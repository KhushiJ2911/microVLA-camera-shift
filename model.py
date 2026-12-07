"""microVLA model and LIBERO cache preparation, vendored from microVLA (MIT)."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import io
import json
import math
import mmap
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from common import DEMO_CACHE


@dataclass
class Config:
    image_size: int = 64
    num_cameras: int = 1
    vocab_size: int = 32
    horizon: int = 10
    action_dim: int = 3
    state_dim: int = 3
    width: int = 256
    depth: int = 6
    heads: int = 4
    head_dim: int = 64
    mlp: int = 1024
    expert_width: int = 128
    expert_mlp: int = 512
    vit_width: int = 192
    vit_depth: int = 4
    vit_heads: int = 3


class RMSNorm(nn.Module):
    def __init__(self, width: int, adaptive: bool = False):
        super().__init__()
        self.modulation = nn.Linear(width, 3 * width) if adaptive else None
        if adaptive:
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)
        else:
            self.scale = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor, cond: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        if self.modulation is None:
            return (y * (1 + self.scale)).to(x.dtype), None
        scale, shift, gate = self.modulation(cond)[:, None].chunk(3, -1)
        return (y * (1 + scale) + shift).to(x.dtype), gate


class GeGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.gelu(gate, approximate="tanh") * value)


class Vision(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.patch = nn.Conv2d(3, c.vit_width, 8, stride=8)
        self.position = nn.Parameter(torch.randn(1, (c.image_size // 8) ** 2, c.vit_width) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(c.vit_width, c.vit_heads, 4 * c.vit_width,
                                       dropout=0, activation="gelu", batch_first=True,
                                       norm_first=True) for _ in range(c.vit_depth)
        ])
        self.norm = nn.LayerNorm(c.vit_width)
        self.project = nn.Linear(c.vit_width, c.width)

    def forward(self, images: Tensor) -> Tensor:
        x = images.float().div(127.5).sub(1).contiguous(memory_format=torch.channels_last)
        x = self.patch(x).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            x = block(x)
        return self.project(self.norm(x))


def attention_mask(prefix_valid: Tensor, horizon: int) -> Tensor:
    """True means allowed; action tokens form one bidirectional suffix block."""
    b, p = prefix_valid.shape
    valid = F.pad(prefix_valid, (0, horizon), value=True)
    group = torch.arange(p + horizon, device=valid.device) >= p
    allowed = group[:, None] >= group[None, :]
    return (allowed[None] & valid[:, None, :])[:, None]  # mask keys only: an all-False query row gives NaN


def rope(x: Tensor, positions: Tensor) -> Tensor:
    freq = 10000 ** (-torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1])
    angle = positions[:, None, :, None].float() * freq
    left, right = x.float().chunk(2, -1)
    return torch.cat((left * angle.cos() - right * angle.sin(),
                      right * angle.cos() + left * angle.sin()), -1).to(x.dtype)


class Expert(nn.Module):
    def __init__(self, width: int, hidden: int, c: Config, adaptive: bool):
        super().__init__()
        self.heads, self.head_dim = c.heads, c.head_dim
        self.attn_norm = RMSNorm(width, adaptive)
        self.ffn_norm = RMSNorm(width, adaptive)
        self.qkv = nn.Linear(width, (c.heads + 2) * c.head_dim, bias=False)
        self.out = nn.Linear(c.heads * c.head_dim, width, bias=False)
        self.ffn = GeGLU(width, hidden)

    def prepare(self, x: Tensor, pos: Tensor, cond: Tensor | None) -> tuple:
        normed, gate = self.attn_norm(x, cond)
        q, k, v = self.qkv(normed).split([self.heads * self.head_dim, self.head_dim, self.head_dim], -1)
        q = q.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        k, v = k[:, None], v[:, None]
        return rope(q, pos), rope(k, pos), v, gate

    def finish(self, x: Tensor, attended: Tensor, gate: Tensor | None, cond: Tensor | None) -> Tensor:
        update = self.out(attended.transpose(1, 2).flatten(2))
        x = x + (update if gate is None else gate * update)
        normed, gate = self.ffn_norm(x, cond)
        update = self.ffn(normed)
        return x + (update if gate is None else gate * update)


class JointBlock(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.prefix = Expert(c.width, c.mlp, c, False)
        self.action = Expert(c.expert_width, c.expert_mlp, c, True)

    def forward(self, p: Tensor | None, a: Tensor | None, mask: Tensor,
                ppos: Tensor, apos: Tensor, cond: Tensor | None, cache: tuple | None = None) -> tuple:
        parts = []
        if p is not None:
            parts.append(self.prefix.prepare(p, ppos, None))
        if a is not None:
            parts.append(self.action.prepare(a, apos, cond))
        q, k, v = (torch.cat([part[i] for part in parts], dim=2) for i in range(3))
        if cache is not None:
            k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
        attended = F.scaled_dot_product_attention(q, k.expand(-1, q.shape[1], -1, -1),
                                                  v.expand(-1, q.shape[1], -1, -1), attn_mask=mask)
        offset = 0
        if p is not None:
            offset = p.shape[1]
            p = self.prefix.finish(p, attended[:, :, :offset], parts[0][3], None)
        if a is not None:
            a = self.action.finish(a, attended[:, :, offset:], parts[-1][3], cond)
        return p, a, (k, v)


class MicroVLA(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.vision = Vision(config)
        self.camera_embedding = nn.Parameter(torch.randn(config.num_cameras, 1, config.width) * 0.02) if config.num_cameras > 1 else None
        self.tokens = nn.Embedding(config.vocab_size + 256 * config.state_dim, config.width)
        nn.init.normal_(self.tokens.weight, std=0.02)
        self.layers = nn.ModuleList([JointBlock(config) for _ in range(config.depth)])
        w = config.expert_width
        self.time_mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.action_in = nn.Linear(config.action_dim, w)
        self.final_norm = RMSNorm(w, True)
        self.action_out = nn.Linear(w, config.action_dim)

    def embed_prefix(self, images: Tensor, state: Tensor, instr: Tensor) -> tuple[Tensor, Tensor]:
        c = self.config
        bins = ((state.clamp(-1, 1) + 1) * 128).long().clamp(max=255)
        ids = bins + c.vocab_size + 256 * torch.arange(c.state_dim, device=state.device)
        words = torch.cat((instr, ids), 1)
        if self.camera_embedding is None:
            visual = self.vision(images)
        else:
            visual = self.vision(images.flatten(0, 1)).unflatten(0, (images.shape[0], c.num_cameras))
            visual = (visual + self.camera_embedding).flatten(1, 2)
        p = torch.cat((visual, self.tokens(words) * math.sqrt(c.width)), 1)
        valid = torch.cat((torch.ones_like(visual[:, :, 0], dtype=torch.bool), instr != 0,
                           torch.ones_like(ids, dtype=torch.bool)), 1)
        return p, valid

    def time_condition(self, t: Tensor) -> Tensor:
        fraction = torch.linspace(0, 1, self.config.expert_width // 2, device=t.device)
        angle = t[:, None] * (2 * math.pi / (0.004 * 1000 ** fraction))
        return self.time_mlp(torch.cat((angle.sin(), angle.cos()), -1))

    def forward(self, images: Tensor, state: Tensor, instr: Tensor, noisy: Tensor, t: Tensor) -> Tensor:
        p, valid = self.embed_prefix(images, state, instr)
        a, cond = self.action_in(noisy), self.time_condition(t)
        pos = F.pad(valid, (0, noisy.shape[1]), value=True).long().cumsum(1) - 1
        mask = attention_mask(valid, noisy.shape[1])
        for layer in self.layers:
            p, a, _ = layer(p, a, mask, pos[:, :p.shape[1]], pos[:, p.shape[1]:], cond)
        return self.action_out(self.final_norm(a, cond)[0])

    def prefix_cache(self, images: Tensor, state: Tensor, instr: Tensor) -> tuple:
        p, valid = self.embed_prefix(images, state, instr)
        pos, cache = valid.long().cumsum(1) - 1, []
        mask = attention_mask(valid, 0)
        for layer in self.layers:
            p, _, kv = layer(p, None, mask, pos, pos[:, :0], None)
            cache.append(kv)
        return cache, valid

    def cached_velocity(self, noisy: Tensor, t: Tensor, cache: list, valid: Tensor) -> Tensor:
        a, cond = self.action_in(noisy), self.time_condition(t)
        pos = valid.sum(1)[:, None] + torch.arange(noisy.shape[1], device=noisy.device)
        mask = F.pad(valid, (0, noisy.shape[1]), value=True)[:, None, None, :]
        for layer, kv in zip(self.layers, cache):
            _, a, _ = layer(None, a, mask, pos[:, :0], pos, cond, kv)
        return self.action_out(self.final_norm(a, cond)[0])

    @torch.no_grad()
    def sample(self, images: Tensor, state: Tensor, instr: Tensor, num_steps: int = 10,
               noise: Tensor | None = None, cached: bool = True) -> Tensor:
        x = torch.randn(state.shape[0], self.config.horizon, self.config.action_dim,
                        device=state.device) if noise is None else noise.clone()
        if cached:
            cache, valid = self.prefix_cache(images, state, instr)
        for step in range(num_steps):
            t = torch.full((x.shape[0],), 1 - step / num_steps, device=x.device)
            v = self.cached_velocity(x, t, cache, valid) if cached else self(images, state, instr, x, t)
            x = x - v / num_steps
        return x

    def loss(self, images: Tensor, state: Tensor, instr: Tensor, actions: Tensor,
             noise: Tensor | None = None, t: Tensor | None = None) -> Tensor:
        noise = torch.randn_like(actions) if noise is None else noise
        # Inverse CDF of Beta(1.5, 1) avoids a CPU distribution sampler.
        t = torch.rand(actions.shape[0], device=actions.device).pow(2 / 3) * 0.999 + 0.001 if t is None else t
        noisy = t[:, None, None] * noise + (1 - t[:, None, None]) * actions
        return F.mse_loss(self(images, state, instr, noisy, t).float(), noise - actions)


def parameter_counts(model: MicroVLA) -> dict[str, int]:
    counts = {"vision": sum(p.numel() for p in model.vision.parameters()),
              "backbone": sum(p.numel() for layer in model.layers for p in layer.prefix.parameters()),
              "action_expert": sum(p.numel() for layer in model.layers for p in layer.action.parameters())}
    counts["embeddings_and_heads"] = sum(p.numel() for p in model.parameters()) - sum(counts.values())
    return {**counts, "total": sum(counts.values())}


def autocast(device: torch.device) -> torch.autocast | nullcontext:
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


REVISION = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
REPO = "HuggingFaceVLA/libero"
DATASET = Path.home() / f".cache/huggingface/hub/datasets--HuggingFaceVLA--libero/snapshots/{REVISION}"
CAMERAS = ("observation.images.image", "observation.images.image2")


def words(text):
    return text.lower().split()


def tokenizer(texts):
    return {"vocab": ["<pad>", "<unk>", *sorted({w for t in texts for w in words(t)})],
            "length": max(map(lambda t: len(words(t)), texts))}


def tokenize(texts, tok, *, truncate=False):
    """Keep training length checks; inference may clip to the saved context length."""
    lookup = {w: i for i, w in enumerate(tok["vocab"])}
    # Reuse the checkpoint's reserved embedding; legacy vocabularies without <unk>
    # use padding (ID 0, masked by MicroVLA), without adding/resizing embeddings.
    unk = lookup.get("<unk>", 0)
    out = np.zeros((len(texts), tok["length"]), dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [lookup.get(w, unk) for w in words(text)]
        if len(ids) > tok["length"]:
            if not truncate:
                raise ValueError("Instruction exceeds saved tokenizer length")
            ids = ids[:tok["length"]]
        out[i, :len(ids)] = ids
    return out


def spatial_tasks():
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    return [suite.get_task(i).language for i in range(suite.n_tasks)]


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def decode_image(value, size):
    # Dataset frames have already undergone LeRobot's 180 degree rotation. Do not flip again.
    if value["bytes"] is None:
        raise ValueError("Expected embedded image bytes")
    with Image.open(io.BytesIO(value["bytes"])) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)).transpose(2, 0, 1)


def array_specs(n, size):
    return {"images": (np.uint8, (n, 2, 3, size, size)), "state": (np.float32, (n, 8)),
            "actions": (np.float32, (n, 7)), "episode": (np.int64, (n,)),
            "task": (np.int64, (n,)), "frame": (np.int64, (n,))}


def open_arrays(cache, manifest, mode="r"):
    return {k: np.memmap(Path(cache) / f"{k}.bin", mode=mode, dtype=dtype, shape=shape)
            for k, (dtype, shape) in array_specs(manifest["frames"], manifest["image_size"]).items()}


def release_pages(array):
    # Random memmap access otherwise grows RSS toward the full 2.93 GB cache.
    if hasattr(array._mmap, "madvise"):
        array._mmap.madvise(mmap.MADV_DONTNEED)


def fit_norm(x):
    low, high = np.quantile(x, [.01, .99], axis=0).astype(np.float32)
    return {"center": ((high + low) / 2).tolist(), "scale": np.maximum((high - low) / 2, 1e-6).tolist()}


def normalize(x, stats):
    return (x - x.new_tensor(stats["center"])) / x.new_tensor(stats["scale"])


def unnormalize(x, stats):
    return x * x.new_tensor(stats["scale"]) + x.new_tensor(stats["center"])


class StreamingSource:
    """Range-read scalar columns; keep at most one full parquet on disk."""
    def __init__(self, cache):
        from huggingface_hub import HfFileSystem
        self.fs = HfFileSystem()
        self.root = f"datasets/{REPO}@{REVISION}/"
        self.scratch = Path(cache) / ".stream-source"
        # Includes partial downloads left by a killed process. Never use the shared HF cache.
        if self.scratch.exists():
            shutil.rmtree(self.scratch)

    def glob(self, pattern):
        return sorted(p.removeprefix(self.root) for p in self.fs.glob(self.root + pattern))

    @contextmanager
    def open(self, file, download=False):
        if not download:
            # No fsspec read-ahead or Arrow pre-buffering of image columns.
            with self.fs.open(self.root + file, "rb", cache_type="none", block_size=64 * 1024) as f:
                yield f
            return
        from huggingface_hub import constants, hf_hub_download
        # Use HTTP streaming: Xet can add persistent chunk caches and large buffers.
        previous_xet = constants.HF_HUB_DISABLE_XET
        constants.HF_HUB_DISABLE_XET = True
        try:
            path = hf_hub_download(REPO, file, repo_type="dataset", revision=REVISION,
                                   local_dir=self.scratch)
            with Path(path).open("rb") as f:
                yield f
        finally:
            constants.HF_HUB_DISABLE_XET = previous_xet
            if self.scratch.exists():
                shutil.rmtree(self.scratch)


def preprocess(source=DATASET, cache=DEMO_CACHE, image_size=128, task_texts=None, seed=0, stream=False):
    """Commit progress per source parquet. Interrupted files are safely replayed in place."""
    import pyarrow.parquet as pq
    source, cache = Path(source), Path(cache)
    remote = StreamingSource(cache) if stream else None
    def paths(pattern):
        return remote.glob(pattern) if remote else sorted(p.relative_to(source).as_posix() for p in source.glob(pattern))

    def batches(file, columns=None, download=False):
        handle = remote.open(file, download) if remote else (source / file).open("rb")
        with handle as f, pq.ParquetFile(f, pre_buffer=False) as parquet:
            yield from parquet.iter_batches(batch_size=32, columns=columns, use_threads=False)

    def metadata(file, columns=None):
        handle = remote.open(file) if remote else (source / file).open("rb")
        with handle as f:
            return pq.read_table(f, columns=columns, use_threads=False, pre_buffer=False).to_pylist()

    texts = spatial_tasks() if task_texts is None else task_texts
    tasks = {r["task_index"]: r["__index_level_0__"] for r in metadata("meta/tasks.parquet")}
    selected = {i: texts.index(t) for i, t in tasks.items() if t in texts}
    if set(tasks[i] for i in selected) != set(texts):
        raise ValueError("Dataset is missing Spatial task languages")
    episodes = []
    columns = ["episode_index", "tasks", "length"]
    for file in paths("meta/episodes/**/*.parquet"):
        episodes.extend(r for r in metadata(file, columns) if len(r["tasks"]) == 1 and r["tasks"][0] in texts)
    episodes.sort(key=lambda r: r["episode_index"])
    if not episodes or len({r["episode_index"] for r in episodes}) != len(episodes):
        raise ValueError("Missing or duplicate episodes")
    offset, by_id = 0, {}
    for r in episodes:
        r["offset"] = offset
        by_id[r["episode_index"]] = r
        offset += r["length"]
    if image_size < 8 or image_size % 8:
        raise ValueError("image_size must be a positive multiple of 8")
    def validate_counts(counts, stage, expected=None):
        expected = {i: ep["length"] for i, ep in by_id.items()} if expected is None else expected
        bad = []
        for i, length in expected.items():
            count = counts.get(i, 0)
            if count != length:
                status = "missing" if count == 0 else "short" if count < length else "excess"
                bad.append(f"{i}: {count}/{length} ({status})")
        if bad:
            raise ValueError(f"Spatial episode frame count mismatch {stage} (episode: found/expected): " + "; ".join(bad))

    # Episode metadata has unreliable data/file_index values. Discover source files
    # using scalar column projection only; unrelated suites need no image reads.
    files, counts = {}, {}
    for file in paths("data/**/*.parquet"):
        found = {}
        for batch in batches(file, ["episode_index", "task_index"]):
            for r in batch.to_pylist():
                i = r["episode_index"]
                if i not in by_id:
                    continue
                if tasks.get(r["task_index"]) != by_id[i]["tasks"][0]:
                    raise ValueError(f"Task mismatch for Spatial episode {i} in {file}")
                found[i] = found.get(i, 0) + 1
                counts[i] = counts.get(i, 0) + 1
        if found:
            files[file] = found
    validate_counts(counts, "before decoding")
    identity = dict(version=2, source=remote.root if remote else str(source.resolve()), image_size=image_size, frames=offset,
                    tasks=texts, episodes=episodes, seed=seed,
                    files={p: {"bytes": remote.fs.size(remote.root + p)} if remote else
                           {"bytes": (source / p).stat().st_size, "mtime_ns": (source / p).stat().st_mtime_ns} for p in files})
    needed = sum(np.dtype(d).itemsize * math.prod(s) for d, s in array_specs(offset, image_size).values())
    path = cache / "manifest.json"
    manifest = None
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["identity"] != identity:
            raise ValueError("Cache configuration/source changed; choose another --cache")
        for name, (dtype, shape) in array_specs(offset, image_size).items():
            if (cache / f"{name}.bin").stat().st_size != np.dtype(dtype).itemsize * math.prod(shape):
                raise ValueError(f"Incomplete cache allocation: {name}")
        if manifest.get("complete"):
            return manifest
    # Account for physical blocks already allocated by an interrupted build, not
    # sparse file lengths. A resume must not require room for a second cache.
    allocated = sum((cache / f"{k}.bin").stat().st_blocks * 512 for k in array_specs(offset, image_size)) if manifest else 0
    required = max(0, needed - allocated) + 2**30
    parent = cache
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    if free < required:
        raise ValueError(f"Insufficient free disk for cache: need {required:,} bytes "
                         f"(cache {needed:,}, already allocated {allocated:,}, plus 1 GiB); have {free:,}")
    cache.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        for name, (dtype, shape) in array_specs(offset, image_size).items():
            with (cache / f"{name}.bin").open("wb") as f:
                f.truncate(np.dtype(dtype).itemsize * math.prod(shape))
        manifest = dict(identity=identity, frames=offset, image_size=image_size, completed_files=[], complete=False)
        atomic_json(path, manifest)
    arrays = open_arrays(cache, manifest, "r+")
    seen, decoded = np.zeros(offset, dtype=bool), {}
    for file in files:
        completed = file in manifest["completed_files"]
        file_decoded = {}
        columns = ["episode_index", "frame_index", "task_index"]
        if not completed:
            columns += [*CAMERAS, "observation.state", "action"]
        # Reconstruct seen frames for committed files without decoding them again.
        for batch in batches(file, columns, download=not completed):
            for r in batch.to_pylist():
                ep = by_id.get(r["episode_index"])
                if ep is None:
                    continue
                frame = r["frame_index"]
                if not 0 <= frame < ep["length"] or r["task_index"] not in selected or tasks[r["task_index"]] != ep["tasks"][0]:
                    raise ValueError(f"Invalid frame/task for Spatial episode {r['episode_index']} in {file}")
                index = ep["offset"] + frame
                if seen[index]:
                    raise ValueError(f"Duplicate frame {frame} for Spatial episode {r['episode_index']} in {file}")
                if not completed:
                    arrays["images"][index] = np.stack([decode_image(r[c], image_size) for c in CAMERAS])
                    arrays["state"][index], arrays["actions"][index] = r["observation.state"], r["action"]
                    arrays["episode"][index], arrays["task"][index], arrays["frame"][index] = r["episode_index"], selected[r["task_index"]], frame
                seen[index] = True
                decoded[r["episode_index"]] = decoded.get(r["episode_index"], 0) + 1
                file_decoded[r["episode_index"]] = file_decoded.get(r["episode_index"], 0) + 1
            if not completed:
                # Bound resident image pages even when a source file is large.
                arrays["images"].flush()
                release_pages(arrays["images"])
        validate_counts(file_decoded, f"after decoding {file}", files[file])
        if completed:
            continue
        for a in arrays.values():
            a.flush()
            release_pages(a)
        manifest["completed_files"].append(file)
        atomic_json(path, manifest)
        print(json.dumps(dict(cached_file=file, completed=len(manifest["completed_files"]), total=len(files))), flush=True)
    validate_counts(decoded, "after decoding")
    # Deterministic, task-stratified episode split; no action chunk ever crosses an episode.
    rng, val_episodes = np.random.default_rng(seed), []
    for text in texts:
        ids = [r["episode_index"] for r in episodes if r["tasks"] == [text]]
        if len(ids) < 2:
            raise ValueError("Need >=2 episodes per task for held-out validation")
        val_episodes.extend(rng.permutation(ids)[:max(1, round(.05 * len(ids)))].tolist())
    train = ~np.isin(arrays["episode"], val_episodes)
    stats = {key: fit_norm(arrays[array][train]) for key, array in (("state", "state"), ("action", "actions"))}
    if not all(np.isfinite(arrays[k]).all() for k in ("state", "actions")):
        raise ValueError("Nonfinite state/action data")
    manifest.update(complete=True, val_episodes=val_episodes, norm=stats, tokenizer=tokenizer(texts),
                    cache_bytes=needed, normalization="train-episode q01/q99; no gripper inversion", orientation="LeRobot canonical; no additional flip")
    manifest["fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    atomic_json(path, manifest)
    return manifest


class Batches:
    """Vectorized NumPy gathers, pinned transfers, no worker copies or decoded-image queue."""
    def __init__(self, cache, horizon, seed=0):
        self.meta = json.loads((Path(cache) / "manifest.json").read_text())
        if not self.meta["complete"]:
            raise ValueError("Run --preprocess first")
        self.arrays = open_arrays(cache, self.meta)
        self.horizon, self.rng = horizon, np.random.default_rng(seed)
        val = np.isin(self.arrays["episode"], self.meta["val_episodes"])
        self.indices = {"train": np.flatnonzero(~val), "val": np.flatnonzero(val)}
        self.ends = np.empty(self.meta["frames"], dtype=np.int64)
        for ep in self.meta["identity"]["episodes"]:
            self.ends[ep["offset"]:ep["offset"] + ep["length"]] = ep["offset"] + ep["length"] - 1
        self.instructions = tokenize(self.meta["identity"]["tasks"], self.meta["tokenizer"])

    def batch(self, size, device, split="train", rng=None):
        rng = self.rng if rng is None else rng
        idx = rng.choice(self.indices[split], size)
        future = np.minimum(idx[:, None] + np.arange(self.horizon), self.ends[idx, None])
        a = self.arrays
        values = [a["images"][idx], a["state"][idx], self.instructions[a["task"][idx]], a["actions"][future]]
        release_pages(a["images"])
        tensors = []
        for value in values:
            t = torch.from_numpy(np.ascontiguousarray(value))
            if device.type == "cuda":
                t = t.pin_memory()
            tensors.append(t.to(device, non_blocking=True))
        images, state, instr, actions = tensors
        return images, normalize(state, self.meta["norm"]["state"]), instr, normalize(actions, self.meta["norm"]["action"])


def augment(images, pad=4):
    b, cameras, channels, h, w = images.shape
    x = F.pad(images.flatten(0, 1).float(), (pad,) * 4, mode="replicate")
    shifts = torch.randint(2 * pad + 1, (b * cameras, 2), device=images.device)
    y = shifts[:, 0, None, None] + torch.arange(h, device=x.device)[None, :, None]
    z = shifts[:, 1, None, None] + torch.arange(w, device=x.device)[None, None, :]
    return x.permute(0, 2, 3, 1)[torch.arange(len(x), device=x.device)[:, None, None], y, z].permute(0, 3, 1, 2).to(torch.uint8).reshape_as(images)


def color_jitter(images, strength=.1):
    # Share small brightness/contrast changes across a sample's cameras.
    x = images.float()
    shape = (len(x), 1, 1, 1, 1)
    brightness, contrast = [torch.empty(shape, device=x.device).uniform_(1 - strength, 1 + strength)
                            for _ in range(2)]
    mean = x.mean(dim=(-3, -2, -1), keepdim=True)
    return ((x - mean) * contrast + mean).mul_(brightness).round_().clamp_(0, 255).to(images.dtype)


@torch.no_grad()
def update_ema(ema, model, decay):
    for name, param in model.named_parameters():
        if param.requires_grad:
            ema[name].lerp_(param.detach(), 1 - decay)


class TinyPolicy(nn.Module):
    """LeRobot rollout adapter: canonical RGB/state in, raw relative 7-D commands out."""
    def __init__(self, ckpt, device="cuda"):
        super().__init__()
        self.model = MicroVLA(Config(**ckpt["config"])).to(device).eval()
        self.model.load_state_dict({**ckpt["model"], **(ckpt.get("ema") or {})})
        self.norm, self.tok = ckpt["norm"], ckpt["tokenizer"]
        self.config = SimpleNamespace(chunk_size=self.model.config.horizon, max_action_dim=7,
                                      n_action_steps=self.model.config.horizon,
                                      use_visual_memory=False, use_proprioceptive_memory=False)

    def prepare(self, batch):
        device = next(self.parameters()).device
        images = []
        for key in CAMERAS:
            value = batch[key]
            x = torch.as_tensor(value.copy() if isinstance(value, np.ndarray) else value)
            if x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            if x.dtype != torch.uint8:  # LeRobot canonical preparation scales RGB into [0,1].
                x = x.float().mul(255).round().clamp(0, 255).to(torch.uint8)
            # PIL bilinear, identical to cache preprocessing (two small images per chunk).
            images.append(torch.stack([torch.from_numpy(np.array(Image.fromarray(im.permute(1, 2, 0).cpu().numpy()).resize(
                (self.model.config.image_size,) * 2, Image.Resampling.BILINEAR))).permute(2, 0, 1) for im in x]))
        value = batch["observation.state"]
        state = torch.as_tensor(value.copy() if isinstance(value, np.ndarray) else value, device=device, dtype=torch.float32)
        instr = torch.from_numpy(tokenize(batch["task"], self.tok, truncate=True)).to(device)
        images, state = torch.stack(images, 1).to(device), normalize(state, self.norm["state"])
        return images, state, instr

    @torch.no_grad()
    def predict_action_chunk(self, batch, *, noise, num_steps):
        obs = batch["tiny_inputs"] if "tiny_inputs" in batch else self.prepare(batch)
        actions = self.model.sample(*obs, num_steps=num_steps, noise=noise)
        return actions

    def postprocess(self, actions):
        return unnormalize(actions.float(), self.norm["action"]).clamp(-1, 1)

def main():
    parser = argparse.ArgumentParser(description="Build or resume the 128 px LIBERO-Spatial demo cache.")
    parser.add_argument("--source", type=Path, default=DATASET, help="local pinned HF snapshot")
    parser.add_argument("--cache", type=Path, default=DEMO_CACHE)
    parser.add_argument("--stream", action="store_true", help="stream the pinned HF dataset one parquet at a time")
    args = parser.parse_args()
    meta = preprocess(args.source, args.cache, image_size=128, seed=0, stream=args.stream)
    print(json.dumps(dict(frames=meta["frames"], fingerprint=meta["fingerprint"])))


if __name__ == "__main__":
    main()

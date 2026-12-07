"""Train MicroVLA on a fixed number of LIBERO-Spatial demos per task."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import DEMO_CACHE, atomic_write, sync_directory, wandb_run
import model as mv
from policies import checkpoint_digest as file_sha256, normalization_digest as norm_digest, torch_save
from sft_mixture import AuxWindows, CoTrainVLA, MixtureBatches, RobotWindows, masked_flow_loss, deployment_weights


SAVE_EVERY = 250


def select_episodes(meta, demos_per_task, seed, eligible_ids=None):
    if demos_per_task < 1:
        raise ValueError("--demos-per-task must be positive")
    rng = np.random.default_rng(seed)
    held_out = set(meta["val_episodes"])
    identity = meta["identity"]
    eligible = None if eligible_ids is None else set(eligible_ids)
    selected = []
    for task in identity["tasks"]:
        candidates = sorted({ep["episode_index"] for ep in identity["episodes"]
                             if (ep["tasks"] == [task] and ep["episode_index"] not in held_out
                                 and (eligible is None or ep["episode_index"] in eligible))})
        if len(candidates) < demos_per_task:
            raise ValueError(f"Task {task!r} has {len(candidates)} training demos, need {demos_per_task}")
        selected.extend(rng.choice(candidates, demos_per_task, replace=False).tolist())
    return sorted(selected)


def training_rows(arrays, episode_ids):
    return np.flatnonzero(np.isin(arrays["episode"], episode_ids))


def pack_subset(cache, demos_per_task, demo_seed, out_path, *, episode_ids=None, verbose=True):
    """Write a compressed NPZ containing only the selected training episodes."""
    data = mv.Batches(cache, horizon=16)
    if episode_ids is None:
        episode_ids = select_episodes(data.meta, demos_per_task, demo_seed)
    else:
        episode_ids = sorted(set(episode_ids))
        available = set(data.arrays["episode"][data.indices["train"]])
        if not episode_ids or not set(episode_ids) <= available:
            raise ValueError("Some selected base episodes are absent from the cache's training split")
    rows = training_rows(data.arrays, episode_ids)
    episodes = []
    chosen = set(episode_ids)
    for ep in sorted(data.meta["identity"]["episodes"], key=lambda ep: ep["offset"]):
        if ep["episode_index"] in chosen:
            episodes.append(dict(ep, offset=int(np.searchsorted(rows, ep["offset"]))))
    meta = {key: data.meta[key] for key in ("image_size", "fingerprint", "tokenizer")}
    meta["norm"] = fit_robot_norm(data.arrays, rows)
    meta["norm_sha256"] = norm_digest(meta["norm"])
    meta.update(complete=True, frames=len(rows), val_episodes=[], episode_ids=episode_ids,
                demos_per_task=demos_per_task, demo_seed=demo_seed,
                identity=dict(tasks=data.meta["identity"]["tasks"], episodes=episodes))
    manifest = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    out_path = Path(out_path)
    with atomic_write(out_path, "wb") as output, ZipFile(output, "w", ZIP_DEFLATED, compresslevel=1) as pack:
        with pack.open("manifest.npy", "w") as entry:
            np.lib.format.write_array(entry, manifest, allow_pickle=False)
        for name, (dtype, shape) in mv.array_specs(len(rows), meta["image_size"]).items():
            with pack.open(f"{name}.npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array_header_2_0(entry, dict(
                    descr=np.dtype(dtype).str, fortran_order=False, shape=shape))
                source = data.arrays[name]
                for start in range(0, len(rows), 64):
                    entry.write(source[rows[start:start + 64]].tobytes())
                    if name == "images":
                        mv.release_pages(source)
    if verbose:
        size = out_path.stat().st_size
        raw_size = sum(np.dtype(dtype).itemsize * math.prod(shape)
                       for dtype, shape in mv.array_specs(len(rows), meta["image_size"]).values())
        print(json.dumps(dict(demos_per_task=demos_per_task, selected_episodes=len(episode_ids),
                              training_frames=len(rows), pack_bytes=size, uncompressed_bytes=raw_size,
                              pack_mib=round(size / 2**20, 2))), flush=True)
    return out_path


def pack_manifest(path):
    with np.load(path, allow_pickle=False) as pack:
        return json.loads(pack["manifest"].tobytes())


def check_pack_header(entry, name, dtype, shape):
    if np.lib.format.read_magic(entry) != (2, 0):
        raise ValueError(f"Invalid NPZ array format for {name}")
    if np.lib.format.read_array_header_2_0(entry) != (shape, False, np.dtype(dtype)):
        raise ValueError(f"Invalid array layout for {name}")


def unpack_demo_cache(path, cache, meta):
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "manifest.json").write_text(json.dumps(meta))
    with ZipFile(path) as pack:
        for name, (dtype, shape) in mv.array_specs(meta["frames"], meta["image_size"]).items():
            target = cache / f"{name}.bin"
            with pack.open(f"{name}.npy") as entry, target.open("wb") as output:
                check_pack_header(entry, name, dtype, shape)
                shutil.copyfileobj(entry, output, length=2**20)
            if target.stat().st_size != math.prod(shape) * np.dtype(dtype).itemsize:
                raise ValueError(f"Invalid array size for {name}")


def fit_robot_norm(arrays, rows):
    return {key: mv.fit_norm(arrays[field][rows]) for key, field in (("state", "state"), ("action", "actions"))}


def frozen_robot_norm(args, fitted):
    if path := getattr(args, "norm_from", None):
        checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True, mmap=True)
        norm = checkpoint["norm"]
        for key, dim in (("state", 8), ("action", 7)):
            center, scale = (np.asarray(norm[key][field]) for field in ("center", "scale"))
            if (center.shape != (dim,) or scale.shape != (dim,) or not np.isfinite(center).all()
                    or not np.isfinite(scale).all() or (scale <= 0).any()):
                raise ValueError(f"Invalid frozen robot {key} normalization")
        if checkpoint.get("norm_sha256", norm_digest(norm)) != norm_digest(norm):
            raise ValueError("Frozen robot normalization hash disagrees with the checkpoint")
        return norm
    return fitted


class PinnedBatches:
    """Keep images in pinned RAM and small gather/normalization tensors on the GPU."""

    def __init__(self, path, meta, horizon, seed, device):
        self.meta, self.horizon = meta, horizon
        self.rng = np.random.default_rng(seed)
        self.indices = {"train": np.arange(meta["frames"]), "val": np.empty(0, dtype=np.int64)}
        dtype, shape = mv.array_specs(meta["frames"], meta["image_size"])["images"]
        self.images = torch.empty(shape, dtype=torch.uint8, pin_memory=device.type == "cuda")
        # Decompress directly into the tensor to avoid a second full image buffer at startup.
        pixels = memoryview(self.images.numpy()).cast("B")
        with ZipFile(path) as pack, pack.open("images.npy") as entry:
            check_pack_header(entry, "images", dtype, shape)
            offset = 0
            while offset < len(pixels):
                count = entry.readinto(pixels[offset:offset + 2**20])
                if not count:
                    raise ValueError("Truncated image array in demo pack")
                offset += count
            if entry.read(1):
                raise ValueError("Invalid image array size in demo pack")
        with np.load(path, allow_pickle=False) as pack:
            self.state = mv.normalize(torch.from_numpy(pack["state"]).to(device), meta["norm"]["state"])
            self.actions = mv.normalize(torch.from_numpy(pack["actions"]).to(device), meta["norm"]["action"])
            instructions = mv.tokenize(meta["identity"]["tasks"], meta["tokenizer"])
            self.tokens = torch.from_numpy(instructions[pack["task"]]).to(device)
        ends = np.empty(meta["frames"], dtype=np.int64)
        for ep in meta["identity"]["episodes"]:
            stop = ep["offset"] + ep["length"]
            ends[ep["offset"]:stop] = stop - 1
        self.ends = torch.from_numpy(ends).to(device)
        self.offsets = torch.arange(horizon, device=device)

    def batch(self, size, device):
        return self.window_batch(self.rng.choice(self.indices["train"], size), device)[:4]

    def window_batch(self, rows, device):
        rows = torch.from_numpy(rows)
        images = torch.empty((len(rows), *self.images.shape[1:]), dtype=self.images.dtype,
                             pin_memory=self.images.is_pinned())
        torch.index_select(self.images, 0, rows, out=images)
        if device.type == "cuda":
            rows = rows.pin_memory()
        rows = rows.to(device, non_blocking=True)
        future = rows[:, None] + self.offsets
        ends = self.ends[rows, None]
        return (images.to(device, non_blocking=True), self.state[rows], self.tokens[rows],
                self.actions[torch.minimum(future, ends)], future <= ends)


@contextmanager
def training_batches(args, horizon, device=None):
    pack_path = getattr(args, "pack", None)
    demo_seed = getattr(args, "demo_seed", 0)
    if pack_path is None:
        data = mv.Batches(args.cache, horizon=horizon, seed=args.seed)
        episode_ids = select_episodes(data.meta, args.demos_per_task, demo_seed)
        data.indices["train"] = training_rows(data.arrays, episode_ids)
        data.meta["norm"] = frozen_robot_norm(args, fit_robot_norm(data.arrays, data.indices["train"]))
        yield data, episode_ids
        return

    meta = pack_manifest(pack_path)
    if (meta["demos_per_task"], meta.get("demo_seed", meta.get("seed"))) != (args.demos_per_task, demo_seed):
        raise ValueError("--demos-per-task and --demo-seed must match the pack")
    # Older packs used the full-cache stats. Refit from the packed robot rows.
    with np.load(pack_path, allow_pickle=False) as pack:
        meta["norm"] = frozen_robot_norm(args, fit_robot_norm(pack, slice(None)))
    if getattr(args, "pin_pack", False):
        yield PinnedBatches(pack_path, meta, horizon, args.seed, device), meta["episode_ids"]
        return
    with TemporaryDirectory(prefix="sft-pack-") as folder:
        cache = Path(folder)
        unpack_demo_cache(pack_path, cache, meta)
        yield mv.Batches(cache, horizon=horizon, seed=args.seed), meta["episode_ids"]


def load_teacher(device, *, dtype=None):
    from transformers import SiglipVisionModel

    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224", local_files_only=True,
                                             torch_dtype=dtype).to(device).eval().requires_grad_(False)


def distill_loss(model, images, teacher, head):
    rows = torch.arange(len(images), device=images.device)
    cameras = torch.randint(2, (len(images),), device=images.device)
    images = images[rows, cameras]
    with torch.no_grad():
        pixels = F.interpolate(images.float().div(127.5).sub(1), size=model.config.image_size * 2,
                               mode="bilinear", align_corners=False)
        target = teacher(pixel_values=pixels.to(next(teacher.parameters()).dtype),
                         interpolate_pos_encoding=True).last_hidden_state.float()
        target = F.layer_norm(target, target.shape[-1:])
    pred = head(model.vision(images)).float()
    return (1 - F.cosine_similarity(pred, target, dim=-1)).mean() + F.mse_loss(pred, target)


def validation_loss(model, data, size, device):
    model.eval()
    devices = [device] if device.type == "cuda" else []
    with torch.no_grad(), mv.autocast(device), torch.random.fork_rng(devices=devices):
        torch.manual_seed(12345)
        rng = np.random.default_rng(12345)
        return sum(model.loss(*data.batch(size, device, "val", rng)).item() for _ in range(4)) / 4


def train_phase(phase, model, data, batches, device, args, settings, path, ckpt, ema, run):
    distill = phase == "distill"
    total = args.distill_steps if distill else args.steps
    size = args.distill_batch_size if distill else args.batch_size
    base_lr = 1e-3 if distill else args.lr
    fp32 = getattr(args, "fp32", False)
    teacher = head = None
    if distill:
        teacher = load_teacher(device, dtype=torch.float32) if fp32 else load_teacher(device)
        head = nn.Linear(model.config.width, teacher.config.hidden_size).to(device)
        params = [*model.vision.parameters(), *head.parameters()]
    else:
        params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=.01)
    first = 1
    if ckpt is not None:
        restore_training(ckpt, model, batches, ema)
        if ckpt["phase"] == phase:
            first = ckpt["step"] + 1
            opt.load_state_dict(ckpt["opt"])
            batches.restore_counts(ckpt["exposure"])
            if head is not None:
                head.load_state_dict(ckpt["head"])
    if args.compile and not distill and first <= total:
        from torch._inductor import config as inductor_config

        inductor_config.compile_threads = 1
        model.forward = torch.compile(model.forward)

    start = time.perf_counter()
    for step in range(first, total + 1):
        model.train()
        batch = batches.batch(distill_rows=size if distill else None)
        images = mv.augment(batch["images"])
        if args.color_jitter:
            images = mv.color_jitter(images)
        images[:, 1].masked_fill_(~batch["has_wrist"][:, None, None, None], 0)
        batch["images"] = images
        opt.zero_grad(set_to_none=True)
        with (nullcontext() if fp32 else mv.autocast(device)):
            loss = (distill_loss(model, images, teacher, head) if distill
                    else masked_flow_loss(model, batch))
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.)
        lr = base_lr * min(step / 100, 1) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / total)))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        if ema is not None:
            mv.update_ema(ema, model, args.ema)

        save = step % SAVE_EVERY == 0 or step == total
        metrics = {}
        if step % 50 == 0 or step == total:
            value = loss.item()
            rate = (step - first + 1) / (time.perf_counter() - start)
            vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
            print(json.dumps(dict(phase=phase, step=step, loss=value, lr=lr, steps_per_s=rate,
                                  eta_minutes=(total - step) / rate / 60, peak_vram_mb=vram,
                                  exposure={source: counts["rows"] for source, counts in batches.counts().items()})),
                  flush=True)
            metrics = {f"{phase}/loss": value, f"{phase}/lr": lr, f"{phase}/steps_per_s": rate}
            if vram is not None:
                metrics[f"{phase}/peak_vram_mb"] = vram
        if save:
            if not distill and data.indices["val"].size:
                val = validation_loss(model, data, size, device)
                metrics["val/loss"] = val
                print(json.dumps(dict(step=step, val_loss=val)), flush=True)
            save_training(path, model, opt, phase, step, data.meta, settings, batches, head, ema)
            write_json(path.with_name(f"exposure-{phase}.json"), batches.counts())
            for source, counts in batches.counts().items():
                metrics[f"{phase}/exposure/{source}"] = counts["rows"]
                metrics.update({f"{phase}/exposure/{source}/{task}": values["rows"]
                                for task, values in counts["tasks"].items()})
        if metrics:
            offset = ckpt["step"] if ckpt is not None and ckpt["phase"] == "distill" else args.distill_steps
            run.log(metrics, step=step if distill else offset + step)
    if first > total and ckpt is not None:
        write_json(path.with_name(f"exposure-{phase}.json"), batches.counts())


def write_json(path, value):
    with atomic_write(path, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")


def save_training(path, model, opt, phase, step, meta, settings, batches, head, ema):
    weights, conditioning = deployment_weights(model.state_dict())
    state = dict(config=asdict(model.config), model=weights, conditioning=conditioning,
                 opt=opt.state_dict(), phase=phase, step=step, norm=meta["norm"],
                 norm_sha256=norm_digest(meta["norm"]), tokenizer=meta["tokenizer"],
                 cache_fingerprint=meta["fingerprint"], settings=dict(settings),
                 numpy_rng=batches.rng.bit_generator.state, extra_rng=batches.extra_rng.bit_generator.state,
                 torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
                 head=head.state_dict() if head is not None else None, exposure=batches.counts())
    if ema is not None:
        state["ema"], state["ema_conditioning"] = deployment_weights(ema)
    torch_save(path, state)
    sync_directory(path.parent)


def restore_training(ckpt, model, batches, ema):
    model.load_state_dict({**ckpt["model"], **ckpt["conditioning"]})
    if ema is not None:
        for name, value in {**ckpt["ema"], **ckpt["ema_conditioning"]}.items():
            ema[name].copy_(value)
    batches.rng.bit_generator.state = ckpt["numpy_rng"]
    batches.extra_rng.bit_generator.state = ckpt["extra_rng"]
    torch.set_rng_state(ckpt["torch_rng"])
    if ckpt["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ckpt["cuda_rng"])


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def validate_settings(args):
    if args.phase not in ("both", "distill", "fm"):
        raise ValueError("Use --phase both, distill or fm")
    if min(args.demos_per_task, args.distill_batch_size) <= 0 or not 0 < args.lr < math.inf:
        raise ValueError("Demo count, batch sizes and learning rate must be positive")
    if min(args.steps, args.distill_steps, args.seed, args.demo_seed) < 0:
        raise ValueError("Use nonnegative step counts and seeds")
    if ((args.phase == "distill" and not args.distill_steps) or (args.phase == "fm" and not args.steps)
            or (args.phase == "both" and not (args.steps or args.distill_steps))):
        raise ValueError("At least one step is required in a selected phase")
    if args.init_from and args.phase != "fm":
        raise ValueError("--init-from requires --phase fm")
    if args.ema is not None and not 0 <= args.ema < 1:
        raise ValueError("--ema must be in [0, 1)")
    if args.aux_rows is None:
        args.aux_rows = 16 if args.aux_pack else 0
    if args.batch_size is None:
        args.batch_size = (args.robot_rows + args.aux_rows if args.robot_rows is not None
                           else 64 if args.aux_rows else 32)
    if args.robot_rows is None:
        args.robot_rows = args.batch_size - args.aux_rows
    if (args.robot_rows < 1 or args.aux_rows < 0 or args.robot_rows + args.aux_rows != args.batch_size
            or bool(args.aux_rows) != bool(args.aux_pack)):
        raise ValueError("Batch size must equal positive robot rows plus aux rows; aux rows require an aux pack")


def run_sft(args, *, config=None):
    for key, default in dict(phase="both", demo_seed=0, init_from=None, norm_from=None, aux_pack=None,
                             robot_rows=None, aux_rows=None).items():
        if not hasattr(args, key):
            setattr(args, key, default)
    validate_settings(args)
    device = torch.device(args.device)
    torch.set_num_threads(4 if device.type == "cuda" else 1)
    torch.manual_seed(args.seed)
    with ExitStack() as stack:
        stack.enter_context(output_lock(args.out))
        data, episode_ids = stack.enter_context(training_batches(
            args, horizon=16 if config is None else config.horizon, device=device))
        do_fm = args.phase != "distill" and args.steps > 0
        aux = None
        if do_fm and args.aux_pack:
            folder = stack.enter_context(TemporaryDirectory(prefix="sft-aux-"))
            aux = AuxWindows(Path(args.aux_pack).expanduser(), folder, data.horizon,
                             data.meta["image_size"], data.meta["tokenizer"])
        return _run_sft(args, config, device, data, episode_ids, aux)


def _run_sft(args, config, device, data, episode_ids, aux):
    config = config or mv.Config(image_size=data.meta["image_size"], num_cameras=2,
                                 vocab_size=len(data.meta["tokenizer"]["vocab"]), horizon=data.horizon,
                                 state_dim=8, action_dim=7)
    settings = {k: getattr(args, k) for k in ("steps", "distill_steps", "batch_size", "distill_batch_size",
                                            "lr", "seed", "demo_seed", "ema", "color_jitter", "demos_per_task",
                                            "robot_rows", "aux_rows", "phase", "compile")}
    settings["fp32"] = getattr(args, "fp32", False)
    settings["episode_ids"] = episode_ids
    settings["aux_pack_sha256"] = file_sha256(args.aux_pack) if aux is not None else None
    settings["init_from_sha256"] = file_sha256(args.init_from) if args.init_from else None
    fingerprint = data.meta["fingerprint"]
    norm_hash = norm_digest(data.meta["norm"])
    distill_path, fm_path = args.out / "distill.pt", args.out / "latest.pt"
    do_distill = args.phase != "fm" and args.distill_steps > 0
    do_fm = args.phase != "distill" and args.steps > 0
    path = fm_path if do_fm else distill_path

    def load(source):
        ckpt = torch.load(Path(source).expanduser(), map_location="cpu", weights_only=True, mmap=True)
        if (ckpt["config"] != asdict(config) or ckpt["cache_fingerprint"] != fingerprint
                or ckpt["settings"]["episode_ids"] != episode_ids or ckpt["settings"]["seed"] != args.seed
                or ckpt["norm_sha256"] != norm_hash or norm_digest(ckpt["norm"]) != norm_hash
                or ckpt["settings"]["ema"] != args.ema or ckpt["tokenizer"] != data.meta["tokenizer"]
                or (ckpt["cuda_rng"] is not None) != (device.type == "cuda")):
            raise ValueError("Checkpoint requires matching model, cache, demos, seed, normalization, EMA and device type")
        return ckpt

    ckpt = None
    if args.resume:
        source = distill_path if do_distill and not path.exists() else path
        ckpt = load(source)
        if ckpt["settings"] != settings:
            raise ValueError("Resume requires the same training settings")
    elif distill_path.exists() or fm_path.exists():
        raise FileExistsError(f"A checkpoint exists in {args.out}. Use --resume or choose another --out.")
    elif args.init_from:
        ckpt = load(args.init_from)
        if ckpt["phase"] != "distill" or ckpt["step"] != ckpt["settings"]["distill_steps"]:
            raise ValueError("--init-from requires a completed distillation checkpoint")

    write_json(args.out / "episodes.json", dict(
        **settings, cache_fingerprint=fingerprint, norm=data.meta["norm"], norm_sha256=norm_hash,
        robot_frames=len(data.indices["train"]), aux_frames=aux.frames if aux else 0,
        aux_norm_sha256=aux.norm_sha256 if aux else None))
    model = CoTrainVLA(config).to(device)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema is not None else None
    robot = RobotWindows(data, episode_ids)
    print(json.dumps(dict(selected_episodes=len(episode_ids), training_frames=len(data.indices["train"]),
                          norm_sha256=norm_hash, parameters=mv.parameter_counts(model))), flush=True)
    run = wandb_run(group="cotrain", name=args.out.name, config={**settings, "model_config": asdict(config)},
                    mode=args.wandb)
    try:
        if do_distill and (ckpt is None or ckpt["phase"] == "distill"):
            batches = MixtureBatches(robot, None, args.seed, args.robot_rows, 0, device)
            train_phase("distill", model, data, batches, device, args, settings, distill_path, ckpt, ema, run)
            if do_fm:
                ckpt = load(distill_path)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        if do_fm:
            batches = MixtureBatches(robot, aux, args.seed, args.robot_rows, args.aux_rows, device)
            train_phase("train", model, data, batches, device, args, settings, fm_path, ckpt, ema, run)
    finally:
        run.finish()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos-per-task", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--distill-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--distill-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema", type=float)
    parser.add_argument("--color-jitter", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--demo-seed", type=int, default=0)
    parser.add_argument("--phase", choices=("both", "distill", "fm"), default="both")
    parser.add_argument("--init-from", type=Path, help="completed distillation checkpoint for --phase fm")
    parser.add_argument("--norm-from", type=Path, help="checkpoint containing frozen robot normalization")
    parser.add_argument("--aux-pack", type=Path)
    parser.add_argument("--robot-rows", type=int)
    parser.add_argument("--aux-rows", type=int)
    parser.add_argument("--out", type=Path, default=Path("runs/libero_tiny"), help="directory for checkpoints and manifests")
    parser.add_argument("--cache", type=Path, default=DEMO_CACHE)
    parser.add_argument("--pack", type=Path, help="use a training-only NPZ made by pack_subset")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--wandb", nargs="?", const="online", default="disabled", choices=("online", "offline", "disabled"))
    args = parser.parse_args()
    try:
        validate_settings(args)
    except ValueError as exc:
        parser.error(str(exc))
    run_sft(args)


if __name__ == "__main__":
    main()

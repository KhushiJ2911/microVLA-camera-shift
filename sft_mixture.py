"""Episode-balanced SFT batches and the source-conditioned flow loss."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from policies import normalization_digest
import model as mv


def to_device(array, device):
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    if device.type == "cuda":
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=True)


class WindowSampler:
    """Sample a task, a trajectory within it, and a valid start within that trajectory."""

    def __init__(self, episodes, horizon, supervised=None):
        self.by_task = defaultdict(list)
        for task, episode, offset, length in episodes:
            stop = offset + length
            starts = np.arange(offset, max(offset + 1, stop - horizon + 1))
            if supervised is not None:
                counts = np.pad(supervised[offset:stop].cumsum(), (1, 0))

                def valid(rows):
                    return counts[np.minimum(rows + horizon, stop) - offset] > counts[rows - offset]

                starts = starts[valid(starts)]
                if not len(starts):
                    candidates = np.arange(offset, stop)
                    starts = candidates[valid(candidates)]
                if not len(starts):
                    raise ValueError(f"Aux episode {episode} in task {task} has no valid action targets")
            self.by_task[str(task)].append((str(episode), starts))
        self.tasks = sorted(self.by_task)
        if not self.tasks:
            raise ValueError("Each sampled source requires at least one trajectory")

    def sample(self, size, rng, exposure):
        rows = np.empty(size, dtype=np.int64)
        for i, task_index in enumerate(rng.integers(len(self.tasks), size=size)):
            task = self.tasks[task_index]
            episodes = self.by_task[task]
            episode, starts = episodes[rng.integers(len(episodes))]
            rows[i] = starts[rng.integers(len(starts))]
            exposure[task][episode] += 1
        return rows


class RobotWindows:
    def __init__(self, data, episode_ids):
        self.data = data
        chosen = set(episode_ids)
        self.sampler = WindowSampler(
            ((ep["tasks"][0], ep["episode_index"], ep["offset"], ep["length"])
             for ep in data.meta["identity"]["episodes"] if ep["episode_index"] in chosen), data.horizon)
        self.offsets = np.arange(data.horizon)

    def batch(self, rows, device):
        data = self.data
        if hasattr(data, "window_batch"):
            images, state, tokens, actions, real = data.window_batch(rows, device)
        else:
            arrays = data.arrays
            future = rows[:, None] + self.offsets
            ends = data.ends[rows, None]
            images, state, tokens, actions, real = (to_device(value, device) for value in
                (arrays["images"][rows], arrays["state"][rows], data.instructions[arrays["task"][rows]],
                 arrays["actions"][np.minimum(future, ends)], future <= ends))
            mv.release_pages(arrays["images"])
            state = mv.normalize(state, data.meta["norm"]["state"])
            actions = mv.normalize(actions, data.meta["norm"]["action"])
        return dict(images=images, state=state, tokens=tokens, actions=actions, mask=real[..., None].expand_as(actions),
                    source=torch.zeros(len(rows), dtype=torch.long, device=device),
                    has_wrist=torch.ones(len(rows), dtype=torch.bool, device=device),
                    has_state=torch.ones(len(rows), dtype=torch.bool, device=device))


def flags(array, name, shapes):
    if array.shape not in shapes or not np.isin(array, (0, 1)).all():
        raise ValueError(f"Invalid shape or non-boolean values for auxiliary {name}")
    return array.astype(bool, copy=False)


class AuxWindows:
    """Memory-map extracted RGB arrays so host RAM does not scale with the auxiliary pack."""

    def __init__(self, path, folder, horizon, image_size, tokenizer):
        self.images = {}
        with ZipFile(path) as archive, np.load(path, allow_pickle=False) as pack:
            for field in ("agentview", "wrist"):
                if field in pack.files:
                    target = Path(folder) / f"{field}.npy"
                    with archive.open(f"{field}.npy") as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output, length=2**20)
                    self.images[field] = np.load(target, mmap_mode="r", allow_pickle=False)
            actions = np.asarray(pack["actions"], dtype=np.float32)
            self.frames = count = len(actions)
            self.mask = np.broadcast_to(flags(pack["action_mask"], "action_mask", {(7,), (count, 7)}), (count, 7))
            state = np.asarray(pack["state"], dtype=np.float32) if "state" in pack.files else None
            self.has_state = np.broadcast_to(flags(pack["has_state"], "has_state", {(), (count,)}), (count,))
            self.has_wrist = np.broadcast_to(flags(pack["has_wrist"], "has_wrist", {(), (count,)}), (count,))
            tasks, episodes, instructions = (pack[k] for k in ("task_id", "episode_id", "instruction"))
            info = pack["norm"]
            norm = json.loads(info.tobytes() if info.dtype == np.uint8 else info.item())
        if (not count or actions.shape != (count, 7) or not np.isfinite(actions[self.mask]).all()
                or not all(a.shape == (count,) for a in (tasks, episodes, instructions))
                or any(a.dtype.kind not in "iuU" for a in (tasks, episodes))
                or instructions.dtype.kind != "U" or any(not text.strip() for text in instructions)):
            raise ValueError("Invalid auxiliary actions or per-frame task, episode or instruction arrays")
        if "agentview" not in self.images or (self.has_wrist.any() and "wrist" not in self.images):
            raise ValueError("Auxiliary agentview and all flagged wrist images are required")
        for field, images in self.images.items():
            if images.shape != (count, 3, image_size, image_size) or images.dtype != np.uint8:
                raise ValueError(f"Invalid auxiliary {field} layout")
        if (state is None and self.has_state.any()) or (
                state is not None and (state.shape != (count, 8) or not np.isfinite(state[self.has_state]).all())):
            raise ValueError("Invalid or missing flagged auxiliary state")
        dims = {"action": 7, **({"state": 8} if self.has_state.any() else {})}
        for key, dim in dims.items():
            center, scale = (np.asarray(norm[key][field], dtype=np.float32) for field in ("center", "scale"))
            if (center.shape != (dim,) or scale.shape != (dim,) or not np.isfinite(center).all()
                    or not np.isfinite(scale).all() or (scale <= 0).any()):
                raise ValueError(f"Invalid frozen auxiliary {key} normalization")
        self.norm_sha256 = normalization_digest(norm)
        self.actions = mv.normalize(torch.from_numpy(np.where(self.mask, actions, 0)), norm["action"]).numpy()
        self.state = np.zeros((count, 8), dtype=np.float32)
        if self.has_state.any():
            self.state[self.has_state] = mv.normalize(torch.from_numpy(state[self.has_state]), norm["state"]).numpy()
        texts, inverse = np.unique(instructions, return_inverse=True)
        self.tokens = mv.tokenize(texts, tokenizer, truncate=True)[inverse]
        boundaries = np.r_[0, np.flatnonzero((tasks[1:] != tasks[:-1]) | (episodes[1:] != episodes[:-1])) + 1, count]
        windows, seen = [], set()
        self.ends = np.empty(count, dtype=np.int64)
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            identity = tasks[start].item(), episodes[start].item()
            if identity in seen or np.any(instructions[start:stop] != instructions[start]):
                raise ValueError("Auxiliary trajectories must be contiguous and have one instruction")
            seen.add(identity)
            windows.append((*identity, start, stop - start))
            self.ends[start:stop] = stop
        self.offsets = np.arange(horizon)
        self.sampler = WindowSampler(windows, horizon, self.mask.any(axis=1))

    def batch(self, rows, device):
        agentview = self.images["agentview"]
        images = np.zeros((len(rows), 2, *agentview.shape[1:]), dtype=np.uint8)
        images[:, 0] = agentview[rows]
        wrist = self.has_wrist[rows]
        if "wrist" in self.images:
            images[wrist, 1] = self.images["wrist"][rows[wrist]]
        for camera in self.images.values():
            mv.release_pages(camera)
        future = rows[:, None] + self.offsets
        ends = self.ends[rows, None]
        safe = np.minimum(future, ends - 1)
        return {key: to_device(value, device) for key, value in dict(
            images=images, state=self.state[rows], tokens=self.tokens[rows], actions=self.actions[safe],
            mask=self.mask[safe] & (future < ends)[..., None], source=np.ones(len(rows), dtype=np.int64),
            has_wrist=wrist, has_state=self.has_state[rows]).items()}


class MixtureBatches:
    def __init__(self, robot, aux, seed, robot_rows, aux_rows, device):
        self.robot, self.aux, self.device = robot, aux, device
        self.robot_rows, self.aux_rows = robot_rows, aux_rows
        self.rng, self.extra_rng = [np.random.default_rng([seed, i]) for i in range(2)]
        self.exposure = {source: defaultdict(Counter) for source in ("robot", "aux")}

    def batch(self, distill_rows=None):
        def draw(source, size, rng):
            stream = self.robot if source == "robot" else self.aux
            rows = stream.sampler.sample(size, rng, self.exposure[source])
            return stream.batch(rows, self.device)

        if distill_rows is not None:
            return draw("robot", distill_rows, self.rng)
        shared = min(self.robot_rows, 48)
        batches = [draw("robot", shared, self.rng)]
        if self.robot_rows > shared:
            batches.append(draw("robot", self.robot_rows - shared, self.extra_rng))
        if self.aux_rows:
            batches.append(draw("aux", self.aux_rows, self.extra_rng))
        return ({key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}
                if len(batches) > 1 else batches[0])

    def counts(self):
        report = {}
        for source, tasks in self.exposure.items():
            counts = {task: dict(rows=sum(episodes.values()), trajectories=dict(episodes))
                      for task, episodes in tasks.items()}
            report[source] = dict(rows=sum(task["rows"] for task in counts.values()), tasks=counts)
        return report

    def restore_counts(self, report):
        for source, counts in report.items():
            for task, entry in counts["tasks"].items():
                self.exposure[source][task].update(entry["trajectories"])


class CoTrainVLA(mv.MicroVLA):
    """Add source and missing-input offsets to the agentview prefix tokens."""

    def __init__(self, config):
        super().__init__(config)
        self.source_embedding = nn.Parameter(torch.zeros(2, config.width))
        self.missing_embedding = nn.Parameter(torch.zeros(2, config.width))

    def embed_prefix(self, images, state, instr, source=None, has_wrist=None, has_state=None):
        # Mirror the two-camera prefix, applying the offsets before flattening the views.
        c = self.config
        bias = self.source_embedding[0] if source is None else self.source_embedding[source]
        if has_wrist is not None:
            bias = bias + (~has_wrist)[:, None] * self.missing_embedding[0]
        if has_state is not None:
            bias = bias + (~has_state)[:, None] * self.missing_embedding[1]
        cameras = torch.stack((self.camera_embedding[0, 0] + bias,
                               self.camera_embedding[1, 0].expand_as(bias)), dim=-2)
        visual = self.vision(images.flatten(0, 1)).unflatten(0, (len(images), c.num_cameras))
        visual = (visual + cameras[..., None, :]).flatten(1, 2)
        bins = ((state.clamp(-1, 1) + 1) * 128).long().clamp(max=255)
        ids = bins + c.vocab_size + 256 * torch.arange(c.state_dim, device=state.device)
        words = torch.cat((instr, ids), 1)
        prefix = torch.cat((visual, self.tokens(words) * math.sqrt(c.width)), 1)
        valid = torch.cat((torch.ones_like(visual[:, :, 0], dtype=torch.bool), instr != 0,
                           torch.ones_like(ids, dtype=torch.bool)), 1)
        return prefix, valid

    def forward(self, images, state, instr, noisy, t, source=None, has_wrist=None, has_state=None):
        prefix, valid = self.embed_prefix(images, state, instr, source, has_wrist, has_state)
        actions, cond = self.action_in(noisy), self.time_condition(t)
        pos = F.pad(valid, (0, noisy.shape[1]), value=True).long().cumsum(1) - 1
        mask = mv.attention_mask(valid, noisy.shape[1])
        for layer in self.layers:
            prefix, actions, _ = layer(prefix, actions, mask, pos[:, :prefix.shape[1]], pos[:, prefix.shape[1]:], cond)
        return self.action_out(self.final_norm(actions, cond)[0])


def masked_flow_loss(model, batch, *, weights=None, noise=None, t=None):
    mask = batch["mask"]
    actions = batch["actions"].masked_fill(~mask, 0)
    noise = torch.randn_like(actions) if noise is None else noise
    t = torch.rand(len(actions), device=actions.device).pow(2 / 3) * 0.999 + 0.001 if t is None else t
    clock = t[:, None, None]
    noisy = (clock * noise + (1 - clock) * actions).masked_fill(~mask, 0)
    velocity = model(batch["images"], batch["state"], batch["tokens"], noisy, t,
                     batch["source"], batch["has_wrist"], batch["has_state"])
    errors = (velocity.float() - (noise - actions)).masked_fill(~mask, 0).square()
    counts = mask.sum(dim=(1, 2))
    losses = errors.sum(dim=(1, 2)) / counts.clamp_min(1)
    weights = (counts > 0) if weights is None else weights * (counts > 0)
    return (losses * weights).sum() / weights.sum().clamp_min(torch.finfo(losses.dtype).tiny)


def deployment_weights(weights):
    # Fold the learned robot source offset into the standard microVLA camera embedding.
    training = {name: weights[name] for name in ("camera_embedding", "source_embedding", "missing_embedding")}
    model = {name: value for name, value in weights.items() if name not in training}
    cameras = training["camera_embedding"].detach().clone()
    cameras[0, 0].add_(training["source_embedding"][0])
    model["camera_embedding"] = cameras
    return model, training

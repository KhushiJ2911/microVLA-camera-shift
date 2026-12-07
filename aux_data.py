"""CPU motion labels, bounded aux pack writing, and Modal result streaming."""
from collections import Counter
from collections.abc import Mapping
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from common import DEMO_CACHE as CACHE, package_pins

IMAGE_SIZE = 128
IMAGE_SHAPE = (3, IMAGE_SIZE, IMAGE_SIZE)
MAX_PACK_BYTES = 1_500_000_000
MAX_FRAMES = 29_000  # Raw RGB at this size leaves room for the other arrays.
MOTION_MASK = np.array([1, 1, 1, 1, 1, 1, 0], dtype=bool)
MOTION_AXES = ("dx_m", "dy_m", "dz_m", "rx_rad", "ry_rad", "rz_rad")
TARGET_HZ = 10
CHUNK = 4 * 1024**2

def motion_labels(positions, orientations, start, stop, scale=1.):
    """Encode world-frame displacement and log(R_next @ R_now.T)."""
    start, stop = np.asarray(start), np.asarray(stop)
    scale = np.broadcast_to(np.asarray(scale, dtype=float), start.shape)
    result = np.zeros((len(start), 7), dtype=np.float32)
    result[:, :3] = (positions[stop] - positions[start]) * scale[:, None]
    result[:, 3:6] = (orientations[stop] * orientations[start].inv()).as_rotvec() * scale[:, None]
    return result


def fit_motion_norm(actions):
    low, high = np.quantile(actions[:, :6], [.01, .99], axis=0).astype(np.float32)
    return {"action": {
        "center": [*((high + low) / 2).tolist(), 0.],
        "scale": [*np.maximum((high - low) / 2, 1e-6).tolist(), 1.],
    }}


def label_stats(actions):
    values = actions[:, :6]
    return {axis: dict(mean=float(column.mean()), std=float(column.std()),
                       p01=float(np.quantile(column, .01)), p99=float(np.quantile(column, .99)))
            for axis, column in zip(MOTION_AXES, values.T, strict=True)}


def rgb128(rgb, *, crop=False):
    image = Image.fromarray(rgb)
    if crop:
        width, height = image.size
        size = min(width, height)
        x, y = (width - size) // 2, (height - size) // 2
        image = image.crop((x, y, x + size, y + size))
    return np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)


def image_strip(rows, path):
    """Rows of (caption, CHW RGB frames)."""
    width = max(len(frames) for _, frames in rows) * IMAGE_SIZE
    row_height = IMAGE_SIZE + 20
    image = Image.new("RGB", (width, len(rows) * row_height), "white")
    draw = ImageDraw.Draw(image)
    for row, (caption, frames) in enumerate(rows):
        draw.text((3, row * row_height + 3), caption, fill="black")
        for column, frame in enumerate(frames):
            image.paste(Image.fromarray(frame.transpose(1, 2, 0)), (column * IMAGE_SIZE, row * row_height + 20))
    image.save(path)


class AuxPack:
    """Append one trajectory at a time to disk, then stream RGB into the final NPZ."""

    def __init__(self, folder):
        self.pixels = Path(folder) / "pixels.bin"
        self.actions = []
        self.episodes = []
        self.task_frames = Counter()
        self.task_trajectories = Counter()
        self.keys = set()
        self.frames = 0

    def add(self, task, episode, instruction, images, actions):
        count = len(actions)
        if (not count or self.frames + count > MAX_FRAMES or actions.shape != (count, 7)
                or not np.isfinite(actions).all() or images.shape != (count, *IMAGE_SHAPE)
                or images.dtype != np.uint8 or not instruction.strip() or (task, episode) in self.keys):
            raise ValueError(f"Invalid auxiliary trajectory {task}/{episode}")
        with self.pixels.open("ab") as output:
            output.write(np.ascontiguousarray(images).tobytes())
        self.actions.append(np.asarray(actions, dtype=np.float32))
        self.episodes.append((task, episode, instruction, count))
        self.keys.add((task, episode))
        self.task_frames[task] += count
        self.task_trajectories[task] += 1
        self.frames += count

    def write(self, path, provenance, norm=None, preview=None):
        if not self.frames:
            raise ValueError("No supervised auxiliary frames were collected")
        actions = np.concatenate(self.actions)
        norm = fit_motion_norm(actions) if norm is None else norm
        tasks, episodes, instructions, counts = zip(*self.episodes, strict=True)
        provenance.update(frames=self.frames, trajectories=len(self.episodes),
                          task_frames=dict(self.task_frames), task_trajectories=dict(self.task_trajectories),
                          label_stats=label_stats(actions))
        arrays = dict(actions=actions, action_mask=MOTION_MASK, task_id=np.repeat(tasks, counts),
                      episode_id=np.repeat(episodes, counts), instruction=np.repeat(instructions, counts),
                      has_wrist=np.array(False), has_state=np.array(False),
                      norm=json_array(norm), provenance=json_array(provenance))
        if preview is not None:
            arrays["preview_png"] = np.frombuffer(preview.read_bytes(), dtype=np.uint8)
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=1) as pack:
            with pack.open("agentview.npy", "w", force_zip64=True) as entry, self.pixels.open("rb") as source:
                np.lib.format.write_array_header_2_0(entry, dict(
                    descr=np.dtype(np.uint8).str, fortran_order=False, shape=(self.frames, *IMAGE_SHAPE)))
                shutil.copyfileobj(source, entry, CHUNK)
            for name, array in arrays.items():
                with pack.open(f"{name}.npy", "w") as entry:
                    np.lib.format.write_array(entry, array, allow_pickle=False)
        if path.stat().st_size > MAX_PACK_BYTES:
            raise ValueError(f"{path.name} exceeds {MAX_PACK_BYTES:,} bytes")
        return provenance


def json_array(value):
    return np.frombuffer(json.dumps(value, allow_nan=False).encode(), dtype=np.uint8)


def download(url, path):
    with urlopen(url, timeout=60) as source, path.open("wb") as output:
        shutil.copyfileobj(source, output, CHUNK)


def stream_results(paths, start, summary):
    for path in paths:
        with path.open("rb") as source:
            while chunk := source.read(CHUNK):
                yield path.name, chunk
    yield None, (time.perf_counter() - start, summary)


def launch_flags(parser):
    parser.add_argument("--spend-cap", type=float, help="Optional cumulative Modal USD cap")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--wandb", choices=("disabled", "online"), default="disabled")


def cost_estimate(cpu, memory, timeout, output_bytes, planned_seconds):
    from spend import MARGIN

    hourly = cpu * .0473 + memory / 1024 * .008
    egress = .04 * output_bytes / 1024**3
    return dict(cpu_cores=cpu, memory_mib=memory, timeout_seconds=timeout, hourly_usd=hourly,
                planned_seconds=planned_seconds, planned_compute_usd=hourly * planned_seconds / 3600,
                output_egress_up_to_usd=egress, reservation_usd=MARGIN * ((timeout + 30) * hourly / 3600 + egress))


def _summary_scalars(metrics, prefix=""):
    """Flatten aggregate metrics into numeric W&B summary entries."""
    for key, value in metrics.items():
        name = prefix + str(key)
        if isinstance(value, Mapping):
            yield from _summary_scalars(value, name + "/")
        elif isinstance(value, (Integral, np.bool_)):
            yield name, int(value)
        elif isinstance(value, Real) and math.isfinite(value):
            yield name, float(value)


def log_summary(mode, name, metrics):
    if mode != "online":
        return
    from common import wandb_run

    scalars = dict(_summary_scalars(metrics))
    if scalars:
        run = wandb_run(group="cotrain", name=name, mode=mode)
        run.update_summary(scalars)
        run.finish()


def submit(app, remote, modal, args, estimate, outputs, *parameters, summary_name):
    """Reserve spend, publish complete downloads, and log the summary locally."""
    from spend import reserve

    outputs = {Path(path).name: Path(path) for path in outputs}
    if not outputs or len({path.parent for path in outputs.values()}) != 1:
        raise ValueError("Expected output paths in one folder")
    parent = next(iter(outputs.values())).parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix=".aux-download-") as scratch:
        scratch = Path(scratch)
        duration = None
        with reserve(args.spend_cap, estimate["reservation_usd"]) as receipt:
            with modal.enable_output(), app.run():
                for name, payload in remote.remote_gen(*parameters):
                    if duration is not None:
                        raise RuntimeError("Modal sent an event after the completion record")
                    if name is None:
                        duration, summary = payload
                        duration = float(duration)
                        continue
                    if name not in outputs:
                        raise RuntimeError(f"Unexpected Modal output {name!r}")
                    target = scratch / name
                    with target.open("ab") as file:
                        file.write(payload)
                    if target.stat().st_size > MAX_PACK_BYTES:
                        raise ValueError(f"{name} exceeds the maximum transfer size")
            if duration is None or not math.isfinite(duration) or duration < 0:
                raise RuntimeError("Modal ended without a valid completion time")
            sizes = [(scratch / name).stat().st_size for name in outputs]
            if not all(sizes):
                raise RuntimeError("Modal returned an empty output file")
            cost = (duration + 30) * estimate["hourly_usd"] / 3600 + .04 * sum(sizes) / 1024**3
            receipt(cost)
        for name, path in outputs.items():
            (scratch / name).replace(path)
    print(json.dumps(dict(estimated_worker_and_egress_usd=cost, paths=list(map(str, outputs.values())))), flush=True)
    log_summary(args.wandb, summary_name, summary)

"""Benchmark helpers vendored from microVLA (MIT)."""
import hashlib
import json
import math
import os

MAX_STEPS = dict(libero_spatial=220, libero_object=280, libero_goal=300, libero_10=520, libero_90=400)


def seed(suite, task, init, chunk):
    return int.from_bytes(hashlib.sha256(f"{suite}:{task}:{init}:{chunk}".encode()).digest()[:4], "little")


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def wilson(successes, n):
    if not n: return [None, None]
    z = 1.959963984540054
    p, d = successes / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0., center - half), min(1., center + half)]


def mcnemar(a, b):
    n = a + b
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def save_video(target, frames, fps):
    from lerobot.utils.io_utils import write_video
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.mp4")
    write_video(temporary, frames, fps)
    temporary.replace(target)

"""LIBERO-Spatial evaluation starts and immutable manifests."""
import json
from pathlib import Path
import random

from rollout import atomic_bytes, make_jobs

SUITE = "libero_spatial"
TASKS = range(10)
DEV_START = 2**31
EPISODE_LIMIT = 220


def evaluation_jobs(split):
    if split not in ("dev", "test"):
        raise ValueError(f"Unknown evaluation split: {split}")
    inits = "bench:0-19" if split == "dev" else "bench:20-49"
    jobs = make_jobs(SUITE, TASKS, inits, 0, EPISODE_LIMIT)
    if split == "dev":
        seeds = iter(random.Random(20261204).sample(range(DEV_START, 2**32), 40))
        for task in TASKS:
            for _ in range(4):
                reset = next(seeds)
                jobs.extend(make_jobs(SUITE, [task], f"random:{reset}-{reset}", 0, EPISODE_LIMIT))
    return [dict(job, verify_reset=True) for job in jobs]


def write_manifest(path, jobs):
    path = Path(path)
    data = (json.dumps(jobs, indent=2, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Job manifest changed: {path}")
    else:
        atomic_bytes(path, data)

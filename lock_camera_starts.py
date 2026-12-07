"""Lock task-balanced random LIBERO-Spatial starts for camera evaluation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

from protocols import DEV_START, EPISODE_LIMIT, SUITE, TASKS, evaluation_jobs, write_manifest


PROTOCOL = "cotrain-camera-test-v1"


def lock_digest(lock):
    return sha256(json.dumps(lock, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def recorded_seeds(value):
    """Read the job formats written by the rollout and evaluation tools."""
    if isinstance(value, list):
        for item in value:
            yield from recorded_seeds(item)
    elif isinstance(value, dict):
        if "init" in value and value.get("suite", SUITE) == SUITE:
            kind, seed = value["init"]
            if kind not in ("bench", "random") or not isinstance(seed, int) or not 0 <= seed < 2**32:
                raise ValueError(f"Invalid recorded start: {value['init']!r}")
            if "reset_seed" in value and (kind != "random" or value["reset_seed"] != seed):
                raise ValueError("Recorded reset seed disagrees with its initial state")
            yield seed
        elif "reset_seed" in value and value.get("suite", SUITE) == SUITE:
            seed = value["reset_seed"]
            if not isinstance(seed, int) or not 0 <= seed < 2**32:
                raise ValueError(f"Invalid recorded reset seed: {seed!r}")
            yield seed
        if "jobs" in value:
            yield from recorded_seeds(value["jobs"])


def build_lock(runs, *, exclude_lock=None, out=None, seed=2026120407, per_task=40):
    if seed < 0 or per_task < 1:
        raise ValueError("Use a nonnegative seed and positive starts per task")
    used = set(range(50)) | {job["init"][1] for job in evaluation_jobs("dev")}
    roots = [Path(root).resolve() for root in runs]
    sources = {path.resolve() for root in roots
               for pattern in ("*manifest*.json", "results.jsonl", "*lock*.json", "noise-replicates.json")
               for path in root.rglob(pattern) if path.is_file()}
    if exclude_lock:
        sources.add(Path(exclude_lock).resolve(strict=True))
    if out:
        sources.discard(Path(out).resolve())
    receipts = {}
    for path in sorted(sources):
        raw = path.read_bytes()
        if path.suffix == ".jsonl":
            # Ignore a partial final commit, as Results does. Earlier rows must parse.
            contents = [json.loads(line) for line in raw.splitlines(keepends=True) if line.endswith(b"\n")]
        else:
            contents = json.loads(raw)
        resets = set(recorded_seeds(contents))
        if resets:
            used.update(resets)
            receipts[str(path)] = dict(sha256=sha256(raw).hexdigest(), starts=len(resets))
    excluded = len(used)
    rng = random.Random(seed)
    jobs = []
    for task in TASKS:
        for _ in range(per_task):
            reset = rng.randrange(DEV_START, 2**32)
            while reset in used:
                reset = rng.randrange(DEV_START, 2**32)
            used.add(reset)
            noise = int.from_bytes(sha256(f"{PROTOCOL}:{task}:{reset}".encode()).digest()[:8], "little")
            jobs.append(dict(suite=SUITE, task_id=task, init=["random", reset], noise_seed=noise,
                             max_steps=EPISODE_LIMIT, verify_reset=True))
    lock = dict(protocol=PROTOCOL, seed=seed, starts_per_task=per_task, excluded_reset_seeds=excluded,
                sources=receipts, jobs=jobs)
    return dict(lock, sha256=lock_digest(lock))


def read_lock(path):
    lock = json.loads(Path(path).read_text())
    payload = {key: value for key, value in lock.items() if key != "sha256"}
    if lock.get("protocol") != PROTOCOL or lock.get("sha256") != lock_digest(payload):
        raise ValueError("Camera start lock SHA-256 or protocol mismatch")
    jobs = lock["jobs"]
    counts = Counter(job["task_id"] for job in jobs)
    seeds = list(recorded_seeds(jobs))
    if (lock["starts_per_task"] < 1 or counts != dict.fromkeys(TASKS, lock["starts_per_task"])
            or len(seeds) != len(jobs) or len(set(seeds)) != len(jobs)
            or any(job["init"][0] != "random" or job["init"][1] < DEV_START or job["suite"] != SUITE
                   or job["max_steps"] != EPISODE_LIMIT for job in jobs)):
        raise ValueError("Invalid stratification or duplicate camera start seeds")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, action="append", help="rollout pool root, repeatable, defaults to runs/")
    parser.add_argument("--exclude-lock", type=Path, help="also exclude the starts in this manifest")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026120407)
    parser.add_argument("--per-task", type=int, default=40)
    args = parser.parse_args()
    if args.out.exists():
        lock = read_lock(args.out)
        if (lock["seed"], lock["starts_per_task"]) != (args.seed, args.per_task):
            raise ValueError("Existing camera lock has different seed or task counts")
    else:
        lock = build_lock(args.runs or [Path("runs")], exclude_lock=args.exclude_lock, out=args.out,
                          seed=args.seed, per_task=args.per_task)
        write_manifest(args.out, lock)
    print(f"Locked {len(lock['jobs'])} starts in {args.out} ({lock['sha256']})")


if __name__ == "__main__":
    main()

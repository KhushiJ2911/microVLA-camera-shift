"""Pre-registered analysis of the 2026-12-07 confirmation block.
Per-seed task-stratified paired differences on the 20/task subset lock (+6.1 cm) and native first 10/task."""
import argparse
import gzip
import itertools
import json
import math
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
NEW, OLD = [2, 3, 4, 5], [0, 1]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}


def seed_dir(seed, root, runs):
    if runs is not None:
        name = "gate1-seed0" if seed == 0 else f"seed{seed}"
        return runs / name / "test"
    return root / f"seed{seed}"


def load(seed, folder, subset=None):
    out = defaultdict(dict)
    archive = folder / "results.jsonl.gz"
    if archive.exists():
        with gzip.open(archive, "rt") as rows:
            for line in rows:
                row = json.loads(line)
                start = row["start_seed"]
                if subset is None or start in subset:
                    out[(row["camera"], row["arm"])][start] = (row["task_id"], bool(row["success"]))
    else:
        with (folder / "results.jsonl").open() as rows:
            for line in rows:
                row = json.loads(line)
                start = row["init"][1]
                if subset is None or start in subset:
                    view = "shift" if any(row["camera_shift"].values()) else "native"
                    arm = Path(row["policy_spec"]).parent.name
                    out[(view, arm)][start] = (row["task_id"], bool(row["success"]))
    return out


def strat_rate(d):
    by = defaultdict(list)
    for t, ok in d.values():
        by[t].append(ok)
    return 100 * sum(sum(v) / len(v) for v in by.values()) / len(by)


def per_seed(seeds, folders, subset, arms=("A", "V", "E")):
    rows = {}
    for s in seeds:
        d = load(s, folders[s], subset)
        rows[s] = {}
        for view in ("shift", "native"):
            starts = set.intersection(*(set(d[(view, a)]) for a in arms))
            for a in arms:
                if set(d[(view, a)]) != starts:
                    sys.exit(f"seed {s} {view} {a}: unpaired starts")
                rows[s][(view, a)] = strat_rate({k: d[(view, a)][k] for k in starts})
            rows[s][(view, "n")] = len(starts)
    return rows


def ci(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    h = T975[n - 1] * sd / math.sqrt(n)
    signs = list(itertools.product([1, -1], repeat=n))
    p = sum(abs(sum(g * x for g, x in zip(sgn, xs))) >= abs(sum(xs)) - 1e-9 for sgn in signs) / len(signs)
    return m, m - h, m + h, p


def report(rows, seeds, label):
    print(f"\n== {label}: seeds {seeds}")
    for s in seeds:
        r = rows[s]
        print(f"seed {s}: shift(n={r[('shift','n')]}) A {r[('shift','A')]:.1f} V {r[('shift','V')]:.1f} E {r[('shift','E')]:.1f} | "
              f"native(n={r[('native','n')]}) A {r[('native','A')]:.1f} V {r[('native','V')]:.1f} E {r[('native','E')]:.1f}")
    for arm in ("V", "E"):
        for view in ("shift", "native"):
            xs = [rows[s][(view, arm)] - rows[s][(view, "A")] for s in seeds]
            m, lo, hi, p = ci(xs)
            print(f"{arm}-A {view}: per-seed {[round(x, 1) for x in xs]} mean {m:+.1f} 95% CI [{lo:+.1f}, {hi:+.1f}] sign-flip p={p:.3f}")
        xs = [(rows[s][("shift", arm)] - rows[s][("shift", "A")]) - (rows[s][("native", arm)] - rows[s][("native", "A")]) for s in seeds]
        m, lo, hi, p = ci(xs)
        print(f"{arm}-A shift-minus-native: mean {m:+.1f} [{lo:+.1f}, {hi:+.1f}] p={p:.3f}")


def full_discovery(folders):
    print("\n== discovery (full lock): seeds [0, 1]")
    print("seed | arm | +6.1 cm | native")
    for seed in OLD:
        data = load(seed, folders[seed])
        rounding = ROUND_HALF_EVEN if seed == 0 else ROUND_HALF_UP
        for arm in ("A", "B", "V", "E"):
            cells = []
            for view in ("shift", "native"):
                rows = data[(view, arm)]
                count = sum(ok for _, ok in rows.values())
                total = len(rows)
                percent = (100 * Decimal(count) / total).quantize(Decimal("0.1"), rounding=rounding)
                cells.append(f"{count}/{total} ({percent}%)")
            print(f"{seed} | {arm} | {cells[0]} | {cells[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT, help="archive directory and subset lock")
    parser.add_argument("--runs", type=Path, help="read fresh evaluation outputs from this run directory")
    parser.add_argument("--confirm-only", action="store_true", help="print only the original confirmation analysis")
    args = parser.parse_args()
    lock = json.loads((args.results / "camera-lock-20.json").read_text())
    subset = {job["init"][1] for job in lock["jobs"]}
    folders = {s: seed_dir(s, args.results, args.runs) for s in OLD + NEW}
    seeds_new = [s for s in NEW if (folders[s] / "summary.json").exists()]
    rows = per_seed(OLD + seeds_new, folders, subset)
    report(rows, OLD, "discovery (rescored on subset)")
    if len(seeds_new) >= 2:
        report(rows, seeds_new, "PROSPECTIVE (primary)")
        report(rows, OLD + seeds_new, "combined (descriptive)")
    if not args.confirm_only:
        full_discovery(folders)


if __name__ == "__main__":
    main()

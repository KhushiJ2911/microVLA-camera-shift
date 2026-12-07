"""Evaluate microVLA checkpoints on paired LIBERO-Spatial camera views."""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
from statistics import mean, variance

from envs import bench, camera_shift_spec
from lock_camera_starts import read_lock
from policies import local_policy_digest
from protocols import SUITE, TASKS, write_manifest
from rollout import (SETTLED_FIELDS, Results, add_rollout_worker_args, atomic_bytes, camera_pairing_issue,
                     collect_evaluation_local, job_args, job_key, make_jobs, same_shard)
from spend import DEFAULT_CAP, DEFAULT_MAX_CONTAINERS


def summarize(rows, specs, *, verify_pairing=False):
    by_replicate = defaultdict(list)
    for row in rows:
        by_replicate[row.get("replicate", 0)].append(row)
    summary = summarize_episodes(rows, specs, verify_pairing=verify_pairing,
                                 seed_replicates=set(by_replicate) or {0})
    summary["per_replicate"] = {
        str(rep): dict(noise_seed=data[0]["noise_seed"],
                       **summarize_episodes(data, specs, verify_pairing=verify_pairing))
        for rep, data in sorted(by_replicate.items())
    }
    return summary


def seed_averaged_pair(left, right, replicates):
    starts = defaultdict(dict)
    for key in sorted(left.keys() | right.keys()):
        # Pair episodes by noise seed, then group those pairs by the fixed start.
        start = (*key[:-2], key[-1])
        effects = starts[start]
        if key in left and key in right:
            effects[left[key].get("replicate", 0)] = int(left[key]["success"]) - int(right[key]["success"])
    by_task = defaultdict(list)
    for start, effects in starts.items():
        if effects.keys() == replicates:
            by_task[start[:2]].append(mean(effects.values()))
    n = sum(map(len, by_task.values()))
    delta = math.fsum(map(sum, by_task.values())) / n if n else None
    ci = None
    if by_task and all(len(effects) > 1 for effects in by_task.values()):
        # The start means are clusters. Center them within each fixed task stratum.
        se = math.sqrt(math.fsum(len(effects) * variance(effects) for effects in by_task.values())) / n
        ci = [max(-1., delta - 1.96 * se), min(1., delta + 1.96 * se)]
    return dict(complete_starts=n, incomplete_starts=len(starts) - n,
                rate_difference_a_minus_b=delta, cluster_robust95=ci)


def summarize_episodes(rows, specs, *, verify_pairing, seed_replicates=None):
    independent = seed_replicates is None or len(seed_replicates) == 1
    arms, per_task, paired = {}, {}, {}
    episodes = {spec: {} for spec in specs}
    jobs = {}
    for row in rows:
        spec = row["policy_spec"]
        key = job_key(spec, row)[1:]
        episodes[spec][key] = row
        jobs.setdefault(key, []).append(row)
    colocated = checked = 0
    mismatches = []
    for key, members in jobs.items():
        complete = len(members) == len(specs)
        shared = same_shard(members)
        colocated += complete and shared
        if not verify_pairing:
            continue
        if len(members) > 1 and not shared:
            raise ValueError(f"Evaluation arms did not share a rollout shard for {key}")
        signatures = []
        for row in members:
            renderer = row.get("modal_renderer", {})
            hashes = tuple(row.get(field) for field in SETTLED_FIELDS)
            if not all(hashes):
                raise ValueError(f"Missing settled observation or pose hash for {key}")
            signatures.append((*hashes, row.get("mujoco_gl"), renderer.get("renderer"),
                               renderer.get("vendor"), row.get("modal_worker")))
        checked += complete and len(specs) > 1
        if any(signature != signatures[0] for signature in signatures[1:]):
            mismatches.append(key)
    if mismatches:
        raise ValueError(f"Evaluation arms disagree on the settled observation, poses or renderer "
                         f"for {len(mismatches)} co-located job(s), first {mismatches[0]}")
    for spec, data in episodes.items():
        wins, n = sum(r["success"] for r in data.values()), len(data)
        arms[spec] = dict(successes=wins, episodes=n, rate=wins / n if n else None,
                          wilson95=bench.wilson(wins, n) if independent else None,
                          modal_cost=sum(row.get("modal_cost", 0.) for row in data.values()))
        for row in data.values():
            task = per_task.setdefault(str(row["task_id"]), {"task_text": row["task_text"]})
            counts = task.setdefault(spec, {"successes": 0, "episodes": 0})
            counts["successes"] += row["success"]
            counts["episodes"] += 1
        for task in per_task.values():
            if spec in task:
                counts = task[spec]
                counts["wilson95"] = bench.wilson(counts["successes"], counts["episodes"]) if independent else None
    for a, b in itertools.combinations(specs, 2):
        left, right = episodes[a], episodes[b]
        table = dict(both_succeed=0, only_a=0, only_b=0, both_fail=0)
        by_task = {}
        for key in left.keys() & right.keys():
            x, y = left[key]["success"], right[key]["success"]
            outcome = "both_succeed" if x and y else "only_a" if x else "only_b" if y else "both_fail"
            table[outcome] += 1
            by_task.setdefault(str(left[key]["task_id"]), dict.fromkeys(table, 0))[outcome] += 1
        complete = sum(table.values())
        delta = (table["only_a"] - table["only_b"]) / complete if complete else None
        ci = None
        if independent and complete > 1:
            var = max(0., (table["only_a"] + table["only_b"]) / complete - delta ** 2)
            half_width = 1.96 * math.sqrt(var / (complete - 1))
            ci = [max(-1., delta - half_width), min(1., delta + half_width)]
        pair = dict(arm_a=a, arm_b=b, table=table, complete_pairs=complete,
                    incomplete_pairs=len(left.keys() | right.keys()) - complete,
                    rate_difference_a_minus_b=delta, paired_normal95=ci, per_task=by_task,
                    mcnemar_exact_p=bench.mcnemar(table["only_a"], table["only_b"]) if independent else None)
        paired[f"{a} vs {b}"] = pair
        if seed_replicates is not None:
            pair["seed_averaged"] = seed_averaged_pair(left, right, seed_replicates)
    return dict(arms=arms, per_task=per_task, paired=paired, co_located_jobs=colocated,
                settled_jobs_checked=checked, settled_mismatches=len(mismatches),
                modal_cost=sum(row.get("modal_cost", 0.) for row in rows))


def camera_label(shift):
    return ",".join(str(shift[axis] or 0) for axis in ("x", "y", "forward"))


def stratified_effect(effects):
    grouped = defaultdict(list)
    for task, effect in effects:
        grouped[task].append(effect)
    if not grouped:
        return dict(complete_starts=0, equal_task_mean=None, paired95=None)
    delta = mean(mean(values) for values in grouped.values())
    interval = None
    if all(len(values) > 1 for values in grouped.values()):
        se = math.sqrt(sum(variance(values) / len(values) for values in grouped.values())) / len(grouped)
        interval = [delta - 1.96 * se, delta + 1.96 * se]
    return dict(complete_starts=sum(map(len, grouped.values())), equal_task_mean=delta, paired95=interval)


def summarize_cameras(bundled_rows, specs, shifts):
    views = {camera_label(shift): [] for shift in shifts}
    for rows in bundled_rows:
        if issue := camera_pairing_issue(rows):
            row = rows[0]
            raise ValueError(f"Camera pairing failed for task {row['task_id']} init {row['init']}: {issue}")
        for row in rows:
            # Drop condition fields for the existing within-view arm summary.
            clean = {key: value for key, value in row.items() if key != "camera_shift"}
            views[camera_label(row["camera_shift"])].append(clean)
    metrics = {view: summarize(rows, specs, verify_pairing=True) for view, rows in views.items()}
    interactions = {}
    for a, b in itertools.combinations(specs, 2):
        effects = {}
        for view, rows in views.items():
            by_arm = {spec: {job_key(spec, row)[1:]: row for row in rows if row["policy_spec"] == spec}
                      for spec in (a, b)}
            left, right = by_arm[a], by_arm[b]
            effects[view] = {key: int(left[key]["success"]) - int(right[key]["success"])
                             for key in left.keys() & right.keys()}
            metrics[view]["paired"][f"{a} vs {b}"]["equal_task_effect"] = stratified_effect(
                (key[1], effect) for key, effect in effects[view].items())
        native = effects.get("0,0,0", {})
        interactions[f"{a} vs {b}"] = {
            view: stratified_effect((key[1], effect[key] - native[key]) for key in native.keys() & effect.keys())
            for view, effect in effects.items() if view != "0,0,0" and native}
    return dict(per_camera=metrics, camera_shifts=shifts, robustness_interaction=interactions,
                camera_bundles_checked=len(bundled_rows),
                modal_cost=sum(view["modal_cost"] for view in metrics.values()))


def log_evaluation(args, summary, rows):
    if args.wandb == "disabled":
        return
    import wandb

    with wandb.init(project="microvla-camera-shift", group=args.group, name=Path(args.out).name,
                    mode=args.wandb, config=vars(args)) as run:
        run.summary.update(summary)
        table = wandb.Table(columns=["camera_shift", "policy", "task_id", "task_text", "successes", "episodes"])
        for camera, metrics in summary.get("per_camera", {"native": summary}).items():
            for task_id, task in sorted(metrics["per_task"].items(), key=lambda item: int(item[0])):
                for spec in args.policy:
                    if spec in task:
                        table.add_data(camera, spec, int(task_id), task["task_text"],
                                       task[spec]["successes"], task[spec]["episodes"])
        videos = {f"video/{i}": wandb.Video(str(Path(args.out) / row["video"]), format="mp4",
                                           caption=f'{row["policy_spec"]} · task {row["task_id"]} · init {row["init_index"]}')
                  for i, row in enumerate(r for r in rows if r.get("video"))}
        run.log({"per_task": table, **videos})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    job_args(parser)
    parser.add_argument("--policy", "--policies", nargs="+", required=True,
                        help="microVLA checkpoints as tiny:PATH")
    parser.add_argument("--backend", choices=("local", "modal"), default="local")
    parser.add_argument("--camera-shifts", nargs="+", type=camera_shift_spec,
                        help="agentview conditions in metres as native or x,y,forward (prefix negatives with shift:)")
    parser.add_argument("--camera-lock", type=Path, help="fresh starts generated by lock_camera_starts.py")
    parser.add_argument("--native-per-task", type=int, help="evaluate native on the first N locked starts per task")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shard-size", type=int, default=10, help="benchmark jobs per shard")
    parser.add_argument("--videos", type=int, default=0, help="number of benchmark jobs to render per policy")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--group")
    parser.add_argument("--max-containers", type=int, default=DEFAULT_MAX_CONTAINERS)
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    add_rollout_worker_args(parser)
    args = parser.parse_args(argv)
    if args.videos < 0 or min(args.workers, args.shard_size) < 1:
        parser.error("Use positive worker and shard counts, with --videos >= 0")
    if args.camera_shifts and len({tuple(shift.values()) for shift in args.camera_shifts}) != len(args.camera_shifts):
        parser.error("Use distinct camera shifts")
    if args.camera_lock and (not args.camera_shifts or args.suite != SUITE or args.tasks != list(TASKS)
                             or args.noise_seed != 0 or args.max_steps is not None or args.inits != "bench:0-19"):
        parser.error("--camera-lock fixes the suite, tasks, starts, noise seed and episode cap")
    if args.native_per_task is not None and (not args.camera_lock or args.native_per_task < 1
            or len(args.camera_shifts) < 2 or not any(not any(shift.values()) for shift in args.camera_shifts)):
        parser.error("--native-per-task requires locked starts with native and shifted views")
    if len(set(args.policy)) != len(args.policy):
        parser.error("Use distinct policy specs")
    lock = None
    if args.camera_lock:
        lock = read_lock(args.camera_lock)
        if args.native_per_task is not None and args.native_per_task > lock["starts_per_task"]:
            parser.error("--native-per-task exceeds the locked starts per task")
        starts = lock["jobs"]
    else:
        starts = make_jobs(args.suite, args.tasks, args.inits, args.noise_seed, args.max_steps)
    jobs = [dict(job, replicate=0) for job in starts]
    for job in jobs[:args.videos]:
        job["video"] = True
    verify_pairing = bool(args.camera_shifts or len(args.policy) > 1)
    arm_manifest = None
    if args.camera_shifts:
        digests = {spec: local_policy_digest(spec) for spec in args.policy}
        arm_manifest = [dict(spec=spec, sha256=digest) for spec, digest in digests.items()]
    seen_per_task = defaultdict(int)
    bundles = []
    for job in jobs:
        seen_per_task[job["task_id"]] += 1
        bundle = []
        for shift in args.camera_shifts or [None]:
            if (shift is not None and not any(shift.values()) and args.native_per_task is not None
                    and seen_per_task[job["task_id"]] > args.native_per_task):
                continue
            for spec in args.policy:
                work = dict(job, _eval=True, verify_reset=verify_pairing)
                if shift is not None:
                    work.update(camera_shift=shift, checkpoint_sha256=digests[spec])
                bundle.append((spec, work))
        bundles.append(bundle)
    with Results(args.out) as results:
        if args.camera_shifts:
            unique_jobs = [dict(job, policy_spec=spec, video=False) for bundle in bundles for spec, job in bundle]
            write_manifest(Path(args.out) / "manifest.json", dict(
                camera_shifts=args.camera_shifts, arms=arm_manifest,
                start_lock_sha256=lock["sha256"] if lock else None, jobs=unique_jobs))
            if lock is not None:
                write_manifest(Path(args.out) / "camera-lock.json", lock)
        if args.backend == "modal":
            from modal_app import collect_evaluation_modal, rollout_config

            collect_evaluation_modal(results, bundles, args.shard_size, config=rollout_config(args),
                                     spend_cap=args.spend_cap, max_containers=args.max_containers)
        else:
            collect_evaluation_local(results, bundles, args.device, args.workers, args.shard_size,
                                     render_on_demand=not args.render_every_step)
        if args.camera_shifts:
            bundled_rows = [[results.rows[job_key(spec, job)] for spec, job in bundle] for bundle in bundles]
            rows = list(itertools.chain.from_iterable(bundled_rows))
        else:
            rows = [results.rows[job_key(spec, job)] for bundle in bundles for spec, job in bundle]
        if arm_manifest is not None:
            digests = {arm["spec"]: arm["sha256"] for arm in arm_manifest}
            if any(row["checkpoint_sha256"] != digests[row["policy_spec"]] for row in rows):
                raise ValueError("An evaluated checkpoint differs from the locked arm")
        videos = [row for row in rows if row.get("video")]
        if args.camera_shifts:
            metrics = summarize_cameras(bundled_rows, args.policy, args.camera_shifts)
        else:
            metrics = summarize(rows, args.policy, verify_pairing=verify_pairing)
        summary = {**metrics,
                   "suite": args.suite, "noise_seed": args.noise_seed, "noise_replicates": 1,
                   "init_indices": sorted({row["init_index"] for row in rows if row["init_index"] is not None})}
        atomic_bytes(Path(args.out) / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    log_evaluation(args, summary, videos)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()

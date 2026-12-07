"""Job-major LIBERO evaluation with co-located camera views and policies."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
import fcntl
import gc
import hashlib
import itertools
import json
import multiprocessing
from multiprocessing.util import Finalize
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4

import numpy as np
import torch

import envs
from policies import load_policy, local_policy_digest

SETTLED_FIELDS = ("settled_pose_sha256", "settled_obs_sha256")


def verify_reset(job):
    return "camera_shift" in job or job.get("verify_reset", False)


def host_cpu():
    try:
        first_cpu = Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0]
    except OSError:
        first_cpu = ""
    fields = dict(tuple(part.strip() for part in line.split(":", 1))
                  for line in first_cpu.splitlines() if ":" in line)
    flags = fields.get("flags", fields.get("Features"))
    return dict(model_name=fields.get("model name"),
                flags_sha256=hashlib.sha256(" ".join(sorted(flags.split())).encode()).hexdigest() if flags else None)


def shard_metadata():
    return dict(shard_id=uuid4().hex, host_cpu=host_cpu())


def same_shard(rows):
    first = rows[0]
    return bool(first.get("shard_id") and first.get("host_cpu")
                and all((row.get("shard_id"), row.get("host_cpu")) == (first["shard_id"], first["host_cpu"])
                        for row in rows))


def chunk_seed(job, chunk):
    suite, task, (kind, init) = job["suite"], job["task_id"], job["init"]
    seed = job["noise_seed"]
    if kind == "bench" and seed == 0:
        return envs.bench.seed(suite, task, init, chunk)
    key = f"{suite}:{task}:{kind}:{init}:{seed}:{chunk}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


class _Episode:
    """Simulator state for one episode, shared by the local and subprocess paths."""

    def __init__(self, env, job, n_exec, render_on_demand):
        self.env = env
        self.limit = min(env.call("_max_episode_steps")[0], job.get("max_steps", float("inf")))
        if self.limit < 1:
            raise ValueError("Episode limit must be positive")
        self.n_exec = n_exec
        self.elapsed = 0
        self.frames = job.get("_frames")
        self.cameras = envs.OnDemandCameras(env) if render_on_demand else None
        self.obs = (envs.reset(env, job["init"], self.cameras, camera_shift=job["camera_shift"])
                    if "camera_shift" in job else envs.reset(env, job["init"], self.cameras))
        self.pose_hash = envs.settled_pose_hash(env) if verify_reset(job) else None
        self.text = envs.task_text(env)
        if self.frames is not None:
            self.frames.append(env.render()[0].copy())

    def execute(self, actions):
        env = self.env
        on_demand = self.cameras is not None and self.frames is None
        for m, action in enumerate(actions, 1):
            candidate = m == self.n_exec and self.elapsed + 1 < self.limit
            if on_demand:
                with self.cameras.stepping(candidate):
                    obs, _, terminated, truncated, info = env.step(action[None])
            else:
                obs, _, terminated, truncated, info = env.step(action[None])
            self.elapsed += 1
            result = info.get("final_info", info)
            if not isinstance(result, dict):
                result = result[0] or {}
            success = bool(np.asarray(result.get("is_success", False)).item())
            done = success or bool(terminated[0] or truncated[0]) or self.elapsed >= self.limit
            if self.frames is not None:
                self.frames.append(env.render()[0].copy())
            if done:
                return None, m, success, done
        if on_demand:
            self.cameras.finish(obs)
        return obs, m, success, done


class _Trace:
    """Policy-side episode bookkeeping and the existing row/shard format."""

    def __init__(self, job):
        self.start = time.perf_counter()
        self.job = job
        self.latencies = []
        self.elapsed = 0

    def accept(self, result):
        self.obs, m, self.success, done = result
        self.elapsed += m
        return done

    def finish(self, policy):
        job = self.job
        kind, index = job["init"]
        row = dict(suite=job["suite"], task_id=job["task_id"], task_text=self.text, init=[kind, index],
                   init_index=index if kind == "bench" else None, noise_seed=job["noise_seed"],
                   env_seed=envs.ENV_SEED if kind == "bench" else index, success=self.success,
                   episode_length=self.elapsed, policy_calls=len(self.latencies),
                   mean_policy_latency_s=float(np.mean(self.latencies)),
                   wall_time_s=time.perf_counter() - self.start, policy=policy.name,
                   checkpoint_sha256=policy.checkpoint_sha256, steps=getattr(policy, "flow_steps", None),
                   max_episode_steps=self.limit, chunk_size=policy.horizon, n_action_steps=policy.n_exec,
                   checkpoint_n_action_steps=getattr(policy, "checkpoint_n_action_steps", policy.n_exec),
                   device=str(getattr(policy, "device", "unknown")), mujoco_gl=os.environ.get("MUJOCO_GL"))
        if "camera_shift" in job:
            row["camera_shift"] = envs.camera_shift_spec(job["camera_shift"])
            if job.get("checkpoint_sha256") not in (None, policy.checkpoint_sha256):
                raise ValueError("Camera evaluation checkpoint differs from the submitted identity")
            row.update(settled_images_sha256=self.image_hash, settled_wrist_sha256=self.wrist_hash)
        if "replicate" in job:
            row["replicate"] = job["replicate"]
        if verify_reset(job):
            row.update(settled_pose_sha256=self.pose_hash, settled_obs_sha256=self.settled_obs_hash)
        return row


def _decide(policy, traces):
    if not 1 <= policy.n_exec <= policy.horizon:
        raise ValueError("Policy execution horizon must be positive and no larger than its chunk")
    prepared = []
    for trace in traces:
        checking = verify_reset(trace.job) and not trace.latencies
        if checking and "camera_shift" in trace.job:
            images = {k: v for k, v in trace.obs.items() if k.startswith("observation.images.")}
            trace.image_hash = _observation_hash(images)
            trace.wrist_hash = _observation_hash({"wrist": images["observation.images.image2"]})
        raw = checking and trace.job.get("_eval")
        if raw:
            # Evaluation can compare policies with different observation preprocessing.
            trace.settled_obs_hash = _observation_hash(trace.obs)
        obs = policy.observe(trace.obs, trace.text)
        prepared.append(obs)
        if checking and not raw:
            trace.settled_obs_hash = _observation_hash(obs)
    batch = policy.collate(prepared)
    generators = [torch.Generator(device="cpu").manual_seed(chunk_seed(trace.job, len(trace.latencies)))
                  for trace in traces]
    # Draw at the historical singleton shape using the per-chunk CPU generator.
    noise = torch.cat([policy.sample_noise(1, generator) for generator in generators])
    tick = time.perf_counter()
    proposals, actions = policy.act(batch, noise=noise)
    latency = time.perf_counter() - tick
    for trace in traces:
        trace.latencies.append(latency)
    expected = (len(traces), policy.horizon)
    if proposals.ndim != 3 or actions.ndim != 3 or proposals.shape[:2] != expected or actions.shape[:2] != expected:
        raise ValueError(f"Unexpected policy chunk shapes: {proposals.shape}, {actions.shape}")
    if not torch.isfinite(proposals).all() or not np.isfinite(actions).all():
        raise ValueError("Policy produced a nonfinite action")
    return actions[:, :policy.n_exec]


def _observation_hash(obs):
    digest = hashlib.sha256()
    for key in sorted(obs):
        digest.update(np.asarray(obs[key]).tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def run_episode(policy, env, job, *, render_on_demand=True):
    """Run one episode. Use the policy's fixed execution horizon."""
    policy.reset()
    trace = _Trace(job)
    episode = _Episode(env, job, policy.n_exec, render_on_demand)
    trace.obs, trace.text, trace.limit = episode.obs, episode.text, episode.limit
    trace.pose_hash = episode.pose_hash
    while True:
        actions = _decide(policy, [trace])
        if trace.accept(episode.execute(actions[0])):
            return trace.finish(policy)


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def index_range(value):
    try:
        ids = []
        for part in value.split(","):
            bounds = [int(n) for n in part.split("-")]
            if len(bounds) not in (1, 2) or bounds[0] < 0 or bounds[-1] < bounds[0]:
                raise ValueError
            ids.extend(range(bounds[0], bounds[-1] + 1))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated indices or inclusive ranges, e.g. 0-9") from exc
    return sorted(set(ids))


def make_jobs(suite, tasks, inits, noise_seed, max_steps=None):
    kind, _, value = inits.partition(":")
    if kind == "bench":
        indices = index_range(value)
        if not indices or indices[-1] >= 50:
            raise ValueError("Use benchmark initial states within 0-49")
    elif kind == "random":
        try:
            first, sep, last = value.partition("-")
            start, stop = (int(first), int(last) + 1) if sep else (0, int(first))
            if not 0 <= start < stop <= 2**32:
                raise ValueError
        except ValueError as exc:
            raise ValueError("Use random:N or random:START-END with seeds within 0..2**32-1") from exc
        indices = range(start, stop)
    else:
        raise ValueError("Use bench:0-19, random:N or random:START-END")
    jobs = [dict(suite=suite, task_id=task, init=(kind, i), noise_seed=noise_seed)
            for task, i in itertools.product(tasks, indices)]
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        for job in jobs:
            job["max_steps"] = min(max_steps, envs.MAX_STEPS[suite])
    return jobs


def job_key(spec, job):
    # A random init stores the absolute reset seed, including any range offset.
    limit = job.get("max_steps", job.get("max_episode_steps", envs.MAX_STEPS[job["suite"]]))
    key = (spec, job["suite"], job["task_id"], *job["init"], job["noise_seed"], limit)
    if "camera_shift" in job:
        shift = envs.camera_shift_spec(job["camera_shift"])
        key = (*key, tuple(shift.values()), job.get("checkpoint_sha256"))
    return key


class Results:
    """Write artifacts before the JSONL commit; repair only interrupted last lines."""

    def __init__(self, out):
        self.out = Path(out)
        self.path = self.out / "results.jsonl"
        self.rows = {}
        self.identities = {}

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = (self.out / ".lock").open("a")
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.path.open("a+b") as f:
                f.seek(0)
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        f.truncate(f.tell() - len(line))
                        f.flush()
                        os.fsync(f.fileno())
                        break
                    row = json.loads(line)
                    self._check_identity(row)
                    self.rows[job_key(row["policy_spec"], row)] = row
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self, *_):
        self.lock.close()

    def pending(self, spec, jobs):
        if spec in self.identities:
            self._check_identity(dict(policy_spec=spec, checkpoint_sha256=local_policy_digest(spec)))
        for job in jobs:
            row = self.rows.get(job_key(spec, job))
            if row is None or (job.get("video") and not self._has_video(row)):
                yield job

    def _has_video(self, row):
        return bool(row.get("video") and (self.out / row["video"]).is_file())

    def _check_identity(self, row):
        spec, digest = row["policy_spec"], row["checkpoint_sha256"]
        if self.identities.setdefault(spec, digest) != digest:
            raise ValueError(f"Checkpoint changed for {spec}. Choose a new output directory.")

    def commit(self, row, video=None):
        key = job_key(row["policy_spec"], row)
        previous = self.rows.get(key, {})
        self._check_identity(row)
        stem = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
        if video is not None:
            path = f"videos/{stem}.mp4"
            atomic_bytes(self.out / path, video)
            row["video"] = path
        elif self._has_video(previous):
            if row["success"] != previous["success"]:
                raise ValueError("Episode outcome changed while regenerating a video")
            row["video"] = previous["video"]
        envs.bench.append_row(self.path, row)
        self.rows[key] = row


class Runner:
    """Reuse the current task's environment per worker."""

    def __init__(self, *, render_on_demand=True):
        self.env, self.task = None, None
        self.render_on_demand = render_on_demand

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.task = None
            # Release cyclic Robosuite objects while the display still exists.
            gc.collect()

    def run(self, spec, policy, job):
        task = job["suite"], job["task_id"]
        if task != self.task:
            self.close()
            self.env = envs.make_env(*task)
            self.task = task
        if job.get("video"):
            job = {**job, "_frames": []}
        row = run_episode(policy, self.env, job, render_on_demand=self.render_on_demand)
        video = _encode_video(job["_frames"], self.env) if job.get("video") else None
        return dict(row, policy_spec=spec), video


def _encode_video(frames, env):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "episode.mp4"
        envs.bench.save_video(path, frames, env.metadata["render_fps"])
        return path.read_bytes()


def _load_rollout_policy(spec, device, digest):
    policy = load_policy(spec, device)
    if digest is not None:
        # The worker loads a slim file. Rows use the original checkpoint identity.
        policy.checkpoint_sha256 = digest
    return policy


@contextmanager
def evaluation_runner(arms, device, render_on_demand):
    """Load each distinct policy once and run all arms of each job on one worker."""
    policies = {spec: _load_rollout_policy(source, device, digest) for spec, (source, digest) in arms.items()}
    runner = Runner(render_on_demand=render_on_demand)

    def run(shard):
        metadata = shard_metadata()
        for bundle in shard:
            for spec, job in bundle:
                row, video = runner.run(spec, policies[spec], job)
                row.update(metadata)
                yield row, video

    try:
        yield run
    finally:
        runner.close()


def setup_threads(threads):
    # Mesa can otherwise create one render thread per host core for each process.
    os.environ.setdefault("LP_NUM_THREADS", str(threads))
    torch.set_num_threads(threads)


def pool_map(pool, workers, items, run):
    """Keep only a bounded number of jobs and results in flight."""
    from concurrent.futures import FIRST_COMPLETED, wait

    remaining = iter(items)
    futures = {pool.submit(run, item) for item in itertools.islice(remaining, workers)}
    while futures:
        ready, futures = wait(futures, return_when=FIRST_COMPLETED)
        for future in ready:
            yield future.result()
            if (item := next(remaining, None)) is not None:
                futures.add(pool.submit(run, item))


def camera_pairing_issue(rows):
    if not same_shard(rows):
        return "camera views and policies ran on different shards"
    if any(not all(row.get(field) for field in (*SETTLED_FIELDS, "settled_images_sha256", "settled_wrist_sha256"))
           for row in rows):
        return "missing settled physical-state or image hashes"
    for field in ("settled_pose_sha256", "settled_wrist_sha256"):
        if len({row[field] for row in rows}) != 1:
            return f"{field} differs across camera views or policies"
    if any((row.get("mujoco_gl"), row.get("modal_renderer"), row.get("modal_worker"))
           != (rows[0].get("mujoco_gl"), rows[0].get("modal_renderer"), rows[0].get("modal_worker"))
           for row in rows[1:]):
        return "renderer configuration differs across camera views or policies"
    views = {}
    for row in rows:
        view = tuple(envs.camera_shift_spec(row["camera_shift"]).values())
        signature = row["settled_images_sha256"], row["settled_obs_sha256"]
        if views.setdefault(view, signature) != signature:
            return f"settled images differ within camera view {view}"
    return None


def pending_evaluation(results, bundles, worker=None):
    jobs_by_spec = {}
    for bundle in bundles:
        for spec, job in bundle:
            jobs_by_spec.setdefault(spec, []).append(job)
    pending = {job_key(spec, job) for spec, jobs in jobs_by_spec.items() for job in results.pending(spec, jobs)}
    for bundle in bundles:
        keys = [job_key(spec, job) for spec, job in bundle]
        rows = [results.rows.get(key, {}) for key in keys]
        if (pending.intersection(keys) or not same_shard(rows)
                or any(job.get("verify_reset") and not all(row.get(field) for field in SETTLED_FIELDS)
                       for (_, job), row in zip(bundle, rows, strict=True))
                or any(row.get("modal_worker") != worker for row in rows)
                or ("camera_shift" in bundle[0][1] and camera_pairing_issue(rows))):
            yield [(spec, dict(job, video=True) if row.get("video") else job)
                   for (spec, job), row in zip(bundle, rows, strict=True)]


def _eval_worker_init(arms, device, threads, render_on_demand):
    global _eval_worker
    setup_threads(threads)
    context = evaluation_runner(arms, device, render_on_demand)
    _eval_worker = context.__enter__()
    Finalize(None, context.__exit__, (None, None, None), exitpriority=10)


def _eval_worker_run(shard):
    return list(_eval_worker(shard))


def collect_evaluation_local(results, bundles, device, workers, shard_size, *, render_on_demand=True):
    if min(workers, shard_size) < 1:
        raise ValueError("Use positive worker and shard counts")
    pending = list(pending_evaluation(results, bundles))
    if not pending:
        return
    shards = itertools.batched(pending, shard_size)
    arms = {spec: (spec, None) for spec, _ in pending[0]}
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = max(1, min(2, available // workers))
    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_eval_worker_init, initargs=(arms, device, threads, render_on_demand)))
            batches = pool_map(pool, workers, shards, _eval_worker_run)
        else:
            setup_threads(threads)
            run = stack.enter_context(evaluation_runner(arms, device, render_on_demand))
            batches = (run(shard) for shard in shards)
        for batch in batches:
            with closing(iter(batch)) if workers == 1 else nullcontext(batch) as outputs:
                for row, video in outputs:
                    results.commit(row, video)
                    print(json.dumps(row), flush=True)


def job_args(parser):
    parser.add_argument("--suite", choices=envs.MAX_STEPS, default="libero_spatial")
    parser.add_argument("--tasks", type=index_range, default="0-9")
    parser.add_argument("--inits", default="bench:0-19", help="bench:0-19, random:N, or random:START-END (inclusive)")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--out", required=True)


def add_rollout_worker_args(parser):
    parser.add_argument("--rollout-cpu", type=float, default=2.)
    parser.add_argument("--rollout-memory", type=int, help="worker memory in MiB")
    parser.add_argument("--rollout-lp-threads", type=int)
    parser.add_argument("--render-every-step", action="store_true")

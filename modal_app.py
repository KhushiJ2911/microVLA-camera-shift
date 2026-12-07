"""Modal CPU evaluation workers with mounted microVLA checkpoints."""
import base64
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import itertools
import os
from pathlib import Path
import shutil
import site
import sys
import tempfile
import time

from common import package_pins
from spend import DEFAULT_CAP, DEFAULT_MAX_CONTAINERS


def import_modal():
    try:
        import modal
    except ModuleNotFoundError as exc:
        if exc.name != "modal":
            raise
        # Support a standalone Modal CLI installed for the same Python version.
        executable = shutil.which("modal")
        if executable is None:
            raise
        cli = Path(executable).resolve()
        site.addsitedir(str(cli.parents[1] / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
                            / "site-packages"))
        import modal
    return modal


modal = import_modal()
CPU, MEMORY = 2.0, 3072
ASSET_REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
MESA_VENDOR = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
ROLLOUT_TIMEOUT = 2400
STARTUP_ALLOWANCE = 15
BASELINE_EPISODE_COST = .00072


@dataclass(frozen=True)
class RolloutConfig:
    cpu: float = CPU
    memory: int = MEMORY  # MiB
    lp_threads: int | None = None
    render_on_demand: bool = True
    num_envs: int = field(default=1, init=False)
    gpu: None = field(default=None, init=False)

    def __post_init__(self):
        if min(self.cpu, self.memory, self.mesa_threads) <= 0:
            raise ValueError("Use positive CPU, memory and thread counts")

    @property
    def mesa_threads(self):
        return self.lp_threads if self.lp_threads is not None else max(1, int(self.cpu))

    @property
    def hourly_cost(self):
        return self.cpu * 0.0473 + self.memory / 1024 * 0.008


def rollout_config(args):
    memory = args.rollout_memory if args.rollout_memory is not None else MEMORY
    return RolloutConfig(args.rollout_cpu, memory, args.rollout_lp_threads, not args.render_every_step)


def rollout_charge(config, durations, episode_count):
    from spend import MARGIN, dollars

    floor = float(dollars(os.environ.get("MICROVLA_ROLLOUT_COST_FLOOR", BASELINE_EPISODE_COST)))
    rate = config.hourly_cost / 3600
    return MARGIN * max(max(BASELINE_EPISODE_COST, floor) * episode_count,
                        sum(duration + STARTUP_ALLOWANCE for duration in durations) * rate)


def rollout_reservation(config, wave_size):
    from spend import MARGIN

    return MARGIN * wave_size * (ROLLOUT_TIMEOUT + STARTUP_ALLOWANCE) * config.hourly_cost / 3600


def image_for(*, files=(), extra_packages=()):
    backend = os.environ.get("MUJOCO_GL", "egl")
    if backend not in ("egl", "osmesa"):
        raise ValueError("Modal software rendering supports MUJOCO_GL=egl or osmesa")
    build_assets = f"""
import importlib.util
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

package = Path(next(iter(importlib.util.find_spec("libero").submodule_search_locations))) / "libero"
assets = package / "assets"
snapshot_download("lerobot/libero-assets", repo_type="dataset", revision={ASSET_REVISION!r}, local_dir=assets)
assert (assets / "scenes").is_dir()
config = Path(os.environ["LIBERO_CONFIG_PATH"])
config.mkdir(parents=True, exist_ok=True)
# JSON is valid YAML and avoids importing LIBERO's interactive configuration.
(config / "config.yaml").write_text(json.dumps(dict(benchmark_root=str(package), assets=str(assets),
    init_states=str(package / "init_files"), bddl_files=str(package / "bddl_files"), datasets=str(package.parent / "datasets"))))
"""
    # Keep the generated Dockerfile RUN command on a single line.
    encoded_assets = base64.b64encode(build_assets.encode("utf-8"))
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("libegl1", "libegl-mesa0", "libgl1", "libgl1-mesa-dri", "libosmesa6",
                          "libopengl0", "libglib2.0-0", "libgomp1", "cmake", "build-essential"))
    torch, torchvision = package_pins("torch", "torchvision")
    image = image.pip_install(f"{torch}+cpu", f"{torchvision}+cpu",
                              index_url="https://download.pytorch.org/whl/cpu",
                              extra_index_url="https://pypi.org/simple")
    renderer_env = {
        "LIBGL_ALWAYS_SOFTWARE": "1", "__EGL_VENDOR_LIBRARY_FILENAMES": MESA_VENDOR,
        # Keep llvmpipe on its 256-bit shader path even on AVX-512 hosts.
        "GALLIUM_OVERRIDE_CPU_CAPS": "avx", "LP_NATIVE_VECTOR_WIDTH": "256",
    }
    image = (image
             .pip_install(*package_pins("lerobot", "hf-libero", "robosuite", "mujoco", "numpy", "pillow",
                                        "huggingface-hub", "gymnasium", "numba", "scipy", "pyopengl",
                                        "opencv-python", "opencv-python-headless", "transformers", "av",
                                        *extra_packages))
             .env({**renderer_env, "MUJOCO_GL": backend,
                   "LIBERO_CONFIG_PATH": "/opt/libero-config",
                   # OSC torques during LIBERO settling depend on OpenBLAS's CPU dispatch.
                   "OPENBLAS_CORETYPE": "HASWELL",
                   "NUMBA_CACHE_DIR": "/tmp/numba", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
             .run_commands(f"python -c \"import base64; exec(base64.b64decode({encoded_assets!r}))\"")
             .add_local_python_source("modal_app", "rollout", "envs", "libero_bench", "policies",
                                      "spend", "common", "model"))
    for source, target in files:
        image = image.add_local_file(source, target)
    return image


def evaluation_shard(arms, bundles, config):
    start = time.perf_counter()
    from rollout import evaluation_runner, setup_threads

    os.environ["LP_NUM_THREADS"] = str(config.mesa_threads)
    setup_threads(config.mesa_threads)
    renderer = {"renderer": "llvmpipe" if os.environ.get("MUJOCO_GL", "egl") == "egl" else "osmesa"}
    with evaluation_runner(arms, "cpu", config.render_on_demand) as run:
        outputs = list(run(bundles))
    return outputs, time.perf_counter() - start, renderer


def rollout_function(remote_app, config, *, max_containers=DEFAULT_MAX_CONTAINERS, files=()):
    return remote_app.function(image=image_for(files=files),
                               cpu=config.cpu, memory=config.memory, timeout=ROLLOUT_TIMEOUT,
                               serialized=True, single_use_containers=True,
                               max_containers=max_containers)(evaluation_shard)


def slim_weights(ckpt):
    slim = dict(phase="train", model={**ckpt["model"], **(ckpt.get("ema") or {})},
                config=ckpt["config"], norm=ckpt["norm"], tokenizer=ckpt["tokenizer"])
    if "norm_sha256" in ckpt:
        slim["norm_sha256"] = ckpt["norm_sha256"]
    return slim


def slim_checkpoint(source, target):
    import torch
    from policies import read_tiny

    ckpt, digest = read_tiny(source)
    torch.save(slim_weights(ckpt), target)
    return digest


def _worker_signature(config):
    return dict(asdict(config), mujoco_gl=os.environ.get("MUJOCO_GL", "egl"))


def _mount_policies(specs, folder):
    from policies import policy_path

    arms, digests, bases, files = {}, {}, {}, []
    for spec in specs:
        source = Path(policy_path(spec)).expanduser()
        if source not in bases:
            name = f"tiny-{len(bases)}.pt"
            target, mounted = folder / name, f"/checkpoints/{name}"
            bases[source] = mounted, slim_checkpoint(source, target)
            files.append((target, mounted))
        mounted, digest = bases[source]
        arms[spec], digests[spec] = (f"tiny:{mounted}", digest), digest
    return arms, digests, files


def _collect_waves(results, shards, build, policies, config, quiet, spend_cap, max_containers):
    from rollout import job_key
    from spend import reserve

    signature = _worker_signature(config)
    start = time.perf_counter()
    seconds, episodes = 0., 0
    total = sum(len(keys) for _, keys in shards)
    for wave in itertools.batched(shards, max_containers):
        calls, keys = zip(*wave)
        pending = set().union(*keys)
        expected_episodes = len(pending)
        durations = []
        estimated = max(rollout_reservation(config, len(wave)), rollout_charge(config, [], expected_episodes))
        remote_app = modal.App("microvla-camera-shift")
        remote = build(remote_app)
        with reserve(spend_cap, estimated) as receipt:
            with (nullcontext() if quiet else modal.enable_output()), remote_app.run():
                for outputs, duration, renderer in remote.starmap(calls, order_outputs=False):
                    if not outputs:
                        raise RuntimeError("Modal returned an empty rollout shard")
                    durations.append(duration)
                    seconds += duration
                    share = duration * config.hourly_cost / (3600 * len(outputs))
                    for row, video in outputs:
                        spec, digest = policies[row["policy_spec"]]
                        if row["checkpoint_sha256"] != digest:
                            raise ValueError("Rollout worker checkpoint disagrees with the submitted policy")
                        key = job_key(spec, row)
                        if key not in pending:
                            raise RuntimeError(f"Unexpected or duplicate Modal rollout result for {key}")
                        pending.remove(key)
                        prior = results.rows.get(key, {})
                        row.update(policy_spec=spec, modal_renderer=renderer, modal_worker=signature,
                                   modal_cost=prior.get("modal_cost", 0.) + share)
                        results.commit(row, video)
                        episodes += 1
                        if not quiet:
                            print(f"{episodes}/{total} episodes", flush=True)
            if pending or len(durations) != len(wave):
                raise RuntimeError("Modal returned an incomplete rollout wave")
            receipt(sum(durations) * config.hourly_cost / 3600)
    if not quiet:
        throughput = 60 * episodes / (time.perf_counter() - start)
        print(f"{episodes} episodes, {throughput:.2f} episodes/min, "
              f"estimated compute ${seconds * config.hourly_cost / 3600:.4f}", flush=True)


def collect_evaluation_modal(results, bundles, shard_size, *, config=RolloutConfig(),
                             spend_cap=DEFAULT_CAP, max_containers=DEFAULT_MAX_CONTAINERS):
    from rollout import job_key, pending_evaluation

    if min(shard_size, max_containers) < 1:
        raise ValueError("Shard size and maximum containers must be positive")
    pending = list(pending_evaluation(results, bundles, _worker_signature(config)))
    if not pending:
        return
    with tempfile.TemporaryDirectory(prefix="microvla-modal-") as folder:
        arms, digests, files = _mount_policies(dict.fromkeys(spec for spec, _ in pending[0]), Path(folder))

        def build(remote_app):
            return rollout_function(remote_app, config, max_containers=max_containers, files=files)

        shards = [((arms, chunk, config), {job_key(spec, job) for bundle in chunk for spec, job in bundle})
                  for chunk in itertools.batched(pending, shard_size)]
        _collect_waves(results, shards, build, {spec: (spec, digest) for spec, digest in digests.items()},
                       config, False, spend_cap, max_containers)

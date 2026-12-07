"""Run few-demo MicroVLA SFT on an ephemeral Modal GPU."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import netrc
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import modal

from common import package_pins

from spend import DEFAULT_CAP, MARGIN, reserve


app = modal.App("microvla-sft-cli")
CPU, MEMORY_MIB = 4, 6144
SFT_MEMORY_MIB, AUX_MEMORY_MIB = 8192, 10240
DISTILL_TIMEOUT, FM_TIMEOUT = 3600, 3600
GPU_RATES = {"L4": 0.80, "T4": 0.59, "A10G": 1.10}
CPU_RATE, MEMORY_RATE = 0.0000131, 0.00000222  # USD per core/GiB second
REMOTE_PACK = "/opt/sft-data/subset.npz"
REMOTE_AUX = "/opt/sft-data/aux.npz"
REMOTE_INIT = "/opt/sft-data/distill.pt"
REMOTE_NORM = "/opt/sft-data/norm.pt"
TEACHER = "google/siglip-base-patch16-224"


def training_image(extra_packages=()):
    packages = ("torch", "numpy", "pillow", "transformers", "huggingface-hub", "safetensors", "wandb",
                *extra_packages)
    return (modal.Image.debian_slim(python_version="3.12")
            .apt_install("build-essential", "libgomp1")
            .pip_install(*package_pins(*packages),
                         index_url="https://pypi.org/simple")
            .env({"HF_HUB_CACHE": "/opt/hf-hub", "WANDB_CONSOLE": "off"}))


def image_for():
    download = ("from huggingface_hub import snapshot_download; "
                f"snapshot_download({TEACHER!r}, allow_patterns=['config.json', 'model.safetensors'])")
    return (training_image()
            .run_commands("python -c " + shlex.quote(download))
            .env({"HF_HUB_OFFLINE": "1"})
            .add_local_python_source("modal_sft", "sft", "sft_mixture", "policies", "common", "spend", "model"))


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, value):
        self.log.write(value)
        return self.stream.write(value)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def train_on_gpu(settings, name, gpu):
    start = time.perf_counter()
    import torch
    from sft import run_sft

    log = StringIO()
    with TemporaryDirectory(prefix="modal-sft-") as folder:
        args = SimpleNamespace(**settings, pack=Path(REMOTE_PACK), out=Path(folder) / name,
                               device="cuda", resume=False, fp32=gpu == "T4", pin_pack=True)
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"{name}: {torch.cuda.get_device_name()} with PyTorch {torch.__version__} "
                  f"and CUDA {torch.version.cuda}", flush=True)
            path = run_sft(args)
        artifacts = {file.name: file.read_bytes() for file in path.parent.glob("*.json")}
        distill = path.with_name("distill.pt")
        if distill.exists():
            artifacts[distill.name] = distill.read_bytes()
        if path.name == "latest.pt":
            checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            fields = ("model", "ema", "config", "norm", "norm_sha256", "tokenizer", "phase", "step",
                      "cache_fingerprint", "settings", "exposure")
            payload = BytesIO()
            torch.save({key: checkpoint[key] for key in fields if key in checkpoint}, payload)
            artifacts[path.name] = payload.getvalue()
        artifacts["train.log"] = log.getvalue().encode()
    return artifacts, time.perf_counter() - start


def wandb_secrets(mode):
    if mode != "online":
        return []
    try:
        auth = netrc.netrc().hosts.get("api.wandb.ai")
    except (OSError, netrc.NetrcParseError):
        auth = None
    if not auth or not auth[2]:
        raise ValueError("--wandb online requires an api.wandb.ai password in ~/.netrc") from None
    return [modal.Secret.from_dict({"WANDB_API_KEY": auth[2]})]


@app.local_entrypoint()
def main(demos_per_task: str, out: str, cache: str | None = None, gpu: str = "L4", steps: int = 8000,
         distill_steps: int = 1000, batch_size: int | None = None, distill_batch_size: int = 16,
         lr: float = 3e-4, ema: float | None = None, color_jitter: bool = False, seed: int = 0,
         demo_seed: int = 0, phase: str = "both", init_from: str | None = None, norm_from: str | None = None,
         aux_pack: str | None = None, robot_rows: int | None = None, aux_rows: int | None = None,
         compile: bool = False, wandb: str = "disabled", spend_cap: float | None = DEFAULT_CAP,
         fm_timeout_s: int = FM_TIMEOUT):
    """Pack the local demo cache, train remotely, and write the resulting checkpoints."""
    counts = [int(value) for value in demos_per_task.split(",")]
    gpu = gpu.upper()
    if gpu not in GPU_RATES:
        raise ValueError("--gpu must be T4, L4 or A10G")
    if len(set(counts)) != len(counts):
        raise ValueError("--demos-per-task must contain distinct counts")
    if gpu == "T4" and compile and steps and phase != "distill":
        raise ValueError("--compile requires L4 or A10G because the T4 is outside Triton's GPU support")
    if wandb not in ("disabled", "online"):
        raise ValueError("--wandb must be disabled or online")
    if fm_timeout_s <= 0:
        raise ValueError("--fm-timeout-s must be > 0")

    from common import DEMO_CACHE, atomic_write
    from sft import output_lock, pack_subset, validate_settings

    cache_path = Path(cache).expanduser() if cache else DEMO_CACHE
    out_path = Path(out).expanduser().resolve()
    settings = dict(steps=steps, distill_steps=distill_steps, batch_size=batch_size,
                    distill_batch_size=distill_batch_size, lr=lr, ema=ema,
                    color_jitter=color_jitter, seed=seed, demo_seed=demo_seed, phase=phase,
                    init_from=REMOTE_INIT if init_from else None, norm_from=REMOTE_NORM if norm_from else None,
                    aux_pack=REMOTE_AUX if aux_pack else None, robot_rows=robot_rows, aux_rows=aux_rows,
                    compile=compile, wandb=wandb)
    for k in counts:
        validate_settings(SimpleNamespace(**settings, demos_per_task=k))
    uploads = [(Path(source).expanduser().resolve(strict=True), target)
               for source, target in ((aux_pack, REMOTE_AUX), (init_from, REMOTE_INIT), (norm_from, REMOTE_NORM))
               if source]
    secrets = wandb_secrets(wandb)
    memory = AUX_MEMORY_MIB if aux_pack else SFT_MEMORY_MIB
    timeout = (DISTILL_TIMEOUT if phase != "fm" and distill_steps else 0) + (
        fm_timeout_s if phase != "distill" and steps else 0)
    rate = GPU_RATES[gpu] / 3600 + CPU * CPU_RATE + memory / 1024 * MEMORY_RATE
    reservation = len(counts) * timeout * rate * MARGIN
    print(f"Modal SFT per worker: {memory / 1024:g} GiB host RAM, {timeout / 3600:.2f} h timeout, "
          f"${rate * 3600:.3f}/h. Spend reservation ${reservation:.3f}.", flush=True)
    destinations = {k: out_path if len(counts) == 1 else out_path / f"k{k}" for k in counts}
    remote_app = modal.App("microvla-sft")
    seconds = cost = 0.
    failures = []
    with ExitStack() as stack:
        folder = Path(stack.enter_context(TemporaryDirectory(prefix="modal-sft-packs-")))
        for target in destinations.values():
            stack.enter_context(output_lock(target))
            if any((target / name).exists() for name in ("latest.pt", "distill.pt")):
                raise FileExistsError(f"{target} already contains a checkpoint. Choose another --out.")
        image = image_for()
        for source, target in uploads:
            image = image.add_local_file(source, target, copy=False)
        calls = {}
        for k in counts:
            pack = pack_subset(cache_path, k, demo_seed, folder / f"k{k}.npz")
            calls[k] = remote_app.function(
                name=f"train_k{k}", image=image.add_local_file(pack, REMOTE_PACK, copy=False),
                gpu=gpu, cpu=CPU, memory=memory, timeout=timeout, secrets=secrets,
                serialized=True, single_use_containers=True,
            )(train_on_gpu)

        with reserve(spend_cap, reservation) as receipt:
            with modal.enable_output(), remote_app.run(), ThreadPoolExecutor(max_workers=len(calls)) as pool:
                pending = {}
                for k, function in calls.items():
                    try:
                        call = function.spawn(dict(settings, demos_per_task=k), destinations[k].name, gpu)
                    except Exception as exc:
                        failures.append((k, exc))
                        continue
                    pending[pool.submit(call.get)] = k
                for future in as_completed(pending):
                    k = pending[future]
                    try:
                        artifacts, duration = future.result()
                    except Exception as exc:
                        failures.append((k, exc))
                        continue
                    target = destinations[k]
                    for name, value in artifacts.items():
                        with atomic_write(target / name, "wb") as output:
                            output.write(value)
                    estimate = duration * rate
                    print(f"K={k} wrote {target}: {duration:.1f} GPU seconds, "
                          f"estimated compute ${estimate:.4f} ({gpu} + CPU/memory)", flush=True)
                    seconds += duration
                    cost += estimate
            if failures:
                failed = ", ".join(f"K={k} ({type(exc).__name__})" for k, exc in failures)
                raise RuntimeError(f"Modal training failed for {failed}") from failures[0][1]
            receipt(cost)
    if len(counts) > 1:
        print(f"Completed sweep jobs: {seconds:.1f} GPU seconds, estimated compute ${cost:.4f}", flush=True)

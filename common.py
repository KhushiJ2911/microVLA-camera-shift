"""Shared paths, logging and persistence for the co-training experiment."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import tomllib


ROOT = Path(__file__).resolve().parent
DEMO_CACHE = Path(os.environ.get("MICROVLA_DEMO_CACHE", "runs/libero_cache_128")).expanduser()


def package_pins(*names):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    pins = dict(pin.split("==", 1) for pin in project["dependencies"])
    return [f"{name}=={pins[name]}" for name in names]


@contextmanager
def _wandb_warnings(name):
    try:
        yield
    except Exception as exc:
        print(f"Warning: W&B logging failed for {name}: {exc}", file=sys.stderr, flush=True)


def wandb_run(project="microvla-camera-shift", *, group=None, name=None, config=None, mode="disabled"):
    """Start an optional W&B run and report SDK failures as warnings."""
    run = None
    if mode != "disabled":
        with _wandb_warnings(name):
            import wandb

            run = wandb.init(project=project, group=group, name=name, config=config, mode=mode)

    def log(*args, **kwargs):
        if run is not None:
            with _wandb_warnings(name):
                run.log(*args, **kwargs)

    def update_summary(metrics):
        if run is not None:
            with _wandb_warnings(name):
                run.summary.update(metrics)

    def finish():
        if run is not None:
            with _wandb_warnings(name):
                run.finish()

    return SimpleNamespace(log=log, update_summary=update_summary, finish=finish)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def atomic_write(path, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        temporary = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            temporary.replace(path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)

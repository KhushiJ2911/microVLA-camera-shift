"""Load and run the microVLA Euler policy used for camera evaluation."""
from contextlib import nullcontext
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import default_collate

from model import TinyPolicy, autocast


def torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            torch.save(value, f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def normalization_digest(norm):
    return sha256(json.dumps(norm, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_tiny(path):
    with Path(path).expanduser().resolve().open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
        f.seek(0)
        ckpt = torch.load(f, map_location="cpu", weights_only=True)
    if ckpt.get("phase") != "train":
        raise ValueError("Tiny checkpoint must have completed action training")
    if "norm_sha256" in ckpt and ckpt["norm_sha256"] != normalization_digest(ckpt["norm"]):
        raise ValueError("Checkpoint normalization does not match its SHA-256")
    return ckpt, digest


def checkpoint_digest(path):
    with Path(path).expanduser().open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def canonical_batch(raw, task_text):
    """Apply LeRobot's canonical LIBERO observation conversion."""
    from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation

    if "pixels" in raw:
        obs = preprocess_observation(raw)
    else:
        if raw["observation.state"].ndim == 1:
            raw = {k: v[None] for k, v in raw.items()}
        obs = prepare_canonical_observation(raw)
    return {**obs, "task": [task_text]}


def libero_processors(config):
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors

    return make_env_pre_post_processors(LiberoEnvConfig(), config)


class TinyVLA(nn.Module):
    n_exec = 5
    name = "tiny"
    flow_steps = 10
    checkpoint_sha256 = None

    def __init__(self, ckpt, device="cpu", *, use_ema=True):
        super().__init__()
        self.device = torch.device(device)
        self.adapter = TinyPolicy(ckpt if use_ema else {**ckpt, "ema": None}, device=self.device)
        self._inference_amp = False
        if self.device.type == "cuda":
            # T4 predates native BF16. Use FP32 inference on those GPUs.
            with torch.cuda.device(self.device):
                self._inference_amp = torch.cuda.is_bf16_supported(including_emulation=False)
        self.model_config = self.adapter.model.config
        self.horizon = self.model_config.horizon
        self.n_exec = min(self.n_exec, self.horizon)
        self.checkpoint_n_action_steps = self.adapter.config.n_action_steps
        self.env_pre, self.env_post = libero_processors(self.adapter.config)
        self.meta = ckpt.get("meta", {})
        self.eval()

    @property
    def model(self):
        return self.adapter.model

    def reset(self):
        """The evaluation policy carries no observation history between episodes."""

    @classmethod
    def load(cls, path, device="cpu", *, use_ema=True, **model_kwargs):
        ckpt, digest = read_tiny(path)
        policy = cls(ckpt, device, use_ema=use_ema, **model_kwargs)
        policy.checkpoint_sha256 = digest
        policy.meta = {**{k: ckpt[k] for k in ("settings", "demo_episode_ids", "train_episode_ids",
                                                "cache_fingerprint", "norm_sha256") if k in ckpt}, **policy.meta}
        return policy

    def observe(self, raw_env_obs, task_text):
        batch = self.env_pre(canonical_batch(raw_env_obs, task_text))
        images, state, tokens = self.adapter.prepare(batch)
        return {k: v[0].cpu().numpy() for k, v in zip(("images", "state", "tokens"), (images, state, tokens))}

    def collate(self, observations):
        return {k: v.to(self.device) for k, v in default_collate(observations).items()}

    def sample_noise(self, batch_size, generator):
        return torch.randn(batch_size, self.horizon, self.model_config.action_dim,
                           generator=generator, device=generator.device if generator else "cpu")

    @torch.inference_mode()
    def act(self, batch, noise=None, generator=None):
        if noise is None:
            noise = self.sample_noise(len(batch["state"]), generator)
        inputs = batch["images"], batch["state"], batch["tokens"]
        with autocast(self.device) if self._inference_amp else nullcontext():
            proposal = self.adapter.predict_action_chunk({"tiny_inputs": inputs}, noise=noise.to(self.device),
                                                         num_steps=self.flow_steps)
        actions = self.env_post({"action": self.adapter.postprocess(proposal)})["action"]
        return proposal, actions.cpu().numpy()



def local_policy_digest(spec):
    return checkpoint_digest(policy_path(spec))


def policy_path(spec):
    kind, sep, source = spec.partition(":")
    if not (sep and source and kind == "tiny"):
        raise ValueError("Expected tiny:PATH to a microVLA checkpoint")
    return source


def load_policy(spec, device):
    return TinyVLA.load(policy_path(spec), device)

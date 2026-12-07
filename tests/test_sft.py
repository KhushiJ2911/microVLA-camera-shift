import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sft
from sft import mv


@pytest.fixture
def demo_cache(tmp_path):
    tasks = ["pick up the bowl", "open the drawer"]
    episodes = [dict(episode_index=i, tasks=[tasks[i % 2]], length=3, offset=i * 3) for i in range(8)]
    meta = dict(complete=True, image_size=8, frames=24, fingerprint="test-cache",
                identity=dict(tasks=tasks, episodes=episodes), val_episodes=[2, 7],
                tokenizer=mv.tokenizer(tasks), norm={
                    "state": dict(center=[1.] * 8, scale=[2.] * 8),
                    "action": dict(center=[0.] * 7, scale=[2.] * 7),
                })
    cache = tmp_path / "cache"
    cache.mkdir()
    arrays = mv.open_arrays(cache, meta, "w+")
    for ep in episodes:
        i = ep["episode_index"]
        rows = slice(ep["offset"], ep["offset"] + ep["length"])
        arrays["episode"][rows] = i
        arrays["task"][rows] = i % 2
        arrays["frame"][rows] = np.arange(ep["length"])
        arrays["images"][rows] = i
        arrays["state"][rows] = 3
        arrays["actions"][rows] = i / 4
    for array in arrays.values():
        array.flush()
    (cache / "manifest.json").write_text(json.dumps(meta))
    return cache, meta


def test_select_episodes(demo_cache):
    _, meta = demo_cache
    selected = sft.select_episodes(meta, 2, seed=5)
    assert selected == sft.select_episodes(meta, 2, seed=5)
    assert set(selected).isdisjoint(meta["val_episodes"])
    tasks = {ep["episode_index"]: ep["tasks"][0] for ep in meta["identity"]["episodes"]}
    for task in meta["identity"]["tasks"]:
        assert sum(tasks[i] == task for i in set(selected)) == 2
    assert len(selected) == 4
    with pytest.raises(ValueError, match="has 3 training demos, need 4"):
        sft.select_episodes(meta, 4, seed=5)


@pytest.fixture
def small_config(demo_cache):
    _, meta = demo_cache
    return mv.Config(image_size=8, num_cameras=2, vocab_size=len(meta["tokenizer"]["vocab"]), horizon=2,
                     action_dim=7, state_dim=8, width=8, depth=1, heads=2, head_dim=4, mlp=16,
                     expert_width=8, expert_mlp=16, vit_width=8, vit_depth=1, vit_heads=2)


@pytest.fixture
def args(demo_cache, tmp_path):
    cache, _ = demo_cache
    return SimpleNamespace(cache=cache, out=tmp_path / "reference", device="cpu", seed=5, demo_seed=1,
                           demos_per_task=1, steps=2, distill_steps=2, batch_size=2, distill_batch_size=1,
                           lr=3e-4, ema=.999, color_jitter=True, resume=False, compile=False, wandb="disabled")


def test_normalization_uses_selected_episodes_only(demo_cache, tmp_path, args):
    cache, meta = demo_cache
    selected = sft.select_episodes(meta, args.demos_per_task, args.demo_seed)
    arrays = mv.open_arrays(cache, meta, "r+")
    rows = np.isin(arrays["episode"], selected)
    arrays["state"][~rows] = 1000
    arrays["actions"][~rows] = 1000
    arrays["state"][rows] = np.arange(rows.sum())[:, None]
    arrays["actions"][rows] = np.arange(rows.sum())[:, None] / 2
    expected = {"state": mv.fit_norm(arrays["state"][rows]), "action": mv.fit_norm(arrays["actions"][rows])}
    with sft.training_batches(args, 2) as (data, episodes):
        assert episodes == selected
        assert data.meta["norm"] == expected
    pack = sft.pack_subset(cache, args.demos_per_task, args.demo_seed, tmp_path / "selected.npz")
    assert sft.pack_manifest(pack)["norm"] == expected
    assert sft.pack_manifest(pack)["norm_sha256"] == sft.norm_digest(expected)
    fixed = tmp_path / "fixed.pt"
    torch.save({"norm": meta["norm"], "norm_sha256": sft.norm_digest(meta["norm"])}, fixed)
    args.pack, args.norm_from, args.seed = pack, fixed, args.seed + 1
    with sft.training_batches(args, 2) as (data, episodes):
        assert episodes == selected
        assert data.meta["norm"] == meta["norm"]

import json

import numpy as np
import torch

import sft
from sft_mixture import AuxWindows, CoTrainVLA, MixtureBatches, RobotWindows, masked_flow_loss
from test_sft import args, demo_cache, small_config  # noqa: F401


def batch_for_model(config):
    return dict(images=torch.zeros((2, 2, 3, 8, 8), dtype=torch.uint8), state=torch.zeros(2, 8),
                tokens=torch.ones(2, 2, dtype=torch.long), actions=torch.randn(2, config.horizon, 7),
                source=torch.tensor([0, 1]), has_wrist=torch.tensor([True, False]),
                has_state=torch.tensor([True, False]), mask=torch.ones(2, config.horizon, 7, dtype=torch.bool))


def test_masked_proxy_label_changes_neither_loss_nor_gradient(small_config):
    torch.manual_seed(17)
    model = CoTrainVLA(small_config)
    batch = batch_for_model(small_config)
    batch["mask"][1, :, -1] = False
    batch["mask"][1, -1, :] = False
    noise, t = torch.randn_like(batch["actions"]), torch.tensor([0.23, 0.58])
    aux = {key: value[1:] for key, value in batch.items()}

    def gradients(window, noise, t):
        value = masked_flow_loss(model, window, noise=noise, t=t)
        return value, torch.autograd.grad(value, tuple(model.parameters()), allow_unused=True, materialize_grads=True)

    before = gradients(aux, noise[1:], t[1:])
    corrupted = dict(aux, actions=aux["actions"].masked_fill(~aux["mask"], float("nan")))
    after = gradients(corrupted, noise[1:], t[1:])
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    robot = {key: value[:1] for key, value in batch.items()}
    loss = masked_flow_loss(model, robot, noise=noise[:1], t=t[:1])
    gradient, = torch.autograd.grad(loss, model.action_out.weight)
    assert gradient[-1].abs().sum() > 0


def test_zero_init_matches_unconditioned_prefix_and_flow(small_config):
    torch.manual_seed(42)
    native = sft.mv.MicroVLA(small_config)
    torch.manual_seed(42)
    cotrain = CoTrainVLA(small_config)
    batch = batch_for_model(small_config)
    inputs = batch["images"], batch["state"], batch["tokens"]
    source = batch["source"].zero_()
    flags = torch.ones(2, dtype=torch.bool)
    torch.testing.assert_close(native.embed_prefix(*inputs), cotrain.embed_prefix(*inputs, source, flags, flags),
                               rtol=0, atol=0)
    noisy, t = batch["actions"], torch.tensor([.4, .7])
    torch.testing.assert_close(native(*inputs, noisy, t), cotrain(*inputs, noisy, t, source, flags, flags),
                               rtol=0, atol=0)


def test_mixture_counts_padding_missing_inputs_and_shared_robot_stream(args, tmp_path):
    path = tmp_path / "aux.npz"
    ids = np.repeat(np.arange(3), [1, 2, 4])
    tasks = np.where(ids == 0, 0, 1)
    mask = np.arange(7) != 6
    tokenized = sft.mv.tokenizer(["pick up the bowl", "open the drawer"])
    aux_norm = {"action": {"center": [3.] * 7, "scale": [2.] * 7}}
    np.savez_compressed(path, agentview=np.full((7, 3, 8, 8), 7, dtype=np.uint8),
                        actions=np.full((7, 7), 5., dtype=np.float32), action_mask=mask, episode_id=ids,
                        task_id=tasks, instruction=np.where(tasks == 0, "open the drawer", "pick up the bowl"),
                        has_state=False, has_wrist=False, norm=json.dumps(aux_norm))
    aux = AuxWindows(path, tmp_path, horizon=2, image_size=8, tokenizer=tokenized)
    device = torch.device("cpu")
    with sft.training_batches(args, 2) as (data, episodes):
        robot = RobotWindows(data, episodes)
        a = MixtureBatches(robot, None, 12, 64, 0, device)
        b = MixtureBatches(robot, aux, 12, 48, 16, device)
        for _ in range(5):
            native, mixture = a.batch(), b.batch()
            for key in native:
                torch.testing.assert_close(native[key][:48], mixture[key][:48], rtol=0, atol=0)
            assert mixture["source"].bincount().tolist() == [48, 16]
            assert mixture["mask"][:48, :, 6].all()
            assert not mixture["mask"][48:, :, 6].any()
            assert not mixture["has_state"][48:].any() and not mixture["has_wrist"][48:].any()
            assert not mixture["state"][48:].any() and not mixture["images"][48:, 1].any()
            assert mixture["actions"][48:][mixture["mask"][48:]].eq(1).all()
        assert a.counts()["robot"]["rows"] == 320
        assert b.counts()["robot"]["rows"] == 240
        counts = b.counts()["aux"]
        assert counts["rows"] == 80
        assert set(counts["tasks"]["1"]["trajectories"]) == {"1", "2"}
        assert sum(task["rows"] for task in counts["tasks"].values()) == 80
        aux_batch = aux.batch(np.array([0, 3]), device)
        assert not aux_batch["mask"][0, 1].any()
        assert aux_batch["mask"][1, 1, :6].all()
        draws = b.aux.sampler.sample(2048, np.random.default_rng(1), b.exposure["aux"])
        assert 3 <= max(draws) <= 5  # Full windows on the four-frame trajectory.
        assert 850 < (draws == 0).sum() < 1200  # Uniform tasks despite unequal trajectory counts.

import numpy as np
import torch

import model
from policies import load_policy, normalization_digest


def test_tiny_matches_eval(tmp_path):
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.utils import prepare_canonical_observation

    texts = ["pick up the black bowl and place it on the plate"]
    tokenizer = model.tokenizer(texts)
    config = model.Config(image_size=8, num_cameras=2, vocab_size=len(tokenizer["vocab"]), horizon=4,
                          action_dim=7, state_dim=8, width=8, depth=1, heads=2, head_dim=4, mlp=16,
                          expert_width=8, expert_mlp=16, vit_width=8, vit_depth=1, vit_heads=2)
    norm = {"state": {"center": [0.] * 8, "scale": [2.] * 8},
            "action": {"center": [.1] * 7, "scale": [.5] * 7}}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        weights = model.MicroVLA(config).state_dict()
    checkpoint = dict(phase="train", config=vars(config), model=weights, norm=norm,
                      tokenizer=tokenizer, norm_sha256=normalization_digest(norm))
    path = tmp_path / "tiny.pt"
    torch.save(checkpoint, path)
    policy = load_policy(f"tiny:{path}", "cpu")
    policy.reset()
    rng = np.random.default_rng(12)
    raw = {f"observation.images.{key}": rng.integers(256, size=(1, 256, 256, 3), dtype=np.uint8)
           for key in ("image", "image2")}
    raw["observation.state"] = rng.normal(size=(1, 8)).astype(np.float32)
    obs = policy.observe(raw, texts[0])
    assert obs["images"].shape == (2, 3, config.image_size, config.image_size)
    assert obs["images"].dtype == np.uint8
    batch = policy.collate([obs])
    noise = torch.randn((1, config.horizon, 7), generator=torch.Generator().manual_seed(57))
    proposal, actions = policy.act(batch, noise=noise)
    generated, generated_actions = policy.act(batch, generator=torch.Generator().manual_seed(57))
    assert proposal.shape == actions.shape == (1, config.horizon, 7)
    torch.testing.assert_close(generated, proposal, atol=0, rtol=0)
    np.testing.assert_array_equal(generated_actions, actions)

    original = model.TinyPolicy(checkpoint, device="cpu")
    pre, post = make_env_pre_post_processors(LiberoEnvConfig(), original.config)
    canonical = pre({**prepare_canonical_observation(raw), "task": texts})
    with torch.inference_mode():
        expected = original.predict_action_chunk(canonical, noise=noise, num_steps=10)
        expected_action = post({"action": original.postprocess(expected)})["action"]
    torch.testing.assert_close(proposal, expected, atol=0, rtol=0)
    np.testing.assert_array_equal(actions, expected_action.numpy())

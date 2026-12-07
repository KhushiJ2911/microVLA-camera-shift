from contextlib import nullcontext
import json
import math
from types import SimpleNamespace

import pytest

import evaluate
import modal_app
import rollout
import spend
from policies import checkpoint_digest


@pytest.fixture
def modal_workers(monkeypatch):
    calls, loads, seen = [], [], []

    def load(spec, device):
        loads.append(spec)
        return SimpleNamespace(spec=spec)

    def episode(policy, env, job, **kwargs):
        seen.append((env, policy.spec, job))
        row = dict(job, checkpoint_sha256=policy.checkpoint_sha256, task_text="pick",
                   init_index=job["init"][1], success=True, settled_pose_sha256="poses",
                   settled_obs_sha256="observations")
        if "camera_shift" in job:
            view = evaluate.camera_label(job["camera_shift"])
            row.update(settled_images_sha256=f"image-{view}", settled_obs_sha256=f"raw-{view}",
                       settled_wrist_sha256="wrist")
        return row

    def function(_app, _config, *, files=(), **_kwargs):
        state.mounts = [target for _, target in files]

        def starmap(wave, *, order_outputs):
            assert not order_outputs
            for call in reversed(wave):
                calls.append(call)
                outputs, _, renderer = modal_app.evaluation_shard(*call)
                yield outputs, 60, renderer

        return SimpleNamespace(starmap=starmap)

    state = SimpleNamespace(calls=calls, loads=loads, seen=seen)
    monkeypatch.setattr(modal_app, "rollout_function", function)
    monkeypatch.setattr(modal_app, "slim_checkpoint", lambda source, _: checkpoint_digest(source))
    monkeypatch.setattr(modal_app, "modal",
                        SimpleNamespace(App=lambda _: SimpleNamespace(run=nullcontext), enable_output=nullcontext))
    monkeypatch.setattr(spend, "reserve", lambda *_: nullcontext(lambda *_: None))
    monkeypatch.setattr(rollout, "load_policy", load)
    monkeypatch.setattr(rollout, "run_episode", episode)
    monkeypatch.setattr(rollout.envs, "make_env", lambda *_: SimpleNamespace(close=lambda: None))
    return state


def test_colocated_settled_mismatch_fails():
    job, = rollout.make_jobs("libero_spatial", [0], "bench:0", 0)
    specs = ["euler", "sde"]
    common = dict(job, **rollout.shard_metadata(), settled_pose_sha256="pose")
    rows = [dict(common, policy_spec=spec, settled_obs_sha256=spec) for spec in specs]
    with pytest.raises(ValueError, match=r"settled observation.*1 co-located job"):
        evaluate.summarize(rows, specs, verify_pairing=True)


def test_seed_averaged_pair_uses_start_clusters_within_tasks():
    specs = ["A", "V", "E"]
    # The two seeds vary within a start. Task 0 has effects [1, 0, .5], task 1 has [-1, -1].
    effects = [(0, 0, (1, 1)), (0, 1, (-1, 1)), (0, 2, (1, 0)),
               (1, 0, (-1, -1)), (1, 1, (-1, -1))]
    rows = [dict(job, policy_spec=spec, task_text="pick", replicate=rep, success=success)
            for task, init, outcomes in effects
            for rep, diff in enumerate(outcomes)
            for job in rollout.make_jobs("libero_spatial", [task], f"bench:{init}-{init}", rep)
            for spec, success in zip(specs, (diff == 1, diff == -1, False), strict=True)]
    summary = evaluate.summarize(rows, specs)
    assert len(summary["paired"]) == 3
    assert all(pair["seed_averaged"]["complete_starts"] == 5 for pair in summary["paired"].values())
    pair = summary["paired"]["A vs V"]
    assert pair["paired_normal95"] is None and pair["mcnemar_exact_p"] is None
    assert pair["seed_averaged"]["rate_difference_a_minus_b"] == pytest.approx(-.1)
    half_width = 1.96 * math.sqrt(3 * .25) / 5
    assert pair["seed_averaged"]["cluster_robust95"] == pytest.approx([-.1 - half_width, -.1 + half_width])

    partial = evaluate.summarize(rows[3:], specs)["paired"]["A vs V"]["seed_averaged"]
    assert partial["complete_starts"] == 4 and partial["incomplete_starts"] == 1
    assert partial["rate_difference_a_minus_b"] == pytest.approx(-.375)


def test_camera_evaluation_colocates_views_and_reruns_inconsistent_bundles(tmp_path, modal_workers):
    paths = [tmp_path / "a.pt", tmp_path / "b.pt"]
    for path in paths:
        path.write_text(path.name)
    specs = [f"tiny:{path}" for path in paths]
    out = tmp_path / "views"
    argv = ["--backend", "modal", "--tasks", "0", "--inits", "bench:0-1", "--policy", *specs,
            "--out", str(out), "--camera-shifts", "native", "0.122,0,0", "--wandb", "disabled"]

    summary = evaluate.main(argv)
    assert summary["camera_bundles_checked"] == 2
    assert set(summary["per_camera"]) == {"0,0,0", "0.122,0,0"}
    assert all(len(bundle) == 4 for _, shard, _ in modal_workers.calls for bundle in shard)
    saved = json.loads((out / "manifest.json").read_text())
    assert {arm["sha256"] for arm in saved["arms"]} == {checkpoint_digest(path) for path in paths}
    assert len(saved["jobs"]) == 8
    assert evaluate.main(argv) == summary
    assert len(modal_workers.calls) == 1

    result = out / "results.jsonl"
    rows = [json.loads(line) for line in result.read_text().splitlines()]
    rows[0]["settled_pose_sha256"] = "different"
    result.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="settled_pose_sha256 differs"):
        evaluate.summarize_cameras([rows[:4]], specs, saved["camera_shifts"])
    assert evaluate.main(argv)["camera_bundles_checked"] == 2
    assert len(modal_workers.calls) == 2
    assert len(modal_workers.calls[-1][1]) == 1 and len(modal_workers.calls[-1][1][0]) == 4
    paths[0].write_text("changed")
    with pytest.raises(ValueError, match="Job manifest changed"):
        evaluate.main(argv)


def test_camera_lock_native_subset_is_paired(tmp_path, modal_workers):
    from lock_camera_starts import build_lock

    path = tmp_path / "a.pt"
    path.write_text("a")
    spec = f"tiny:{path}"
    lock_path = tmp_path / "camera-lock.json"
    lock_path.write_text(json.dumps(build_lock([], per_task=2)))
    summary = evaluate.main(["--backend", "modal", "--policy", spec, "--camera-lock", str(lock_path),
                             "--out", str(tmp_path / "views"), "--camera-shifts", "native", "0.122,0,0",
                             "--native-per-task", "1", "--wandb", "disabled"])
    assert summary["camera_bundles_checked"] == 20
    assert summary["per_camera"]["0,0,0"]["arms"][spec]["episodes"] == 10
    assert summary["per_camera"]["0.122,0,0"]["arms"][spec]["episodes"] == 20
    assert sorted(len(bundle) for _, shard, _ in modal_workers.calls for bundle in shard) == [1] * 10 + [2] * 10

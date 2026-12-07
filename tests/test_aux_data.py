"""CPU tests for the C2 dataset builders using synthetic inputs only."""
from contextlib import contextmanager, nullcontext
from io import BytesIO
import json
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import av
import h5py
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

import aux_egodex
import aux_libero
import spend
from aux_data import AuxPack, IMAGE_SHAPE, fit_motion_norm, log_summary, motion_labels, submit
from aux_libero import match_task, proxy_episodes, step_labels, usable
from sft_mixture import AuxWindows


def test_wandb_summary_flattens_numeric_aggregates(monkeypatch):
    logged = {}
    run = SimpleNamespace(summary=logged, finish=lambda: None)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **_: run))
    log_summary("online", "aux-test", {
        "offset_median_psnr_db": {-2: {0: np.float32(24.5), "missing": None}},
        "task_frames": {3: np.int64(42)},
        "replay_feasible": True,
        "access": "HTTP range",
        "frames_detail": [{0: 1}],
        "invalid": float("inf"),
    })
    assert logged == {"offset_median_psnr_db/-2/0": 24.5, "task_frames/3": 42, "replay_feasible": 1}
    assert all(type(value) in (int, float) for value in logged.values())


@pytest.mark.parametrize(("job", "failure"), [("gate0", "summary"), ("B", "init"),
                                               ("V", "finish"), ("E", "summary")])
def test_aux_outputs_are_published_before_wandb(tmp_path, monkeypatch, capsys, job, failure):
    names = aux_libero.GATE_FILES if job == "gate0" else (f"aux-{job}.npz",)
    files = {name: name.encode() for name in names}
    paths = [tmp_path / name for name in names]

    def build(folder):
        for name, data in files.items():
            (folder / name).write_bytes(data)
        return {"counts": {0: 5}}

    def build_pack(folder, *args, **kwargs):
        return folder / names[0], build(folder)

    if job == "E":
        monkeypatch.setattr(aux_egodex, "build_egodex", build_pack)
        worker, parameters = aux_egodex.egodex_worker, (5, 0, names[0])
    else:
        monkeypatch.setenv("LP_NUM_THREADS", str(aux_libero.CPU))
        monkeypatch.delenv("MUJOCO_GL", raising=False)
        monkeypatch.setattr(aux_libero, "gate0", build)
        monkeypatch.setattr(aux_libero, "build_proxy", build_pack)
        parameters = ("gate0", {}) if job == "gate0" else ("build", {"arm": job})
        worker = aux_libero.libero_worker

    published, calls = {}, []

    def wandb_stage(stage):
        calls.append(stage)
        if stage == failure:
            raise TypeError(f"simulated {stage} failure")

    def init(**kwargs):
        published.update({path.name: path.read_bytes() for path in paths})
        wandb_stage("init")
        return SimpleNamespace(summary=SimpleNamespace(update=lambda _: wandb_stage("summary")),
                               finish=lambda: wandb_stage("finish"))

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init))
    monkeypatch.setattr(spend, "reserve", lambda *_: nullcontext(lambda _: None))
    submit(SimpleNamespace(run=nullcontext), SimpleNamespace(remote_gen=worker),
           SimpleNamespace(enable_output=nullcontext), SimpleNamespace(wandb="online", spend_cap=1),
           {"reservation_usd": 1, "hourly_usd": 1}, paths, *parameters, summary_name=f"aux-{job}")

    assert published == files
    assert {path.name: path.read_bytes() for path in paths} == files
    assert calls == (["init"] if failure == "init" else ["init", "summary", "finish"])
    assert f"Warning: W&B logging failed for aux-{job}: simulated {failure} failure" in capsys.readouterr().err


def test_world_rotation_composition_and_raw_clock_scaling():
    initial = Rotation.from_euler("x", .65)
    delta = Rotation.from_rotvec([0., .25, -.1])
    orientations = Rotation.concatenate([initial, delta * initial, delta * initial, delta * initial])
    positions = np.array([[0., 0., 0.], [.01, .02, -.03], [.8, .2, .1], [.81, .2, .1]])
    labels = motion_labels(positions, orientations, [0, 1], [1, 1])
    np.testing.assert_allclose(labels[0], [.01, .02, -.03, 0., .25, -.1, 0.], atol=1e-7)
    np.testing.assert_array_equal(labels[1], 0)

    replay = SimpleNamespace(states=np.arange(4)[:, None] * .05)
    start, labels = step_labels(replay, (positions, orientations), [0, 2, 3], offset=0)
    np.testing.assert_array_equal(start, [0, 2])
    np.testing.assert_allclose(labels[0], [.02, .04, -.06, 0., .5, -.2, 0.], atol=1e-7)
    np.testing.assert_allclose(labels[1], [.02, 0., 0., 0., 0., 0., 0.], atol=1e-7)


def test_trajectory_match_detects_noop_filters_decimation_polarity_and_ambiguity():
    raw = np.zeros((7, 7))
    raw[:, 0] = [.1, 0, .2, .27, .35, .55, .65]
    raw[:, -1] = [-1, -1, -1, -1, 1, 1, -1]
    cache = raw[[0, 2, 4, 6]].copy()
    cache[:, -1] *= -1
    match = match_task({10: cache}, {"demo_a": raw, "wrong": raw * .9})[10]
    assert usable(match)
    assert match["raw_indices"] == [0, 2, 4, 6]
    assert match["gripper_polarity"] == -1
    assert (match["skipped_interior"], match["skipped_interior_noops"]) == (3, 1)
    two_matches = match_task({10: cache}, {"demo_a": raw, "demo_b": raw})[10]
    assert not usable(two_matches) and len(two_matches["candidates"]) == 2
    repeated = match_task({10: cache}, {"demo_a": raw[[0, 1, 2, 2, 3, 4, 5, 6]]})[10]
    assert not usable(repeated) and repeated["ambiguous_rows"] == 1


def test_proxy_selection_is_disjoint_and_matches_per_task():
    tasks = ["pick from table center", "open drawer"]
    episodes = [dict(episode_index=i, tasks=[tasks[i % 2]], length=5) for i in range(70)]
    meta = dict(identity=dict(tasks=tasks, episodes=episodes), val_episodes=[4, 5, 7])
    k30, pairs = proxy_episodes(meta, 0)
    assert len(k30) == 60
    assert len(pairs) == 7
    assert len({b["episode_index"] for _, _, b, _ in pairs}) == 7
    k30_ids = {row["episode_index"] for row in k30}
    for task, _, b, v in pairs:
        assert b["episode_index"] not in k30_ids | set(meta["val_episodes"])
        assert v["episode_index"] in k30_ids
        assert b["tasks"] == v["tasks"] == [tasks[task]]
    assert proxy_episodes(meta, 0) == (k30, pairs)


@pytest.mark.parametrize(("center", "lateral_ranges"), [
    (.030, [[-.06, .01], [.05, .06]]),
    (.061, [[-.06, .041]]),
    (.122, [[-.06, .06]]),
])
def test_proxy_lateral_exclusion(center, lateral_ranges):
    bounds = (.06, .04, .04, 5., 5.)
    excluded, ranges = aux_libero.camera_ranges(bounds, (center, .02))
    np.testing.assert_allclose(ranges["right_m"], lateral_ranges)
    rng = np.random.default_rng([0, 2, 1])
    poses = np.stack([aux_libero.sample_camera_pose(rng, bounds, excluded) for _ in range(256)])
    assert np.all(np.abs(poses) <= bounds)
    assert not np.any((excluded[0] <= poses[:, 0]) & (poses[:, 0] <= excluded[1]))
    for left, right in lateral_ranges:
        assert np.any((left < poses[:, 0]) & (poses[:, 0] < right))


def test_proxy_redraws_the_whole_pose_and_retains_defaults():
    options = aux_libero.parser().parse_args(["build", "--set", "B", "--spend-cap", "29"])
    bounds = (options.camera_x, options.camera_y, options.camera_forward, options.camera_yaw, options.camera_pitch)
    default_excluded, _ = aux_libero.camera_ranges(bounds, options.exclude_x)
    assert default_excluded == pytest.approx((.082, .162))
    rng = np.random.default_rng(7)
    np.testing.assert_array_equal(aux_libero.sample_camera_pose(rng, bounds, default_excluded),
                                  np.random.default_rng(7).uniform(-np.array(bounds), bounds))
    excluded, _ = aux_libero.camera_ranges(bounds, (.03, .02))
    accepted = np.array([-.012, -.01, 0, -2, 1])
    draws = iter(([.03, .01, .02, 2, -1], [excluded[1], 0, 0, 0, 0], accepted))
    np.testing.assert_array_equal(aux_libero.sample_camera_pose(SimpleNamespace(uniform=lambda *_: next(draws)),
                                                               bounds, excluded), accepted)
    with pytest.raises(ValueError, match="covers the entire lateral camera range"):
        aux_libero.camera_ranges(bounds, (0., .06))


@pytest.mark.parametrize("mismatch", (False, True))
def test_gate0_renders_the_reset_evaluator_model(tmp_path, monkeypatch, mismatch):
    import envs

    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    tasks = {"drawer": (4, "drawer.hdf5"), "stove": (7, "stove.hdf5"), "table center": (2, "pick.hdf5")}
    actions = np.zeros((8, 7), dtype=np.float32)
    actions[:, 0] = np.arange(1, 9) * .03
    actions[:, 6] = [-1, -1, 1, 1, 1, -1, -1, -1]
    states = np.zeros((8, 5))
    states[:, 0] = np.arange(8) * .1
    states[:, 1] = [.04, .04, .04, .02, .02, .02, .04, .04]
    for _, filename in tasks.values():
        with h5py.File(tmp_path / filename, "w") as handle:
            demo = handle.create_group("data/demo_0")
            demo["states"], demo["actions"] = states, actions
            demo.attrs["model_file"] = "invalid XML"
    manifest = dict(complete=True, image_size=128, frames=24, fingerprint="test",
                    identity=dict(source="synthetic", tasks=list(tasks), episodes=[
                        dict(episode_index=i, tasks=[task], offset=8 * i, length=8) for i, task in enumerate(tasks)]))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    np.tile(actions, (3, 1)).tofile(tmp_path / "actions.bin")
    np.zeros((24, 8), dtype=np.float32).tofile(tmp_path / "state.bin")
    color = 20 * (np.arange(24) % 8)[:, None] + [0, 80]
    np.broadcast_to(color[:, :, None, None, None], (24, 2, *IMAGE_SHAPE)).astype(np.uint8).tofile(tmp_path / "images.bin")
    aux_libero.gate_samples(tmp_path, manifest, tmp_path / "samples.npz")
    calls, fallback_calls = [], []

    def make_sim(expected):
        model = SimpleNamespace(nq=2, nv=expected - 3, na=0, site_names=["robot0_grip_site"],
                                joint_names=["gripper_finger_joint1", "gripper_finger_joint2"],
                                site_name2id=lambda _: 0, get_joint_qpos_addr=lambda name: int(name[-1]) - 1)
        data = SimpleNamespace(site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).reshape(1, 9))
        sim = SimpleNamespace(model=model, data=data, ready=False,
                              get_state=lambda: SimpleNamespace(flatten=lambda: np.zeros(expected)))

        def restore(state):
            sim.time, sim.ready = state[0], False

        def forward():
            sim.ready = True

        def render(width, height, *, camera_name):
            assert sim.ready
            value = 20 * round(sim.time / .1) + (80 if camera_name == "robot0_eye_in_hand" else 0)
            return np.full((height, width, 3), value, np.uint8)

        sim.set_state_from_flattened, sim.forward, sim.render = restore, forward, render
        return sim

    def make_env(suite, task_id):
        calls.append(("make", suite, task_id))
        sim = make_sim(6 if mismatch and task_id == 4 else 5)
        return SimpleNamespace(task_id=task_id, _env=SimpleNamespace(sim=sim),
                               close=lambda: calls.append(("close", task_id)))

    @contextmanager
    def raw_xml_replay(demo, recorded):
        fallback_calls.append(demo.attrs["model_file"])
        yield aux_libero.Replay(recorded, make_sim(5))

    monkeypatch.setattr(envs, "make_env", make_env)
    monkeypatch.setattr(envs, "reset", lambda env, init: calls.append(("reset", env.task_id, init)))
    monkeypatch.setattr(envs, "_libero_env", lambda env: env)
    monkeypatch.setattr(aux_libero, "MOUNT", tmp_path)
    monkeypatch.setattr(aux_libero, "raw_tasks", lambda _: tasks)
    monkeypatch.setattr(aux_libero, "raw_archive", lambda _: nullcontext(("synthetic", lambda name: tmp_path / name)))
    monkeypatch.setattr(aux_libero, "raw_xml_replay", raw_xml_replay)

    aux_libero.gate0(tmp_path)
    result = json.loads((tmp_path / "gate0.json").read_text())
    assert calls == [call for task in (4, 7, 2) for call in (
        ("make", "libero_spatial", task), ("reset", task, ("bench", 0)), ("close", task))]
    assert result["replay_model"] == "evaluator_env"
    assert result["state_offset_from_raw_command"] == 0
    assert result["pixel_check_passed"] is not mismatch
    assert result["gripper_check_passed"]
    assert result["offset_wrist_median_psnr_db"]["0"]["stove"] > 100
    assert fallback_calls == (["invalid XML"] if mismatch else [])
    if mismatch:
        assert result["offset_median_psnr_db"]["0"]["drawer"] is None
        error = result["replay_errors"][0]
        assert "shape (8, 5). The model expects 6 values per frame (1 time + nq=2 + nv=3, na=0)" in error["error"]
        assert error["raw_xml_diagnostic"]["by_offset"]["0"]["frames"][0]["psnr_db"] > 100


def test_wrist_segments_split_at_unsampled_confidence_gaps():
    wrist = np.repeat(np.eye(4)[None], 19, axis=0)
    wrist[:, 2, 3] = -.01 * np.arange(19)
    wrist[:, :3, :3] = Rotation.from_rotvec(np.arange(19)[:, None] * [0., .04, 0.]).as_matrix()
    confidence = np.ones(19)
    confidence[7] = .49
    segments = aux_egodex.wrist_segments(wrist, confidence)
    assert [segment.tolist() for segment in segments] == [[0, 3], [9, 12, 15]]
    labels = aux_egodex.wrist_motion(wrist, segments[0])
    np.testing.assert_allclose(labels, [[.03, 0., 0., 0., 0., .12, 0.]] * 2, atol=1e-7)


def test_stationary_wrist_with_translating_and_rotating_camera():
    wrist = np.repeat(np.eye(4)[None], 7, axis=0)
    wrist[:, :3, 3] = [2., 1., .25]
    camera = wrist.copy()
    camera[:, 0, 3] += np.linspace(0, 1, len(camera))
    camera[:, :3, :3] = Rotation.from_rotvec(np.linspace(0, 1, len(camera))[:, None] * [0., 1., 0.]).as_matrix()
    starts = np.array([0, 3])
    labels = aux_egodex.wrist_motion(wrist, starts)
    np.testing.assert_allclose(labels, 0., atol=1e-8)
    check = aux_egodex.stationarity(wrist, camera, starts, labels)
    np.testing.assert_allclose(check["stationary_control_camera_translation_m"], .5)
    assert check["stationary_control_error_m"] < 1e-7
    assert check["stationary_control_error_rad"] < 1e-7


def load_windows(path, folder):
    return AuxWindows(path, folder, horizon=3, image_size=128,
                      tokenizer={"vocab": ["<pad>", "<unk>", "put"], "length": 4})


def test_streamed_pack_loads_in_auxwindows(tmp_path):
    builder = AuxPack(tmp_path)
    images = np.ones((2, *IMAGE_SHAPE), dtype=np.uint8)
    labels = np.zeros((2, 7), dtype=np.float32)
    labels[:, 1] = [.01, .02]
    builder.add(0, 123, "put the bowl down", images, labels)
    out = tmp_path / "aux-B.npz"
    norm = fit_motion_norm(labels)
    builder.write(out, {"arm": "B"}, norm)
    with np.load(out, allow_pickle=False) as raw:
        assert json.loads(raw["norm"].tobytes()) == norm
        assert json.loads(raw["provenance"].tobytes())["task_frames"] == {"0": 2}
        np.testing.assert_array_equal(raw["actions"], labels)
    aux = load_windows(out, tmp_path)
    batch = aux.batch(np.array([0]), torch.device("cpu"))
    assert batch["mask"][0, :2, :6].all()
    assert not batch["mask"][0, :, 6].any()
    assert not batch["mask"][0, 2].any()
    assert not batch["has_state"].any() and not batch["has_wrist"].any()
    assert batch["images"][0, 0].eq(1).all()
    assert not batch["images"][0, 1].any()


def test_egodex_range_build(tmp_path, monkeypatch):
    wrist = np.repeat(np.eye(4)[None], 13, axis=0)
    wrist[:, 2, 3] = -.01 * np.arange(13)
    camera = wrist.copy()
    camera[:, 0, 3] = np.linspace(0, 1, 13)
    with h5py.File(tmp_path / "annotations.h5", "w") as h5:
        h5["transforms/rightHand"] = wrist
        h5["transforms/camera"] = camera
        h5["confidences/rightHand"] = np.ones(13)
        h5.attrs["llm_description"] = "Put the apple in the bowl on the table."
    with av.open(str(tmp_path / "video.mp4"), "w") as video:
        stream = video.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 48, 32, "yuv420p"
        for _ in wrist:
            frame = av.VideoFrame.from_ndarray(np.full((32, 48, 3), 90, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    file = BytesIO()
    with ZipFile(file, "w", allowZip64=True) as archive:
        archive.write(tmp_path / "annotations.h5", "test/put_apple_in_bowl/0.hdf5")
        archive.write(tmp_path / "video.mp4", "test/put_apple_in_bowl/0.mp4")
    payload = file.getvalue()

    def urlopen(request, **_):
        first, last = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        response = BytesIO(payload[first:last + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {first}-{last}/{len(payload)}", "ETag": '"example"'}
        return response

    monkeypatch.setattr(aux_egodex, "urlopen", urlopen)
    out, summary = aux_egodex.build_egodex(tmp_path, 3, 0)
    assert summary["frames"] == 3 and summary["access"] == "HTTP range"
    with np.load(out, allow_pickle=False) as pack:
        np.testing.assert_allclose(pack["actions"][:, 0], .03, atol=1e-7)
        assert pack["instruction"].tolist() == ["Put the apple in the bowl on the table."] * 3
    assert load_windows(out, tmp_path).frames == 3

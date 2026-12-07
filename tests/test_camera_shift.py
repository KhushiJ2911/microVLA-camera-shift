import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import calibrate_camera
import envs
import rollout
from lock_camera_starts import DEV_START, PROTOCOL, build_lock, lock_digest, read_lock


def fake_sim():
    angle = Rotation.from_euler("z", 90, degrees=True).as_quat()[[3, 0, 1, 2]]
    model = SimpleNamespace(cam_pos=np.array([[1., 2., 3.], [4., 5., 6.]]),
                            cam_quat=np.array([angle, [1, 0, 0, 0]]),
                            camera_name2id={"agentview": 0, "wrist": 1}.__getitem__,
                            body_pos=np.zeros(3), body_quat=np.zeros(4))
    return SimpleNamespace(model=model, data=SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1)))


def fake_rgb(sim, camera_name, width, height):
    position = sim.model.cam_pos[sim.model.camera_name2id(camera_name)]
    colors = np.rint(position * 29 + sim.data.qpos[0]).astype(np.uint8)
    return np.broadcast_to(colors, (height, width, 3)).copy()


class FakeSuite:
    def __init__(self):
        self.object_property_initializers = []
        self._initialize_sim()

    def _initialize_sim(self):
        self.sim = fake_sim()


class FakeLibero:
    def __init__(self):
        self.env = FakeSuite()

    def step(self, action):
        self.sim.data.qpos += 1
        return self.images()

    @property
    def sim(self):
        return self.env.sim

    def images(self):
        render = getattr(self.sim, "render", lambda **kwargs: fake_rgb(self.sim, **kwargs))
        return {camera: render(camera_name=camera, width=4, height=4)
                for camera in ("agentview", "wrist")}


class FakeRaw:
    def __init__(self):
        self._env = FakeLibero()
        self.init_state_id = 0

    def _ensure_env(self):
        pass


class FakeEnv:
    def __init__(self):
        self.raw = FakeRaw()

    def reset(self, seed):
        self.raw._env.env._initialize_sim()
        for _ in range(self.raw.num_steps_wait):
            images = self.raw._env.step(0)
        return images, {}


class CapturedFakeCameras(envs.OnDemandCameras):
    """Use deterministic synthetic pixels at the production scene capture boundaries."""

    def _capture(self, sim, camera, width, height):
        self.captured[camera] = fake_rgb(sim, camera, width, height)

    def finish(self, obs):
        obs.update(self.captured)


def test_native_image_hash_and_shift_persists_at_later_decisions(monkeypatch):
    from contextlib import nullcontext

    env = FakeEnv()
    monkeypatch.setattr(envs, "_libero_env", lambda env: env.raw)
    monkeypatch.setattr(envs, "_rebuild_property_samplers", lambda suite: nullcontext())
    cameras = CapturedFakeCameras(env)
    init = ("random", DEV_START)
    baseline = envs.reset(env, init)
    baseline_pose = envs.settled_pose_hash(env)
    zero = envs.reset(env, init, cameras, camera_shift=envs.camera_shift_spec("native"))
    assert rollout._observation_hash(zero) == rollout._observation_hash(baseline)

    shift = envs.camera_shift_spec("0.122,0.061,0.01")
    shifted = envs.reset(env, init, cameras, camera_shift=shift)
    sim = env.raw._env.sim
    expected = np.array([1 - .061, 2 + .122, 3 - .01])
    np.testing.assert_allclose(sim.model.cam_pos[0], expected)
    assert envs.settled_pose_hash(env) == baseline_pose
    assert not np.array_equal(shifted["agentview"], zero["agentview"])
    np.testing.assert_array_equal(shifted["wrist"], zero["wrist"])
    quat = fake_sim().model.cam_quat
    np.testing.assert_array_equal(sim.model.cam_quat, quat)
    for _ in range(4):
        with cameras.stepping(False):
            env.raw._env.step(0)
        assert cameras.captured == {}
        with cameras.stepping(True):
            obs = env.raw._env.step(0)
        cameras.finish(obs)
        np.testing.assert_array_equal(obs["agentview"], fake_rgb(sim, "agentview", 4, 4))
        np.testing.assert_allclose(sim.model.cam_pos[0], expected)
    repeat = envs.reset(env, init, cameras, camera_shift=shift)
    assert env.raw._env.sim is not sim
    assert rollout._observation_hash(repeat) == rollout._observation_hash(shifted)
    restored = envs.reset(env, init, cameras, camera_shift=envs.camera_shift_spec("native"))
    assert rollout._observation_hash(restored) == rollout._observation_hash(baseline)


def test_camera_and_checkpoint_are_job_key_components():
    job, = rollout.make_jobs("libero_spatial", [0], "bench:0", 0)
    zero = dict(job, camera_shift=envs.camera_shift_spec("native"), checkpoint_sha256="a")
    shift = dict(zero, camera_shift=envs.camera_shift_spec("0.122,0,0"))
    spec = "tiny:policy.pt"
    keys = {rollout.job_key(spec, condition) for condition in (job, zero, shift, dict(shift, checkpoint_sha256="b"))}
    assert len(keys) == 4
    assert rollout.chunk_seed(zero, 0) == rollout.chunk_seed(shift, 0)


def test_fresh_camera_lock_excludes_saved_pools_and_lock(tmp_path):
    baseline = build_lock([], per_task=2)
    resets = [job["init"][1] for job in baseline["jobs"]]
    runs = tmp_path / "runs"
    legacy = runs / "older" / "round-002"
    legacy.mkdir(parents=True)
    (legacy / "manifest.json").write_text(json.dumps([baseline["jobs"][0]]))
    (legacy / "results.jsonl").write_text(json.dumps(baseline["jobs"][1]) + "\n{")
    previous = runs / "previous-lock.json"
    previous.write_text(json.dumps({"jobs": [baseline["jobs"][2]]}))
    lock = build_lock([runs], per_task=2)
    assert lock["protocol"] == PROTOCOL
    assert lock["excluded_reset_seeds"] == baseline["excluded_reset_seeds"] + 3
    assert len(lock["sources"]) == 3
    seeds = [job["init"][1] for job in lock["jobs"]]
    assert set(seeds).isdisjoint(set(resets[:3]) | set(range(50)))
    assert len(set(seeds)) == len(seeds) == 20
    out = runs / "new-lock.json"
    out.write_text(json.dumps(lock))
    assert read_lock(out) == lock
    assert build_lock([runs], per_task=2, out=out) == lock
    lock["jobs"][0]["noise_seed"] += 1
    out.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="SHA-256"):
        read_lock(out)
    lock["jobs"][0]["init"][1] = lock["jobs"][1]["init"][1]
    lock.pop("sha256")
    out.write_text(json.dumps(dict(lock, sha256=lock_digest(lock))))
    with pytest.raises(ValueError, match="duplicate"):
        read_lock(out)


def test_projected_displacement_at_model_resolution():
    eye = np.zeros(3)
    point = np.array([0., 0., -1.])
    rotation = np.eye(3)
    xy, depth = calibrate_camera.project_point(point, eye, rotation, 45, 128)
    shifted, _ = calibrate_camera.project_point(point, np.array([.122, 0, 0]), rotation, 45, 128)
    assert depth == 1
    assert shifted[0] - xy[0] == pytest.approx(18.85, abs=.01)
    assert shifted[1] == xy[1]

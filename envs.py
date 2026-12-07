"""LIBERO resets and camera sampling using the microVLA evaluation convention."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import math
import os

import numpy as np

import libero_bench as bench

os.environ.setdefault("MUJOCO_GL", "egl")

MAX_STEPS = bench.MAX_STEPS
ENV_SEED = 7
SETTLE_STEPS = 10
CAMERA_AXES = ("x", "y", "forward")
NATIVE_CAMERA = dict.fromkeys(CAMERA_AXES, 0.0)


def camera_shift_spec(value):
    """Translation in metres along agentview's right, up and viewing axes."""
    if isinstance(value, str):
        value = NATIVE_CAMERA if value == "native" else dict(
            zip(CAMERA_AXES, value.removeprefix("shift:").split(","), strict=True))
    if value is None:
        return NATIVE_CAMERA.copy()
    if set(value) != set(CAMERA_AXES):
        raise ValueError("Camera shift requires x,y,forward in metres")
    shift = {axis: float(value[axis]) for axis in CAMERA_AXES}
    if not all(math.isfinite(offset) for offset in shift.values()):
        raise ValueError("Camera shift must be finite")
    return {axis: offset or 0.0 for axis, offset in shift.items()}


def apply_camera_shift(sim, shift):
    from scipy.spatial.transform import Rotation

    camera = sim.model.camera_name2id("agentview")
    model = sim.model
    # cam_pos and cam_quat are both in the parent body's frame. MuJoCo's camera
    # looks along local -Z. Retain the native origin for repeated soft resets.
    if not hasattr(sim, "_cotrain_native_agentview"):
        sim._cotrain_native_agentview = model.cam_pos[camera].copy()
    x, y, forward = (shift[axis] for axis in CAMERA_AXES)
    if x or y or forward:
        rotation = Rotation.from_quat(model.cam_quat[camera][[1, 2, 3, 0]])
        model.cam_pos[camera] = sim._cotrain_native_agentview + rotation.apply((x, y, -forward))
    else:
        model.cam_pos[camera] = sim._cotrain_native_agentview


@contextmanager
def _shift_camera_on_reset(suite_env, shift):
    initialize = suite_env._initialize_sim
    previous = suite_env.__dict__.get("_initialize_sim")

    def initialize_shifted(*args, **kwargs):
        initialize(*args, **kwargs)
        apply_camera_shift(suite_env.sim, shift)

    # Also cover a reset that reuses mjModel. Robosuite forwards the model before rendering.
    if hasattr(suite_env.sim, "_cotrain_native_agentview") or any(shift.values()):
        apply_camera_shift(suite_env.sim, shift)
    if not any(shift.values()):
        yield
        return

    suite_env._initialize_sim = initialize_shifted
    try:
        yield
    finally:
        if previous is None:
            del suite_env._initialize_sim
        else:
            suite_env._initialize_sim = previous


def make_env(suite, task_id, resolution=256):
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env as make_lerobot_env

    cfg = LiberoEnvConfig(task=suite, task_ids=[task_id], episode_length=MAX_STEPS[suite], hard_reset=True,
                          observation_height=resolution, observation_width=resolution)
    return make_lerobot_env(cfg, n_envs=1)[suite][task_id]


def _libero_env(env):
    env.call("_max_episode_steps")  # Materialize the synchronous wrapper.
    raw = env._envs[0]
    if env.num_envs != 1 or env.use_async_envs or not hasattr(raw, "init_state_id"):
        raise RuntimeError("LIBERO resets require LeRobot's synchronous single-env wrapper")
    return raw


@contextmanager
def _rebuild_property_samplers(suite_env):
    setup = suite_env._setup_placement_initializer

    def setup_fresh(mujoco_arena):
        # LIBERO appends drawer/stove samplers on each model load. Leftovers
        # consume extra RNG draws before fixture and object placement.
        suite_env.object_property_initializers.clear()
        setup(mujoco_arena)

    suite_env._setup_placement_initializer = setup_fresh
    try:
        yield
    finally:
        del suite_env._setup_placement_initializer


@contextmanager
def _restore_benchmark_on_clean_data(libero):
    set_init_state = libero.set_init_state

    def restore(init_state):
        # LIBERO's vector contains only time, qpos and qvel. Reset the rest of
        # mjData (including solver warmstart) after the seeded fixture placement.
        # MjSim.reset leaves the fixture poses in mjModel intact.
        libero.sim.reset()
        return set_init_state(init_state)

    libero.set_init_state = restore
    try:
        yield
    finally:
        del libero.set_init_state


def reset(env, init, cameras=None, *, camera_shift=None):
    """Return the batched environment observation after the wrapper's settle steps."""
    raw = _libero_env(env)
    kind, index = init
    if kind == "bench":
        if not 0 <= index < len(raw._init_states):
            raise ValueError(f"Benchmark init {index} is unavailable for task {raw.task_id}")
        raw.init_states, raw.init_state_id, seed = True, index, ENV_SEED
    elif kind == "random" and 0 <= index < 2**32:
        raw.init_states, seed = False, index
    else:
        raise ValueError(f"Invalid LIBERO init: {init!r}")
    raw.num_steps_wait = SETTLE_STEPS
    if raw._env is None:
        # LeRobot's first sim creation includes an unseeded reset.
        np.random.seed(seed)
    with ExitStack() as stack:
        if cameras is not None:
            stack.enter_context(cameras.settling())
        raw._ensure_env()
        stack.enter_context(_shift_camera_on_reset(raw._env.env, camera_shift_spec(camera_shift)))
        stack.enter_context(_rebuild_property_samplers(raw._env.env))
        if kind == "bench":
            stack.enter_context(_restore_benchmark_on_clean_data(raw._env))
        obs, _ = env.reset(seed=[seed])
    if cameras is not None:
        cameras.finish(obs)
    return obs


def settled_pose_hash(env):
    """Include joint poses of free objects and model poses of fixed fixtures."""
    sim = _libero_env(env)._env.env.sim
    digest = sha256()
    for array in (sim.data.qpos, sim.data.qvel, sim.model.body_pos, sim.model.body_quat):
        digest.update(array.tobytes())
    return digest.hexdigest()


class OnDemandCameras:
    """Gate RGB rasterization while leaving Robosuite's sensor clocks intact.

    Robosuite 1.4 samples during a physics substep. A render after env.step
    would see a different pose. On a possible decision step, save the scenes
    at the original sample time and rasterize them only if the episode lives.
    """

    def __init__(self, env):
        self.raw = _libero_env(env)
        self.scenes = {}
        # LeRobot expects RGB keys even when the caller will discard the observation.
        self.placeholder = np.zeros((1, 1, 3), dtype=np.uint8)

    @contextmanager
    def _gate(self, sim, capture):
        def gated(width, height, *, camera_name, depth=False):
            if depth:
                raise ValueError("On-demand LIBERO cameras require RGB observations")
            if capture():
                self._capture(sim, camera_name, width, height)
            return self.placeholder

        sim.render = gated
        try:
            yield
        finally:
            del sim.render

    @contextmanager
    def settling(self):
        # Keep LeRobot's seeding, hard reset, init-state selection and no-op loop.
        # The last settle step supplies the sample for the initial decision.
        raw = self.raw
        if raw._env is None:
            # LeRobot creates and resets the first sim inside _ensure_env.
            # During that bootstrap there is no instance to gate yet.
            from robosuite.utils.binding_utils import MjSim

            render = MjSim.render
            MjSim.render = lambda _sim, **_camera: self.placeholder
            try:
                raw._ensure_env()
            finally:
                MjSim.render = render
        libero = raw._env
        suite_env = libero.env
        initialize = suite_env._initialize_sim
        step = libero.step
        settled = 0
        self.scenes.clear()
        self.captured = {}

        def capture():
            return settled == raw.num_steps_wait

        def settle(action):
            nonlocal settled
            settled += 1
            return step(action)

        with ExitStack() as stack:
            stack.enter_context(self._gate(suite_env.sim, capture))

            def initialize_gated(*args, **kwargs):
                initialize(*args, **kwargs)
                stack.enter_context(self._gate(suite_env.sim, capture))

            suite_env._initialize_sim = initialize_gated
            libero.step = settle
            try:
                yield
            finally:
                del suite_env._initialize_sim
                del libero.step

    @contextmanager
    def stepping(self, decision):
        self.captured = {}
        with self._gate(self.raw._env.sim, lambda: decision):
            yield

    def _capture(self, sim, camera, width, height):
        import mujoco

        context = sim._render_context_offscreen
        if camera not in self.scenes:
            self.scenes[camera] = mujoco.MjvScene(sim.model._model, maxgeom=context.scn.maxgeom)
        context.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        context.cam.fixedcamid = sim.model.camera_name2id(camera)
        mujoco.mjv_updateScene(sim.model._model, sim.data._data, context.vopt, context.pert,
                               context.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scenes[camera])
        self.captured[camera] = width, height

    def finish(self, obs):
        import mujoco
        from lerobot.sim.integrations.libero import canonical_observation
        from robosuite.macros import IMAGE_CONVENTION
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

        context = self.raw._env.sim._render_context_offscreen
        convention = IMAGE_CONVENTION_MAPPING[IMAGE_CONVENTION]
        pixels = {}
        for camera, (width, height) in self.captured.items():
            if width > context.con.offWidth or height > context.con.offHeight:
                model = self.raw._env.sim.model
                context.update_offscreen_size(max(width, model.vis.global_.offwidth),
                                              max(height, model.vis.global_.offheight))
            mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scenes[camera], context.con)
            image = context.read_pixels(width, height)[::convention]
            pixels[self.raw.camera_name_mapping[f"{camera}_image"]] = image
        if len(pixels) != len(self.raw.camera_name):
            raise RuntimeError("Robosuite did not sample both RGB cameras on a LIBERO decision step")
        obs.update({key: image[None] for key, image in canonical_observation({"pixels": pixels}).items()})


def task_text(env):
    return env.call("task_description")[0]

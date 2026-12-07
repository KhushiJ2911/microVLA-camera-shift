"""Render static LIBERO starts at native, +6.1 cm and +12.2 cm agentview positions."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

import envs
from rollout import atomic_bytes, index_range, make_jobs


SHIFTS = tuple(envs.camera_shift_spec(f"{x},0,0") for x in (0, .061, .122))
TIMEOUT = 600


def project_point(point, position, rotation, fovy, size, convention=1):
    x, y, z = rotation.T @ (point - position)
    depth = float(-z)
    if depth <= 0:
        return None, depth
    focal = (size / 2) / math.tan(math.radians(fovy) / 2)
    center = (size - 1) / 2
    # Account for bottom-up OpenGL readback, then LeRobot's 180-degree image rotation.
    return [float(center - focal * x / depth), float(center - convention * focal * y / depth)], depth


def scene_landmarks(suite_env):
    sim = suite_env.sim
    model, data = sim.model, sim.data
    landmarks = {name: (data.body_xpos[body].copy(), body) for name, body in suite_env.obj_body_id.items()}
    robot = suite_env.robots[0]
    gripper = model.body_name2id(robot.gripper.root_body)
    landmarks["gripper"] = data.site_xpos[robot.eef_site_id].copy(), gripper
    return landmarks


def geom_subtree(model, body):
    parents = np.asarray(model.body_parentid)
    descendants = {body}
    for index in range(body + 1, len(parents)):
        if parents[index] in descendants:
            descendants.add(index)
    return np.flatnonzero(np.isin(model.geom_bodyid, list(descendants)))


def segmentation_geoms(sim, camera, width, height):
    import mujoco

    context = sim._render_context_offscreen
    context.render(width, height, camera_id=camera, segmentation=True)
    # Decode in a wide dtype. Robosuite 1.4's uint8 arithmetic overflows with NumPy 2.
    red, green, blue = context.read_pixels(width, height).astype(np.int32).transpose(2, 0, 1)
    labels = red | (green << 8) | (blue << 16)
    mapping = np.full(context.scn.ngeom + 1, -1, dtype=np.int32)
    for index in range(context.scn.ngeom):
        geom = context.scn.geoms[index]
        if geom.segid >= 0 and geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
            mapping[geom.segid + 1] = geom.objid
    return mapping[np.where(labels < len(mapping), labels, 0)]


def capture(env, resolution):
    from robosuite.macros import IMAGE_CONVENTION
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    raw = envs._libero_env(env)
    suite_env = raw._env.env
    sim = suite_env.sim
    camera = sim.model.camera_name2id("agentview")
    position = sim.data.cam_xpos[camera].copy()
    rotation = sim.data.cam_xmat[camera].reshape(3, 3).copy()
    fovy = float(sim.model.cam_fovy[camera])
    convention = IMAGE_CONVENTION_MAPPING[IMAGE_CONVENTION]
    geom = segmentation_geoms(sim, camera, raw.observation_width, raw.observation_height)
    geom = np.asarray(Image.fromarray(geom).resize((resolution, resolution), Image.Resampling.NEAREST))
    landmarks = {}
    for name, (point, body) in scene_landmarks(suite_env).items():
        xy, depth = project_point(point, position, rotation, fovy, resolution, convention)
        pixels = int(np.isin(geom, geom_subtree(sim.model, body)).sum())
        landmarks[name] = dict(position_world_m=point.tolist(), pixel_xy=xy, depth_m=depth,
                               center_in_frame=xy is not None and all(0 <= value < resolution for value in xy),
                               visible=bool(pixels), visible_pixels=pixels)
    return dict(position_world_m=position.tolist(), rotation_camera_to_world=rotation.tolist(),
                fovy_degrees=fovy, landmarks=landmarks)


def calibrate(jobs, resolution):
    records, strips = [], {}
    env, task = None, None
    try:
        for job in jobs:
            current_task = job["suite"], job["task_id"]
            if current_task != task:
                if env is not None:
                    env.close()
                env = envs.make_env(*current_task)
                task = current_task
            strip = Image.new("RGB", (3 * resolution, resolution))
            views = []
            native = None
            for column, shift in enumerate(SHIFTS):
                obs = envs.reset(env, job["init"], envs.OnDemandCameras(env), camera_shift=shift)
                view = capture(env, resolution)
                image = obs["observation.images.image"][0]
                wrist = obs["observation.images.image2"][0]
                view.update(camera_shift=shift, pose_sha256=envs.settled_pose_hash(env),
                            agentview_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                            wrist_sha256=hashlib.sha256(wrist.tobytes()).hexdigest())
                if native is None:
                    native = view
                if any(view[key] != native[key] for key in ("pose_sha256", "wrist_sha256", "fovy_degrees",
                                                             "rotation_camera_to_world")):
                    raise ValueError(f"Calibration reset or camera pairing mismatch for {job}")
                for name, landmark in view["landmarks"].items():
                    xy, baseline = landmark["pixel_xy"], native["landmarks"][name]["pixel_xy"]
                    landmark["displacement_xy_px"] = (np.subtract(xy, baseline).tolist()
                                                      if xy is not None and baseline is not None else None)
                views.append(view)
                strip.paste(Image.fromarray(image).resize((resolution, resolution), Image.Resampling.BILINEAR),
                            (column * resolution, 0))
            kind, index = job["init"]
            with io.BytesIO() as buffer:
                strip.save(buffer, format="PNG")
                name = f"{job['suite']}-t{job['task_id']}-{kind}-{index}.png"
                strips[name] = buffer.getvalue()
            records.append(dict(job, display_order=["native", "+6.1 cm", "+12.2 cm"], model_resolution=resolution,
                                strip=name, views=views))
    finally:
        if env is not None:
            env.close()
    return records, strips


def modal_worker(jobs, resolution):
    start = time.perf_counter()
    from rollout import setup_threads

    setup_threads(1)
    return calibrate(jobs, resolution), time.perf_counter() - start


def calibrate_modal(jobs, resolution, spend_cap):
    from modal_app import RolloutConfig, image_for, modal
    from spend import MARGIN, reserve

    config = RolloutConfig(lp_threads=1)
    app = modal.App("microvla-camera-calibration")
    image = image_for().add_local_python_source("calibrate_camera")
    run = app.function(image=image, cpu=config.cpu, memory=config.memory, timeout=TIMEOUT,
                       serialized=True)(modal_worker)
    rate = config.hourly_cost / 3600
    print(f"Calibration CPU compute ${config.hourly_cost:.4f}/h. Reservation ${TIMEOUT * rate * MARGIN:.4f}.",
          flush=True)
    with reserve(spend_cap, TIMEOUT * rate * MARGIN) as receipt, modal.enable_output(), app.run():
        output, elapsed = run.remote(jobs, resolution)
        receipt(elapsed * rate)
    print(f"Calibration compute estimate ${elapsed * rate:.4f} ({elapsed:.1f} s).", flush=True)
    return output


def main():
    from spend import DEFAULT_CAP

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("local", "modal"), default="local")
    parser.add_argument("--suite", choices=envs.MAX_STEPS, default="libero_spatial")
    parser.add_argument("--tasks", type=index_range, default="0")
    parser.add_argument("--inits", default="bench:0")
    parser.add_argument("--resolution", type=int, default=128, help="model image resolution")
    parser.add_argument("--spend-cap", type=float, default=DEFAULT_CAP)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.resolution < 1:
        parser.error("--resolution must be positive")
    jobs = make_jobs(args.suite, args.tasks, args.inits, noise_seed=0)
    if args.backend == "modal":
        records, strips = calibrate_modal(jobs, args.resolution, args.spend_cap)
    else:
        (records, strips), _ = modal_worker(jobs, args.resolution)
    for name, data in strips.items():
        atomic_bytes(args.out / name, data)
    report = json.dumps(records, indent=2) + "\n"
    atomic_bytes(args.out / "calibration.json", report.encode())
    print(report, end="")


if __name__ == "__main__":
    main()

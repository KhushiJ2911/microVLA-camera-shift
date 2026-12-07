"""Modal CPU launcher for LIBERO recorded-state replay and B/V proxy packs."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from aux_data import (
    AuxPack, CACHE, CHUNK, IMAGE_SHAPE, MAX_PACK_BYTES, MOTION_AXES, TARGET_HZ,
    cost_estimate, download, fit_motion_norm, image_strip, launch_flags, motion_labels,
    rgb128, stream_results, submit,
)

SUITE = "libero_spatial"
RAW_MIRROR_REVISION = "97773100c1474cd0d686ebd173cc0e4fd5442466"
MOUNT = Path("/opt/aux-input")
DEFAULT_OUT = Path("runs/cotrain/aux")
GATE_GROUPS = {"drawer": "drawer", "stove": "stove", "plain-pick": "table center"}
GATE_FILES = ("gate0.json", *(f"{group}.png" for group in GATE_GROUPS))
OFFSETS = (0, -1, 1, -2, 2)
COMMAND_TOLERANCE = 2e-5
NOOP_TOLERANCE = 1e-4
GATE_PSNR_MIN = 20.
GATE_SCHEMA = 2
REPLAY_INIT = ("bench", 0)
REPLAY_ERRORS = (ValueError, RuntimeError, KeyError, StopIteration, AssertionError, OSError)
CAMERA_AXES = ("right_m", "up_m", "forward_m", "yaw_deg", "pitch_deg")
DEFAULT_EXCLUDE_X = (.122, .04)
CPU, MEMORY = 2, 4096


def cache_manifest(path):
    meta = json.loads(path.read_text())
    if not meta["complete"] or meta["image_size"] != 128:
        raise ValueError("Expected a complete 128 px Spatial cache")
    return meta


def proxy_episodes(meta, pair_seed):
    from sft import select_episodes

    k30_ids = set(select_episodes(meta, 30, 0))
    training = [ep for ep in meta["identity"]["episodes"] if ep["episode_index"] not in meta["val_episodes"]]
    k30 = [ep for ep in training if ep["episode_index"] in k30_ids]
    extra = [ep for ep in training if ep["episode_index"] not in k30_ids]
    rng = np.random.default_rng(pair_seed)
    pairs = []
    for task, text in enumerate(meta["identity"]["tasks"]):
        left = sorted((ep for ep in extra if ep["tasks"] == [text]), key=lambda ep: ep["episode_index"])
        right = sorted((ep for ep in k30 if ep["tasks"] == [text]), key=lambda ep: ep["episode_index"])
        sampled = rng.choice(len(right), len(left), replace=False)
        pairs.extend((task, slot, b, right[index]) for slot, (b, index) in enumerate(zip(left, sampled, strict=True)))
    return k30, pairs


def cache_rows(ep):
    return slice(ep["offset"], ep["offset"] + ep["length"])


def command_digest(commands):
    return sha256(np.asarray(commands, dtype="<f4").tobytes()).hexdigest()


def gate_samples(cache, meta, path):
    """Copy only fixed diagnostic frames to the mount. The full RGB cache stays local."""
    actions = np.memmap(cache / "actions.bin", dtype=np.float32, mode="r", shape=(meta["frames"], 7))
    images = np.memmap(cache / "images.bin", dtype=np.uint8, mode="r", shape=(meta["frames"], 2, *IMAGE_SHAPE))
    samples = {}
    for category, keyword in GATE_GROUPS.items():
        candidates = [ep for ep in meta["identity"]["episodes"] if keyword in ep["tasks"][0]]
        for ep in candidates[:4]:
            command = actions[cache_rows(ep)]
            events = np.flatnonzero(np.diff(np.sign(command[:, -1]))) + 1
            frames = np.unique(np.r_[np.linspace(3, len(command) - 4, 7, dtype=int), events, events + 2])
            frames = frames[(frames >= 3) & (frames < len(command) - 3)]
            ep_id = ep["episode_index"]
            samples[f"{category}/{ep_id}/frames"] = frames
            samples[f"{category}/{ep_id}/rgb"] = images[ep["offset"] + frames]
    np.savez_compressed(path, **samples)


@contextmanager
def raw_archive(folder):
    """Use the release URL and official task-file mirror declared by installed LIBERO."""
    from libero.libero.utils.download_utils import DATASET_LINKS, HF_REPO_ID
    from huggingface_hub import hf_hub_download

    source = DATASET_LINKS[SUITE]
    path = folder / "libero_spatial.zip"
    try:
        print(f"Downloading {source} on Modal", flush=True)
        download(source, path)
        archive = ZipFile(path)
    except (URLError, TimeoutError, BadZipFile) as exc:
        path.unlink(missing_ok=True)
        print(f"Release ZIP unavailable ({exc}); using {HF_REPO_ID}@{RAW_MIRROR_REVISION}", flush=True)

        def fetch(name):
            return Path(hf_hub_download(HF_REPO_ID, f"{SUITE}/{name}", repo_type="dataset",
                                        revision=RAW_MIRROR_REVISION, local_dir=folder))
        yield f"hf://datasets/{HF_REPO_ID}@{RAW_MIRROR_REVISION}/{SUITE}", fetch
        return
    with archive:
        members = {Path(name).name: name for name in archive.namelist() if name.endswith("_demo.hdf5")}

        def extract(name):
            target = folder / name
            with archive.open(members[name]) as data, target.open("wb") as output:
                shutil.copyfileobj(data, output, CHUNK)
            return target
        yield source, extract


def raw_tasks(meta):
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()[SUITE]()
    tasks = {suite.get_task(i).language: (i, suite.get_task(i).name + "_demo.hdf5") for i in range(suite.n_tasks)}
    return {text: tasks[text] for text in meta["identity"]["tasks"]}


def subsequence(hits, size, reverse=False):
    order = range(len(hits) - 1, -1, -1) if reverse else range(len(hits))
    boundary = size if reverse else -1
    result = np.empty(len(hits), dtype=int)
    for row in order:
        candidates = [i for i in hits[row] if (i < boundary if reverse else i > boundary)]
        if not candidates:
            return None
        boundary = (max if reverse else min)(candidates)
        result[row] = boundary
    return result


def match_task(actions, raw):
    """Find exact-with-tolerance monotone command matches, allowing dropped raw rows."""
    trees = {name: cKDTree(commands) for name, commands in raw.items()}
    results = {}
    for ep_id, cached in actions.items():
        found = []
        for polarity in (1, -1):
            query = cached * (1, 1, 1, 1, 1, 1, polarity)
            for name, tree in trees.items():
                if tree.n < len(query):
                    continue
                hits = tree.query_ball_point(query, COMMAND_TOLERANCE, p=np.inf)
                first = subsequence(hits, tree.n)
                if first is None:
                    continue
                commands = raw[name]
                previous = np.r_[commands[0, 6], commands[:-1, 6]]
                noop = (np.linalg.norm(commands[:, :6], axis=1) < NOOP_TOLERANCE) & (commands[:, 6] == previous)
                filtered = np.flatnonzero(~noop)
                last = subsequence(hits, tree.n, reverse=True)
                # Prefer dropping canonical no-ops if that resolves repeated command rows.
                known = [np.intersect1d(row, filtered, assume_unique=True) for row in hits] if np.any(first != last) else hits
                preferred = subsequence(known, tree.n)
                if preferred is not None:
                    first, last = preferred, subsequence(known, tree.n, reverse=True)
                skipped = np.setdiff1d(np.arange(first[0], first[-1] + 1), first, assume_unique=True)
                found.append(dict(raw_demo=name, gripper_polarity=polarity, raw_indices=first.tolist(),
                                  raw_length=len(commands), ambiguous_rows=int(np.count_nonzero(first != last)),
                                  skipped_interior=len(skipped), skipped_interior_noops=int(noop[skipped].sum()),
                                  raw_command_sha256=command_digest(commands[first]),
                                  max_command_error=float(np.abs(query - commands[first]).max())))
        results[ep_id] = dict(candidates=[f"{m['raw_demo']}:{m['gripper_polarity']:+d}" for m in found])
        if len(found) == 1:
            results[ep_id].update(found[0])
    # A unique forward match can still collide with another cached trajectory.
    counts = Counter(row.get("raw_demo") for row in results.values())
    for row in results.values():
        if "raw_demo" in row:
            row["duplicate_raw"] = counts[row["raw_demo"]] > 1
    return results


def file_text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def state_digest(states, xml):
    digest = sha256(np.asarray(states, dtype="<f8").tobytes())
    digest.update(file_text(xml).encode())
    return digest.hexdigest()


def relocated_xml(value):
    import robosuite
    from libero.libero import get_libero_path

    tree = ElementTree.fromstring(file_text(value))
    libero_assets = Path(get_libero_path("assets"))
    robosuite_root = Path(robosuite.__file__).parent
    for node in tree.findall(".//asset/*[@file]"):
        parts = Path(node.attrib["file"]).parts
        if "robosuite" in parts:
            index = max(i for i, part in enumerate(parts) if part == "robosuite")
            node.set("file", str(robosuite_root.joinpath(*parts[index + 1:])))
        elif "assets" in parts:
            # LIBERO published meshes and textures are laid out below its asset root.
            index = parts.index("assets")
            node.set("file", str(libero_assets.joinpath(*parts[index + 1:])))
    return ElementTree.tostring(tree, encoding="unicode")


@contextmanager
def evaluator_sim(task_id):
    import envs

    env = envs.make_env(SUITE, task_id)
    try:
        # Keep the reset's installed assets and offscreen render options on the task model.
        envs.reset(env, REPLAY_INIT)
        yield envs._libero_env(env)._env.sim
    finally:
        env.close()


@contextmanager
def raw_xml_replay(demo, states):
    from robosuite.utils.binding_utils import MjRenderContextOffscreen, MjSim

    sim = MjSim.from_xml_string(relocated_xml(demo.attrs["model_file"]))
    try:
        replay = Replay(states, sim)
        MjRenderContextOffscreen(sim, device_id=-1)
        yield replay
    finally:
        # Break the binding's sim <-> render context cycle before loading another model.
        sim._render_context_offscreen = None


class Replay:
    def __init__(self, states, sim):
        self.states = states
        self.sim = sim
        model = sim.model
        expected = sim.get_state().flatten().size
        if states.ndim != 2 or states.shape[1] != expected or model.na:
            raise ValueError(f"Recorded states have shape {states.shape}. The model expects {expected} values "
                             f"per frame (1 time + nq={model.nq} + nv={model.nv}, na={model.na}). "
                             "Robosuite flattened replay requires a matching layout and na=0")
        if len(states) < 2 or not np.isfinite(states).all() or not np.all(np.diff(states[:, 0]) > 0):
            raise ValueError("Recorded states must be finite with a strictly increasing simulation clock")
        self.site = model.site_name2id(next(name for name in model.site_names if name.endswith("_grip_site")))
        names = [next(name for name in model.joint_names if name.endswith(f"_finger_joint{i}")) for i in (1, 2)]
        self.fingers = [model.get_joint_qpos_addr(name) for name in names]

    def restore(self, index):
        self.sim.set_state_from_flattened(self.states[index])
        self.sim.forward()

    def poses(self):
        positions = np.empty((len(self.states), 3))
        matrices = np.empty((len(self.states), 3, 3))
        for i in range(len(self.states)):
            self.restore(i)
            positions[i] = self.sim.data.site_xpos[self.site]
            matrices[i] = self.sim.data.site_xmat[self.site].reshape(3, 3)
        return positions, Rotation.from_matrix(matrices)

    def aperture(self):
        return self.states[:, 1 + self.fingers[0]] - self.states[:, 1 + self.fingers[1]]

    def rgb(self, index, camera="agentview"):
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

        self.restore(index)
        pixels = self.sim.render(256, 256, camera_name=camera)
        # Match the environment sensor convention, then LeRobot's 180 degree rotation.
        return rgb128(pixels[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]][::-1, ::-1])

    @contextmanager
    def camera(self, offsets):
        from envs import apply_camera_shift

        sim = self.sim
        camera = sim.model.camera_name2id("agentview")
        x, y, forward, yaw, pitch = offsets
        pos = sim.model.cam_pos[camera].copy()
        quat = sim.model.cam_quat[camera].copy()
        try:
            apply_camera_shift(sim, dict(x=x, y=y, forward=forward))
            native = Rotation.from_quat(quat[[1, 2, 3, 0]])
            # Camera-local yaw about +Y and pitch about +X, relative to the native axes.
            attitude = native * Rotation.from_euler("YX", [yaw, pitch], degrees=True)
            sim.model.cam_quat[camera] = attitude.as_quat()[[3, 0, 1, 2]]
            yield camera
        finally:
            sim.model.cam_pos[camera] = pos
            sim.model.cam_quat[camera] = quat

    def extrinsics(self, camera):
        return dict(position_world_m=self.sim.data.cam_xpos[camera].tolist(),
                    camera_to_world=self.sim.data.cam_xmat[camera].reshape(3, 3).tolist(),
                    vertical_fov_deg=float(self.sim.model.cam_fovy[camera]))


def usable(match):
    return ("raw_demo" in match and not match["duplicate_raw"] and not match["ambiguous_rows"]
            and not match.get("state_error"))


def step_labels(replay, poses, indices, offset, stride=1):
    start = np.asarray(indices)[::stride] + offset
    start = start[(start >= 0) & (start + 1 < len(replay.states))]
    stop = start + 1
    elapsed = replay.states[stop, 0] - replay.states[start, 0]
    if not len(start):
        raise ValueError("No cache-aligned raw transitions with recorded endpoints")
    return start, motion_labels(*poses, start, stop, stride / (TARGET_HZ * elapsed))


def correlation(a, b):
    if not len(a):
        return [None] * a.shape[1]
    a, b = a.astype(float) - a.mean(axis=0), b.astype(float) - b.mean(axis=0)
    divisor = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    return [float(top / bottom) if bottom > 1e-12 else None
            for top, bottom in zip(np.sum(a * b, axis=0), divisor, strict=True)]


def pixel_diff(reference, rendered):
    delta = reference.astype(np.float32) - rendered
    mse = float(np.mean(delta**2))
    return dict(psnr_db=float(10 * np.log10(255**2 / max(mse, 1e-10))),
                mae=float(np.mean(np.abs(delta))), rmse=float(np.sqrt(mse)),
                unequal_pixels=float(np.mean(np.any(delta != 0, axis=0))))


def event_diagnostics(replay, cached, indices):
    command = np.sign(cached[:, 6])
    changes = np.flatnonzero(np.diff(command)) + 1
    aperture = replay.aperture()
    events = []
    for change, stop in zip(changes, np.r_[changes[1:], len(command)], strict=True):
        i = indices[change]
        end_time = replay.states[i, 0] + .6
        end = min(int(np.searchsorted(replay.states[:, 0], end_time, side="right")),
                  indices[stop] if stop < len(command) else len(aperture))
        if end <= i + 1:
            continue
        closing = command[change] > command[change - 1]
        directed = (aperture[i:end] - aperture[i]) * (-1 if closing else 1)
        reached = np.flatnonzero(directed >= .002)
        events.append(dict(cache_frame=int(change), raw_index=int(i), kind="close" if closing else "open",
                           peak_directed_aperture_m=float(directed.max()),
                           delay_s=float(replay.states[i + reached[0], 0] - replay.states[i, 0]) if len(reached) else None))
    return events


def diagnose(replay, cached, state, indices, frames, references, episode):
    poses = replay.poses()
    indices = np.asarray(indices)
    raw_aperture = replay.aperture()
    cached_aperture = state[:, 6] - state[:, 7]
    model = replay.sim.model
    data = dict(episode=episode, raw_hz=float(1 / np.median(np.diff(replay.states[:, 0]))),
                state_layout=dict(width=replay.states.shape[1], nq=model.nq, nv=model.nv, na=model.na),
                gripper_events=event_diagnostics(replay, cached, indices), by_offset={})
    best_images = {}
    # Use identical per-episode timestamps for every offset comparison.
    valid = (indices[frames] >= -min(OFFSETS)) & (indices[frames] + max(OFFSETS) < len(replay.states))
    for offset in OFFSETS:
        pixels, images = [], []
        selected = indices[frames[valid]] + offset
        for frame, i, (ref, wrist_ref) in zip(frames[valid], selected, references[valid], strict=True):
            rgb = replay.rgb(i)
            wrist = replay.rgb(i, "robot0_eye_in_hand")
            pixels.append(dict(cache_frame=int(frame), raw_index=int(i), **pixel_diff(ref, rgb),
                               wrist_psnr_db=pixel_diff(wrist_ref, wrist)["psnr_db"]))
            images.append((int(frame), ref, rgb))
        start, labels = step_labels(replay, poses, indices, offset)
        rows = np.searchsorted(indices, start - offset)
        # Also compare successive aligned observations. This exposes gaps from dropped raw rows.
        aligned = indices + offset
        valid_pairs = (aligned[:-1] >= 0) & (aligned[1:] < len(replay.states))
        a, b = aligned[:-1][valid_pairs], aligned[1:][valid_pairs]
        pair_times = replay.states[b, 0] - replay.states[a, 0]
        paired = motion_labels(*poses, a, b, 1 / (TARGET_HZ * pair_times))
        data["by_offset"][str(offset)] = dict(
            frames=pixels, motion_pearson=correlation(labels[:, :6], cached[rows, :6]),
            ee_position_pearson=correlation(poses[0][start], state[rows, :3]),
            ee_position_mae_m=np.abs(poses[0][start] - state[rows, :3]).mean(axis=0).tolist(),
            gripper_aperture_pearson=correlation(raw_aperture[start, None], cached_aperture[rows, None])[0],
            gripper_aperture_mae_m=float(np.abs(raw_aperture[start] - cached_aperture[rows]).mean()),
            next_cache_observation_motion_pearson=correlation(paired[:, :6], cached[:-1, :6][valid_pairs]),
        )
        best_images[offset] = images
    return data, best_images


def gate0(folder):
    import h5py

    meta = cache_manifest(MOUNT / "manifest.json")
    commands = np.memmap(MOUNT / "actions.bin", dtype=np.float32, mode="r", shape=(meta["frames"], 7))
    states = np.memmap(MOUNT / "state.bin", dtype=np.float32, mode="r", shape=(meta["frames"], 8))
    mapping, tasks, diagnostic_images = {}, {}, {}
    diagnostics = {group: [] for group in GATE_GROUPS}
    errors = []
    with raw_archive(folder) as (source, fetch), np.load(MOUNT / "samples.npz", allow_pickle=False) as samples:
        for text, (task_id, filename) in raw_tasks(meta).items():
            rows = {ep["episode_index"]: cache_rows(ep) for ep in meta["identity"]["episodes"] if ep["tasks"] == [text]}
            path = fetch(filename)
            with h5py.File(path) as handle, ExitStack() as stack:
                group = handle["data"]
                action_arrays = {name: demo["actions"][:] for name, demo in group.items()}
                matches = match_task({i: commands[region] for i, region in rows.items()}, action_arrays)
                sim, env_error = None, None
                try:
                    sim = stack.enter_context(evaluator_sim(task_id))
                except REPLAY_ERRORS as exc:
                    env_error = f"Evaluator reset failed for task {task_id}: {type(exc).__name__}: {exc}"
                for i, match in matches.items():
                    match["task"] = text
                    mapping[i] = match
                    if not usable(match):
                        continue
                    demo = group[match["raw_demo"]]
                    indices = np.asarray(match["raw_indices"])
                    if "states" not in demo:
                        match["state_error"] = "Mapped actions lack recorded states"
                        continue
                    raw_states = demo["states"][:]
                    if raw_states.ndim != 2 or not raw_states.shape[1] or indices[-1] >= len(raw_states):
                        match["state_error"] = f"Recorded state shape {raw_states.shape} cannot index mapped frames"
                        continue
                    clock = raw_states[:, 0]
                    if len(clock) < 2 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
                        match["state_error"] = "Missing or invalid raw simulation clock"
                        continue
                    gaps = np.diff(indices)
                    match.update(raw_hz=float(1 / np.median(np.diff(clock))),
                                 raw_state_sha256=state_digest(raw_states, demo.attrs.get("model_file", "")),
                                 mapped_interval_s_quantiles=np.quantile(np.diff(clock[indices]), [.1, .5, .9]).tolist(),
                                 mapped_raw_step_histogram={int(n): int((gaps == n).sum()) for n in np.unique(gaps)})
                    replay = None
                    if env_error is not None:
                        match["state_error"] = env_error
                    else:
                        try:
                            replay = Replay(raw_states, sim)
                        except REPLAY_ERRORS as exc:
                            match["state_error"] = f"{type(exc).__name__}: {exc}"
                    for category in GATE_GROUPS:
                        key = f"{category}/{i}"
                        if f"{key}/frames" not in samples:
                            continue
                        inputs = (commands[rows[i]], states[rows[i]], indices,
                                  samples[f"{key}/frames"], samples[f"{key}/rgb"], i)
                        try:
                            if replay is None:
                                raise ValueError(match["state_error"])
                            report, images = diagnose(replay, *inputs)
                            diagnostics[category].append(report)
                            diagnostic_images[i] = images
                        except REPLAY_ERRORS as exc:
                            error = dict(episode=i, task_id=task_id, error=str(exc))
                            try:
                                with raw_xml_replay(demo, raw_states) as fallback:
                                    raw_report, _ = diagnose(fallback, *inputs)
                                error["raw_xml_diagnostic"] = raw_report
                            except (*REPLAY_ERRORS, ElementTree.ParseError) as raw_exc:
                                error["raw_xml_error"] = f"{type(raw_exc).__name__}: {raw_exc}"
                            errors.append(error)
                tasks[text] = dict(task_id=task_id, cached=len(rows), raw=len(action_arrays),
                                   unique_demo_matches=sum("raw_demo" in m and not m["duplicate_raw"] for m in matches.values()),
                                   unambiguous=sum(map(usable, matches.values())))
            path.unlink()
            print(json.dumps(dict(task=text, **tasks[text])), flush=True)

    def medians(metric):
        scores = {offset: {group: [frame[metric] for report in rows
                                   for frame in report["by_offset"][str(offset)]["frames"]]
                           for group, rows in diagnostics.items()} for offset in OFFSETS}
        return {offset: {group: float(np.median(values)) if values else None for group, values in groups.items()}
                for offset, groups in scores.items()}

    offsets = medians("psnr_db")
    wrist_offsets = medians("wrist_psnr_db")

    def offset_score(offset):
        values = list(offsets[offset].values())
        return float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else -np.inf

    offset = max(OFFSETS, key=offset_score)
    passing_pixels = all(score is not None and score >= GATE_PSNR_MIN for score in offsets[offset].values())
    events = [event for group in diagnostics.values() for row in group for event in row["gripper_events"]]
    gripper = {kind: dict(observed=sum(e["kind"] == kind for e in events),
                          followed=sum(e["kind"] == kind and e["delay_s"] is not None for e in events))
               for kind in ("open", "close")}
    passing_gripper = all(row["observed"] and row["followed"] / row["observed"] >= .5 for row in gripper.values())
    matched = sum("raw_demo" in m and not m["duplicate_raw"] for m in mapping.values())
    unambiguous = sum(map(usable, mapping.values()))
    for category, reports in diagnostics.items():
        strips = [(f"ep {r['episode']} frame {frame} | cache / evaluator replay / 3x abs diff", [ref, rgb,
                   np.minimum(np.abs(ref.astype(np.int16) - rgb) * 3, 255).astype(np.uint8)])
                  for r in reports[:2] for frame, ref, rgb in diagnostic_images[r["episode"]][offset][::2]]
        if not strips:
            strips = [("No successful recorded-state comparisons", [np.zeros(IMAGE_SHAPE, dtype=np.uint8)])]
        image_strip(strips, folder / f"{category}.png")
    cadence = Counter()
    for match in mapping.values():
        cadence.update(match.get("mapped_raw_step_histogram", {}))
    report = dict(schema=GATE_SCHEMA, cache_fingerprint=meta["fingerprint"], cache_source=meta["identity"]["source"],
                  replay_model="evaluator_env", replay_init=REPLAY_INIT,
                  raw_source=source, cached_episodes=len(mapping), unique_demo_matches=matched,
                  match_rate=matched / len(mapping), unambiguous_matches=unambiguous,
                  ambiguous_demo_matches=sum(len(m["candidates"]) > 1 or m.get("duplicate_raw", False) for m in mapping.values()),
                  ambiguous_command_rows=sum(m.get("ambiguous_rows", 0) for m in mapping.values()),
                  unmatched_episodes=sum(not m["candidates"] for m in mapping.values()), tasks=tasks, mapping=mapping,
                  unusable_recorded_states=sum("state_error" in m for m in mapping.values()),
                  observed_raw_hz=sorted({round(m["raw_hz"], 3) for m in mapping.values() if "raw_hz" in m}),
                  mapped_raw_step_histogram=dict(sorted(cadence.items())),
                  command_tolerance=COMMAND_TOLERANCE, noop_tolerance=NOOP_TOLERANCE,
                  cache_hz=TARGET_HZ, state_offset_from_raw_command=offset, motion_axes=MOTION_AXES,
                  offset_median_psnr_db=offsets, offset_wrist_median_psnr_db=wrist_offsets,
                  threshold_median_psnr_db=GATE_PSNR_MIN,
                  gripper_aperture_events=gripper, diagnostics=diagnostics, replay_errors=errors,
                  label_definition="Achieved grip-site motion over one recorded raw control step starting at the "
                  "pixel-selected state offset, scaled by 0.1 s / recorded elapsed. Compare with the "
                  "normalized motion across consecutive aligned observations as a timing diagnostic.",
                  replay_feasible=bool(passing_pixels and passing_gripper), pixel_check_passed=passing_pixels,
                  gripper_check_passed=passing_gripper)
    (folder / "gate0.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return {key: report[key] for key in ("match_rate", "unambiguous_matches", "replay_feasible",
                                         "offset_median_psnr_db", "offset_wrist_median_psnr_db",
                                         "gripper_aperture_events")}


def check_gate(report, meta, k30, pairs, arm):
    if report.get("schema") != GATE_SCHEMA or report.get("cache_fingerprint") != meta["fingerprint"]:
        raise ValueError("Run Gate 0 with the evaluator model for this cache before building proxy packs")
    scores = report["offset_median_psnr_db"][str(report["state_offset_from_raw_command"])]
    if any(scores.get(category) is None for category in GATE_GROUPS):
        raise ValueError("Gate 0 needs recorded-state comparisons for the drawer, stove and plain pick")
    if not report["replay_feasible"]:
        print("Gate 0 fell below the diagnostic thresholds. See the recorded pixel and gripper results.", flush=True)
    side = 2 if arm == "B" else 3
    selected = {ep["episode_index"] for ep in k30} | {pair[side]["episode_index"] for pair in pairs}
    unusable = sorted(i for i in selected if not usable(report["mapping"].get(str(i), {})))
    if unusable:
        raise ValueError(f"Gate 0 has no unambiguous recorded-state alignment for training episodes {unusable}")


def camera_ranges(bounds, exclude_x):
    center, halfwidth = exclude_x
    low, high = center - halfwidth, center + halfwidth
    if not np.isfinite([*bounds, low, high]).all() or min(bounds) < 0 or halfwidth < 0:
        raise ValueError("Use finite camera bounds and exclusion endpoints with nonnegative bounds and halfwidth")
    ranges = {axis: [[-bound, bound]] for axis, bound in zip(CAMERA_AXES, bounds, strict=True)}
    x = bounds[0]
    if low <= x and high >= -x:
        ranges["right_m"] = [[left, right] for left, right in ((-x, low), (high, x)) if left < right]
        if not ranges["right_m"]:
            raise ValueError("--exclude-x covers the entire lateral camera range")
    return (low, high), ranges


def sample_camera_pose(rng, bounds, excluded):
    lower = -np.asarray(bounds)
    pose = rng.uniform(lower, bounds)
    while excluded[0] <= pose[0] <= excluded[1]:
        pose = rng.uniform(lower, bounds)
    return pose


def build_proxy(folder, arm, frame_stride, pair_seed, camera_seed, bounds, exclude_x=DEFAULT_EXCLUDE_X):
    import h5py

    excluded, ranges = camera_ranges(bounds, exclude_x)
    meta = cache_manifest(MOUNT / "manifest.json")
    report = json.loads((MOUNT / "gate0.json").read_text())
    k30, pairs = proxy_episodes(meta, pair_seed)
    check_gate(report, meta, k30, pairs, arm)
    offset = report["state_offset_from_raw_command"]
    side = 2 if arm == "B" else 3
    render = {p[side]["episode_index"]: p[:2] for p in pairs}
    pack = AuxPack(folder)
    fit, previews, trajectory_info = [], {}, []
    poses_by_slot = {p[:2]: sample_camera_pose(np.random.default_rng([camera_seed, *p[:2]]), bounds, excluded)
                     for p in pairs}
    wanted = sorted({ep["episode_index"] for ep in k30} | set(render))
    fits = {ep["episode_index"] for ep in k30}
    with raw_archive(folder) as (source, fetch):
        if source != report["raw_source"]:
            print(f"Gate 0 used {report['raw_source']}; verifying alignment against {source}", flush=True)
        for text, (task_id, filename) in raw_tasks(meta).items():
            task_episodes = [i for i in wanted if report["mapping"][str(i)]["task"] == text]
            if not task_episodes:
                continue
            path = fetch(filename)
            with h5py.File(path) as handle, evaluator_sim(task_id) as sim:
                for i in task_episodes:
                    match = report["mapping"][str(i)]
                    demo = handle["data"][match["raw_demo"]]
                    indices = match["raw_indices"]
                    # Check that the recorded source agrees with Gate 0 even if the mirror changed.
                    command = demo["actions"][:]
                    if len(command) != match["raw_length"] or command.shape[1] != 7:
                        raise ValueError(f"Raw demo layout changed for cache episode {i}")
                    matched_commands = command[indices].astype(np.float32)
                    if command_digest(matched_commands) != match["raw_command_sha256"]:
                        raise ValueError(f"Raw demonstration changed for cache episode {i}")
                    raw_states = demo["states"][:]
                    if state_digest(raw_states, demo.attrs.get("model_file", "")) != match["raw_state_sha256"]:
                        raise ValueError(f"Raw states or scene XML changed for cache episode {i}")
                    try:
                        replay = Replay(raw_states, sim)
                    except ValueError as exc:
                        raise ValueError(f"Evaluator model for task {task_id}, cache episode {i}: {exc}") from exc
                    start, labels = step_labels(replay, replay.poses(), indices, offset, frame_stride)
                    if i in fits:
                        fit.append(labels)
                    if i in render:
                        task, slot = render[i]
                        offsets = poses_by_slot[task, slot]
                        with replay.camera(offsets) as camera:
                            replay.restore(start[0])
                            extrinsics = replay.extrinsics(camera)
                            images = np.stack([replay.rgb(frame) for frame in start])
                            if replay.extrinsics(camera) != extrinsics:
                                raise ValueError(f"Agentview changed within cache episode {i}")
                        pack.add(task, i, text, images, labels)
                        trajectory_info.append(dict(task_id=task, episode_id=i, pair_slot=slot,
                                                    raw_demo=match["raw_demo"], frames=len(start),
                                                    first_raw_state=int(start[0]), last_raw_state=int(start[-1]),
                                                    sampled_offset=offsets.tolist(),
                                                    agentview_first=extrinsics))
                        if task not in previews:
                            frames = np.linspace(0, len(images) - 1, 5, dtype=int)
                            previews[task] = (f"task {task} | cache episode {i}", images[frames])
            path.unlink()
            print(json.dumps(dict(task=text, trajectories=len(trajectory_info), frames=pack.frames)), flush=True)
    norm = fit_motion_norm(np.concatenate(fit))
    preview = folder / "preview.png"
    image_strip([previews[task] for task in sorted(previews)], preview)
    provenance = dict(arm=arm, source=source, cache_fingerprint=meta["fingerprint"], demo_seed=0,
                      k30_episode_ids=sorted(fits), normalization_frames=sum(map(len, fit)),
                      normalization_source="Identically converted K30 trajectories",
                      pair_seed=pair_seed, camera_seed=camera_seed, frame_stride=frame_stride,
                      label_hz=TARGET_HZ / frame_stride, coordinate_frame="MuJoCo world (z up)",
                      label_definition=report["label_definition"], raw_state_offset=offset,
                      replay_model=report["replay_model"], replay_init=report["replay_init"],
                      camera_axes=CAMERA_AXES, camera_symmetric_bounds=list(bounds), camera_sample_ranges=ranges,
                      held_out_test_x_m=exclude_x[0], excluded_test_x_interval_m=excluded,
                      trajectories_detail=trajectory_info,
                      task_language=meta["identity"]["tasks"])
    path = folder / f"aux-{arm}.npz"
    pack.write(path, provenance, norm, preview)
    summary = {key: provenance[key] for key in ("arm", "frames", "trajectories", "task_frames",
                                              "task_trajectories", "label_stats")}
    print(json.dumps(summary), flush=True)
    return path, summary


def libero_worker(mode, settings):
    start = time.perf_counter()
    os.environ["LP_NUM_THREADS"] = str(CPU)
    if os.environ.get("MUJOCO_GL") == "egl":
        # Mesa is the image's sole EGL vendor. Robosuite otherwise consults CUDA's device filter.
        os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    with TemporaryDirectory(prefix="aux-libero-") as work:
        folder = Path(work)
        if mode == "gate0":
            summary = gate0(folder)
            outputs = [folder / name for name in GATE_FILES]
        else:
            path, summary = build_proxy(folder, **settings)
            outputs = [path]
        yield from stream_results(outputs, start, summary)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="mode", required=True)
    for mode in ("gate0", "build"):
        command = commands.add_parser(mode)
        command.add_argument("--cache", type=Path, default=CACHE)
        command.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
        launch_flags(command)
        if mode == "build":
            command.add_argument("--set", choices=("B", "V"), dest="arm", required=True)
            command.add_argument("--gate-report", type=Path, default=DEFAULT_OUT / "gate0.json")
            command.add_argument("--frame-stride", type=int, default=1)
            command.add_argument("--pair-seed", type=int, default=0)
            command.add_argument("--camera-seed", type=int, default=0)
            command.add_argument("--camera-x", type=float, default=.06)
            command.add_argument("--camera-y", type=float, default=.04)
            command.add_argument("--camera-forward", type=float, default=.04)
            command.add_argument("--camera-yaw", type=float, default=5.)
            command.add_argument("--camera-pitch", type=float, default=5.)
            command.add_argument("--exclude-x", nargs=2, type=float, metavar=("CENTER", "HALFWIDTH"),
                                 default=DEFAULT_EXCLUDE_X,
                                 help="Exclude this closed lateral interval in metres (default: 0.122 0.04)")
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    gate = args.mode == "gate0"
    timeout = 2700 if gate else 3600
    estimate = cost_estimate(CPU, MEMORY, timeout, 8 * 1024**2 if gate else MAX_PACK_BYTES, 900 if gate else 1500)
    settings = {}
    if not gate:
        bounds = (args.camera_x, args.camera_y, args.camera_forward, args.camera_yaw, args.camera_pitch)
        if args.frame_stride < 1 or min(args.pair_seed, args.camera_seed) < 0:
            cli.error("Use nonnegative seeds and a positive frame stride")
        try:
            camera_ranges(bounds, args.exclude_x)
        except ValueError as exc:
            cli.error(str(exc))
        settings = dict(arm=args.arm, frame_stride=args.frame_stride, pair_seed=args.pair_seed,
                        camera_seed=args.camera_seed, bounds=bounds, exclude_x=args.exclude_x)
    print(json.dumps(estimate), flush=True)
    if args.estimate_only:
        return

    from modal_app import image_for, modal

    meta = cache_manifest(args.cache / "manifest.json")
    with TemporaryDirectory(prefix="libero-aux-input-") as work:
        files = [(args.cache / "manifest.json", str(MOUNT / "manifest.json"))]
        if gate:
            sample = Path(work) / "samples.npz"
            gate_samples(args.cache, meta, sample)
            files.extend((p, str(MOUNT / p.name)) for p in (sample, args.cache / "actions.bin", args.cache / "state.bin"))
        else:
            report = json.loads(args.gate_report.read_text())
            k30, pairs = proxy_episodes(meta, args.pair_seed)
            check_gate(report, meta, k30, pairs, args.arm)
            files.append((args.gate_report, str(MOUNT / "gate0.json")))
        app = modal.App(f"microvla-aux-libero-{args.mode}")
        image = (image_for(files=files, extra_packages=("h5py",))
                 .add_local_python_source("aux_libero", "aux_data", "sft", "sft_mixture", "common"))
        remote = app.function(image=image, cpu=CPU, memory=MEMORY, timeout=timeout, max_containers=1,
                              serialized=True)(libero_worker)
        names = GATE_FILES if gate else (f"aux-{args.arm}.npz",)
        summary_name = f"aux-libero-{args.mode}-{settings.get('arm', 'spatial')}"
        submit(app, remote, modal, args, estimate, [args.out / name for name in names],
               args.mode, settings, summary_name=summary_name)


if __name__ == "__main__":
    main()

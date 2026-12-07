"""Build a private 10 Hz EgoDex tabletop auxiliary pack on Modal CPU."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from http.client import IncompleteRead
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from aux_data import (
    AuxPack, CACHE, CHUNK, MAX_FRAMES, MAX_PACK_BYTES, TARGET_HZ, cost_estimate,
    download, launch_flags, motion_labels, package_pins, rgb128, stream_results, submit,
)

EGO_URL = "https://ml-site.cdn-apple.com/datasets/egodex/test.zip"
EGO_LICENSE = "CC-BY-NC-ND 4.0"
SOURCE_HZ = 30
SOURCE_STEP = SOURCE_HZ // TARGET_HZ
MIN_CONFIDENCE = .5
# ARKit +X right, +Y up, -Z forward -> robot +X forward, +Y left, +Z up.
ARKIT_TO_ROBOT = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
RUNS = Path("runs")
CPU, MEMORY, TIMEOUT = 2, 4096, 5400
TABLETOP = re.compile(
    r"\b(?:stack(?:ing)?|unstack(?:ing)?|pick and place|pick(?:ing)? up|mov(?:e|ing) (?:an? )?objects?|"
    r"(?:put(?:ting)?|plac(?:e|ing)|mov(?:e|ing)|insert(?:ing)?) .{1,90}?"
    r"\b(?:in(?:to)?|on(?:to)?|inside|to|from|between)\b|"
    r"(?:open(?:ing)?|clos(?:e|ing)|shut(?:ting)?) .{0,40}?\bdrawer)\b"
)
EXCLUDED = re.compile(r"\b(?:fridge|refrigerator|dishwasher|oven|washing machine|clothes|laundry|wardrobe)\b")


class RangeUnavailable(RuntimeError):
    pass


class HTTPZipReader:
    """Seekable, bounded HTTP range reader for ZIP64 central directories and members."""

    def __init__(self, url):
        self.url = url
        self.size = None
        self.offset = 0
        self.cache = b""
        self.cache_offset = 0
        self.bytes_read = 0
        self.validator = None
        self._range(0, 1)

    def _range(self, start, stop):
        headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
        if self.validator:
            headers["If-Range"] = self.validator
        for attempt in range(3):
            try:
                with urlopen(Request(self.url, headers=headers), timeout=60) as response:
                    if response.status != 206:
                        if self.size is None:
                            raise RangeUnavailable(f"CDN returned HTTP {response.status} for a one-byte range")
                        raise OSError("CDN stopped honoring byte ranges during the read")
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if match is None or tuple(map(int, match.groups()[:2])) != (start, stop - 1):
                        raise OSError(f"Unexpected Content-Range {content_range!r}")
                    size = int(match[3])
                    if self.size is not None and size != self.size:
                        raise OSError("Archive size changed during range reads")
                    etag = response.headers.get("ETag", "")
                    if self.size is None:
                        self.validator = etag if etag and not etag.startswith("W/") else response.headers.get("Last-Modified")
                    data = response.read(stop - start + 1)
                    self.bytes_read += len(data)
                    if len(data) != stop - start:
                        raise OSError("Short or oversized CDN response")
                    self.size = size
                    return data
            except HTTPError as exc:
                if self.size is None and exc.code in (400, 405, 416, 501):
                    raise RangeUnavailable(f"CDN rejected Range with HTTP {exc.code}") from exc
                if attempt == 2 or exc.code < 500 and exc.code != 429:
                    raise
            except (URLError, OSError, IncompleteRead):
                if attempt == 2:
                    raise
            time.sleep(2**attempt)

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.offset, 2: self.size}[whence]
        if base + offset < 0:
            raise OSError("Cannot seek before the start of the archive")
        self.offset = base + offset
        return self.offset

    def read(self, size=-1):
        start = self.offset
        stop = self.size if size < 0 else min(self.size, start + size)
        if stop <= start:
            return b""
        cached = start - self.cache_offset
        if 0 <= cached and cached + (stop - start) <= len(self.cache):
            data = self.cache[cached:cached + (stop - start)]
        elif stop - start <= 8192:
            self.cache = self._range(start, min(self.size, start + 65536))
            self.cache_offset = start
            data = self.cache[:stop - start]
        else:
            data = self._range(start, stop)
        self.offset = stop
        return data


@contextmanager
def egodex_archive(folder):
    try:
        reader = HTTPZipReader(EGO_URL)
    except RangeUnavailable as exc:
        print(f"{exc}; downloading test.zip to ephemeral Modal disk", flush=True)
        path = folder / "test.zip"
        download(EGO_URL, path)
        with ZipFile(path) as archive:
            yield archive, "full download", lambda: path.stat().st_size
    else:
        with ZipFile(reader) as archive:
            yield archive, "HTTP range", lambda: reader.bytes_read


def paired_members(archive):
    groups = defaultdict(dict)
    for member in archive.namelist():
        parts = PurePosixPath(member).parts
        if len(parts) != 3 or parts[0] != "test" or parts[1].startswith("."):
            continue
        name = PurePosixPath(parts[2])
        if name.suffix in (".mp4", ".hdf5") and name.stem.isdecimal():
            key = parts[1], int(name.stem)
            if name.suffix in groups[key]:
                raise ValueError(f"Duplicate EgoDex archive member for {key}: {member}")
            groups[key][name.suffix] = member
    pairs = defaultdict(list)
    for (task, episode), files in sorted(groups.items()):
        if files.keys() == {".hdf5", ".mp4"}:
            pairs[task].append((episode, files[".hdf5"], files[".mp4"]))
    if not pairs:
        raise ValueError("No test/<task>/<number>.hdf5 + .mp4 pairs in the EgoDex archive")
    return dict(pairs), len(groups) - sum(map(len, pairs.values()))


def description(h5):
    text = h5.attrs.get("llm_description", "")
    return (text.decode() if isinstance(text, bytes) else str(text)).strip()


@contextmanager
def open_annotations(archive, name):
    import h5py

    with archive.open(name) as member, BytesIO() as data:
        shutil.copyfileobj(member, data, CHUNK)
        data.seek(0)
        with h5py.File(data) as h5:
            yield h5


def task_name(text):
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).replace("_", " ").replace("-", " ").lower()


def inventory(archive, pairs):
    """Inspect one annotation per folder. Fetch videos only for selected episodes."""
    result = {}
    for task, clips in pairs.items():
        index, annotation, _ = clips[0]
        with open_annotations(archive, annotation) as h5:
            text = description(h5)
        name = task_name(task)
        selected = not EXCLUDED.search(name) and bool(TABLETOP.search(name) or (
            text and re.search(r"\b(?:table|counter|desk|workbench)\b", text.lower())
            and not EXCLUDED.search(text.lower()) and TABLETOP.search(text.lower())))
        result[task] = dict(episodes=len(clips), example_episode=index, llm_description=text, selected=selected)
    return result


def episode_order(pairs, catalog, seed):
    rng = np.random.default_rng(seed)
    tasks = sorted(task for task, row in catalog.items() if row["selected"])
    tasks = [tasks[i] for i in rng.permutation(len(tasks))]
    ordered = {task: iter(rng.permutation(len(pairs[task]))) for task in tasks}
    for depth in range(max((len(pairs[task]) for task in tasks), default=0)):
        for task in tasks:
            if depth < len(pairs[task]):
                yield task, pairs[task][next(ordered[task])]


def wrist_segments(transforms, confidence):
    """Split at any low-confidence source frame, including unsampled frames."""
    count = len(transforms)
    confidence = np.asarray(confidence)
    if transforms.shape != (count, 4, 4) or confidence.shape != (count,):
        raise ValueError("Unexpected EgoDex wrist pose or confidence layout")
    valid = np.isfinite(transforms).all(axis=(1, 2)) & np.isfinite(confidence) & (confidence >= MIN_CONFIDENCE)
    valid &= np.isclose(transforms[:, 3], [0, 0, 0, 1], atol=1e-3).all(axis=1)
    good = np.flatnonzero(valid)
    valid[good] &= np.linalg.det(transforms[good, :3, :3]) > .8
    starts = np.arange(0, max(0, count - SOURCE_STEP), SOURCE_STEP)
    valid_spans = np.lib.stride_tricks.sliding_window_view(valid, SOURCE_STEP + 1)[starts] if len(starts) else []
    starts = starts[np.all(valid_spans, axis=1)] if len(starts) else starts
    if not len(starts):
        return []
    return np.split(starts, np.flatnonzero(np.diff(starts) != SOURCE_STEP) + 1)


def wrist_motion(transforms, starts):
    indices = np.r_[starts, starts + SOURCE_STEP]
    poses = transforms[indices]
    position = poses[:, :3, 3] @ ARKIT_TO_ROBOT.T
    rotation = Rotation.from_matrix(ARKIT_TO_ROBOT @ poses[:, :3, :3])
    rows = np.arange(len(starts))
    return motion_labels(position, rotation, rows, rows + len(starts))


def stationarity(wrist, camera, starts, labels):
    """Report a world-frame invariant and measured low-motion windows from this recording."""
    stops = starts + SOURCE_STEP
    head = np.linalg.norm(camera[stops, :3, 3] - camera[starts, :3, 3], axis=1)
    hand = np.linalg.norm(labels[:, :3], axis=1)
    if not np.isfinite(head).all():
        return None
    best = int(np.lexsort((-head, hand))[0])
    # Use the clip's measured camera motion with a fixed world hand transform.
    moving = int(head.argmax())
    indices = [starts[moving], stops[moving]]
    extrinsics = camera[indices]
    fixed_world = wrist[indices[0]]
    hand_in_camera = np.linalg.solve(extrinsics, np.broadcast_to(fixed_world, (2, 4, 4)))
    recovered = extrinsics @ hand_in_camera
    invariant = motion_labels(recovered[:, :3, 3], Rotation.from_matrix(recovered[:, :3, :3]), [0], [1])[0]
    return dict(least_moving_frame=int(starts[best]), recorded_wrist_translation_m=float(hand[best]),
                recorded_wrist_rotation_rad=float(np.linalg.norm(labels[best, 3:6])),
                camera_translation_at_least_moving_frame_m=float(head[best]),
                stationary_control_camera_translation_m=float(head[moving]),
                stationary_control_error_m=float(np.linalg.norm(invariant[:3])),
                stationary_control_error_rad=float(np.linalg.norm(invariant[3:6])))


def decode_samples(path, expected_frames, starts):
    import av

    frames = np.empty((len(starts), 3, 128, 128), dtype=np.uint8)
    out, count = 0, 0
    with av.open(str(path)) as clip:
        stream, = clip.streams.video
        if stream.average_rate is None or abs(float(stream.average_rate) - SOURCE_HZ) > .25:
            raise ValueError(f"Unexpected source video rate {stream.average_rate}")
        stream.codec_context.thread_count = 2
        first = None
        for index, frame in enumerate(clip.decode(stream)):
            count = index + 1
            if frame.time is None:
                raise ValueError("Video frame has no presentation time")
            if first is None:
                first = frame.time
            if abs((frame.time - first) - index / float(stream.average_rate)) > .5 / SOURCE_HZ:
                raise ValueError(f"Irregular video presentation time at frame {index}")
            if out < len(starts) and index == starts[out]:
                frames[out] = rgb128(frame.to_ndarray(format="rgb24"), crop=True)
                out += 1
    if count != expected_frames or out != len(starts):
        raise ValueError(f"Video/pose length mismatch: {count} decoded, {expected_frames} annotations")
    return frames


def build_egodex(folder, target, seed, output_name="aux-E.npz"):
    import av

    pack = AuxPack(folder)
    skipped, accepted, stationary = Counter(), [], []
    with egodex_archive(folder) as (archive, access, bytes_read):
        pairs, incomplete_pairs = paired_members(archive)
        catalog = inventory(archive, pairs)
        print(json.dumps(dict(access=access, inventory=catalog, incomplete_pairs=incomplete_pairs)), flush=True)
        print(json.dumps(dict(selected={task: row["episodes"] for task, row in catalog.items() if row["selected"]},
                              target_frames=target)), flush=True)
        video = folder / "source.mp4"
        for task, (episode, annotation, movie) in episode_order(pairs, catalog, seed):
            if pack.frames >= target:
                break
            with open_annotations(archive, annotation) as h5:
                text = description(h5)
                if not text:
                    skipped["missing_description"] += 1
                    continue
                if "confidences/rightHand" not in h5:
                    skipped["missing_right_hand_confidence"] += 1
                    continue
                if "transforms/rightHand" not in h5:
                    skipped["missing_right_hand_pose"] += 1
                    continue
                wrist = h5["transforms/rightHand"][:]
                camera = h5["transforms/camera"][:] if "transforms/camera" in h5 else None
                segments = wrist_segments(wrist, h5["confidences/rightHand"][:])
            if not segments:
                skipped["no_valid_motion"] += 1
                continue
            starts = np.concatenate(segments)[:target - pack.frames]
            with archive.open(movie) as data, video.open("wb") as output:
                shutil.copyfileobj(data, output, CHUNK)
            try:
                images = decode_samples(video, len(wrist), starts)
            except (ValueError, av.error.FFmpegError) as exc:
                skipped["video_pose_alignment"] += 1
                print(f"Skipping {task}/{episode} ({exc})", flush=True)
                continue
            finally:
                video.unlink()
            labels = wrist_motion(wrist, starts)
            if camera is not None and camera.shape == wrist.shape:
                try:
                    check = stationarity(wrist, camera, starts, labels)
                except (ValueError, np.linalg.LinAlgError):
                    check = None
                if check is not None:
                    stationary.append(dict(task=task, episode=episode, **check))
            cursor = 0
            for segment, rows in enumerate(segments):
                end = min(cursor + len(rows), len(starts))
                if end == cursor:
                    break
                pack.add(task, f"{episode}.{segment}", text, images[cursor:end], labels[cursor:end])
                cursor = end
            accepted.append(dict(task=task, source_episode=episode, frames=len(starts)))
        transferred = bytes_read()
    if pack.frames != target:
        raise ValueError(f"Selected inventory yielded {pack.frames}/{target} frames, skipped {dict(skipped)}")
    if not stationary or max(max(d["stationary_control_error_m"], d["stationary_control_error_rad"])
                             for d in stationary) > 1e-6:
        raise ValueError("EgoDex stationary-world control could not be verified")
    provenance = dict(arm="E", source=EGO_URL, license=EGO_LICENSE, access=access, source_bytes_read=transferred,
                      incomplete_archive_pairs=incomplete_pairs, seed=seed, target_frames=target,
                      source_hz=SOURCE_HZ, label_hz=TARGET_HZ, right_hand_confidence_min=MIN_CONFIDENCE,
                      task_inventory=catalog, accepted_source_episodes=accepted, skipped_episodes=dict(skipped),
                      stationary_world_checks=stationary, arkit_to_robot_rotation=ARKIT_TO_ROBOT.tolist(),
                      coordinate_frame="Episode-stationary ARKit world, rotated to z-up with original heading",
                      label_definition="Right wrist world displacement in metres and spatial axis-angle in radians over 0.1 s",
                      normalization_source="Valid slice wrist motions; human wrist displacement and speed scales differ from the robot proxy")
    path = folder / output_name
    pack.write(path, provenance)
    summary = {key: provenance[key] for key in ("frames", "trajectories", "access", "source_bytes_read", "skipped_episodes", "label_stats")}
    print(json.dumps(summary), flush=True)
    return path, summary


def egodex_worker(target, seed, output_name):
    start = time.perf_counter()
    with TemporaryDirectory(prefix="aux-egodex-") as work:
        path, summary = build_egodex(Path(work), target, seed, output_name)
        yield from stream_results([path], start, summary)


def frame_target(args):
    if args.target_frames is not None:
        return args.target_frames
    if args.match_pack is not None:
        with np.load(args.match_pack, allow_pickle=False) as pack:
            info = json.loads(pack["provenance"].tobytes())
        if info["arm"] != "B":
            raise ValueError("--match-pack requires aux-B.npz")
        return int(info["frames"])
    from aux_libero import cache_manifest, proxy_episodes

    _, pairs = proxy_episodes(cache_manifest(args.cache / "manifest.json"), 0)
    return sum(pair[2]["length"] for pair in pairs)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("mode", nargs="?", choices=("build",), default="build")
    result.add_argument("--cache", type=Path, default=CACHE)
    result.add_argument("--out", type=Path, default=RUNS / "cotrain/aux/aux-E.npz")
    result.add_argument("--seed", type=int, default=0)
    target = result.add_mutually_exclusive_group()
    target.add_argument("--target-frames", type=int)
    target.add_argument("--match-pack", type=Path)
    launch_flags(result)
    return result


def main():
    args = parser().parse_args()
    estimate = cost_estimate(CPU, MEMORY, TIMEOUT, MAX_PACK_BYTES, 2100)
    print(json.dumps(estimate), flush=True)
    if args.estimate_only:
        return
    out = args.out.resolve()
    if out.suffix != ".npz":
        raise ValueError("EgoDex output must be an NPZ")
    target = frame_target(args)
    if not 1 <= target <= MAX_FRAMES or args.seed < 0:
        raise ValueError(f"Use a frame target of 1..{MAX_FRAMES} and a nonnegative seed")

    from modal_app import modal

    app = modal.App("microvla-aux-egodex")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install(*package_pins("numpy", "pillow", "scipy", "h5py", "av"))
             .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
             .add_local_python_source("aux_egodex", "aux_data", "common"))
    remote = app.function(image=image, cpu=CPU, memory=MEMORY, timeout=TIMEOUT, max_containers=1,
                          serialized=True)(egodex_worker)
    submit(app, remote, modal, args, estimate, [out], target, args.seed, out.name, summary_name="aux-egodex-E")


if __name__ == "__main__":
    main()

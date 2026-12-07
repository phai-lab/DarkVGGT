from __future__ import annotations

import argparse
import json
import shutil
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from common import (
    CALIB_DIR,
    CANONICAL_DIRS,
    DarknessSampler,
    TimedTransform,
    TransformGraph,
    TransformInterpolator,
    acquire_scene_lock,
    darkness_statistics,
    decode_image,
    invert_transform,
    load_split,
    matrix_from_pose,
    nearest_rigid_transform,
    open_bag,
    refine_depth,
    reproject_depth,
    save_depth_npz,
    save_pose_rows,
    stamp_ns,
    undistort_depth,
    undistort_image,
    unique_sorted,
    validate_scene,
    write_frame_map,
    write_json,
    write_lines,
)

SOURCE = "https://drive.google.com/drive/folders/1cJ4w3Dj21EMIox2ZSx7TSdzflxNHhTVL"
PLATFORM = "Handheld"
TOPIC_RGB = "/camera/color/image_raw"
TOPIC_THERMAL = "/flir_boson/image_raw"
TOPIC_DEPTH = "/camera/depth/image_rect_raw"
TOPIC_LOAM = "/aft_mapped_to_init"
INFO_RGB = "/camera/color/camera_info"
INFO_DEPTH = "/camera/depth/camera_info"
INFO_THERMAL = "/flir_boson/camera_info"
RGB_TAIL = (("camera_link", "camera_color_frame"), ("camera_color_frame", "camera_color_optical_frame"))
DEPTH_CHAIN = (("camera_link", "camera_depth_frame"), ("camera_depth_frame", "camera_depth_optical_frame"))
DEFAULT_CALIB = CALIB_DIR / "odombeyondvision.json"
POSE_GAP_MS = 160.0
POSE_BRACKET_POLICY = "max_span_with_exact_sample_exception_v1"
QUEUE_LIMIT = 240
MANIFESTS = (
    "_train_obv_handheld_scenes.txt",
    "_train_obv_handheld_daylight_scenes.txt",
    "_test_obv_handheld_scenes.txt",
)


@dataclass
class StampedMessage:
    timestamp_ns: int
    message: object


def scene_name(sequence: str) -> str:
    return f"obv_handheld_{sequence.replace('-', '_')}"


def camera_info(reader, topic: str):
    for connection in reader.connections:
        if connection.topic != topic or "CameraInfo" not in connection.msgtype:
            continue
        for _, _, raw in reader.messages(connections=[connection]):
            message = reader.deserialize(raw, connection.msgtype)
            return (
                np.asarray(message.K, dtype=np.float64).reshape(3, 3),
                np.asarray(message.D, dtype=np.float64).reshape(-1),
            )
    return None


def load_rig(calibration_path: Path) -> dict:
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Rig calibration {calibration_path} is missing")
    rigs = json.loads(calibration_path.read_text())
    if PLATFORM not in rigs:
        raise KeyError(f"{calibration_path} has no entry for platform {PLATFORM!r}")
    return rigs[PLATFORM]


def rig_matrix(rig: dict, key: str) -> np.ndarray:
    if key not in rig:
        raise KeyError(f"Rig calibration for {PLATFORM} lacks {key!r}; refusing to guess it")
    return nearest_rigid_transform(np.asarray(rig[key], dtype=np.float64).reshape(4, 4))


def handheld_geometry(reader) -> dict:
    graph = TransformGraph()
    static = [connection for connection in reader.connections if connection.topic == "/tf_static"]
    if not static:
        raise ValueError("Handheld bag carries no /tf_static; the rig is unknown")
    for connection, _, raw in reader.messages(connections=static):
        graph.add_tf_message(reader.deserialize(raw, connection.msgtype))
    geometry = {}
    for name, topic in (("rgb", INFO_RGB), ("depth", INFO_DEPTH), ("thermal", INFO_THERMAL)):
        info = camera_info(reader, topic)
        if info is None:
            raise ValueError(f"Handheld bag is missing {topic}")
        geometry[f"k_{name}"], geometry[f"d_{name}"] = info
    geometry["rgb_from_depth"] = invert_transform(graph.chain(RGB_TAIL)) @ graph.chain(DEPTH_CHAIN)
    return geometry


def load_trajectory(gt_bag: Path) -> list[TimedTransform]:
    items: list[TimedTransform] = []
    with open_bag([gt_bag]) as reader:
        connections = [connection for connection in reader.connections if connection.topic == TOPIC_LOAM]
        if not connections:
            raise ValueError(f"{gt_bag} has no {TOPIC_LOAM}")
        for connection, _, raw in reader.messages(connections=connections):
            message = reader.deserialize(raw, connection.msgtype)
            items.append(TimedTransform(stamp_ns(message.header), matrix_from_pose(message.pose.pose)))
    return unique_sorted(items)


def handheld_pose_stream(gt_bag: Path, body_from_rgb: np.ndarray, offset_ns: int, max_gap_ns: int):
    trajectory = load_trajectory(gt_bag)
    if len(trajectory) < 2:
        raise ValueError(f"{gt_bag} carries {len(trajectory)} usable poses")
    interpolator = TransformInterpolator(trajectory, max_gap_ns)

    def world_from_rgb(timestamp_ns: int) -> np.ndarray:
        return interpolator(timestamp_ns + offset_ns) @ body_from_rgb

    return world_from_rgb


def convert_bag(
    bag: Path,
    gt_bag: Path,
    output_root: Path,
    calibration_path: Path,
    *,
    frame_stride: int,
    lighting: str,
    max_sync_ms: float,
    max_pose_gap_ms: float,
    min_depth: float,
    max_depth: float,
    min_frames: int,
) -> Path:
    name = scene_name(bag.stem)
    final_scene = output_root / name
    if (final_scene / ".complete").is_file():
        print(f"[obv] {name} already complete")
        return final_scene

    rig = load_rig(calibration_path)
    rgb_from_thermal = rig_matrix(rig, "rgb_from_thermal")
    body_from_rgb = rig_matrix(rig, "body_from_rgb")
    offset_ns = int(rig.get("body_from_rgb_provenance", {}).get("time_offset_ms", 0.0) * 1e6)
    max_sync_ns = int(max_sync_ms * 1e6)
    max_pose_gap_ns = int(max_pose_gap_ms * 1e6)
    if not gt_bag.is_file():
        raise FileNotFoundError(f"Handheld needs its paired ground-truth bag for {bag.name}; got {gt_bag}")

    with open_bag([bag]) as reader:
        available = {connection.topic for connection in reader.connections}
        missing = {TOPIC_RGB, TOPIC_THERMAL, TOPIC_DEPTH} - available
        if missing:
            raise ValueError(f"{bag} is missing {sorted(missing)}")
        geometry = handheld_geometry(reader)
        k_rgb, d_rgb = geometry["k_rgb"], geometry["d_rgb"]
        k_depth, d_depth = geometry["k_depth"], geometry["d_depth"]
        k_thermal, d_thermal = geometry["k_thermal"], geometry["d_thermal"]
        rgb_from_depth = geometry["rgb_from_depth"]
        world_from_rgb_at = handheld_pose_stream(gt_bag, body_from_rgb, offset_ns, max_pose_gap_ns)

        partial_scene = final_scene.with_name(final_scene.name + ".partial")
        with acquire_scene_lock(output_root, name):
            if partial_scene.exists():
                shutil.rmtree(partial_scene)
            for directory in CANONICAL_DIRS:
                (partial_scene / directory).mkdir(parents=True, exist_ok=True)

            rgb_queue: deque[StampedMessage] = deque()
            thermal_queue: deque[StampedMessage] = deque()
            depth_queue: deque[StampedMessage] = deque()
            rgb_w2c: list[np.ndarray] = []
            thermal_w2c: list[np.ndarray] = []
            frame_rows: list[dict] = []
            darkness = DarknessSampler()
            reference_from_world: np.ndarray | None = None
            counters = {"sync": 0, "pose": 0, "empty_depth": 0}
            rgb_seen = 0

            def emit_ready(force: bool) -> None:
                nonlocal reference_from_world
                while rgb_queue:
                    target = rgb_queue[0]
                    have_thermal_after = thermal_queue and thermal_queue[-1].timestamp_ns >= target.timestamp_ns
                    have_depth_after = depth_queue and depth_queue[-1].timestamp_ns >= target.timestamp_ns
                    if not force and not (have_thermal_after and have_depth_after):
                        if len(rgb_queue) <= QUEUE_LIMIT:
                            return
                        rgb_queue.popleft()
                        counters["sync"] += 1
                        continue
                    rgb_queue.popleft()
                    if not thermal_queue or not depth_queue:
                        continue
                    thermal = min(thermal_queue, key=lambda item: abs(item.timestamp_ns - target.timestamp_ns))
                    depth_message = min(depth_queue, key=lambda item: abs(item.timestamp_ns - target.timestamp_ns))
                    delta_thermal = thermal.timestamp_ns - target.timestamp_ns
                    delta_depth = depth_message.timestamp_ns - target.timestamp_ns
                    while len(thermal_queue) > 1 and thermal_queue[0] is not thermal:
                        thermal_queue.popleft()
                    while len(depth_queue) > 1 and depth_queue[0] is not depth_message:
                        depth_queue.popleft()
                    if abs(delta_thermal) > max_sync_ns or abs(delta_depth) > max_sync_ns:
                        counters["sync"] += 1
                        continue
                    try:
                        world_from_rgb = world_from_rgb_at(target.timestamp_ns)
                        world_from_rgb_at_thermal = world_from_rgb_at(thermal.timestamp_ns)
                        world_from_rgb_at_depth = world_from_rgb_at(depth_message.timestamp_ns)
                    except ValueError:
                        counters["pose"] += 1
                        continue
                    world_from_thermal = world_from_rgb_at_thermal @ rgb_from_thermal
                    world_from_depth = world_from_rgb_at_depth @ rgb_from_depth
                    rgb_from_depth_native = invert_transform(world_from_rgb) @ world_from_depth
                    thermal_from_depth_native = invert_transform(world_from_thermal) @ world_from_depth

                    rgb = decode_image(target.message)
                    thermal_image = decode_image(thermal.message)
                    depth_raw = decode_image(depth_message.message)
                    if rgb.ndim != 3 or rgb.shape[2] < 3:
                        raise ValueError(f"Expected a colour image, got {rgb.shape}")
                    rgb = rgb[:, :, :3]
                    if thermal_image.ndim == 3:
                        thermal_image = thermal_image[:, :, 0]
                    depth_m = depth_raw.astype(np.float32) / 1000.0
                    depth_m[(depth_m < min_depth) | (depth_m > max_depth)] = 0.0

                    rgb = undistort_image(rgb, k_rgb, d_rgb)
                    thermal_image = undistort_image(thermal_image, k_thermal, d_thermal)
                    depth_m = undistort_depth(depth_m, k_depth, d_depth)
                    depth_rgb = reproject_depth(
                        depth_m, k_depth, rgb_from_depth_native, k_rgb, rgb.shape[:2], min_depth, max_depth
                    )
                    depth_thermal = reproject_depth(
                        depth_m,
                        k_depth,
                        thermal_from_depth_native,
                        k_thermal,
                        thermal_image.shape[:2],
                        min_depth,
                        max_depth,
                    )
                    if not np.any(depth_rgb > 0) or not np.any(depth_thermal > 0):
                        counters["empty_depth"] += 1
                        continue

                    if reference_from_world is None:
                        reference_from_world = invert_transform(world_from_rgb)
                    rgb_w2c.append(invert_transform(reference_from_world @ world_from_rgb))
                    thermal_w2c.append(invert_transform(reference_from_world @ world_from_thermal))

                    stem = f"{len(rgb_w2c) - 1:06d}"
                    if not cv2.imwrite(str(partial_scene / "RGB" / f"{stem}.png"), rgb):
                        raise OSError(f"Failed to write RGB frame {stem}")
                    if not cv2.imwrite(str(partial_scene / "Thermal" / f"{stem}.png"), thermal_image):
                        raise OSError(f"Failed to write thermal frame {stem}")
                    save_depth_npz(partial_scene / "Depth_RGB" / stem, depth_rgb)
                    save_depth_npz(partial_scene / "Depth_T" / stem, depth_thermal)
                    darkness.offer(rgb)
                    frame_rows.append(
                        {
                            "frame": stem,
                            "rgb_timestamp_ns": target.timestamp_ns,
                            "thermal_timestamp_ns": thermal.timestamp_ns,
                            "depth_timestamp_ns": depth_message.timestamp_ns,
                            "thermal_sync_delta_ms": f"{delta_thermal / 1e6:.6f}",
                            "depth_sync_delta_ms": f"{delta_depth / 1e6:.6f}",
                            "rgb_depth_valid_fraction": f"{np.mean(depth_rgb > 0):.8f}",
                            "thermal_depth_valid_fraction": f"{np.mean(depth_thermal > 0):.8f}",
                        }
                    )

            topics = {TOPIC_RGB, TOPIC_THERMAL, TOPIC_DEPTH}
            connections = [connection for connection in reader.connections if connection.topic in topics]
            for connection, record_time_ns, raw in reader.messages(connections=connections):
                message = reader.deserialize(raw, connection.msgtype)
                item = StampedMessage(record_time_ns, message)
                if connection.topic == TOPIC_RGB:
                    if rgb_seen % frame_stride == 0:
                        rgb_queue.append(item)
                    rgb_seen += 1
                elif connection.topic == TOPIC_THERMAL:
                    thermal_queue.append(item)
                else:
                    depth_queue.append(item)
                emit_ready(force=False)
            emit_ready(force=True)

    if len(rgb_w2c) < min_frames:
        raise ValueError(f"Only {len(rgb_w2c)} synchronized frames survived in {bag}")

    save_pose_rows(partial_scene / "poses_RGB.txt", rgb_w2c, "%.12g")
    save_pose_rows(partial_scene / "poses_T.txt", thermal_w2c, "%.12g")
    np.savetxt(partial_scene / "cam_RGB.txt", k_rgb.reshape(3, 3), fmt="%.12g")
    np.savetxt(partial_scene / "cam_T.txt", k_thermal.reshape(3, 3), fmt="%.12g")
    np.savetxt(partial_scene / "Tr_T2RGB.txt", rgb_from_thermal.reshape(4, 4), fmt="%.12g")
    write_frame_map(partial_scene, frame_rows)
    sync_thermal = [abs(float(row["thermal_sync_delta_ms"])) for row in frame_rows]
    sync_depth = [abs(float(row["depth_sync_delta_ms"])) for row in frame_rows]
    metadata = {
        "canonical_format": "vivid-v1",
        "source_dataset": "OdomBeyondVision",
        "source_bag": bag.name,
        "source_platform": PLATFORM,
        "source_subset": bag.stem,
        "illumination_condition": lighting,
        "num_frames": len(rgb_w2c),
        "frame_stride": frame_stride,
        "rgb_topic": TOPIC_RGB,
        "thermal_topic": TOPIC_THERMAL,
        "depth_topic": TOPIC_DEPTH,
        "pose_topic": f"{gt_bag.name}:{TOPIC_LOAM} (LOAM 6-DoF)",
        "calibration_source": f"in-bag camera_info and /tf_static; body_from_rgb from {calibration_path.name}",
        "thermal_extrinsic_source": rig.get("rgb_from_thermal_provenance", "unknown"),
        "pose_convention_source": "C2W world<-camera",
        "pose_convention_output": "W2C camera<-reference_world",
        "pose_quality": "LiDAR SLAM (LOAM) 6-DoF",
        "image_timestamp_policy": "bag record clock (sensor headers are unusable)",
        "pose_timestamp_policy": "native pose header timestamps with SE(3) interpolation",
        "pose_interpolation_bracket_policy": POSE_BRACKET_POLICY,
        "body_to_camera_extrinsic_applied": True,
        "body_to_camera_extrinsic_source": (
            f"Park & Martin hand-eye solved for this release; body_from_rgb in {calibration_path.name}"
        ),
        "handeye_calibrated": True,
        "rgb_pose_file": "poses_RGB.txt",
        "thermal_pose_file": "poses_T.txt",
        "dynamic_thermal_to_rgb": True,
        "sync_skipped_frames": counters["sync"],
        "pose_gap_skipped_frames": counters["pose"],
        "empty_depth_skipped_frames": counters["empty_depth"],
        "depth_definition": (
            "RealSense camera-Z reprojected into RGB/T in metres; ego-motion "
            "compensated from depth time to each camera time; no inpainting"
        ),
        "rgb_raw_depth_dir": "Depth_RGB",
        "thermal_raw_depth_dir": "Depth_T",
        "raw_depth_motion_compensated": True,
        "raw_depth_intra_scan_deskewed": True,
        "raw_depth_motion_compensation": {
            "method": (
                "source RealSense camera-Z at native depth time -> native RGB/T "
                "times through the platform trajectory and the rigid rig"
            ),
            "learned_completion": False,
            "intra_scan_deskewed": True,
            "intra_scan_note": "not applicable to a timestamped depth image",
            "pose_interpolation_bracket_policy": POSE_BRACKET_POLICY,
        },
        "depth_storage": "float32 np.savez_compressed",
        "thermal_storage": "original mono8 AGC values",
        "thermal_sync_abs_ms_p95": float(np.percentile(sync_thermal, 95)),
        "depth_sync_abs_ms_p95": float(np.percentile(sync_depth, 95)),
        **darkness_statistics(darkness.samples),
    }
    write_json(partial_scene / "preprocess_metadata.json", metadata)
    for raw_key, modality in (("rgb_raw_depth_dir", "rgb"), ("thermal_raw_depth_dir", "thermal")):
        raw_name = str(metadata[raw_key])
        write_json(
            partial_scene / raw_name / "_raw_motion_compensation.json",
            {
                "scene": name,
                "modality": modality,
                "status": "motion_compensated",
                "raw_depth_directory": raw_name,
                "source_dataset": metadata["source_dataset"],
                "source_bag": metadata["source_bag"],
                "source_platform": metadata["source_platform"],
                "num_frames": metadata["num_frames"],
                "geometry_excluded_frames": metadata.get("geometry_excluded_frames", []),
                "num_geometry_excluded_frames": len(metadata.get("geometry_excluded_frames", [])),
                "learned_completion": False,
                "intra_scan_deskewed": metadata["raw_depth_intra_scan_deskewed"],
                "intra_scan_note": metadata["raw_depth_motion_compensation"]["intra_scan_note"],
                "method": metadata["raw_depth_motion_compensation"]["method"],
                "depth_definition": metadata["depth_definition"],
                "pose_interpolation_bracket_policy": metadata["pose_interpolation_bracket_policy"],
                "pose_timestamp_policy": metadata["pose_timestamp_policy"],
                "handeye_calibrated": metadata["handeye_calibrated"],
                "body_to_camera_extrinsic_source": metadata["body_to_camera_extrinsic_source"],
                "derived_from": "preprocess_metadata.json",
            },
        )
    report = validate_scene(partial_scene, min_frames=min_frames)
    write_json(partial_scene / "validation.json", report)
    (partial_scene / ".complete").write_text("ok\n")
    partial_scene.rename(final_scene)
    print(f"[obv] converted {len(rgb_w2c)} frames -> {final_scene}")
    return final_scene


def write_manifests(output_root: Path, rows: list[dict]) -> None:
    for manifest in MANIFESTS:
        scenes = [scene_name(row["sequence"]) for row in rows if row["manifest"] == manifest]
        write_lines(output_root / manifest, scenes)
        present = sum((output_root / scene / ".complete").is_file() for scene in scenes)
        print(f"[obv] {manifest}: {len(scenes)} scenes ({present} converted)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Convert OdomBeyondVision Handheld bags ({SOURCE}) into the DarkVGGT scene layout and write "
        "the scene manifests the v1.1 configs read."
    )
    parser.add_argument("--data-dir", dest="raw_root", metavar="DATA_DIR", type=Path, help="holds <sequence>.bag and gt_<sheet_index>.bag")
    parser.add_argument("--output-root", type=Path, default=Path("dataset/obv_handheld"))
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--sequences", nargs="*", help="default: every sequence in splits/obv_handheld.json")
    parser.add_argument("--max-sync-ms", type=float, default=60.0)
    parser.add_argument("--max-pose-gap-ms", type=float, default=POSE_GAP_MS)
    parser.add_argument("--min-depth", type=float, default=0.2)
    parser.add_argument("--max-depth", type=float, default=20.0)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--manifests-only", action="store_true", help="only (re)write the three scene manifests")
    parser.add_argument("--lingbot-path", help="also densify the training depth with LingBot-Depth")
    args = parser.parse_args()
    if args.raw_root is None and not args.manifests_only:
        parser.error("--data-dir is required")

    rows = load_split("obv_handheld")["sequences"]
    args.output_root.mkdir(parents=True, exist_ok=True)
    if not args.manifests_only:
        selected = [row for row in rows if not args.sequences or row["sequence"] in args.sequences]
        failed = []
        for row in selected:
            bag = args.raw_root / f"{row['sequence']}.bag"
            gt_bag = args.raw_root / f"gt_{row['sheet_index']}.bag"
            if not bag.is_file():
                print(f"[obv] {bag} not found, skipping")
                failed.append(row["sequence"])
                continue
            try:
                scene = convert_bag(
                    bag,
                    gt_bag,
                    args.output_root,
                    args.calibration,
                    frame_stride=int(row["frame_stride"]),
                    lighting=row["lighting"],
                    max_sync_ms=args.max_sync_ms,
                    max_pose_gap_ms=args.max_pose_gap_ms,
                    min_depth=args.min_depth,
                    max_depth=args.max_depth,
                    min_frames=args.min_frames,
                )
            except Exception as error:
                print(f"[obv] {row['sequence']} failed: {error}")
                failed.append(row["sequence"])
                continue
            frames = json.loads((scene / "preprocess_metadata.json").read_text())["num_frames"]
            if frames != row["expected_frames"]:
                print(f"[obv] warning: {scene.name} has {frames} frames, the released scene had {row['expected_frames']}")
        if failed:
            print(f"[obv] {len(failed)} sequence(s) not converted: {failed}")
    write_manifests(args.output_root, rows)
    if args.lingbot_path and not args.manifests_only:
        refine_depth(args.output_root, "anchored", args.lingbot_path, [str(args.output_root / m) for m in MANIFESTS[:2]])


if __name__ == "__main__":
    main()

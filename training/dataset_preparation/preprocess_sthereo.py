from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import (
    NS_PER_S,
    interpolate_pose,
    invert_transform,
    load_split,
    nearest,
    nearest_rigid_transform,
    project_points,
    refine_depth,
    save_pose_rows,
    write_json,
)

SOURCE = "https://sites.google.com/view/rpmsthereo/download"
SENSOR_RGB, SENSOR_THERMAL, SENSOR_LIDAR = "stereo", "stereo_thermal_14_left", "ouster"
RGB_HW, THERMAL_HW = (560, 1280), (512, 640)


def parse_calibration(path: Path) -> tuple[np.ndarray, np.ndarray]:
    content = path.read_text()
    match = re.search(r"camera_matrix.*?data:\s*\[([^\]]+)\]", content, re.DOTALL)
    if not match:
        raise ValueError(f"{path}: no camera_matrix block")
    intrinsics = np.array([float(value) for value in match.group(1).split(",") if value.strip()]).reshape(3, 3)
    match = re.search(r"distortion_coefficients.*?data:\s*\[([^\]]+)\]", content, re.DOTALL)
    distortion = (
        np.array([float(value) for value in match.group(1).split(",") if value.strip()]) if match else np.zeros(5)
    )
    return intrinsics, distortion


def parse_extrinsic(path: Path) -> np.ndarray:
    values = [float(value) for value in path.read_text().replace("[", " ").replace("]", " ").split()]
    if len(values) != 16:
        raise ValueError(f"{path}: expected 16 values, got {len(values)}")
    return np.array(values).reshape(4, 4)


def parse_data_stamp(path: Path) -> dict[str, np.ndarray]:
    stamps: dict[str, list[int]] = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) == 2 and parts[0].strip().isdigit():
            stamps.setdefault(parts[1], []).append(int(parts[0]))
    return {key: np.array(sorted(values), dtype=np.int64) for key, values in stamps.items()}


def parse_local_pose(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    stamps, poses = [], []
    for line in path.read_text().splitlines():
        parts = line.strip().split(",")
        if len(parts) != 7:
            continue
        try:
            values = [float(part) for part in parts]
        except ValueError:
            continue
        roll, pitch, yaw = np.deg2rad(values[4:7])
        cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        matrix = np.eye(4)
        matrix[:3, :3] = (
            np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        )
        matrix[:3, 3] = values[1:4]
        stamps.append(int(round(values[0] * NS_PER_S)))
        poses.append(matrix)
    if not stamps:
        raise ValueError(f"{path}: no usable pose rows")
    order = np.argsort(stamps)
    return np.asarray(stamps, dtype=np.int64)[order], [poses[i] for i in order]


def convert_sequence(sequence_dir: Path, output_root: Path, args: argparse.Namespace) -> int:
    name = sequence_dir.name
    calibration_dir = sequence_dir / "calibration"
    stamps = parse_data_stamp(sequence_dir / "sensor_data" / "data_stamp.csv")
    rgb_stamps, thermal_stamps = stamps.get(SENSOR_RGB), stamps.get(SENSOR_THERMAL)
    lidar_stamps = stamps.get(SENSOR_LIDAR, np.zeros(0, dtype=np.int64))
    if rgb_stamps is None or thermal_stamps is None:
        raise SystemExit(f"{name}: data_stamp.csv lacks {SENSOR_RGB!r}/{SENSOR_THERMAL!r}")

    k_rgb_raw, d_rgb = parse_calibration(calibration_dir / "left.yaml")
    k_thermal_raw, d_thermal = parse_calibration(calibration_dir / "thermal_14bit_left.yaml")
    thermal_from_lidar = nearest_rigid_transform(parse_extrinsic(calibration_dir / "extrinsic" / "lidar_2_thermal_left"))
    thermal_from_rgb = nearest_rigid_transform(
        parse_extrinsic(calibration_dir / "extrinsic" / "rgb_left_2_thermal_left")
    )
    rgb_from_thermal = invert_transform(thermal_from_rgb)
    lidar_from_thermal = invert_transform(thermal_from_lidar)

    k_rgb, _ = cv2.getOptimalNewCameraMatrix(k_rgb_raw, d_rgb, (RGB_HW[1], RGB_HW[0]), 0)
    map_rgb = cv2.initUndistortRectifyMap(k_rgb_raw, d_rgb, None, k_rgb, (RGB_HW[1], RGB_HW[0]), cv2.CV_32FC1)
    k_thermal_full, _ = cv2.getOptimalNewCameraMatrix(k_thermal_raw, d_thermal, (THERMAL_HW[1], THERMAL_HW[0]), 0)
    map_thermal = cv2.initUndistortRectifyMap(
        k_thermal_raw, d_thermal, None, k_thermal_full, (THERMAL_HW[1], THERMAL_HW[0]), cv2.CV_32FC1
    )

    angle_top = np.arctan2(-k_rgb[1, 2], k_rgb[1, 1])
    angle_bottom = np.arctan2(RGB_HW[0] - k_rgb[1, 2], k_rgb[1, 1])
    row_top = max(0, int(np.floor(k_thermal_full[1, 2] + k_thermal_full[1, 1] * np.tan(angle_top))))
    row_bottom = min(THERMAL_HW[0], int(np.ceil(k_thermal_full[1, 2] + k_thermal_full[1, 1] * np.tan(angle_bottom))))
    if row_bottom - row_top < 32:
        raise SystemExit(f"{name}: thermal FOV crop collapsed; check the calibration")
    k_thermal = k_thermal_full.copy()
    k_thermal[1, 2] -= row_top
    thermal_hw = (row_bottom - row_top, THERMAL_HW[1])

    pose_stamps, pose_matrices = parse_local_pose(sequence_dir / "pose" / "local_pose.csv")

    out = output_root / name
    if out.exists() and not args.overwrite:
        print(f"[sthereo] {name}: exists, skipping")
        return 0
    staging = output_root / f".{name}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    for sub in ("RGB", "Thermal", "Depth_RGB", "Depth_T"):
        (staging / sub).mkdir(parents=True, exist_ok=True)

    pair_gap = int(args.max_time_diff_ms * 1e6)
    lidar_gap = int(args.max_lidar_diff_ms * 1e6)
    pose_gap = int(args.max_pose_gap_ms * 1e6)
    rejected = {"thermal_gap": 0, "pose_gap": 0, "lidar_gap": 0, "missing_file": 0, "empty_depth": 0}
    offsets: list[int] = []
    poses_rgb: list[np.ndarray] = []
    poses_thermal: list[np.ndarray] = []

    for index, rgb_stamp in enumerate(rgb_stamps.tolist()):
        if index % args.frame_stride:
            continue
        slot, offset = nearest(thermal_stamps, rgb_stamp)
        if abs(offset) > pair_gap:
            rejected["thermal_gap"] += 1
            continue
        thermal_stamp = int(thermal_stamps[slot])
        try:
            world_from_lidar_rgb = interpolate_pose(pose_stamps, pose_matrices, rgb_stamp, pose_gap)
            world_from_lidar_thermal = interpolate_pose(pose_stamps, pose_matrices, thermal_stamp, pose_gap)
        except ValueError:
            rejected["pose_gap"] += 1
            continue
        world_from_thermal = world_from_lidar_thermal @ lidar_from_thermal
        world_from_rgb = world_from_lidar_rgb @ lidar_from_thermal @ thermal_from_rgb

        rgb_path = sequence_dir / "image" / "stereo_left" / f"{rgb_stamp}.png"
        thermal_path = sequence_dir / "image" / SENSOR_THERMAL / f"{thermal_stamp}.png"
        bayer = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE)
        thermal_raw = cv2.imread(str(thermal_path), cv2.IMREAD_UNCHANGED)
        if bayer is None or thermal_raw is None:
            rejected["missing_file"] += 1
            continue
        rgb = cv2.remap(cv2.cvtColor(bayer, cv2.COLOR_BayerRG2BGR), *map_rgb, cv2.INTER_LINEAR)
        if thermal_raw.ndim == 3:
            thermal_raw = thermal_raw[..., 0]
        thermal_raw = cv2.remap(thermal_raw, *map_thermal, cv2.INTER_NEAREST)[row_top:row_bottom]

        depth_rgb = np.zeros(RGB_HW, dtype=np.float32)
        depth_thermal = np.zeros(thermal_hw, dtype=np.float32)
        if not args.skip_depth and lidar_stamps.size:
            slot, offset_lidar = nearest(lidar_stamps, rgb_stamp)
            if abs(offset_lidar) > lidar_gap:
                rejected["lidar_gap"] += 1
                continue
            lidar_path = sequence_dir / "sensor_data" / SENSOR_LIDAR / f"{int(lidar_stamps[slot])}.bin"
            if not lidar_path.is_file():
                rejected["missing_file"] += 1
                continue
            points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)[:, :3]
            points = points[np.isfinite(points).all(1) & (np.linalg.norm(points, axis=1) > 0.5)]
            try:
                world_from_scan = interpolate_pose(pose_stamps, pose_matrices, int(lidar_stamps[slot]), pose_gap)
            except ValueError:
                rejected["pose_gap"] += 1
                continue
            depth_rgb = project_points(
                points, invert_transform(world_from_rgb) @ world_from_scan, k_rgb, RGB_HW, args.min_depth, args.max_depth
            )
            depth_thermal = project_points(
                points,
                invert_transform(world_from_thermal) @ world_from_scan,
                k_thermal,
                thermal_hw,
                args.min_depth,
                args.max_depth,
            )
            if float(np.mean(depth_rgb > 0)) < args.min_valid_fraction:
                rejected["empty_depth"] += 1
                continue

        stem = f"{len(poses_rgb) + 1:06d}"
        cv2.imwrite(str(staging / "RGB" / f"{stem}.png"), rgb)
        cv2.imwrite(str(staging / "Thermal" / f"{stem}.png"), thermal_raw)
        np.savez_compressed(staging / "Depth_RGB" / f"{stem}.npz", depth_rgb)
        np.savez_compressed(staging / "Depth_T" / f"{stem}.npz", depth_thermal)
        poses_rgb.append(world_from_rgb)
        poses_thermal.append(world_from_thermal)
        offsets.append(int(offset))
        if len(poses_rgb) % 1000 == 0:
            print(f"[sthereo] {name}: {len(poses_rgb)} frames", flush=True)
        if args.max_frames and len(poses_rgb) >= args.max_frames:
            break

    if not poses_rgb:
        shutil.rmtree(staging, ignore_errors=True)
        raise SystemExit(f"{name}: no frame survived; rejected={rejected}")

    np.savetxt(staging / "cam_RGB.txt", k_rgb, fmt="%.10f")
    np.savetxt(staging / "cam_T.txt", k_thermal, fmt="%.10f")
    np.savetxt(staging / "Tr_T2RGB.txt", rgb_from_thermal, fmt="%.10f")
    save_pose_rows(staging / "poses_RGB.txt", poses_rgb, "%.10f")
    save_pose_rows(staging / "poses_T.txt", poses_thermal, "%.10f")
    offsets_ms = np.abs(np.asarray(offsets)) / 1e6
    write_json(
        staging / "preprocess_metadata.json",
        {
            "source_dataset": "STheReO",
            "sequence": name,
            "pose_convention": "c2w",
            "body_frame": "lidar (local_pose.csv, ZYX intrinsic Euler in degrees)",
            "thermal_fov_crop_rows": [row_top, row_bottom],
            "lidar_motion_compensated": not args.skip_depth,
            "dynamic_thermal_to_rgb": True,
            "tolerances_ms": {
                "rgb_thermal": args.max_time_diff_ms,
                "lidar": args.max_lidar_diff_ms,
                "pose": args.max_pose_gap_ms,
            },
            "rgb_thermal_offset_ms": {
                "mean": float(offsets_ms.mean()),
                "p50": float(np.percentile(offsets_ms, 50)),
                "p95": float(np.percentile(offsets_ms, 95)),
                "max": float(offsets_ms.max()),
            },
            "rejected": rejected,
            "emitted": len(poses_rgb),
        },
    )
    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    print(
        f"[sthereo] {name}: {len(poses_rgb)} frames, rejected={rejected}, "
        f"RGB-thermal offset p95 {np.percentile(offsets_ms, 95):.1f} ms"
    )
    return len(poses_rgb)


def main() -> None:
    split = load_split("sthereo")
    parser = argparse.ArgumentParser(
        description=f"Convert STheReO release directories ({SOURCE}) into the DarkVGGT scene layout."
    )
    parser.add_argument("--data-dir", dest="input_root", metavar="DATA_DIR", required=True, help="holds one directory per sequence")
    parser.add_argument("--output-root", default="dataset/sthereo")
    parser.add_argument("--sequences", nargs="*", default=split["train"] + split["test"])
    parser.add_argument("--max-time-diff-ms", type=float, default=30.0, help="RGB/thermal pairing tolerance")
    parser.add_argument("--max-lidar-diff-ms", type=float, default=100.0, help="RGB/LiDAR pairing tolerance")
    parser.add_argument("--max-pose-gap-ms", type=float, default=50.0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--min-depth", type=float, default=0.5)
    parser.add_argument("--max-depth", type=float, default=120.0)
    parser.add_argument("--min-valid-fraction", type=float, default=0.001)
    parser.add_argument("--skip-depth", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--lingbot-path", help="also densify the depth with LingBot-Depth")
    args = parser.parse_args()

    input_root, output_root = Path(args.input_root), Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for name in args.sequences:
        sequence_dir = input_root / name
        if not (sequence_dir / "sensor_data").is_dir():
            print(f"[sthereo] {name}: not found under {input_root}, skipping")
            continue
        convert_sequence(sequence_dir, output_root, args)
    if args.lingbot_path:
        refine_depth(output_root, "legacy", args.lingbot_path)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common import (
    NS_PER_S,
    decode_image,
    decode_pointcloud_xyz,
    interpolate_pose,
    invert_transform,
    matrix_from_pose_message,
    nearest,
    nearest_rigid_transform,
    open_bag,
    project_points,
    refine_depth,
    repair_vivid,
    reproject_depth,
    save_pose_rows,
    scale_intrinsics,
    stamp_ns,
    undistort_image,
    write_json,
)

SOURCE = "https://visibilitydataset.github.io"
REQUEST_FORM = "https://forms.gle/o1boKS4LL6jzCR137"
CALIBRATION_URL = "https://urserver.kaist.ac.kr/publicdata/ViViD++/calibration/calibration_results.zip"

RGB_HW, THERMAL_HW = (480, 640), (512, 640)
RGB_TARGET_HW = (512, 640)

BAGS: dict[str, str] = {
    "indoor_robust_dark": "handheld_indoor/dark_robust",
    "indoor_aggresive_dark": "handheld_indoor/dark_aggresive",
    "indoor_unstable_dark": "handheld_indoor/dark_unstable",
    "indoor_robust_global": "handheld_indoor/global_robust",
    "indoor_aggresive_global": "handheld_indoor/global_aggressive",
    "indoor_unstable_global": "handheld_indoor/global_unstable",
    "indoor_robust_local": "handheld_indoor/local_robust",
    "indoor_aggresive_local": "handheld_indoor/local_aggressive",
    "indoor_unstable_local": "handheld_indoor/local_unstable",
    "indoor_robust_varying": "handheld_indoor/varying_robust",
    "outdoor_robust_day1": "handheld_outdoor/outdoor_robust_day1",
    "outdoor_robust_day2": "handheld_outdoor/outdoor_robust_day2",
    "outdoor_robust_night1": "handheld_outdoor/outdoor_robust_night1",
    "outdoor_robust_night2": "handheld_outdoor/outdoor_robust_night2",
}
POSE_TYPES = [
    "geometry_msgs/msg/PoseStamped",
    "geometry_msgs/msg/TransformStamped",
    "nav_msgs/msg/Odometry",
    "geometry_msgs/msg/PoseWithCovarianceStamped",
]
IMAGE_TYPES = ["sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"]


def fetch_calibration(root: Path) -> Path:
    extracted = root / "calibration_results"
    if (extracted / "handheld_results" / "camchain-therrgb.yaml").is_file():
        return extracted
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "calibration_results.zip"
    print(f"[vivid] downloading {CALIBRATION_URL}")
    urllib.request.urlretrieve(CALIBRATION_URL, archive)
    with zipfile.ZipFile(archive) as handle:
        for member in handle.namelist():
            if member.startswith("/") or ".." in Path(member).parts:
                raise SystemExit(f"refusing unsafe archive member {member!r}")
        handle.extractall(root)
    return extracted


def load_calibration(root: Path) -> dict:
    import yaml

    results = root / "handheld_results"
    required = [results / name for name in ("camchain-therrgb.yaml", "rgbgt.yaml", "rgblidar.yaml")]
    absent = [str(path) for path in required if not path.is_file()]
    if absent:
        raise SystemExit(f"ViViD++ calibration files missing: {absent}")
    chain = yaml.safe_load(required[0].read_text())
    calibration = {}
    for key, camera in (("thermal", chain["cam0"]), ("rgb", chain["cam1"])):
        fx, fy, cx, cy = camera["intrinsics"]
        calibration[f"K_{key}"] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        calibration[f"D_{key}"] = np.asarray(camera["distortion_coeffs"], dtype=np.float64)
    calibration["rgb_from_thermal"] = np.asarray(chain["cam1"]["T_cn_cnm1"], dtype=np.float64)
    ground_truth = yaml.safe_load(required[1].read_text())
    calibration["rgb_from_gt"] = np.asarray(ground_truth["cam0"]["T_cam_gt"], dtype=np.float64)
    calibration["dt_gt_ros"] = dict(ground_truth.get("dt_gt_ros") or {})
    lidar = yaml.safe_load(required[2].read_text())
    calibration["lidar_from_rgb"] = np.asarray(lidar["cam0"]["T_lidar_cam"], dtype=np.float64)
    return calibration


def gt_time_offset_s(scene: str, calibration: dict) -> float:
    stem = BAGS[scene].rsplit("/", 1)[-1]
    for key in (stem, stem.replace("aggresive", "aggressive")):
        if key in calibration["dt_gt_ros"]:
            return float(calibration["dt_gt_ros"][key])
    return 0.0


def resolve_topic(types: dict[str, str], override, wanted, include=(), exclude=(), label="topic") -> str:
    if override:
        if override not in types:
            raise SystemExit(f"{label} topic {override!r} is not in the bag; available: {sorted(types)}")
        return override
    suffixes = {name.split("/")[-1] for name in wanted}
    candidates = [topic for topic, message_type in types.items() if message_type.split("/")[-1] in suffixes]
    hinted = [topic for topic in candidates if any(hint in topic.lower() for hint in include)]
    candidates = hinted or candidates
    candidates = [topic for topic in candidates if not any(hint in topic.lower() for hint in exclude)]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit(f"no {label} topic of type {list(wanted)}; run --inspect")
    raise SystemExit(f"ambiguous {label} topic {sorted(candidates)}; pass --topic-*")


def read_pose_file(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    raw = np.loadtxt(path, ndmin=2)
    poses = []
    if raw.shape[1] == 8:
        for row in raw:
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(row[4:8]).as_matrix()
            matrix[:3, 3] = row[1:4]
            poses.append(matrix)
    elif raw.shape[1] in (13, 17):
        size = 3 if raw.shape[1] == 13 else 4
        for row in raw:
            matrix = np.eye(4)
            matrix[:size] = row[1:].reshape(size, 4)
            poses.append(matrix)
    else:
        raise SystemExit(f"{path}: {raw.shape[1]} columns; expected TUM (8) or 13/17")
    return (raw[:, 0] * NS_PER_S).astype(np.int64), poses


def relative_to_first(poses: list[np.ndarray]) -> list[np.ndarray]:
    world_from_first = invert_transform(poses[0])
    return [world_from_first @ pose for pose in poses]


def convert(args: argparse.Namespace, calibration: dict) -> int:
    scene = args.scene
    indoor = scene.startswith("indoor")
    reader = open_bag([Path(args.bag)])
    reader.open()
    try:
        types = {connection.topic: connection.msgtype for connection in reader.connections}
        if args.inspect:
            for topic in sorted(types):
                print(f"  {topic:50s} {types[topic]}")
            return 0

        topic_rgb = resolve_topic(types, args.topic_rgb, IMAGE_TYPES, ("rgb", "color"), ("depth", "thermal", "ir"), "RGB")
        topic_thermal = resolve_topic(types, args.topic_thermal, IMAGE_TYPES, ("thermal", "ther", "lwir"), (), "thermal")
        topic_depth = (
            resolve_topic(types, args.topic_depth, ["sensor_msgs/msg/Image"], ("depth",), (), "depth") if indoor else None
        )
        topic_lidar = (
            None
            if indoor
            else resolve_topic(
                types,
                args.topic_lidar,
                ["sensor_msgs/msg/PointCloud2"],
                ("points", "cloud", "velodyne", "os1", "lidar"),
                (),
                "LiDAR",
            )
        )

        def index(topic):
            stamps, payloads = [], []
            connections = [connection for connection in reader.connections if connection.topic == topic]
            for connection, _, raw in reader.messages(connections=connections):
                message = reader.deserialize(raw, connection.msgtype)
                stamps.append(stamp_ns(message.header))
                payloads.append(message)
            order = np.argsort(stamps)
            return np.asarray(stamps, dtype=np.int64)[order], [payloads[i] for i in order]

        thermal_stamps, thermal_messages = index(topic_thermal)
        depth_stamps, depth_messages = index(topic_depth) if topic_depth else (None, None)
        lidar_stamps, lidar_messages = index(topic_lidar) if topic_lidar else (None, None)

        if args.pose_file:
            gt_stamps, gt_poses = read_pose_file(Path(args.pose_file))
        else:
            topic_pose = resolve_topic(
                types,
                args.topic_pose,
                POSE_TYPES,
                ("gt", "mocap", "vrpn", "optitrack", "vicon", "pose", "odom"),
                (),
                "ground-truth pose",
            )
            stamps, messages = index(topic_pose)
            gt_stamps, gt_poses = stamps, [matrix_from_pose_message(message) for message in messages]

        k_rgb_native = calibration["K_rgb"]
        k_rgb = scale_intrinsics(k_rgb_native, RGB_HW, RGB_TARGET_HW)
        k_thermal = calibration["K_thermal"]
        rgb_from_thermal = nearest_rigid_transform(calibration["rgb_from_thermal"])
        gt_from_rgb = invert_transform(nearest_rigid_transform(calibration["rgb_from_gt"]))
        rgb_from_lidar = invert_transform(nearest_rigid_transform(calibration["lidar_from_rgb"]))
        thermal_from_rgb = invert_transform(rgb_from_thermal)

        pair_gap = int(args.max_pair_gap_ms * 1e6)
        pose_gap = int(args.max_pose_gap_ms * 1e6)
        offset_ns = int(round(gt_time_offset_s(scene, calibration) * NS_PER_S))
        print(f"[vivid] {scene}: dt_gt_ros = {offset_ns / NS_PER_S:+.3f} s")

        output_root = Path(args.output_root)
        out = output_root / scene
        if out.exists() and not args.overwrite:
            print(f"[vivid] {scene}: exists, skipping")
            return 0
        staging = output_root / f".{scene}.partial"
        if staging.exists():
            shutil.rmtree(staging)
        for sub in ("RGB", "Thermal", "Depth_RGB", "Depth_T"):
            (staging / sub).mkdir(parents=True, exist_ok=True)

        rejected = {"thermal_gap": 0, "depth_gap": 0, "pose_gap": 0, "empty_depth": 0}
        poses_rgb: list[np.ndarray] = []
        poses_rig_at_thermal: list[np.ndarray] = []

        connections = [connection for connection in reader.connections if connection.topic == topic_rgb]
        for position, (connection, _, raw) in enumerate(reader.messages(connections=connections)):
            if position % args.frame_stride:
                continue
            rgb_message = reader.deserialize(raw, connection.msgtype)
            rgb_stamp = stamp_ns(rgb_message.header)
            slot, gap = nearest(thermal_stamps, rgb_stamp)
            if abs(gap) > pair_gap:
                rejected["thermal_gap"] += 1
                continue
            thermal_stamp = int(thermal_stamps[slot])
            try:
                pose_rgb = interpolate_pose(gt_stamps, gt_poses, rgb_stamp + offset_ns, pose_gap) @ gt_from_rgb
                pose_rig_at_thermal = (
                    interpolate_pose(gt_stamps, gt_poses, thermal_stamp + offset_ns, pose_gap) @ gt_from_rgb
                )
            except ValueError:
                rejected["pose_gap"] += 1
                continue

            rgb = decode_image(rgb_message)
            if rgb.ndim == 2:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
            rgb = undistort_image(rgb, k_rgb_native, calibration["D_rgb"])
            thermal_raw = decode_image(thermal_messages[slot])
            if thermal_raw.ndim == 3:
                thermal_raw = thermal_raw[..., 0]
            thermal_raw = undistort_image(thermal_raw, k_thermal, calibration["D_thermal"])

            if indoor:
                slot_depth, gap_depth = nearest(depth_stamps, rgb_stamp)
                if abs(gap_depth) > pair_gap:
                    rejected["depth_gap"] += 1
                    continue
                depth = decode_image(depth_messages[slot_depth])
                depth_native = depth.astype(np.float32)
                if depth.dtype == np.uint16:
                    depth_native /= 1000.0
                depth_native[~np.isfinite(depth_native)] = 0.0
            else:
                slot_lidar, gap_lidar = nearest(lidar_stamps, rgb_stamp)
                if abs(gap_lidar) > pair_gap:
                    rejected["depth_gap"] += 1
                    continue
                depth_native = project_points(
                    decode_pointcloud_xyz(lidar_messages[slot_lidar]),
                    rgb_from_lidar,
                    k_rgb_native,
                    RGB_HW,
                    args.min_depth,
                    args.max_depth,
                )

            if float(np.mean(depth_native > 0)) < args.min_valid_fraction:
                rejected["empty_depth"] += 1
                continue
            depth_thermal = reproject_depth(
                depth_native, k_rgb_native, thermal_from_rgb, k_thermal, THERMAL_HW, args.min_depth, args.max_depth
            )

            stem = f"{len(poses_rgb) + 1:06d}"
            cv2.imwrite(
                str(staging / "RGB" / f"{stem}.png"),
                cv2.resize(rgb, (RGB_TARGET_HW[1], RGB_TARGET_HW[0]), interpolation=cv2.INTER_LINEAR),
            )
            cv2.imwrite(str(staging / "Thermal" / f"{stem}.png"), thermal_raw)
            np.save(staging / "Depth_RGB" / f"{stem}.npy", depth_native.astype(np.float32))
            np.save(staging / "Depth_T" / f"{stem}.npy", depth_thermal)
            poses_rgb.append(pose_rgb)
            poses_rig_at_thermal.append(pose_rig_at_thermal)
            if args.max_frames and len(poses_rgb) >= args.max_frames:
                break
    finally:
        reader.close()

    if not poses_rgb:
        shutil.rmtree(staging, ignore_errors=True)
        raise SystemExit(f"{scene}: no frame survived; rejected={rejected}")

    np.savetxt(staging / "cam_RGB.txt", k_rgb, fmt="%.18e")
    np.savetxt(staging / "cam_T.txt", k_thermal, fmt="%.18e")
    np.savetxt(staging / "Tr_T2RGB.txt", rgb_from_thermal, fmt="%.18e")
    save_pose_rows(staging / "poses_RGB.txt", relative_to_first(poses_rgb), "%.6e")
    save_pose_rows(staging / "poses_T.txt", relative_to_first(poses_rig_at_thermal), "%.6e")
    write_json(
        staging / "preprocess_metadata.json",
        {
            "source_dataset": "ViViD++",
            "source_bag": Path(args.bag).name,
            "scene": scene,
            "subset": "indoor" if indoor else "outdoor",
            "pose_convention": "c2w",
            "pose_origin": "each pose file is expressed relative to its own first row",
            "thermal_pose_frame": "RGB rig pose at the thermal timestamp; run repair_vivid_thermal_poses.py",
            "calibration_source": "ViViD++ calibration_results.zip (handheld_results)",
            "gt_time_offset_s": offset_ns / NS_PER_S,
            "depth_source": "RealSense aligned depth" if indoor else "LiDAR projection",
            "rejected": rejected,
            "emitted": len(poses_rgb),
        },
    )
    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    print(f"[vivid] {scene}: {len(poses_rgb)} frames, rejected={rejected}")
    return len(poses_rgb)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Convert the ViViD++ handheld rosbags ({SOURCE}) into the DarkVGGT scene layout."
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="holds handheld_indoor/<bag>.bag, handheld_outdoor/<bag>.bag and handheld_outdoor/pose/<bag>.txt",
    )
    parser.add_argument("--output-root", default="dataset/vivid")
    parser.add_argument("--scenes", nargs="*", choices=sorted(BAGS), help="default: all scenes")
    parser.add_argument("--lingbot-path", help="also densify the depth with LingBot-Depth")
    parser.add_argument("--topic-rgb")
    parser.add_argument("--topic-thermal")
    parser.add_argument("--topic-depth")
    parser.add_argument("--topic-lidar")
    parser.add_argument("--topic-pose")
    parser.add_argument("--inspect", action="store_true", help="list topics and exit")
    parser.add_argument("--max-pair-gap-ms", type=float, default=30.0)
    parser.add_argument("--max-pose-gap-ms", type=float, default=50.0)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--min-depth", type=float, default=0.2)
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--min-valid-fraction", type=float, default=0.001)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    calibration = {} if args.inspect else load_calibration(fetch_calibration(data_dir))
    for scene in args.scenes or list(BAGS):
        bag = data_dir / f"{BAGS[scene]}.bag"
        if not bag.is_file():
            raise SystemExit(f"{bag} not found. ViViD++ bags are distributed after the request form at {REQUEST_FORM}.")
        pose_file = None
        if scene.startswith("outdoor"):
            pose_file = data_dir / "handheld_outdoor" / "pose" / f"{Path(BAGS[scene]).name}.txt"
            if not pose_file.is_file():
                raise SystemExit(f"{pose_file} not found: put the outdoor trajectory of {scene} there.")
        convert(argparse.Namespace(**vars(args), bag=str(bag), scene=scene, pose_file=pose_file), calibration)
    if args.inspect:
        return
    if args.lingbot_path:
        refine_depth(Path(args.output_root), "legacy", args.lingbot_path)
    repair_vivid(Path(args.output_root), args.scenes or ())


if __name__ == "__main__":
    main()

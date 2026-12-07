from __future__ import annotations

import csv
import fcntl
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

PREPARATION_DIR = Path(__file__).resolve().parent


def refine_depth(data_root: Path, preset: str, lingbot_path: str, scenes_files: Sequence[str] = ()) -> None:
    command = [sys.executable, str(PREPARATION_DIR / "refine_depth.py"), "--preset", preset,
               "--data-root", str(data_root), "--lingbot-path", str(lingbot_path)]
    for scenes_file in scenes_files:
        command += ["--scenes-file", scenes_file]
    subprocess.run(command, check=True)


def repair_vivid(data_root: Path, scenes: Sequence[str] = ()) -> None:
    command = [sys.executable, str(PREPARATION_DIR / "repair_vivid_thermal_poses.py"), "--source-root", str(data_root)]
    if scenes:
        command += ["--scenes", *scenes]
    subprocess.run(command, check=True)

NS_PER_S = 1_000_000_000
HERE = Path(__file__).resolve().parent
SPLITS_DIR = HERE / "splits"
CALIB_DIR = HERE / "calib"
CANONICAL_DIRS = ("RGB", "Thermal", "Depth_RGB", "Depth_T")


def load_split(name: str) -> dict:
    return json.loads((SPLITS_DIR / f"{name}.json").read_text())


def read_scene_list(path: Path) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def write_json(path: Path, value: dict) -> None:
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text("".join(f"{line}\n" for line in lines))
    os.replace(temporary, path)


def acquire_scene_lock(output_root: Path, scene_name: str):
    lock_root = Path(output_root) / ".scene_locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    handle = (lock_root / f"{scene_name}.lock").open("a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    return handle


def open_bag(paths: Sequence[Path]):
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as error:
        raise SystemExit("reading ROS bags needs the pure-Python reader: pip install rosbags") from error
    return AnyReader([Path(path) for path in paths])


def stamp_ns(header) -> int:
    stamp = header.stamp
    seconds = int(getattr(stamp, "sec", getattr(stamp, "secs", 0)))
    nanoseconds = int(getattr(stamp, "nanosec", getattr(stamp, "nsecs", 0)))
    return seconds * NS_PER_S + nanoseconds


def matrix_from_quaternion_translation(quaternion_xyzw, translation_xyz) -> np.ndarray:
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    translation = np.asarray(translation_xyz, dtype=np.float64)
    if quaternion.shape != (4,) or translation.shape != (3,):
        raise ValueError(
            f"Expected quaternion (4,) and translation (3,), got {quaternion.shape} and {translation.shape}"
        )
    if not np.isfinite(quaternion).all() or not np.isfinite(translation).all():
        raise ValueError("Pose quaternion/translation contains non-finite values")
    quaternion_norm = float(np.linalg.norm(quaternion))
    if quaternion_norm < 1e-8 or abs(quaternion_norm - 1.0) > 0.05:
        raise ValueError(f"Invalid quaternion norm: {quaternion_norm:.8f}")
    quaternion /= quaternion_norm
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def matrix_from_pose(pose) -> np.ndarray:
    return matrix_from_quaternion_translation(
        (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
        (pose.position.x, pose.position.y, pose.position.z),
    )


def matrix_from_transform(transform) -> np.ndarray:
    return matrix_from_quaternion_translation(
        (transform.rotation.x, transform.rotation.y, transform.rotation.z, transform.rotation.w),
        (transform.translation.x, transform.translation.y, transform.translation.z),
    )


def matrix_from_pose_message(message) -> np.ndarray:
    pose = getattr(message, "pose", None)
    if pose is not None and hasattr(pose, "pose"):
        pose = pose.pose
    if pose is not None and hasattr(pose, "position"):
        return matrix_from_pose(pose)
    if hasattr(message, "transform"):
        return matrix_from_transform(message.transform)
    raise ValueError(f"unsupported pose message {type(message).__name__}")


def invert_transform(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def nearest_rigid_transform(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    u, _, vt = np.linalg.svd(matrix[:3, :3])
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = matrix[:3, 3]
    return result


def scale_intrinsics(intrinsics, source_hw, target_hw) -> np.ndarray:
    result = np.array(intrinsics, dtype=np.float64, copy=True)
    scale_x, scale_y = target_hw[1] / source_hw[1], target_hw[0] / source_hw[0]
    result[0, 0] *= scale_x
    result[0, 2] *= scale_x
    result[1, 1] *= scale_y
    result[1, 2] *= scale_y
    return result


class TransformGraph:
    def __init__(self) -> None:
        self._edges: dict[str, list[tuple[str, np.ndarray]]] = {}

    def add(self, parent: str, child: str, parent_from_child: np.ndarray) -> None:
        matrix = np.asarray(parent_from_child, dtype=np.float64)
        self._edges.setdefault(child, []).append((parent, matrix))
        self._edges.setdefault(parent, []).append((child, invert_transform(matrix)))

    def add_tf_message(self, message) -> None:
        for transform in message.transforms:
            self.add(
                transform.header.frame_id.lstrip("/"),
                transform.child_frame_id.lstrip("/"),
                matrix_from_transform(transform.transform),
            )

    def lookup(self, target: str, source: str) -> np.ndarray:
        target = target.lstrip("/")
        source = source.lstrip("/")
        if target == source:
            return np.eye(4, dtype=np.float64)
        queue: list[tuple[str, np.ndarray]] = [(source, np.eye(4, dtype=np.float64))]
        visited = {source}
        while queue:
            current, current_from_source = queue.pop(0)
            for neighbour, neighbour_from_current in self._edges.get(current, []):
                if neighbour in visited:
                    continue
                neighbour_from_source = neighbour_from_current @ current_from_source
                if neighbour == target:
                    return neighbour_from_source
                visited.add(neighbour)
                queue.append((neighbour, neighbour_from_source))
        raise KeyError(f"No TF path from {source!r} to {target!r}")

    def chain(self, edges) -> np.ndarray:
        result = np.eye(4, dtype=np.float64)
        for parent, child in edges:
            result = result @ self.lookup(parent, child)
        return result


@dataclass(frozen=True)
class TimedTransform:
    timestamp_ns: int
    world_from_body: np.ndarray


def unique_sorted(items: list[TimedTransform]) -> list[TimedTransform]:
    items = sorted(items, key=lambda item: item.timestamp_ns)
    unique: list[TimedTransform] = []
    for item in items:
        if not unique or item.timestamp_ns > unique[-1].timestamp_ns:
            unique.append(item)
    return unique


class TransformInterpolator:
    def __init__(self, transforms: Sequence[TimedTransform], max_gap_ns: int):
        if len(transforms) < 2:
            raise ValueError("Need at least two timed transforms")
        self.times = np.asarray([item.timestamp_ns for item in transforms], dtype=np.int64)
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("Pose timestamps must be strictly increasing")
        matrices = np.stack([item.world_from_body for item in transforms]).astype(np.float64)
        self.first = matrices[0].copy()
        self.last = matrices[-1].copy()
        self.translations = matrices[:, :3, 3]
        self.quaternions = Rotation.from_matrix(matrices[:, :3, :3]).as_quat()
        for index in range(1, len(self.quaternions)):
            if np.dot(self.quaternions[index - 1], self.quaternions[index]) < 0.0:
                self.quaternions[index] *= -1.0
        self.max_gap_ns = int(max_gap_ns)

    def at_many(self, timestamps_ns) -> np.ndarray:
        queries = np.asarray(timestamps_ns, dtype=np.int64).reshape(-1)
        if not len(queries):
            return np.empty((0, 4, 4), dtype=np.float64)
        before = queries <= self.times[0]
        after = queries >= self.times[-1]
        if np.any(self.times[0] - queries[before] > self.max_gap_ns):
            raise ValueError("Target precedes pose stream by more than max_gap")
        if np.any(queries[after] - self.times[-1] > self.max_gap_ns):
            raise ValueError("Target follows pose stream by more than max_gap")

        right = np.searchsorted(self.times, queries, side="left")
        right = np.clip(right, 1, len(self.times) - 1)
        left = right - 1
        interior = ~(before | after)
        left_gap = queries - self.times[left]
        right_gap = self.times[right] - queries
        exact_sample = (left_gap == 0) | (right_gap == 0)
        bracket_valid = exact_sample | ((self.times[right] - self.times[left]) <= self.max_gap_ns)
        if np.any(interior & ~bracket_valid):
            raise ValueError("Pose interpolation bracket crosses a tracking gap")
        span = (self.times[right] - self.times[left]).astype(np.float64)
        alpha = (queries - self.times[left]).astype(np.float64) / span
        alpha = np.clip(alpha, 0.0, 1.0)

        translation = (1.0 - alpha[:, None]) * self.translations[left] + alpha[:, None] * self.translations[right]
        q0 = self.quaternions[left]
        q1 = self.quaternions[right].copy()
        dot = np.sum(q0 * q1, axis=1)
        flip = dot < 0.0
        q1[flip] *= -1.0
        dot = np.clip(np.abs(dot), 0.0, 1.0)
        theta = np.arccos(dot)
        sin_theta = np.sin(theta)
        near = sin_theta < 1e-8
        weight0 = np.empty_like(alpha)
        weight1 = np.empty_like(alpha)
        weight0[~near] = np.sin((1.0 - alpha[~near]) * theta[~near]) / sin_theta[~near]
        weight1[~near] = np.sin(alpha[~near] * theta[~near]) / sin_theta[~near]
        weight0[near] = 1.0 - alpha[near]
        weight1[near] = alpha[near]
        quaternion = weight0[:, None] * q0 + weight1[:, None] * q1
        quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)

        result = np.repeat(np.eye(4, dtype=np.float64)[None], len(queries), axis=0)
        result[:, :3, :3] = Rotation.from_quat(quaternion).as_matrix()
        result[:, :3, 3] = translation
        result[before] = self.first
        result[after] = self.last
        return result

    def __call__(self, timestamp_ns: int) -> np.ndarray:
        return self.at_many([timestamp_ns])[0]


def nearest(stamps: np.ndarray, target: int) -> tuple[int, int]:
    index = int(np.searchsorted(stamps, target))
    best, offset = None, None
    for candidate in sorted({max(0, index - 1), min(index, stamps.size - 1)}):
        delta = int(stamps[candidate]) - target
        if offset is None or abs(delta) < abs(offset):
            best, offset = candidate, delta
    return best, offset


def interpolate_pose(stamps: np.ndarray, poses: list[np.ndarray], target: int, max_gap_ns: int) -> np.ndarray:
    index = int(np.searchsorted(stamps, target))
    if index == 0 or index == stamps.size:
        edge = 0 if index == 0 else -1
        if abs(int(stamps[edge]) - target) > max_gap_ns:
            raise ValueError("outside the trajectory")
        return poses[edge].copy()
    left, right = index - 1, index
    span = int(stamps[right]) - int(stamps[left])
    if span <= 0:
        raise ValueError("pose stamps must increase")
    if min(target - int(stamps[left]), int(stamps[right]) - target) > max_gap_ns:
        raise ValueError("nearest keyframe too far")
    alpha = (target - int(stamps[left])) / float(span)
    first, second = poses[left], poses[right]
    result = np.eye(4)
    result[:3, 3] = (1 - alpha) * first[:3, 3] + alpha * second[:3, 3]
    result[:3, :3] = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([first[:3, :3], second[:3, :3]])))(
        [alpha]
    ).as_matrix()[0]
    return result


IMAGE_ENCODINGS = {
    "mono8": (np.uint8, 1),
    "8uc1": (np.uint8, 1),
    "mono16": (np.uint16, 1),
    "16uc1": (np.uint16, 1),
    "32fc1": (np.float32, 1),
    "bgr8": (np.uint8, 3),
    "rgb8": (np.uint8, 3),
    "8uc3": (np.uint8, 3),
    "bgra8": (np.uint8, 4),
    "rgba8": (np.uint8, 4),
    "bayer_rggb8": (np.uint8, 1),
    "bayer_bggr8": (np.uint8, 1),
    "bayer_gbrg8": (np.uint8, 1),
    "bayer_grbg8": (np.uint8, 1),
}
BAYER_CONVERSIONS = {
    "bayer_rggb8": cv2.COLOR_BayerBG2BGR,
    "bayer_bggr8": cv2.COLOR_BayerRG2BGR,
    "bayer_gbrg8": cv2.COLOR_BayerGR2BGR,
    "bayer_grbg8": cv2.COLOR_BayerGB2BGR,
}


def decode_image(message) -> np.ndarray:
    if hasattr(message, "format"):
        image = cv2.imdecode(np.asarray(message.data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"cannot decode compressed image ({message.format!r})")
        return image
    encoding = message.encoding.lower()
    if encoding not in IMAGE_ENCODINGS:
        raise ValueError(f"Unsupported sensor_msgs/Image encoding: {message.encoding!r}")
    dtype, channels = IMAGE_ENCODINGS[encoding]
    dtype = np.dtype(dtype).newbyteorder(">" if bool(message.is_bigendian) else "<")
    row_items = int(message.step) // dtype.itemsize
    raw = np.frombuffer(np.asarray(message.data, dtype=np.uint8), dtype=dtype)
    rows = raw[: int(message.height) * row_items].reshape(int(message.height), row_items)
    useful = rows[:, : int(message.width) * channels]
    if channels == 1:
        image = useful.reshape(int(message.height), int(message.width)).copy()
        return cv2.cvtColor(image, BAYER_CONVERSIONS[encoding]) if encoding in BAYER_CONVERSIONS else image
    image = useful.reshape(int(message.height), int(message.width), channels).copy()
    if encoding == "rgb8":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif encoding == "rgba8":
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    return image


def decode_pointcloud_xyz(message) -> np.ndarray:
    types = {1: np.int8, 2: np.uint8, 3: np.int16, 4: np.uint16, 5: np.int32, 6: np.uint32, 7: np.float32, 8: np.float64}
    fields = {field.name: field for field in message.fields}
    if {"x", "y", "z"} - fields.keys():
        raise ValueError("PointCloud2 without xyz fields")
    order = ">" if bool(message.is_bigendian) else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [np.dtype(types[fields[name].datatype]).newbyteorder(order) for name in "xyz"],
            "offsets": [fields[name].offset for name in "xyz"],
            "itemsize": int(message.point_step),
        }
    )
    count = int(message.width) * int(message.height)
    points = np.frombuffer(np.asarray(message.data, dtype=np.uint8), dtype=dtype, count=count)
    xyz = np.column_stack([points["x"], points["y"], points["z"]]).astype(np.float64)
    return xyz[np.isfinite(xyz).all(1)]


def undistort_image(image: np.ndarray, intrinsics: np.ndarray, distortion) -> np.ndarray:
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if distortion.size == 0 or np.max(np.abs(distortion)) < 1e-12:
        return image
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    return cv2.undistort(image, intrinsics, distortion, None, intrinsics)


def undistort_depth(depth: np.ndarray, intrinsics: np.ndarray, distortion) -> np.ndarray:
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if distortion.size == 0 or np.max(np.abs(distortion)) < 1e-12:
        return depth
    height, width = depth.shape[:2]
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    map_x, map_y = cv2.initUndistortRectifyMap(intrinsics, distortion, None, intrinsics, (width, height), cv2.CV_32FC1)
    return cv2.remap(depth, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def project_points(points, target_from_source, intrinsics, hw, min_depth: float, max_depth: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    height, width = hw
    if points.size == 0:
        return np.zeros((height, width), dtype=np.float32)
    moved = points @ target_from_source[:3, :3].T + target_from_source[:3, 3]
    keep = np.isfinite(moved).all(axis=1) & (moved[:, 2] > min_depth) & (moved[:, 2] < max_depth)
    moved = moved[keep]
    if moved.size == 0:
        return np.zeros((height, width), dtype=np.float32)
    projected = moved @ np.asarray(intrinsics, dtype=np.float64).T
    u = np.rint(projected[:, 0] / projected[:, 2]).astype(np.int64)
    v = np.rint(projected[:, 1] / projected[:, 2]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    flat = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(flat, v[inside] * width + u[inside], moved[inside, 2].astype(np.float32))
    flat[~np.isfinite(flat)] = 0.0
    return flat.reshape(height, width)


def reproject_depth(depth, source_intrinsics, target_from_source, target_intrinsics, target_hw, min_depth, max_depth):
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    v, u = np.nonzero(valid)
    if not len(u):
        return np.zeros(target_hw, dtype=np.float32)
    z = depth[v, u].astype(np.float64)
    pixels = np.column_stack([u, v, np.ones_like(u)])
    points = (pixels @ np.linalg.inv(np.asarray(source_intrinsics, dtype=np.float64)).T) * z[:, None]
    return project_points(points, target_from_source, target_intrinsics, target_hw, min_depth, max_depth)


def save_depth_npz(path_without_suffix: Path, depth: np.ndarray) -> None:
    np.savez_compressed(Path(path_without_suffix).with_suffix(".npz"), np.asarray(depth, np.float32))


def load_depth(path_without_suffix: Path) -> np.ndarray | None:
    path_without_suffix = Path(path_without_suffix)
    for suffix in (".npy", ".npz"):
        path = path_without_suffix.with_suffix(suffix)
        if not path.is_file():
            continue
        if suffix == ".npz":
            with np.load(path) as archive:
                if not archive.files:
                    raise ValueError(f"Empty depth archive: {path}")
                return np.asarray(archive[archive.files[0]])
        return np.asarray(np.load(path))
    return None


def depth_stems(directory: Path) -> set[str]:
    return {
        path.stem
        for pattern in ("*.npy", "*.npz")
        for path in Path(directory).glob(pattern)
        if not path.name.startswith(".")
    }


def save_pose_rows(path: Path, poses: Sequence[np.ndarray], fmt: str) -> None:
    np.savetxt(path, np.stack([np.asarray(pose)[:3].reshape(-1) for pose in poses]), fmt=fmt)


def write_frame_map(scene_dir: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    with (Path(scene_dir) / "frame_map.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


class DarknessSampler:
    def __init__(self, capacity: int = 64, seed: int = 0) -> None:
        self.capacity = int(capacity)
        self._rng = random.Random(seed)
        self._seen = 0
        self.samples: list[np.ndarray] = []

    def offer(self, image: np.ndarray) -> None:
        self._seen += 1
        if len(self.samples) < self.capacity:
            self.samples.append(image)
            return
        index = self._rng.randrange(self._seen)
        if index < self.capacity:
            self.samples[index] = image


def darkness_statistics(images_bgr: Sequence[np.ndarray]) -> dict[str, float]:
    if not images_bgr:
        return {}
    medians, low_fractions, clipped_fractions = [], [], []
    for image in images_bgr:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        medians.append(float(np.median(gray)))
        low_fractions.append(float(np.mean(gray < 0.1)))
        clipped_fractions.append(float(np.mean(gray <= 1.0 / 255.0)))
    return {
        "rgb_luminance_median": float(np.median(medians)),
        "rgb_dark_pixel_fraction": float(np.mean(low_fractions)),
        "rgb_black_clip_fraction": float(np.mean(clipped_fractions)),
    }


def rigid_transform_error(matrix: np.ndarray) -> dict[str, float]:
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    return {
        "orthogonality_max_abs": float(np.max(np.abs(rotation.T @ rotation - np.eye(3)))),
        "determinant_error": float(abs(np.linalg.det(rotation) - 1.0)),
    }


def validate_scene(scene_dir: Path, min_frames: int = 8) -> dict:
    scene_dir = Path(scene_dir)
    metadata_path = scene_dir / "preprocess_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    rgb_pose_name = str(metadata.get("rgb_pose_file", "poses_RGB.txt"))
    thermal_pose_name = str(metadata.get("thermal_pose_file", "poses_T.txt"))
    if Path(rgb_pose_name).name != rgb_pose_name or Path(thermal_pose_name).name != thermal_pose_name:
        raise ValueError("Pose metadata must name files inside the scene directory")
    dynamic_thermal_to_rgb = bool(metadata.get("dynamic_thermal_to_rgb", False))
    rgb_depth_name = str(metadata.get("rgb_raw_depth_dir", "Depth_RGB"))
    thermal_depth_name = str(metadata.get("thermal_raw_depth_dir", "Depth_T"))
    if Path(rgb_depth_name).name != rgb_depth_name or Path(thermal_depth_name).name != thermal_depth_name:
        raise ValueError("Raw-depth metadata must name directories inside the scene")
    directories = {
        "RGB": ("RGB", ".png"),
        "Thermal": ("Thermal", ".png"),
        "Depth_RGB": (rgb_depth_name, None),
        "Depth_T": (thermal_depth_name, None),
    }
    stems_by_dir: dict[str, set[str]] = {}
    for directory, (disk_name, suffix) in directories.items():
        root = scene_dir / disk_name
        if not root.is_dir():
            raise ValueError(f"Missing directory: {root}")
        if suffix:
            stems_by_dir[directory] = {path.stem for path in root.glob(f"*{suffix}") if not path.name.startswith(".")}
        else:
            stems_by_dir[directory] = depth_stems(root)
    image_stems = stems_by_dir["RGB"]
    if stems_by_dir["Thermal"] != image_stems:
        raise ValueError(f"RGB/T image stem mismatch: RGB={len(image_stems)} Thermal={len(stems_by_dir['Thermal'])}")
    excluded = {str(stem) for stem in metadata.get("geometry_excluded_frames", [])}
    unknown_excluded = excluded - image_stems
    if unknown_excluded:
        raise ValueError(f"geometry_excluded_frames contains unknown frame ids: {sorted(unknown_excluded)[:5]}")
    expected_geometry = image_stems - excluded
    if len(expected_geometry) < min_frames:
        raise ValueError(f"Only {len(expected_geometry)} geometry-valid frames in {scene_dir}; need {min_frames}")
    for name in ("Depth_RGB", "Depth_T"):
        if stems_by_dir[name] != expected_geometry:
            missing = expected_geometry - stems_by_dir[name]
            extra = stems_by_dir[name] - expected_geometry
            raise ValueError(
                f"{name} stem mismatch: expected={len(expected_geometry)} actual={len(stems_by_dir[name])} "
                f"missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}"
            )

    ordered_images = sorted(image_stems, key=int)
    ordered = sorted(expected_geometry, key=int)
    pose_index = {stem: index for index, stem in enumerate(ordered_images)}
    rgb_poses = np.loadtxt(scene_dir / rgb_pose_name).reshape(-1, 3, 4)
    thermal_poses = np.loadtxt(scene_dir / thermal_pose_name).reshape(-1, 3, 4)
    if not np.isfinite(rgb_poses).all() or not np.isfinite(thermal_poses).all():
        raise ValueError("Camera poses contain non-finite values")
    if len(rgb_poses) != len(ordered_images) or len(thermal_poses) != len(ordered_images):
        raise ValueError(
            f"Pose/frame mismatch: frames={len(ordered_images)} rgb={len(rgb_poses)} thermal={len(thermal_poses)}"
        )
    k_rgb = np.loadtxt(scene_dir / "cam_RGB.txt").reshape(3, 3)
    k_thermal = np.loadtxt(scene_dir / "cam_T.txt").reshape(3, 3)
    thermal_to_rgb = np.loadtxt(scene_dir / "Tr_T2RGB.txt").reshape(4, 4)
    if not all(np.isfinite(value).all() for value in (k_rgb, k_thermal, thermal_to_rgb)):
        raise ValueError("Camera calibration contains non-finite values")
    if min(k_rgb[0, 0], k_rgb[1, 1], k_thermal[0, 0], k_thermal[1, 1]) <= 0:
        raise ValueError("Camera focal lengths must be positive")
    if not np.allclose(k_rgb[2], [0.0, 0.0, 1.0], atol=1e-6) or not np.allclose(k_thermal[2], [0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("Camera intrinsics do not follow the OpenCV pinhole layout")

    all_rotations = np.concatenate((rgb_poses[:, :3, :3], thermal_poses[:, :3, :3]), axis=0)
    gram = np.swapaxes(all_rotations, -1, -2) @ all_rotations
    pose_orthogonality_max_abs = float(np.max(np.abs(gram - np.eye(3, dtype=np.float64))))
    pose_determinant_error_max = float(np.max(np.abs(np.linalg.det(all_rotations) - 1.0)))

    calibration_error = rigid_transform_error(thermal_to_rgb)
    if not np.allclose(thermal_to_rgb[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("Tr_T2RGB.txt has an invalid homogeneous bottom row")
    if calibration_error["orthogonality_max_abs"] > 1e-5 or calibration_error["determinant_error"] > 1e-5:
        raise ValueError(f"Tr_T2RGB.txt is not a rigid transform: {calibration_error}")

    relation_errors, translation_deviation, rotation_deviation_deg = [], [], []
    valid_rgb, valid_thermal = [], []
    for index in np.linspace(0, len(ordered) - 1, min(16, len(ordered)), dtype=int):
        stem = ordered[index]
        camera_index = pose_index[stem]
        rgb = cv2.imread(str(scene_dir / "RGB" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        thermal = cv2.imread(str(scene_dir / "Thermal" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if rgb is None or thermal is None:
            raise ValueError(f"Unreadable image at frame {stem}")
        depth_rgb = load_depth(scene_dir / rgb_depth_name / stem)
        depth_thermal = load_depth(scene_dir / thermal_depth_name / stem)
        if depth_rgb is None or depth_thermal is None:
            raise ValueError(f"Missing depth for frame {stem}")
        if not np.isfinite(depth_rgb).all() or not np.isfinite(depth_thermal).all():
            raise ValueError(f"Non-finite raw depth at frame {stem}")
        if np.any(depth_rgb < 0) or np.any(depth_thermal < 0):
            raise ValueError(f"Negative raw depth at frame {stem}")
        if depth_rgb.shape != rgb.shape[:2] or depth_thermal.shape != thermal.shape[:2]:
            raise ValueError(
                f"Native depth/image shape mismatch at {stem}: RGB {depth_rgb.shape}/{rgb.shape[:2]}, "
                f"T {depth_thermal.shape}/{thermal.shape[:2]}"
            )
        valid_rgb.append(float(np.mean(np.isfinite(depth_rgb) & (depth_rgb > 0))))
        valid_thermal.append(float(np.mean(np.isfinite(depth_thermal) & (depth_thermal > 0))))
        rgb_pose = np.eye(4)
        thermal_pose = np.eye(4)
        rgb_pose[:3] = rgb_poses[camera_index]
        thermal_pose[:3] = thermal_poses[camera_index]
        inferred = rgb_pose @ invert_transform(thermal_pose)
        relation_errors.append(float(np.max(np.abs(inferred - thermal_to_rgb))))
        relation_delta = inferred @ invert_transform(thermal_to_rgb)
        translation_deviation.append(float(np.linalg.norm(relation_delta[:3, 3])))
        cosine = np.clip((np.trace(relation_delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
        rotation_deviation_deg.append(float(np.degrees(np.arccos(cosine))))
    report = {
        "scene": scene_dir.name,
        "num_frames": len(ordered),
        "num_image_frames": len(ordered_images),
        "num_geometry_excluded_frames": len(excluded),
        "depth_rgb_valid_fraction_mean": float(np.mean(valid_rgb)),
        "depth_thermal_valid_fraction_mean": float(np.mean(valid_thermal)),
        "rgb_raw_depth_dir": rgb_depth_name,
        "thermal_raw_depth_dir": thermal_depth_name,
        "dynamic_thermal_to_rgb": dynamic_thermal_to_rgb,
        "thermal_to_rgb_pose_consistency_max_abs": float(max(relation_errors)),
        "thermal_to_rgb_static_deviation_translation_m_max": float(max(translation_deviation)),
        "thermal_to_rgb_static_deviation_rotation_deg_max": float(max(rotation_deviation_deg)),
        "pose_orthogonality_max_abs": pose_orthogonality_max_abs,
        "pose_determinant_error_max": pose_determinant_error_max,
    }
    if not dynamic_thermal_to_rgb and report["thermal_to_rgb_pose_consistency_max_abs"] > 5e-4:
        raise ValueError(f"Thermal/RGB pose convention mismatch: {report}")
    if report["pose_orthogonality_max_abs"] > 1e-4 or report["pose_determinant_error_max"] > 1e-4:
        raise ValueError(f"Non-rigid camera poses: {report}")
    return report

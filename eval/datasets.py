import glob
import json
import os

import cv2
import numpy as np


NUM_FRAMES = 10
WINDOW_LENGTH = 50
MAX_WINDOWS_PER_SCENE = 30
STHEREO_TRIM_RATIO = 0.05
DARK3R_FRAME_STRIDE = 20

VIVID_SCENES = ("indoor_aggresive_dark", "indoor_unstable_dark", "outdoor_robust_night2")
STHEREO_SCENES = ("kaist_evening", "valley_evening")
DARK3R_HELDOUT_SCENES = ("dark_chapel", "dark_kitchen")
DARK3R_ZERO_SHOT_SCENES = (
    "dark_chapel", "dark_kitchen", "dark_fireplace", "dark_quad", "dark_university_college",
)
OBV_HANDHELD_MANIFEST = "_test_obv_handheld_scenes.txt"

BENCHMARKS = {
    "vivid": "ViViD",
    "sthereo": "STheReO",
    "obv_handheld": "OBVHandheld",
    "dark3r": "Dark3R",
    "dark3r_zero_shot": "Dark3R",
}
ROOT_KEYS = {"dark3r_zero_shot": "dark3r"}
# Every dataset is read from dataset/<name> in the repository root (the layout of training/dataset_preparation)
DATA_DIR = "dataset"
FRAMES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames")


def linspace_offsets(length, num_frames=NUM_FRAMES):
    """``num_frames`` evenly spaced offsets round(i * (length - 1) / (num_frames - 1)), without duplicates."""
    if num_frames == 1:
        return [length // 2]
    return sorted({int(round(i * (length - 1) / (num_frames - 1))) for i in range(num_frames)})


def strided_windows(total_frames, window_length=WINDOW_LENGTH, num_frames=NUM_FRAMES):
    """
    Cut a scene into consecutive, non-overlapping blocks of ``window_length`` frames (an incomplete tail is
    dropped) and pick ``num_frames`` evenly spaced frames from each block.

    Returns:
        List of windows, each a list of frame positions.
    """
    if window_length < num_frames:
        return []
    offsets = linspace_offsets(window_length, num_frames)
    return [
        [start + o for o in offsets]
        for start in range(0, total_frames - window_length + 1, window_length)
    ]


def cap_windows(windows, max_windows=MAX_WINDOWS_PER_SCENE):
    """Keep at most ``max_windows`` evenly spaced windows."""
    n = len(windows)
    if n <= max_windows:
        return windows
    return [windows[i] for i in linspace_offsets(n, max_windows)]


def full_scene_offsets(total_frames, num_frames=NUM_FRAMES):
    """``num_frames`` evenly spaced frame positions over the whole scene, or None if it is shorter."""
    if total_frames < num_frames:
        return None
    return linspace_offsets(total_frames, num_frames)


def orthonormalize_poses(poses_34):
    """Project the rotations of poses [N, 3, 4] onto SO(3); raises if a rotation is too far from SO(3)."""
    poses_34 = np.asarray(poses_34, dtype=np.float64)
    if poses_34.ndim != 3 or poses_34.shape[1:] != (3, 4):
        raise ValueError(f"Expected (N,3,4) poses, got {poses_34.shape}")
    rotations = poses_34[:, :3, :3]
    gram_error = float(np.max(np.abs(np.swapaxes(rotations, 1, 2) @ rotations - np.eye(3, dtype=np.float64))))
    determinants = np.linalg.det(rotations)
    if (
        not np.isfinite(gram_error)
        or not np.isfinite(determinants).all()
        or gram_error > 5e-2
        or float(np.min(determinants)) < 0.5
    ):
        raise ValueError(
            "Pose rotation corruption is too large for numerical SO(3) repair: "
            f"gram={gram_error:.3e}, det=[{float(np.min(determinants)):.6f},{float(np.max(determinants)):.6f}]"
        )
    u, _, vt = np.linalg.svd(rotations)
    projected = u @ vt
    negative = np.linalg.det(projected) < 0
    if np.any(negative):
        u = u.copy()
        u[negative, :, -1] *= -1.0
        projected = u @ vt
    result = poses_34.copy()
    result[:, :3, :3] = projected
    return result


def load_pose_file(path):
    data = np.atleast_2d(np.loadtxt(path))
    return orthonormalize_poses(data.reshape(-1, 3, 4).astype(np.float64))


def to_homogeneous(pose_34):
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :] = pose_34
    return mat


def read_calibration(scene_dir, rgb_paths, thermal_paths):
    """
    Read the RGB-T calibration of a scene.

    Returns:
        Dict with ``rgb_intrinsics`` and ``thermal_intrinsics`` [3, 3], ``thermal_to_rgb`` [4, 4] (from
        cam_RGB.txt, cam_T.txt and Tr_T2RGB.txt) and the source image sizes ``rgb_source_hw`` and
        ``thermal_source_hw`` of the window, or None if any of them is missing or malformed.
    """
    paths = {
        "rgb_intrinsics": os.path.join(scene_dir, "cam_RGB.txt"),
        "thermal_intrinsics": os.path.join(scene_dir, "cam_T.txt"),
        "thermal_to_rgb": os.path.join(scene_dir, "Tr_T2RGB.txt"),
    }
    if not all(os.path.isfile(path) for path in paths.values()):
        return None
    try:
        calibration = {key: np.loadtxt(path).astype(np.float32) for key, path in paths.items()}
        if calibration["rgb_intrinsics"].shape != (3, 3):
            return None
        if calibration["thermal_intrinsics"].shape != (3, 3):
            return None
        if calibration["thermal_to_rgb"].shape != (4, 4):
            return None

        def first_hw(candidates):
            for candidate in candidates or []:
                if candidate and os.path.isfile(candidate):
                    image = cv2.imread(candidate, cv2.IMREAD_UNCHANGED)
                    if image is not None:
                        return tuple(int(value) for value in image.shape[:2])
            return None

        calibration["rgb_source_hw"] = first_hw(rgb_paths)
        calibration["thermal_source_hw"] = first_hw(thermal_paths)
        if calibration["rgb_source_hw"] is None or calibration["thermal_source_hw"] is None:
            return None
        return calibration
    except (OSError, ValueError):
        return None


def read_metadata(scene_dir):
    path = os.path.join(scene_dir, "preprocess_metadata.json")
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _stem(path):
    return int(os.path.splitext(os.path.basename(path))[0])


def _existing_or_none(path):
    return path if os.path.exists(path) else None


def _depth_path(depth_dir, index):
    for extension in (".npy", ".npz"):
        path = os.path.join(depth_dir, f"{index:06d}{extension}")
        if os.path.exists(path):
            return path
    return None


def _safe_name(metadata, key, default):
    value = str(metadata.get(key, default))
    if os.path.basename(value) != value:
        raise RuntimeError(f"Unsafe {key} in preprocess_metadata.json: {value}")
    return value


def _check_raw_depth_provenance(depth_dir):
    """Raise unless the provenance file of ``depth_dir`` records raw sensor depth (no learned completion)."""
    for name in ("_raw_deskew_provenance.json", "_raw_motion_compensation.json"):
        path = os.path.join(depth_dir, name)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as handle:
                if json.load(handle).get("learned_completion") is False:
                    return
            break
    raise RuntimeError(f"Sidecar depth lacks verifiable raw-sensor provenance: {depth_dir}")


def load_rgbt_scene(
    scene_dir,
    dataset,
    poses_are_c2w,
    trim_ratio=0.0,
    dynamic_default=False,
    short_scene_fallback=False,
):
    """
    Build the evaluation windows of an RGB-T scene in the training layout.

    Frame k of the sorted RGB listing uses row k of the pose files. Frames listed as
    ``geometry_excluded_frames`` in preprocess_metadata.json are dropped, and windows are built with
    strided_windows and cap_windows. With ``dynamic_thermal_to_rgb``, the thermal-to-RGB transform of every frame
    is derived from the RGB and thermal poses.

    Args:
        scene_dir: Scene directory.
        dataset: Dataset name stored in the windows.
        poses_are_c2w: Whether the pose files store camera-to-world (else world-to-camera) poses.
        trim_ratio: Fraction of frames dropped at each end of the scene.
        dynamic_default: ``dynamic_thermal_to_rgb`` when the metadata does not set it.
        short_scene_fallback: Use one window spread over the scene if it is too short for a block.

    Returns:
        Dict with ``dataset``, ``scene``, ``num_frames`` and ``windows``, or None if the scene has no frames.
        Each window holds the RGB, thermal and depth paths, camera-to-world ground-truth poses [S, 4, 4] and
        the calibration (see read_calibration).
    """
    scene = os.path.basename(os.path.normpath(scene_dir))
    metadata = read_metadata(scene_dir)
    complete_rgb = sorted(glob.glob(os.path.join(scene_dir, "RGB", "*.png")))
    if not complete_rgb:
        return None
    complete_indices = [_stem(path) for path in complete_rgb]
    pose_row = {index: row for row, index in enumerate(complete_indices)}

    n_trim = int(len(complete_rgb) * trim_ratio)
    all_rgb = complete_rgb[n_trim:-n_trim] if n_trim > 0 else list(complete_rgb)
    excluded = {int(stem) for stem in metadata.get("geometry_excluded_frames", [])}
    unknown = excluded - set(complete_indices)
    if unknown:
        raise RuntimeError(f"[{dataset}:{scene}] geometry_excluded_frames has unknown ids: {sorted(unknown)[:5]}")
    all_rgb = [path for path in all_rgb if _stem(path) not in excluded]
    if not all_rgb:
        return None
    all_indices = [_stem(path) for path in all_rgb]

    rgb_pose_file = _safe_name(metadata, "rgb_pose_file", "poses_RGB.txt")
    thermal_pose_file = _safe_name(metadata, "thermal_pose_file", "poses_T.txt")
    depth_dir_name = _safe_name(metadata, "rgb_raw_depth_dir", "Depth_RGB")
    depth_dir = os.path.join(scene_dir, depth_dir_name)
    if depth_dir_name != "Depth_RGB":
        _check_raw_depth_provenance(depth_dir)
    dynamic_transform = bool(metadata.get("dynamic_thermal_to_rgb", dynamic_default))

    poses_path = os.path.join(scene_dir, rgb_pose_file)
    poses_34 = load_pose_file(poses_path) if os.path.exists(poses_path) else None
    thermal_poses_34 = None
    if dynamic_transform:
        thermal_pose_path = os.path.join(scene_dir, thermal_pose_file)
        if not os.path.isfile(thermal_pose_path):
            raise RuntimeError(f"Dynamic calibration requires {thermal_pose_path}")
        thermal_poses_34 = load_pose_file(thermal_pose_path)
        if poses_34 is None or len(thermal_poses_34) != len(poses_34):
            raise RuntimeError(f"RGB/T pose count mismatch for dynamic calibration in {scene_dir}")

    windows = cap_windows(strided_windows(len(all_rgb)))
    if short_scene_fallback and not windows and len(all_rgb) >= NUM_FRAMES:
        windows = [full_scene_offsets(len(all_rgb))]

    scene_windows = []
    for window_id, selection in enumerate(windows):
        rgb_paths = [all_rgb[i] for i in selection]
        indices = [all_indices[i] for i in selection]

        poses = None
        rgb_w2c, thermal_w2c = [], []
        if poses_34 is not None:
            poses = []
            for index in indices:
                mat = to_homogeneous(poses_34[pose_row[index]])
                if poses_are_c2w:
                    poses.append(mat)
                    rgb_w2c.append(np.linalg.inv(mat))
                else:
                    poses.append(np.linalg.inv(mat))
                    rgb_w2c.append(mat)
                if thermal_poses_34 is not None:
                    thermal_mat = to_homogeneous(thermal_poses_34[pose_row[index]])
                    thermal_w2c.append(np.linalg.inv(thermal_mat) if poses_are_c2w else thermal_mat)
            poses = np.array(poses)

        thermal_paths = [_existing_or_none(os.path.join(scene_dir, "Thermal", f"{i:06d}.png")) for i in indices]
        depth_paths = [_depth_path(depth_dir, i) for i in indices]

        calibration = read_calibration(scene_dir, rgb_paths, thermal_paths)
        if thermal_poses_34 is not None:
            if calibration is None or not thermal_w2c:
                raise RuntimeError(f"Dynamic RGB-T calibration is incomplete in {scene_dir}")
            calibration["thermal_to_rgb"] = np.stack(
                [r @ np.linalg.inv(t) for r, t in zip(rgb_w2c, thermal_w2c)]
            ).astype(np.float32)

        scene_windows.append({
            "dataset": dataset, "scene": scene, "window": window_id,
            "rgb_paths": rgb_paths, "thermal_paths": thermal_paths,
            "depth_paths": depth_paths, "depth_format": "npy",
            "poses": poses, "calibration": calibration,
        })
    return {"dataset": dataset, "scene": scene, "num_frames": len(all_rgb), "windows": scene_windows}


def load_dark3r_scene(scene_dir, dataset):
    """One window with every DARK3R_FRAME_STRIDE-th frame of a Dark3R scene (None if fewer than two)."""
    scene = os.path.basename(os.path.normpath(scene_dir))
    all_rgb = sorted(glob.glob(os.path.join(scene_dir, "RGB", "*.png")))
    if not all_rgb:
        return None
    all_indices = [_stem(path) for path in all_rgb]
    poses_path = os.path.join(scene_dir, "poses_RGB.txt")
    poses_34 = load_pose_file(poses_path) if os.path.exists(poses_path) else None
    pose_row = {index: row for row, index in enumerate(all_indices)}

    selection = list(range(0, len(all_rgb), DARK3R_FRAME_STRIDE))
    if len(selection) < 2:
        return None
    rgb_paths = [all_rgb[i] for i in selection]
    indices = [all_indices[i] for i in selection]
    poses = None
    if poses_34 is not None:
        poses = np.array([to_homogeneous(poses_34[pose_row[index]]) for index in indices])
    thermal_paths = [_existing_or_none(os.path.join(scene_dir, "Thermal", f"{i:06d}.png")) for i in indices]
    depth_paths = [_existing_or_none(os.path.join(scene_dir, "Depth", f"{i:06d}.npy")) for i in indices]
    window = {
        "dataset": dataset, "scene": scene, "window": 0,
        "rgb_paths": rgb_paths, "thermal_paths": thermal_paths,
        "depth_paths": depth_paths, "depth_format": "npy",
        "poses": poses, "calibration": read_calibration(scene_dir, rgb_paths, thermal_paths),
    }
    return {"dataset": dataset, "scene": scene, "num_frames": len(all_rgb), "windows": [window]}


def read_manifest(root, manifest_name):
    """Scene names of a held-out manifest under ``root``; each scene needs a ``.complete`` marker."""
    path = os.path.join(root, manifest_name)
    try:
        with open(path, "r") as handle:
            scenes = [
                os.path.basename(line.strip().rstrip("/"))
                for line in handle
                if line.strip() and not line.lstrip().startswith("#")
            ]
    except OSError as exc:
        raise RuntimeError(f"Held-out manifest missing: {path}") from exc
    if not scenes:
        raise RuntimeError(f"Held-out manifest is empty: {path}")
    if len(scenes) != len(set(scenes)):
        raise RuntimeError(f"Duplicate scenes in {path}")
    incomplete = [scene for scene in scenes if not os.path.isfile(os.path.join(root, scene, ".complete"))]
    if incomplete:
        raise RuntimeError(f"{len(incomplete)} held-out scenes are incomplete; first={incomplete[:5]}")
    return scenes


def load_benchmark(name, root):
    """
    Load the scenes and windows of a benchmark.

    Args:
        name: Benchmark name, a key of BENCHMARKS.
        root: Data root of the benchmark.

    Returns:
        List of scenes (see load_rgbt_scene). Raises if a window uses refined instead of raw sensor depth.
    """
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}; expected one of {sorted(BENCHMARKS)}")
    dataset = BENCHMARKS[name]
    if name == "vivid":
        scenes = [load_rgbt_scene(os.path.join(root, s), dataset, poses_are_c2w=True) for s in VIVID_SCENES]
    elif name == "sthereo":
        scenes = [
            load_rgbt_scene(
                os.path.join(root, s), dataset, poses_are_c2w=True,
                trim_ratio=STHEREO_TRIM_RATIO, dynamic_default=True,
            )
            for s in STHEREO_SCENES
        ]
    elif name == "obv_handheld":
        scenes = [
            load_rgbt_scene(os.path.join(root, s), dataset, poses_are_c2w=False, short_scene_fallback=True)
            for s in read_manifest(root, OBV_HANDHELD_MANIFEST)
        ]
    elif name in ("dark3r", "dark3r_zero_shot"):
        names = DARK3R_HELDOUT_SCENES if name == "dark3r" else DARK3R_ZERO_SHOT_SCENES
        scenes = [load_dark3r_scene(os.path.join(root, s), dataset) for s in names]
    scenes = [scene for scene in scenes if scene]
    for scene in scenes:
        for window in scene["windows"]:
            for path in window["depth_paths"]:
                if path and ("refined" in path.lower() or "_refine" in path.lower()):
                    raise RuntimeError(f"Evaluation depth must be raw sensor depth, got {path}")
    return scenes


def load_depth(path, fmt):
    """
    Load a ground-truth depth map in meters.

    Args:
        path: Depth file, or None.
        fmt: "npy" (.npy or first array of .npz).

    Returns:
        Depth [H, W] (float32), or None if it is missing or unreadable.
    """
    if path is None:
        return None
    if fmt == "npy":
        base = os.path.splitext(path)[0]
        for candidate in (base + ".npy", base + ".npz"):
            if not os.path.exists(candidate):
                continue
            try:
                if candidate.endswith(".npz"):
                    with np.load(candidate) as data:
                        return data[list(data.keys())[0]].astype(np.float32)
                return np.load(candidate).astype(np.float32)
            except Exception:
                continue
        return None
    raise ValueError(f"Unknown depth format {fmt!r}")


def window_frame_names(scene):
    return [[os.path.splitext(os.path.basename(p))[0] for p in w["rgb_paths"]] for w in scene["windows"]]


def check_frames(name, scenes, frames_dir=FRAMES_DIR):
    """Raise if the scenes or window frames differ from ``<frames_dir>/<name>.json`` (skipped if absent)."""
    path = os.path.join(frames_dir, f"{name}.json")
    if not os.path.isfile(path):
        return
    with open(path, "r") as handle:
        expected = json.load(handle)
    found = {scene["scene"]: window_frame_names(scene) for scene in scenes}
    if sorted(found) != sorted(expected):
        raise RuntimeError(f"[{name}] scenes {sorted(found)} differ from {path}: {sorted(expected)}")
    for scene, windows in found.items():
        if windows != expected[scene]:
            raise RuntimeError(f"[{name}] windows of {scene} differ from {path}; is the data root complete?")

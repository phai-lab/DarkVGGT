import glob
import logging
import os.path as osp

import cv2
import numpy as np

from data.base_dataset import BaseDataset
from data.dataset_util import read_image_cv2, threshold_depth_map

MAX_POSE_GRAM_ERROR = 5e-2
MIN_POSE_ROTATION_DETERMINANT = 0.5


def read_intrinsics(path: str) -> np.ndarray:
    return np.loadtxt(path).reshape(3, 3).astype(np.float64)


def read_transform(path: str) -> np.ndarray:
    return np.loadtxt(path).reshape(4, 4).astype(np.float64)


def project_rotations_to_so3(rotations: np.ndarray) -> np.ndarray:
    """Project rotations [N, 3, 3] onto SO(3) (nearest rotation via SVD)."""
    rotations = np.asarray(rotations, dtype=np.float64)
    u, _, vt = np.linalg.svd(rotations)
    projected = u @ vt
    negative = np.linalg.det(projected) < 0
    if np.any(negative):
        u = u.copy()
        u[negative, :, -1] *= -1.0
        projected = u @ vt
    return projected


def read_poses(path: str, invert: bool = False) -> np.ndarray:
    """
    Read a pose file with one flattened 3x4 pose per row.

    Rotations are projected onto SO(3); a file whose rotations are too far from SO(3) raises a ValueError.

    Args:
        path: Pose file.
        invert: Invert every pose (camera-to-world files to world-to-camera extrinsics).

    Returns:
        Poses [N, 3, 4].
    """
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    num_poses = data.shape[0]
    poses = data.reshape(num_poses, 3, 4).astype(np.float64)

    rotations = poses[:, :3, :3]
    gram_error = float(np.max(np.abs(np.swapaxes(rotations, 1, 2) @ rotations - np.eye(3))))
    determinants = np.linalg.det(rotations)
    if (
        not np.isfinite(gram_error)
        or not np.isfinite(determinants).all()
        or gram_error > MAX_POSE_GRAM_ERROR
        or float(np.min(determinants)) < MIN_POSE_ROTATION_DETERMINANT
    ):
        raise ValueError(
            f"{path}: rotations are too far from SO(3) to repair "
            f"(gram error {gram_error:.3e}, det range [{float(np.min(determinants)):.6f}, "
            f"{float(np.max(determinants)):.6f}])"
        )
    poses = poses.copy()
    poses[:, :3, :3] = project_rotations_to_so3(rotations)

    if invert:
        poses_4x4 = np.zeros((num_poses, 4, 4), dtype=np.float64)
        poses_4x4[:, :3, :] = poses
        poses_4x4[:, 3, 3] = 1.0
        poses = np.linalg.inv(poses_4x4)[:, :3, :]
    return poses


def read_thermal_u8(path: str):
    """Read a single-band thermal image and stretch its 1-99 % percentile range to uint8 [H, W] (None if unreadable)."""
    if not osp.exists(path):
        return None
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    image = image.astype(np.float32)
    if image.ndim == 3:
        image = image[:, :, 0]

    low, high = np.percentile(image, [1, 99])
    if high - low < 1e-3:
        low, high = image.min(), image.max()
    if high > low:
        image = (np.clip(image, low, high) - low) / (high - low) * 255.0
    else:
        image = np.zeros_like(image)
    return image.astype(np.uint8)


def colorize_thermal(thermal_u8: np.ndarray) -> np.ndarray:
    """Thermal model input: CLAHE and the inferno colormap, as an RGB image [H, W, 3]."""
    thermal_u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(thermal_u8)
    return cv2.cvtColor(cv2.applyColorMap(thermal_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def frame_stems(frame_indices) -> set:
    return {f"{frame_index:06d}" for frame_index in frame_indices}


def available_stems(directory: str) -> set:
    return {
        osp.splitext(osp.basename(path))[0]
        for pattern in ("*.npy", "*.npz")
        for path in glob.glob(osp.join(directory, pattern))
        if not osp.basename(path).startswith(".")
    }


def load_depth_array(path: str):
    """Load a depth map from ``<stem>.npy`` or the first array of ``<stem>.npz`` (None if unavailable)."""
    stem = osp.splitext(path)[0]
    for candidate in (stem + ".npy", stem + ".npz"):
        if not osp.exists(candidate):
            continue
        try:
            if candidate.endswith(".npz"):
                with np.load(candidate) as archive:
                    return archive[archive.files[0]].astype(np.float32)
            return np.load(candidate).astype(np.float32)
        except Exception as error:
            logging.warning(f"Failed to load {candidate}: {error}")
    return None


class RGBTDataset(BaseDataset):
    """
    Base class of the paired RGB-thermal training datasets.

    A scene directory holds ``RGB/`` and ``Thermal/`` frames named ``%06d.png``, depth maps, ``poses_RGB.txt`` and
    ``poses_T.txt`` (one pose per RGB frame in sorted order), ``cam_RGB.txt``, ``cam_T.txt`` and ``Tr_T2RGB.txt``.
    Subclasses register scenes with add_scene and implement load_depths.
    """

    name = "RGBT"
    seq_prefix = "rgbt"
    emits_raw_point_masks = False

    def __init__(self, common_conf, len_train: int, expand_ratio: float, depth_max: float):
        """
        Args:
            common_conf: Shared dataset configuration.
            len_train: Number of samples per epoch.
            expand_ratio: Size of the frame range sampled around an anchor frame, relative to the number of
                frames (see get_nearby_ids).
            depth_max: Depth values above this are set to zero (invalid).
        """
        super().__init__(common_conf=common_conf)
        self.training = common_conf.training
        self.len_train = len_train
        self.expand_ratio = expand_ratio
        self.depth_max = depth_max
        self.data_store = {}

    def add_scene(
        self,
        scene_dir: str,
        frame_indices: list,
        stride: int,
        invert_poses: bool,
        thermal_to_rgb: np.ndarray,
        dynamic_thermal_to_rgb: bool,
        rgb_pose_file: str = "poses_RGB.txt",
        thermal_pose_file: str = "poses_T.txt",
        **scene_info,
    ) -> None:
        """
        Register a scene.

        Args:
            scene_dir: Scene directory.
            frame_indices: Frame ids available for sampling.
            stride: Subsampling stride already applied to ``frame_indices``; it divides the expand ratio.
            invert_poses: Invert the poses of the pose files (see read_poses).
            thermal_to_rgb: Static 4x4 thermal-to-RGB transform.
            dynamic_thermal_to_rgb: Derive a per-frame thermal-to-RGB transform from the RGB and thermal poses
                instead.
            rgb_pose_file, thermal_pose_file: Pose file names in the scene directory.
            **scene_info: Extra entries stored with the scene.
        """
        all_frames = sorted(
            int(osp.splitext(osp.basename(path))[0])
            for path in glob.glob(osp.join(scene_dir, "RGB", "*.png"))
        )
        self.data_store[osp.basename(osp.normpath(scene_dir))] = {
            "scene_dir": scene_dir,
            "frame_indices": frame_indices,
            "frame_to_pose_idx": {frame: index for index, frame in enumerate(all_frames)},
            "intri_rgb": read_intrinsics(osp.join(scene_dir, "cam_RGB.txt")),
            "intri_thermal": read_intrinsics(osp.join(scene_dir, "cam_T.txt")),
            "poses_rgb": read_poses(osp.join(scene_dir, rgb_pose_file), invert=invert_poses),
            "poses_thermal": read_poses(osp.join(scene_dir, thermal_pose_file), invert=invert_poses),
            "Tr_T2RGB": thermal_to_rgb,
            "dynamic_Tr_T2RGB": bool(dynamic_thermal_to_rgb),
            "stride": stride,
            **scene_info,
        }

    def finalize_scenes(self, scene_dirs: list) -> None:
        self.sequence_list = list(self.data_store.keys())
        if not self.sequence_list:
            raise ValueError(
                f"[{self.name}] No usable scenes among {len(scene_dirs)} directories:\n  " + "\n  ".join(scene_dirs)
            )
        total_frames = sum(len(scene["frame_indices"]) for scene in self.data_store.values())
        logging.info(f"[{self.name}] {len(self.sequence_list)} scenes, {total_frames} frames, length {len(self)}")

    def load_depth(self, path: str, target_shape) -> np.ndarray:
        """Load a depth map at ``target_shape`` (nearest) with values above the 98th percentile or depth_max zeroed."""
        depth = load_depth_array(path)
        if depth is None:
            logging.warning(f"[{self.name}] Depth file not found or unreadable: {path}")
            return None
        if depth.shape[:2] != target_shape:
            depth = cv2.resize(depth, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
        return threshold_depth_map(depth, min_percentile=-1, max_percentile=98, max_depth=self.depth_max)

    def load_refined_depths(self, scene: dict, frame_str: str, target_shape, require_thermal: bool):
        """
        Load the RGB and thermal depth of a frame from ``Depth_RGB_refined`` and ``Depth_T_refined``.

        A missing map is replaced by zeros unless it is required.
        """
        rgb_path = osp.join(scene["scene_dir"], "Depth_RGB_refined", f"{frame_str}.npy")
        depth = self.load_depth(rgb_path, target_shape)
        if depth is None:
            if self.require_refined_depth:
                raise FileNotFoundError(f"[{self.name}] Required refined RGB depth is missing: {rgb_path}")
            depth = np.zeros(target_shape, dtype=np.float32)

        thermal_path = osp.join(scene["scene_dir"], "Depth_T_refined", f"{frame_str}.npy")
        thermal_depth = self.load_depth(thermal_path, target_shape)
        if thermal_depth is None:
            if require_thermal or self.require_refined_depth:
                raise FileNotFoundError(f"[{self.name}] Required refined thermal depth is missing: {thermal_path}")
            thermal_depth = np.zeros(target_shape, dtype=np.float32)
        return depth, thermal_depth

    def load_depths(self, scene: dict, frame_str: str, target_shape):
        """Return the (RGB depth, thermal depth) of a frame, each [H, W] at ``target_shape``."""
        raise NotImplementedError

    def sample_expand_ratio(self) -> float:
        """Expand ratio of the next sampled sequence."""
        return self.expand_ratio

    def load_raw_depth(self, scene: dict, frame_str: str, target_shape):
        """Raw sensor RGB depth of a frame for ``raw_point_masks``, or None to reuse the training depth mask."""
        return None

    def load_frame(self, scene: dict, frame_idx: int, target_image_shape):
        """
        Load and process one RGB-T frame.

        The thermal image is resized to the RGB resolution (its intrinsics scaled accordingly), and both
        modalities are processed with the same random state, so they share crop, resize and augmentation.

        Returns:
            Dict of per-frame arrays: RGB and colorized thermal images, depths, extrinsics, intrinsics, camera
            and world points and masks of both modalities, ``thermal_raw`` (single-band thermal [H, W], uint8) and,
            with a dynamic thermal-to-RGB transform, ``Tr_T2RGB`` [4, 4]. None if the RGB image cannot be used.
        """
        frame_str = f"{frame_idx:06d}"
        scene_dir = scene["scene_dir"]
        pose_idx = scene["frame_to_pose_idx"][frame_idx]

        rgb_path = osp.join(scene_dir, "RGB", f"{frame_str}.png")
        image = read_image_cv2(rgb_path)
        if image is None:
            logging.error(f"[{self.name}] Failed to read RGB: {rgb_path}")
            return None

        thermal_path = osp.join(scene_dir, "Thermal", f"{frame_str}.png")
        thermal_u8 = read_thermal_u8(thermal_path)
        if thermal_u8 is None:
            raise FileNotFoundError(f"[{self.name}] Missing thermal image: {thermal_path}")
        thermal = colorize_thermal(thermal_u8)
        thermal_raw = np.stack([thermal_u8, thermal_u8, thermal_u8], axis=-1)

        scale_x = scale_y = 1.0
        if thermal.shape[:2] != image.shape[:2]:
            scale_y = image.shape[0] / thermal.shape[0]
            scale_x = image.shape[1] / thermal.shape[1]
            size = (image.shape[1], image.shape[0])
            thermal = cv2.resize(thermal, size, interpolation=cv2.INTER_LINEAR)
            thermal_raw = cv2.resize(thermal_raw, size, interpolation=cv2.INTER_LINEAR)

        original_size = np.array(image.shape[:2])
        depth, thermal_depth = self.load_depths(scene, frame_str, image.shape[:2])

        extri_rgb = scene["poses_rgb"][pose_idx].astype(np.float64)
        intri_rgb = scene["intri_rgb"].copy().astype(np.float64)
        extri_thermal = scene["poses_thermal"][pose_idx].astype(np.float64)
        intri_thermal = scene["intri_thermal"].copy().astype(np.float64)
        intri_thermal[0, 0] *= scale_x
        intri_thermal[0, 2] *= scale_x
        intri_thermal[1, 1] *= scale_y
        intri_thermal[1, 2] *= scale_y

        rng_state = np.random.get_state()

        def process_with_shared_rng(view, depth_map, extri, intri, filepath):
            np.random.set_state(rng_state)
            return self.process_one_image(
                view, depth_map, extri, intri, original_size, target_image_shape, filepath=filepath,
            )

        (
            image_proc, depth_proc, extri_proc, intri_proc, world_points, cam_points, point_mask, _,
        ) = process_with_shared_rng(image, depth, extri_rgb, intri_rgb, rgb_path)
        (
            thermal_proc, thermal_depth_proc, extri_thermal_proc, intri_thermal_proc,
            thermal_world_points, thermal_cam_points, thermal_point_mask, _,
        ) = process_with_shared_rng(thermal, thermal_depth, extri_thermal, intri_thermal, thermal_path)

        frame = {
            "images": image_proc,
            "thermal_images": thermal_proc,
            "depths": depth_proc,
            "thermal_depths": thermal_depth_proc,
            "extrinsics": extri_proc,
            "intrinsics": intri_proc,
            "thermal_extrinsics": extri_thermal_proc,
            "thermal_intrinsics": intri_thermal_proc,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_mask,
            "thermal_cam_points": thermal_cam_points,
            "thermal_world_points": thermal_world_points,
            "thermal_point_masks": thermal_point_mask,
        }
        if self.emits_raw_point_masks:
            raw_depth = self.load_raw_depth(scene, frame_str, image.shape[:2])
            frame["raw_point_masks"] = (
                point_mask if raw_depth is None
                else process_with_shared_rng(image, raw_depth, extri_rgb, intri_rgb, rgb_path)[6]
            )
        frame["thermal_raw"] = process_with_shared_rng(
            thermal_raw, np.zeros(original_size, dtype=np.float32), extri_thermal, intri_thermal, thermal_path,
        )[0][:, :, 0]

        if (image_proc.shape[:2] != target_image_shape).any():
            logging.error(
                f"[{self.name}] Shape mismatch for {rgb_path}: expected {target_image_shape}, "
                f"got {image_proc.shape[:2]}"
            )
            return None

        if scene["dynamic_Tr_T2RGB"]:
            rgb_w2c = np.eye(4, dtype=np.float64)
            thermal_w2c = np.eye(4, dtype=np.float64)
            rgb_w2c[:3] = extri_proc
            thermal_w2c[:3] = extri_thermal_proc
            frame["Tr_T2RGB"] = (rgb_w2c @ np.linalg.inv(thermal_w2c)).astype(np.float32)
        return frame

    def get_data(self, seq_index: int = None, img_per_seq: int = None, aspect_ratio: float = 1.0) -> dict:
        """
        Sample ``img_per_seq`` nearby frames of a scene.

        Returns:
            Dict of per-frame lists (see load_frame) plus ``Tr_T2RGB``, ``seq_name`` and the frame ``ids``.
        """
        seq_name = self.sequence_list[seq_index % len(self.sequence_list)]
        scene = self.data_store[seq_name]
        frame_indices = scene["frame_indices"]

        ids = np.random.choice(len(frame_indices), img_per_seq, replace=True)
        expand_ratio = max(self.sample_expand_ratio() / scene["stride"], 1.0)
        ids = self.get_nearby_ids(ids, len(frame_indices), expand_ratio=expand_ratio)
        target_image_shape = self.get_target_shape(aspect_ratio)

        frames = []
        for idx in ids:
            frame = self.load_frame(scene, frame_indices[idx], target_image_shape)
            if frame is not None:
                frames.append(frame)
        if not frames:
            raise RuntimeError(f"[{self.name}] No valid frames loaded for scene {seq_name}")
        frames += [frames[-1]] * (img_per_seq - len(frames))

        batch = {key: [frame[key] for frame in frames] for key in frames[0]}
        if not scene["dynamic_Tr_T2RGB"]:
            batch["Tr_T2RGB"] = scene["Tr_T2RGB"].astype(np.float32)
        batch["seq_name"] = f"{self.seq_prefix}_{seq_name}"
        batch["ids"] = np.array([frame_indices[i] for i in ids])
        return batch

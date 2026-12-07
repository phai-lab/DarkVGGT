import glob
import logging
import os.path as osp

import numpy as np

from data.datasets.rgbt_base import RGBTDataset, read_transform


class Dark3RDataset(RGBTDataset):
    """
    Dark3R scenes with pseudo-thermal frames.

    Both modalities use the depth in ``Depth/``; ``Tr_T2RGB.txt`` defaults to the identity when absent.
    """

    name = "Dark3R"
    seq_prefix = "dark3r"

    def __init__(
        self,
        common_conf,
        DARK3R_DIRS: list,
        min_num_images: int = 8,
        len_train: int = 5000,
        expand_ratio: float = 4.0,
        depth_max: float = 20.0,
        max_frames_per_seq: int = 0,
        invert_poses: bool = True,
    ):
        super().__init__(common_conf, len_train, expand_ratio, depth_max)
        scene_dirs = [DARK3R_DIRS] if isinstance(DARK3R_DIRS, str) else list(DARK3R_DIRS)
        for scene_dir in scene_dirs:
            if not osp.isdir(scene_dir):
                logging.warning(f"[Dark3R] Scene directory not found: {scene_dir}")
                continue
            scene_name = osp.basename(osp.normpath(scene_dir))
            frame_indices = sorted(
                int(osp.splitext(osp.basename(path))[0]) for path in glob.glob(osp.join(scene_dir, "RGB", "*.png"))
            )
            if len(frame_indices) < min_num_images:
                logging.warning(f"[Dark3R] Skipping {scene_name}: only {len(frame_indices)} frames")
                continue

            stride = 1
            if max_frames_per_seq > 0 and len(frame_indices) > max_frames_per_seq:
                stride = max(1, len(frame_indices) // max_frames_per_seq)
                frame_indices = frame_indices[::stride]

            transform_path = osp.join(scene_dir, "Tr_T2RGB.txt")
            thermal_to_rgb = read_transform(transform_path) if osp.exists(transform_path) else np.eye(4)
            self.add_scene(scene_dir, frame_indices, stride, invert_poses, thermal_to_rgb, False)
        self.finalize_scenes(scene_dirs)

    def load_depths(self, scene, frame_str, target_shape):
        path = osp.join(scene["scene_dir"], "Depth", f"{frame_str}.npy")
        depth = self.load_depth(path, target_shape)
        if depth is None:
            raise FileNotFoundError(f"[Dark3R] Missing depth: {path}")
        return depth, depth.copy()

import glob
import json
import logging
import os.path as osp

import numpy as np

from data.datasets.rgbt_base import RGBTDataset, available_stems, frame_stems, read_transform


class STheReODataset(RGBTDataset):
    """RGB-T dataset of STheReO scenes, with refined RGB and thermal depth (see RGBTDataset for the layout)."""

    name = "STheReO"
    seq_prefix = "sthereo"

    def __init__(
        self,
        common_conf,
        STHEREO_DIRS: list,
        min_num_images: int = 8,
        len_train: int = 50000,
        expand_ratio: float = 4.0,
        depth_max: float = 1000.0,
        trim_ratio: float = 0.05,
        frame_stride_range: list = (2, 4),
        max_frames_per_seq: int = 0,
        require_refined_depth: bool = False,
        invert_poses: bool = False,
        derive_thermal_to_rgb_from_poses: bool = None,
    ):
        """
        Args:
            common_conf: Shared dataset configuration.
            STHEREO_DIRS: Scene directories.
            min_num_images: Scenes with fewer usable frames are skipped.
            len_train, expand_ratio, depth_max: See RGBTDataset.
            trim_ratio: Fraction of frames dropped at each end of a scene.
            frame_stride_range: [min, max] random factor applied to the expand ratio of each sample.
            max_frames_per_seq: Longer scenes are subsampled to at most about this many frames (0: no limit).
            require_refined_depth: Raise if a selected frame has no refined RGB or thermal depth.
            invert_poses: Invert the poses of the pose files (see read_poses).
            derive_thermal_to_rgb_from_poses: Derive a per-frame thermal-to-RGB transform from the RGB and
                thermal poses instead of using Tr_T2RGB.txt. None reads ``dynamic_thermal_to_rgb`` from
                preprocess_metadata.json (default True).
        """
        super().__init__(common_conf, len_train, expand_ratio, depth_max)
        self.require_refined_depth = bool(require_refined_depth)
        stride_low, stride_high = int(frame_stride_range[0]), int(frame_stride_range[1])
        if not 1 <= stride_low <= stride_high:
            raise ValueError(f"frame_stride_range must satisfy 1 <= min <= max, got {frame_stride_range}")
        self.frame_stride_range = (stride_low, stride_high)

        scene_dirs = [STHEREO_DIRS] if isinstance(STHEREO_DIRS, str) else list(STHEREO_DIRS)
        if not scene_dirs:
            raise ValueError("STHEREO_DIRS declares no scene.")

        for scene_dir in scene_dirs:
            if not osp.isdir(scene_dir):
                logging.warning(f"[STheReO] Scene directory not found: {scene_dir}")
                continue
            scene_name = osp.basename(scene_dir)
            frame_indices = sorted(
                int(osp.splitext(osp.basename(path))[0]) for path in glob.glob(osp.join(scene_dir, "RGB", "*.png"))
            )
            if len(frame_indices) < min_num_images:
                logging.warning(f"[STheReO] Skipping {scene_name}: only {len(frame_indices)} frames")
                continue
            num_trim = int(len(frame_indices) * trim_ratio)
            if num_trim > 0:
                frame_indices = frame_indices[num_trim:-num_trim]
            if len(frame_indices) < min_num_images:
                logging.warning(f"[STheReO] Skipping {scene_name}: only {len(frame_indices)} frames after trimming")
                continue

            stride = 1
            if max_frames_per_seq > 0 and len(frame_indices) > max_frames_per_seq:
                stride = max(1, len(frame_indices) // max_frames_per_seq)
                frame_indices = frame_indices[::stride]

            if self.require_refined_depth:
                selected = frame_stems(frame_indices)
                for refined_name in ("Depth_RGB_refined", "Depth_T_refined"):
                    missing = sorted(selected - available_stems(osp.join(scene_dir, refined_name)))
                    if missing:
                        raise RuntimeError(
                            f"[STheReO:{scene_name}] {refined_name} is missing {len(missing)}/{len(selected)} "
                            f"frames (first={missing[:5]})."
                        )

            if derive_thermal_to_rgb_from_poses is None:
                metadata_path = osp.join(scene_dir, "preprocess_metadata.json")
                metadata = {}
                if osp.isfile(metadata_path):
                    with open(metadata_path, "r", encoding="utf-8") as handle:
                        metadata = json.load(handle)
                dynamic_thermal_to_rgb = metadata.get("dynamic_thermal_to_rgb", True)
            else:
                dynamic_thermal_to_rgb = derive_thermal_to_rgb_from_poses

            self.add_scene(
                scene_dir,
                frame_indices,
                stride,
                invert_poses,
                read_transform(osp.join(scene_dir, "Tr_T2RGB.txt")),
                dynamic_thermal_to_rgb,
            )
        self.finalize_scenes(scene_dirs)

    def sample_expand_ratio(self) -> float:
        """Expand ratio scaled by a random integer stride from ``frame_stride_range``."""
        low, high = self.frame_stride_range
        return self.expand_ratio * int(np.random.randint(low, high + 1))

    def load_depths(self, scene, frame_str, target_shape):
        return self.load_refined_depths(scene, frame_str, target_shape, require_thermal=False)

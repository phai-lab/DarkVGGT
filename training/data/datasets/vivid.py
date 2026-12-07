import glob
import hashlib
import json
import logging
import math
import os
import os.path as osp

from data.datasets.rgbt_base import RGBTDataset, available_stems, frame_stems, read_transform

STRICT_POSE_BRACKET_POLICY = "max_span_with_exact_sample_exception_v1"
LINGBOT_ATTENTION_BACKEND = "batch1_native_sdpa_exact_nested_unwrap_v1"
LINGBOT_SCALE_POLICIES = (
    "lidar_median_outlier_only_v1",
    "sensor_median_outlier_then_raw_anchor_v2",
    "depth_completion_checkpoint_shape_gate_then_sensor_median_and_raw_anchor_v3",
)
LINGBOT_SOURCES = ("OdomBeyondVision",)
RAW_DEPTH_PROVENANCE_FILES = ("_raw_deskew_provenance.json", "_raw_motion_compensation.json")


def frame_stem_digest(stems) -> str:
    """SHA-256 of the numerically sorted frame stems, as recorded in the refined-depth provenance."""
    ordered = sorted((str(stem) for stem in stems), key=int)
    return hashlib.sha256(("\n".join(ordered) + "\n").encode("utf-8")).hexdigest()


def read_scene_manifest(manifest: str) -> list:
    """Scene directories listed in a manifest: one path per line, ``#`` comments, relative to the manifest."""
    manifest_path = osp.abspath(osp.expanduser(os.path.expandvars(str(manifest))))
    if not osp.isfile(manifest_path):
        raise FileNotFoundError(f"[ViViD] Scene manifest not found: {manifest_path}")
    manifest_root = osp.dirname(manifest_path)
    scene_dirs = []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        for line in handle:
            scene_path = line.strip()
            if not scene_path or scene_path.startswith("#"):
                continue
            scene_path = osp.expanduser(os.path.expandvars(scene_path))
            if not osp.isabs(scene_path):
                scene_path = osp.join(manifest_root, scene_path)
            scene_dirs.append(osp.abspath(scene_path))
    return scene_dirs


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class ViViDDataset(RGBTDataset):
    """
    RGB-T dataset in the ViViD++ layout, also used for the OdomBeyondVision handheld scenes.

    Training depth comes from ``Depth_RGB_refined`` and ``Depth_T_refined``. An optional
    ``preprocess_metadata.json`` per scene gives the pose and raw-depth file names, frames to exclude and
    whether the thermal-to-RGB transform is derived per frame from the poses (``dynamic_thermal_to_rgb``).
    """

    name = "ViViD"
    seq_prefix = "vivid"
    emits_raw_point_masks = True

    def __init__(
        self,
        common_conf,
        VIVID_DIRS: list = None,
        VIVID_DIRS_FILE: str = None,
        REQUIRE_METADATA_TRUE: list = None,
        min_num_images: int = 8,
        len_train: int = 50000,
        expand_ratio: float = 4.0,
        depth_max: float = 1000.0,
        max_frames_per_seq: int = 0,
        invert_poses: bool = False,
        require_refined_depth: bool = False,
        require_lingbot_provenance: bool = False,
        emit_raw_point_masks: bool = False,
        use_original_thermal_poses: bool = False,
    ):
        """
        Args:
            common_conf: Shared dataset configuration.
            VIVID_DIRS: Scene directories.
            VIVID_DIRS_FILE: Manifest with further scene directories (see read_scene_manifest).
            REQUIRE_METADATA_TRUE: Flags of preprocess_metadata.json that must be true in every scene.
            min_num_images: Scenes with fewer usable frames are skipped.
            len_train, expand_ratio, depth_max: See RGBTDataset.
            max_frames_per_seq: Longer scenes are subsampled to at most this many frames (0: no limit).
            invert_poses: Invert the poses of the pose files (see read_poses).
            require_refined_depth: Raise if a selected frame has no refined RGB or thermal depth.
            require_lingbot_provenance: Also verify that the refined depth was produced by LingBot-Depth from
                motion-compensated raw sensor depth for exactly the usable frames.
            emit_raw_point_masks: Add ``raw_point_masks`` from the raw sensor depth.
            use_original_thermal_poses: In scenes repaired by repair_vivid_thermal_poses.py, read the thermal poses
                of the original release (``legacy_thermal_pose_file``) with the static Tr_T2RGB.txt, as v1.0 was
                trained. Scenes without the repair are read unchanged.
        """
        super().__init__(common_conf, len_train, expand_ratio, depth_max)
        if require_lingbot_provenance and not require_refined_depth:
            raise ValueError("require_lingbot_provenance requires require_refined_depth=true")
        self.require_refined_depth = bool(require_refined_depth)
        self.require_lingbot_provenance = bool(require_lingbot_provenance)
        self.emit_raw_point_masks = bool(emit_raw_point_masks)
        self.use_original_thermal_poses = bool(use_original_thermal_poses)
        if isinstance(REQUIRE_METADATA_TRUE, str):
            REQUIRE_METADATA_TRUE = [REQUIRE_METADATA_TRUE]
        self.required_metadata = [str(key) for key in (REQUIRE_METADATA_TRUE or [])]

        scene_dirs = [VIVID_DIRS] if isinstance(VIVID_DIRS, str) else list(VIVID_DIRS or [])
        if VIVID_DIRS_FILE is not None:
            scene_dirs += read_scene_manifest(VIVID_DIRS_FILE)
        scene_dirs = list(dict.fromkeys(scene_dirs))
        if not scene_dirs:
            raise ValueError("VIVID_DIRS / VIVID_DIRS_FILE declare no scene.")

        for scene_dir in scene_dirs:
            self._load_scene(scene_dir, min_num_images, max_frames_per_seq, invert_poses)
        self.finalize_scenes(scene_dirs)

    def _load_scene(self, scene_dir, min_num_images, max_frames_per_seq, invert_poses):
        """Read a scene's metadata, drop excluded frames, subsample, check its refined depth and register it."""
        if not osp.isdir(scene_dir):
            logging.warning(f"[ViViD] Scene directory not found: {scene_dir}")
            return
        scene_name = osp.basename(scene_dir)
        metadata_path = osp.join(scene_dir, "preprocess_metadata.json")
        metadata = read_json(metadata_path) if osp.isfile(metadata_path) else {}

        raw_depth_dirs = {
            "rgb": str(metadata.get("rgb_raw_depth_dir", "Depth_RGB")),
            "thermal": str(metadata.get("thermal_raw_depth_dir", "Depth_T")),
        }
        pose_files = {
            "rgb_pose_file": str(metadata.get("rgb_pose_file", "poses_RGB.txt")),
            "thermal_pose_file": str(metadata.get("thermal_pose_file", "poses_T.txt")),
        }
        dynamic_thermal_to_rgb = metadata.get("dynamic_thermal_to_rgb", False)
        if self.use_original_thermal_poses and metadata.get("thermal_optical_pose_repair"):
            pose_files["thermal_pose_file"] = str(metadata["legacy_thermal_pose_file"])
            dynamic_thermal_to_rgb = False
        for name in (*raw_depth_dirs.values(), *pose_files.values()):
            if osp.basename(name) != name:
                raise ValueError(f"[ViViD:{scene_name}] metadata path must be a basename: {name}")

        if self.required_metadata:
            if not metadata:
                raise RuntimeError(f"[ViViD:{scene_name}] {metadata_path} is required for {self.required_metadata}")
            unmet = [key for key in self.required_metadata if not bool(metadata.get(key))]
            if unmet:
                raise RuntimeError(f"[ViViD:{scene_name}] metadata flags {unmet} must be true in {metadata_path}")

        frame_indices = sorted(
            int(osp.splitext(osp.basename(path))[0]) for path in glob.glob(osp.join(scene_dir, "RGB", "*.png"))
        )
        if len(frame_indices) < min_num_images:
            logging.warning(f"[ViViD] Skipping {scene_name}: only {len(frame_indices)} frames")
            return

        excluded_keys = ["geometry_excluded_frames"]
        if self.require_refined_depth:
            excluded_keys.append("lingbot_excluded_frames")
        for key in excluded_keys:
            excluded = {int(stem) for stem in metadata.get(key, [])}
            unknown = excluded - set(frame_indices)
            if unknown:
                raise ValueError(f"[ViViD:{scene_name}] {key} contains unknown frame ids: {sorted(unknown)[:5]}")
            frame_indices = [frame_index for frame_index in frame_indices if frame_index not in excluded]
        refinement_valid_stems = frame_stems(frame_indices)
        if len(frame_indices) < min_num_images:
            logging.warning(f"[ViViD] Skipping {scene_name}: only {len(frame_indices)} frames after exclusions")
            return

        stride = 1
        if max_frames_per_seq > 0 and len(frame_indices) > max_frames_per_seq:
            stride = max(1, math.ceil(len(frame_indices) / max_frames_per_seq))
            frame_indices = frame_indices[::stride]

        if self.require_refined_depth:
            self._check_refined_depth(
                scene_dir, metadata, raw_depth_dirs, frame_stems(frame_indices), refinement_valid_stems
            )

        self.add_scene(
            scene_dir,
            frame_indices,
            stride,
            invert_poses,
            read_transform(osp.join(scene_dir, "Tr_T2RGB.txt")),
            dynamic_thermal_to_rgb,
            rgb_raw_depth_dir=raw_depth_dirs["rgb"],
            **pose_files,
        )

    def _check_refined_depth(self, scene_dir, metadata, raw_depth_dirs, selected_stems, refinement_valid_stems):
        """
        Check that the selected frames have refined RGB and thermal depth.

        With ``require_lingbot_provenance``, the refined directories must match the usable frames exactly and
        the provenance files of the raw and refined depth must match the expected processing.
        """
        scene_name = osp.basename(scene_dir)
        source_dataset = str(metadata.get("source_dataset", ""))
        if self.require_lingbot_provenance:
            if source_dataset not in LINGBOT_SOURCES:
                raise RuntimeError(f"[ViViD:{scene_name}] LingBot provenance is not defined for {source_dataset!r}")
            geometry_contract = {
                "raw_depth_motion_compensated": True,
                "raw_depth_intra_scan_deskewed": True,
                "pose_interpolation_bracket_policy": STRICT_POSE_BRACKET_POLICY,
            }
            mismatches = {
                key: (metadata.get(key), expected)
                for key, expected in geometry_contract.items()
                if metadata.get(key) != expected
            }
            if mismatches:
                raise RuntimeError(f"[ViViD:{scene_name}] raw depth is not the deskewed native-time product: {mismatches}")

        expected_stems = refinement_valid_stems if self.require_lingbot_provenance else selected_stems
        for refined_name, modality in (("Depth_RGB_refined", "rgb"), ("Depth_T_refined", "thermal")):
            refined_dir = osp.join(scene_dir, refined_name)
            available = available_stems(refined_dir)
            missing = sorted(expected_stems - available)
            if missing:
                raise RuntimeError(
                    f"[ViViD:{scene_name}] {refined_name} is missing {len(missing)}/{len(expected_stems)} frames "
                    f"(first={missing[:5]}). Run scripts/datasets/refine_lingbot_depth.py before training."
                )
            if not self.require_lingbot_provenance:
                continue

            extra = sorted(available - expected_stems)
            if extra:
                raise RuntimeError(
                    f"[ViViD:{scene_name}] {refined_name} has {len(extra)} stale outputs (first={extra[:5]}). "
                    "Re-run refinement with --prune-stale."
                )
            raw_name = raw_depth_dirs[modality]
            raw_provenance = None
            for sidecar in RAW_DEPTH_PROVENANCE_FILES:
                candidate = osp.join(scene_dir, raw_name, sidecar)
                if osp.isfile(candidate):
                    raw_provenance = read_json(candidate)
                    break
            if raw_provenance is None or raw_provenance.get("learned_completion") is not False:
                raise RuntimeError(f"[ViViD:{scene_name}] {raw_name} lacks verifiable raw-sensor provenance")

            provenance_path = osp.join(refined_dir, "_lingbot_depth.json")
            if not osp.isfile(provenance_path):
                raise RuntimeError(f"[ViViD:{scene_name}] missing LingBot provenance in {refined_dir}")
            provenance = read_json(provenance_path)
            expected_contract = {
                "modality": modality,
                "raw_depth_directory": raw_name,
                "refined_depth_directory": refined_name,
                "raw_depth_preserved_for_evaluation": True,
                "source_dataset": source_dataset,
                "geometry_contract_version": 1,
                "attention_backend": LINGBOT_ATTENTION_BACKEND,
                "pose_interpolation_bracket_policy": STRICT_POSE_BRACKET_POLICY,
                "num_missing": 0,
                "num_extra": 0,
                "num_expected": len(refinement_valid_stems),
                "geometry_valid_stem_sha256": frame_stem_digest(refinement_valid_stems),
            }
            mismatches = {
                key: (provenance.get(key), expected)
                for key, expected in expected_contract.items()
                if provenance.get(key) != expected
            }
            if "lingbot-depth" not in str(provenance.get("source", "")).lower():
                mismatches["source"] = (provenance.get("source"), "official lingbot-depth repository")
            if provenance.get("metric_scale_alignment_policy") not in LINGBOT_SCALE_POLICIES:
                mismatches["metric_scale_alignment_policy"] = (
                    provenance.get("metric_scale_alignment_policy"), LINGBOT_SCALE_POLICIES,
                )
            if mismatches:
                raise RuntimeError(f"[ViViD:{scene_name}] invalid LingBot provenance in {provenance_path}: {mismatches}")

    def load_depths(self, scene, frame_str, target_shape):
        return self.load_refined_depths(scene, frame_str, target_shape, require_thermal=True)

    def load_raw_depth(self, scene, frame_str, target_shape):
        if not self.emit_raw_point_masks:
            return None
        path = osp.join(scene["scene_dir"], scene["rgb_raw_depth_dir"], f"{frame_str}.npy")
        depth = self.load_depth(path, target_shape)
        if depth is None:
            raise FileNotFoundError(f"[ViViD] raw_point_masks requested but the raw depth is missing: {path}")
        return depth

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from common import depth_stems, load_split, read_scene_list

OBV_REQUIRED_FLAGS = (
    "handeye_calibrated",
    "body_to_camera_extrinsic_applied",
    "raw_depth_motion_compensated",
    "dynamic_thermal_to_rgb",
)
OBV_GEOMETRY_CONTRACT = {
    "raw_depth_motion_compensated": True,
    "raw_depth_intra_scan_deskewed": True,
    "pose_interpolation_bracket_policy": "max_span_with_exact_sample_exception_v1",
}
LINGBOT_ATTENTION_BACKEND = "batch1_native_sdpa_exact_nested_unwrap_v1"
LINGBOT_SCALE_POLICIES = {
    "lidar_median_outlier_only_v1",
    "sensor_median_outlier_then_raw_anchor_v2",
    "depth_completion_checkpoint_shape_gate_then_sensor_median_and_raw_anchor_v3",
}
VIVID_REPAIR_FLAGS = ("thermal_optical_pose_repair", "dynamic_thermal_to_rgb")


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.checked = 0

    def fail(self, message: str) -> None:
        self.errors.append(message)
        print(f"  FAIL {message}")

    def ok(self, message: str) -> None:
        self.checked += 1
        print(f"  ok   {message}")


def metadata_of(scene: Path) -> dict:
    path = scene / "preprocess_metadata.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def stem_digest(stems) -> str:
    ordered = sorted((str(stem) for stem in stems), key=int)
    return hashlib.sha256(("\n".join(ordered) + "\n").encode("utf-8")).hexdigest()


def pose_rows(path: Path) -> int:
    return len(np.atleast_2d(np.loadtxt(path)))


def check_rgbt_scene(scene: Path, report: Report, *, refined: bool, depth_dirs=("Depth_RGB", "Depth_T")) -> set[str] | None:
    if not scene.is_dir():
        report.fail(f"{scene}: missing")
        return None
    metadata = metadata_of(scene)
    rgb = {path.stem for path in (scene / "RGB").glob("*.png")}
    thermal = {path.stem for path in (scene / "Thermal").glob("*.png")}
    problems = []
    if len(rgb) < 8:
        problems.append(f"{len(rgb)} RGB frames")
    if thermal != rgb:
        problems.append(f"Thermal/ has {len(thermal)} frames, RGB/ {len(rgb)}")
    names = ["cam_RGB.txt", "cam_T.txt", "Tr_T2RGB.txt", metadata.get("rgb_pose_file", "poses_RGB.txt"),
             metadata.get("thermal_pose_file", "poses_T.txt")]
    for name in names:
        if not (scene / name).is_file():
            problems.append(f"{name} missing")
    for name in names[3:]:
        if (scene / name).is_file() and pose_rows(scene / name) != len(rgb):
            problems.append(f"{name} has {pose_rows(scene / name)} rows for {len(rgb)} frames")
    excluded = {str(stem) for stem in metadata.get("geometry_excluded_frames", [])}
    for directory in depth_dirs:
        missing = (rgb - excluded) - depth_stems(scene / directory)
        if missing:
            problems.append(f"{directory} lacks {len(missing)} frames")
    if refined:
        expected = rgb - excluded - {str(stem) for stem in metadata.get("lingbot_excluded_frames", [])}
        for directory in ("Depth_RGB_refined", "Depth_T_refined"):
            missing = expected - depth_stems(scene / directory)
            if missing:
                problems.append(f"{directory} lacks {len(missing)} frames")
    if problems:
        report.fail(f"{scene.name}: " + "; ".join(problems))
        return None
    return rgb


def check_vivid(root: Path, report: Report) -> None:
    split = load_split("vivid")
    print(f"[vivid] {root}")
    for name in split["train"] + split["test"]:
        scene = root / name
        frames = check_rgbt_scene(scene, report, refined=name in split["train"])
        if frames is None:
            continue
        metadata = metadata_of(scene)
        unmet = [key for key in VIVID_REPAIR_FLAGS if not metadata.get(key)]
        if unmet:
            report.fail(f"{name}: {unmet} not set; run repair_vivid_thermal_poses.py")
            continue
        legacy = metadata.get("legacy_thermal_pose_file")
        if not legacy or not (scene / legacy).is_file():
            missing = legacy or "legacy_thermal_pose_file"
            report.fail(f"{name}: original thermal poses {missing} missing (read by v1.0)")
            continue
        report.ok(f"{name}: {len(frames)} frames")


def check_sthereo(root: Path, report: Report) -> None:
    split = load_split("sthereo")
    print(f"[sthereo] {root}")
    for name in split["train"] + split["test"]:
        frames = check_rgbt_scene(root / name, report, refined=name in split["train"])
        if frames is not None:
            report.ok(f"{name}: {len(frames)} frames")


def check_dark3r(root: Path, scenes: list[str], report: Report) -> None:
    print(f"[dark3r] {root}")
    for name in scenes:
        frames = check_rgbt_scene(root / name, report, refined=False, depth_dirs=("Depth",))
        if frames is not None:
            report.ok(f"{name}: {len(frames)} frames")


def check_obv_scene(scene: Path, train: bool, report: Report) -> bool:
    if not (scene / ".complete").is_file():
        report.fail(f"{scene.name}: missing or incomplete (.complete marker absent)")
        return False
    rgb = check_rgbt_scene(scene, report, refined=train)
    if rgb is None:
        return False
    metadata = metadata_of(scene)
    problems = [f"{key} not set" for key in OBV_REQUIRED_FLAGS if not metadata.get(key)]
    if metadata.get("source_dataset") != "OdomBeyondVision":
        problems.append(f"source_dataset={metadata.get('source_dataset')!r}")
    problems += [
        f"{key}={metadata.get(key)!r}" for key, expected in OBV_GEOMETRY_CONTRACT.items() if metadata.get(key) != expected
    ]
    excluded = {str(stem) for stem in metadata.get("geometry_excluded_frames", [])}
    valid = rgb - excluded - {str(stem) for stem in metadata.get("lingbot_excluded_frames", [])}
    for raw_key, refined_name, modality in (
        ("rgb_raw_depth_dir", "Depth_RGB_refined", "rgb"),
        ("thermal_raw_depth_dir", "Depth_T_refined", "thermal"),
    ):
        raw_name = metadata.get(raw_key, "Depth_RGB" if modality == "rgb" else "Depth_T")
        sidecar = scene / raw_name / "_raw_motion_compensation.json"
        if not sidecar.is_file() or json.loads(sidecar.read_text()).get("learned_completion") is not False:
            problems.append(f"{raw_name}: raw provenance sidecar missing")
        if not train:
            continue
        extra = depth_stems(scene / refined_name) - valid
        if extra:
            problems.append(f"{refined_name}: {len(extra)} stale outputs")
        provenance_path = scene / refined_name / "_lingbot_depth.json"
        if not provenance_path.is_file():
            problems.append(f"{refined_name}: _lingbot_depth.json missing; run refine_depth.py --preset anchored")
            continue
        provenance = json.loads(provenance_path.read_text())
        expected = {
            "modality": modality,
            "raw_depth_directory": raw_name,
            "refined_depth_directory": refined_name,
            "raw_depth_preserved_for_evaluation": True,
            "source_dataset": "OdomBeyondVision",
            "geometry_contract_version": 1,
            "attention_backend": LINGBOT_ATTENTION_BACKEND,
            "pose_interpolation_bracket_policy": OBV_GEOMETRY_CONTRACT["pose_interpolation_bracket_policy"],
            "num_missing": 0,
            "num_extra": 0,
            "num_expected": len(valid),
            "geometry_valid_stem_sha256": stem_digest(valid),
        }
        problems += [
            f"{refined_name}: {key}={provenance.get(key)!r} (expected {value!r})"
            for key, value in expected.items()
            if provenance.get(key) != value
        ]
        if "lingbot-depth" not in str(provenance.get("source", "")).lower():
            problems.append(f"{refined_name}: provenance source is not LingBot-Depth")
        if provenance.get("metric_scale_alignment_policy") not in LINGBOT_SCALE_POLICIES:
            problems.append(f"{refined_name}: unknown metric_scale_alignment_policy")
    if problems:
        report.fail(f"{scene.name}: " + "; ".join(problems))
        return False
    report.ok(f"{scene.name}: {len(rgb)} frames")
    return True


def check_obv(root: Path, report: Report) -> None:
    print(f"[obv handheld] {root}")
    rows = load_split("obv_handheld")["sequences"]
    for manifest in sorted({row["manifest"] for row in rows}):
        path = root / manifest
        expected = [f"obv_handheld_{row['sequence'].replace('-', '_')}" for row in rows if row["manifest"] == manifest]
        if not path.is_file():
            report.fail(f"{manifest} missing; run preprocess_obv.py --manifests-only")
            continue
        listed = read_scene_list(path)
        if listed != expected:
            report.fail(f"{manifest} lists {len(listed)} scenes, the split file {len(expected)}")
            continue
        passed = sum(check_obv_scene(root / name, manifest.startswith("_train_"), report) for name in listed)
        if passed == len(listed):
            report.ok(f"{manifest}: {len(listed)} scenes")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check prepared dataset roots against the scene lists and the file contract the "
        "release configs read. Pass only the roots you want checked."
    )
    parser.add_argument("--config", choices=("v1.0", "v1.1"), required=True, help="v1.1 also covers v1.1-calib")
    parser.add_argument("--vivid", type=Path, help="VIVID_DIR, after repair_vivid_thermal_poses.py")
    parser.add_argument("--sthereo", type=Path)
    parser.add_argument("--dark3r", type=Path)
    parser.add_argument("--obv", type=Path, help="OBV_DIR with the OdomBeyondVision Handheld scenes (v1.1)")
    args = parser.parse_args()

    report = Report()
    if args.vivid:
        check_vivid(args.vivid, report)
    if args.sthereo:
        check_sthereo(args.sthereo, report)
    if args.dark3r:
        split = load_split("dark3r")
        check_dark3r(args.dark3r, list(dict.fromkeys(split["train"] + split["test"])), report)
    if args.obv:
        check_obv(args.obv, report)
    print(f"{report.checked} checks passed, {len(report.errors)} failed")
    if report.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

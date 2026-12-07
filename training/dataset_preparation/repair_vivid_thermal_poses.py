from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common import load_split

THERMAL_OPTICAL_POSE_FILE = "poses_T_thermal_optical.txt"
REPAIR_VERSION = "vivid_thermal_optical_pose_v1"


def load_poses(path: Path) -> np.ndarray:
    rows = np.loadtxt(path).reshape(-1, 3, 4)
    poses = np.repeat(np.eye(4)[None], len(rows), axis=0)
    poses[:, :3] = rows
    return poses


def project_so3(poses: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(poses[:, :3, :3])
    rotations = u @ vt
    negative = np.linalg.det(rotations) < 0
    if np.any(negative):
        u = u.copy()
        u[negative, :, -1] *= -1.0
        rotations = u @ vt
    result = poses.copy()
    result[:, :3, :3] = rotations
    return result


def load_depth(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    with np.load(path) as archive:
        return np.asarray(archive[archive.files[0]], dtype=np.float32)


def reproject(depth, k_source, target_from_source, k_target, shape):
    v, u = np.nonzero((depth > 0.1) & (depth < 80.0))
    if not len(u):
        return np.zeros(shape, dtype=np.float32)
    z = depth[v, u].astype(np.float64)
    points = np.column_stack(
        [(u - k_source[0, 2]) / k_source[0, 0] * z, (v - k_source[1, 2]) / k_source[1, 1] * z, z]
    )
    moved = points @ target_from_source[:3, :3].T + target_from_source[:3, 3]
    depth_target = moved[:, 2]
    keep = depth_target > 0.1
    moved, depth_target = moved[keep], depth_target[keep]
    columns = np.rint(moved[:, 0] / depth_target * k_target[0, 0] + k_target[0, 2]).astype(int)
    rows = np.rint(moved[:, 1] / depth_target * k_target[1, 1] + k_target[1, 2]).astype(int)
    height, width = shape
    inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    flat = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(flat, rows[inside] * width + columns[inside], depth_target[inside].astype(np.float32))
    flat[~np.isfinite(flat)] = 0.0
    return flat.reshape(height, width)


def depth_agreement(scene: Path, rgb_from_thermal: np.ndarray, samples: int) -> dict:
    k_rgb = np.loadtxt(scene / "cam_RGB.txt").reshape(3, 3)
    k_thermal = np.loadtxt(scene / "cam_T.txt").reshape(3, 3)
    stems = sorted(path.stem for path in (scene / "RGB").glob("*.png"))
    if not stems:
        raise ValueError(f"{scene.name}: no RGB frames")
    candidates = {"static_baseline": np.linalg.inv(rgb_from_thermal), "no_baseline": np.eye(4)}
    agreement = {name: [] for name in candidates}
    for index in np.linspace(0, len(stems) - 1, num=min(samples, len(stems))).astype(int):
        stem = stems[index]
        depth_rgb_path = next(iter((scene / "Depth_RGB").glob(f"{stem}.*")), None)
        depth_t_path = next(iter((scene / "Depth_T").glob(f"{stem}.*")), None)
        if depth_rgb_path is None or depth_t_path is None:
            continue
        depth_rgb = load_depth(depth_rgb_path)
        depth_t = load_depth(depth_t_path)
        k_depth = k_rgb.copy()
        rgb_image = cv2.imread(str(scene / "RGB" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        rgb_hw = rgb_image.shape[:2] if rgb_image is not None else None
        if rgb_hw is not None and depth_rgb.shape != tuple(rgb_hw):
            k_depth[0, 0] *= depth_rgb.shape[1] / rgb_hw[1]
            k_depth[0, 2] *= depth_rgb.shape[1] / rgb_hw[1]
            k_depth[1, 1] *= depth_rgb.shape[0] / rgb_hw[0]
            k_depth[1, 2] *= depth_rgb.shape[0] / rgb_hw[0]
        for name, transform in candidates.items():
            reprojected = reproject(depth_rgb, k_depth, transform, k_thermal, depth_t.shape)
            mask = (reprojected > 0) & (depth_t > 0)
            if mask.sum() < 100:
                continue
            relative = np.abs(reprojected[mask] - depth_t[mask]) / depth_t[mask]
            agreement[name].append(float(np.mean(relative < 0.03)))
    return {
        f"depth_t_agreement_within_3pct_{name}": (float(np.mean(values)) if values else None)
        for name, values in agreement.items()
    }


def repair_scene(scene: Path, *, force: bool, dry_run: bool, evidence_samples: int) -> dict:
    metadata_path = scene / "preprocess_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    previous = metadata.get("thermal_optical_pose_repair")
    if isinstance(previous, dict) and previous.get("version") == REPAIR_VERSION and not force:
        return {"scene": scene.name, "status": "already_repaired"}
    for name in ("poses_RGB.txt", "poses_T.txt", "Tr_T2RGB.txt", "cam_RGB.txt", "cam_T.txt"):
        if not (scene / name).is_file():
            raise FileNotFoundError(scene / name)
    legacy_thermal_name = "poses_T.txt"
    rgb_c2w = project_so3(load_poses(scene / "poses_RGB.txt"))
    rig_c2w_at_thermal = project_so3(load_poses(scene / legacy_thermal_name))
    rgb_from_thermal = np.loadtxt(scene / "Tr_T2RGB.txt").reshape(4, 4)
    if len(rgb_c2w) != len(rig_c2w_at_thermal):
        raise ValueError(f"{scene.name}: RGB/T pose count mismatch")
    frame_count = len(sorted((scene / "RGB").glob("*.png")))
    if frame_count != len(rgb_c2w):
        raise ValueError(f"{scene.name}: {frame_count} RGB frames vs {len(rgb_c2w)} poses")

    legacy_relative = np.linalg.inv(rgb_c2w) @ rig_c2w_at_thermal
    legacy_rotation_deg = np.degrees(Rotation.from_matrix(legacy_relative[:, :3, :3]).magnitude())
    baseline_rotation_deg = float(np.degrees(Rotation.from_matrix(rgb_from_thermal[:3, :3]).magnitude()))
    residual_vs_baseline_deg = np.degrees(
        Rotation.from_matrix(legacy_relative[:, :3, :3] @ rgb_from_thermal[:3, :3].T).magnitude()
    )
    if np.median(residual_vs_baseline_deg) < np.median(legacy_rotation_deg):
        raise ValueError(
            f"{scene.name}: poses_T.txt already contains the static baseline rotation "
            f"(median residual vs baseline {np.median(residual_vs_baseline_deg):.3f} deg < "
            f"{np.median(legacy_rotation_deg):.3f} deg); refusing to compose it twice"
        )

    thermal_c2w = project_so3(rig_c2w_at_thermal @ rgb_from_thermal)
    dynamic = np.linalg.inv(rgb_c2w) @ thermal_c2w @ np.linalg.inv(rgb_from_thermal)
    dynamic_translation_m = np.linalg.norm(dynamic[:, :3, 3], axis=1)
    dynamic_rotation_deg = np.degrees(Rotation.from_matrix(dynamic[:, :3, :3]).magnitude())
    evidence = depth_agreement(scene, rgb_from_thermal, evidence_samples)
    report = {
        "scene": scene.name,
        "status": "would_repair" if dry_run else "repaired",
        "num_frames": int(len(thermal_c2w)),
        "baseline_translation_m": float(np.linalg.norm(rgb_from_thermal[:3, 3])),
        "baseline_rotation_deg": baseline_rotation_deg,
        "legacy_relative_rotation_deg_median": float(np.median(legacy_rotation_deg)),
        "native_time_motion_translation_m_p50": float(np.percentile(dynamic_translation_m, 50)),
        "native_time_motion_translation_m_p95": float(np.percentile(dynamic_translation_m, 95)),
        "native_time_motion_rotation_deg_p95": float(np.percentile(dynamic_rotation_deg, 95)),
        **evidence,
    }
    if dry_run:
        return report

    output = scene / THERMAL_OPTICAL_POSE_FILE
    temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
    np.savetxt(temporary, thermal_c2w[:, :3].reshape(len(thermal_c2w), -1), fmt="%.12g")
    os.replace(temporary, output)
    metadata.update(
        {
            "canonical_format": metadata.get("canonical_format", "vivid-v1"),
            "source_dataset": metadata.get("source_dataset", "ViViD++"),
            "pose_convention": "c2w",
            "rgb_pose_file": "poses_RGB.txt",
            "thermal_pose_file": THERMAL_OPTICAL_POSE_FILE,
            "dynamic_thermal_to_rgb": True,
            "legacy_thermal_pose_file": legacy_thermal_name,
            "legacy_thermal_pose_frame": (
                "RGB rig pose at the thermal timestamp; static RGB<-thermal baseline not composed"
            ),
            "thermal_optical_pose_repair": {
                "version": REPAIR_VERSION,
                "method": "C2W_thermal(t_T) = C2W_rig(t_T) @ Tr_T2RGB, rotations projected onto SO(3)",
                **{key: value for key, value in report.items() if key not in ("scene", "status")},
            },
        }
    )
    temporary = metadata_path.with_name(metadata_path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, metadata_path)
    return report


def stage_scene(source: Path, destination: Path, copy: bool) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for child in sorted(source.iterdir()):
        if child.name.startswith(".") or child.name == THERMAL_OPTICAL_POSE_FILE:
            continue
        target = destination / child.name
        if child.name == "preprocess_metadata.json":
            if not target.exists():
                shutil.copy2(child, target)
            continue
        if target.is_symlink() or target.exists():
            if target.is_symlink() and target.resolve() != child.resolve():
                raise RuntimeError(f"{target} points to {target.resolve()}, expected {child.resolve()}")
            continue
        if copy:
            if child.is_dir():
                shutil.copytree(child, target)
            else:
                shutil.copy2(child, target)
        else:
            target.symlink_to(os.path.relpath(child.resolve(), destination.resolve()), target_is_directory=child.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write ViViD++ thermal-optical-frame poses (poses_T_thermal_optical.txt) and the "
        "preprocess_metadata.json flags the release configs read."
    )
    parser.add_argument("--source-root", type=Path, required=True, help="ViViD++ root from download_mirrors.py or preprocess_vivid.py")
    parser.add_argument(
        "--output-root", type=Path, help="separate root to create; scenes link back to --source-root (default: repair in place)"
    )
    parser.add_argument("--scenes", nargs="*", help="default: all train and test scenes in splits/vivid.json")
    parser.add_argument("--copy", action="store_true", help="copy unchanged files instead of symlinking them")
    parser.add_argument("--evidence-samples", type=int, default=12)
    parser.add_argument("--force", action="store_true", help="repair again even if already repaired")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    split = load_split("vivid")
    scenes = args.scenes or split["train"] + split["test"]
    source_root = args.source_root.resolve()
    output_root = (args.output_root or args.source_root).resolve()
    missing = [name for name in scenes if not (source_root / name / "poses_T.txt").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} scene(s) missing under {source_root}: {missing}")

    repaired = skipped = failed = 0
    for name in scenes:
        scene = output_root / name
        try:
            if output_root != source_root and not args.dry_run:
                stage_scene(source_root / name, scene, args.copy)
            report = repair_scene(
                scene if scene.exists() else source_root / name,
                force=args.force,
                dry_run=args.dry_run,
                evidence_samples=args.evidence_samples,
            )
        except Exception as error:
            failed += 1
            print(f"[FAIL] {name}: {error}", flush=True)
            continue
        if report["status"] == "already_repaired":
            skipped += 1
        else:
            repaired += 1
        print(json.dumps(report, sort_keys=True), flush=True)
    print(f"summary repaired={repaired} skipped={skipped} failed={failed} root={output_root}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

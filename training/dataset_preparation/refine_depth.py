from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

SOURCE = "https://github.com/Robbyant/lingbot-depth"
PRESETS = {
    "legacy": {"model": "robbyant/lingbot-depth-pretrain-vitl-14-v0.5", "revision": None},
    "anchored": {
        "model": "robbyant/lingbot-depth-postrain-dc-vitl14",
        "revision": "d1b06f7538d4b56387412799c528542c795df169",
    },
}
MODALITIES = {
    "rgb": ("RGB", "Depth_RGB", "Depth_RGB_refined", "cam_RGB.txt", "rgb_raw_depth_dir"),
    "thermal": ("Thermal", "Depth_T", "Depth_T_refined", "cam_T.txt", "thermal_raw_depth_dir"),
}
POSE_BRACKET_POLICY = "max_span_with_exact_sample_exception_v1"
ANCHORED_SOURCES = {"OdomBeyondVision"}
ATTENTION_BACKEND = "batch1_native_sdpa_exact_nested_unwrap_v1"
ANCHORED_METRIC_SCALE_POLICY = "depth_completion_checkpoint_shape_gate_then_sensor_median_and_raw_anchor_v3"
LOGGER = logging.getLogger("refine_depth")


def find_lingbot(explicit: str | None) -> Path:
    candidates = [explicit, os.environ.get("LINGBOT_DEPTH_DIR"), str(Path.home() / "lingbot-depth")]
    for candidate in candidates:
        if candidate and (Path(candidate).expanduser() / "mdm").is_dir():
            return Path(candidate).expanduser().resolve()
    raise SystemExit(f"LingBot-Depth not found. Clone {SOURCE} and pass --lingbot-path or set LINGBOT_DEPTH_DIR.")


def lingbot_commit(path: Path) -> str:
    head = path / ".git" / "HEAD"
    if not head.is_file():
        return "unknown"
    value = head.read_text().strip()
    if not value.startswith("ref: "):
        return value
    ref = path / ".git" / value[5:]
    return ref.read_text().strip() if ref.is_file() else "unknown"


def enable_exact_batch_one_native_sdpa(model) -> str:
    if not hasattr(model, "enable_pytorch_native_sdpa"):
        raise RuntimeError("LingBot model lacks the PyTorch SDPA adapter")
    model.enable_pytorch_native_sdpa()
    from mdm.model.dinov2_rgbd.layers.block import Block

    def batch_one_forward(block, value):
        if isinstance(value, list):
            if len(value) != 1:
                raise RuntimeError("The native-SDPA LingBot path is exact only for batch size one")
            return [Block.forward(block, value[0])]
        return Block.forward(block, value)

    for block in model.encoder.backbone.blocks:
        block.forward = MethodType(batch_one_forward, block)
    return ATTENTION_BACKEND


def normalize_intrinsics(intrinsics: np.ndarray, width: int, height: int) -> np.ndarray:
    result = np.asarray(intrinsics, dtype=np.float32).copy()
    result[0] /= float(width)
    result[1] /= float(height)
    return result


def load_depth(path_without_suffix: Path) -> np.ndarray | None:
    for suffix in (".npz", ".npy"):
        path = path_without_suffix.with_suffix(suffix)
        if not path.is_file():
            continue
        if suffix == ".npz":
            with np.load(path) as archive:
                if not archive.files:
                    raise ValueError(f"Empty depth archive: {path}")
                return np.asarray(archive[archive.files[0]], dtype=np.float32)
        return np.asarray(np.load(path), dtype=np.float32)
    return None


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def read_thermal_legacy(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read thermal image: {path}")
    values = image.astype(np.float32)
    if values.ndim == 3:
        values = values[:, :, 0]
    low, high = np.percentile(values, [1, 99])
    if high - low < 1e-3:
        low, high = values.min(), values.max()
    if high > low:
        values = (np.clip(values, low, high) - low) / (high - low)
    else:
        values = np.zeros_like(values)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply((values * 255).astype(np.uint8))
    return np.stack([gray] * 3, axis=-1).astype(np.float32) / 255.0


def read_thermal_anchored(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read thermal image: {path}")
    values = image.astype(np.float32)
    if values.ndim == 3:
        values = values[:, :, 0]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError(f"Thermal image has no finite values: {path}")
    low, high = np.percentile(finite, [1.0, 99.0])
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high > low:
        values = (np.clip(values, low, high) - low) / (high - low)
    else:
        values = np.zeros_like(values)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.rint(values * 255.0).astype(np.uint8))
    return np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32) / 255.0


def atomic_save_depth(path: Path, depth: np.ndarray) -> None:
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(temporary, depth=np.asarray(depth, dtype=np.float32))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: dict) -> None:
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".json", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def depth_stems(directory: Path) -> list[str]:
    return sorted(
        {
            path.stem
            for pattern in ("*.npz", "*.npy")
            for path in directory.glob(pattern)
            if not path.name.startswith(".")
        },
        key=int,
    )


def stem_digest(stems) -> str:
    ordered = sorted((str(stem) for stem in stems), key=int)
    return hashlib.sha256(("\n".join(ordered) + "\n").encode("utf-8")).hexdigest()


def output_is_valid(path: Path, expected_shape: tuple[int, int]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path) as archive:
            depth = np.asarray(archive[archive.files[0]])
        return depth.ndim == 2 and depth.shape == expected_shape and np.isfinite(depth).all() and np.any(depth > 0)
    except Exception:
        return False


def infer(model, image, sparse, intrinsics, device, resolution_level) -> np.ndarray:
    height, width = image.shape[:2]
    output = model.infer(
        torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device),
        depth_in=torch.from_numpy(sparse).unsqueeze(0).to(device),
        intrinsics=torch.from_numpy(normalize_intrinsics(intrinsics, width, height)).unsqueeze(0).to(device),
        resolution_level=resolution_level,
        apply_mask=False,
    )
    return output["depth"].squeeze().float().cpu().numpy()


def refine_legacy(model, scene: Path, modality: str, device, args) -> dict:
    image_name, raw_name, output_name, intrinsics_name, _ = MODALITIES[modality]
    image_dir, raw_dir, output_dir = scene / image_name, scene / raw_name, scene / output_name
    intrinsics_path = scene / intrinsics_name
    for required in (image_dir, raw_dir, intrinsics_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing refinement input: {required}")
    output_dir.mkdir(parents=True, exist_ok=True)
    intrinsics = np.loadtxt(intrinsics_path).reshape(3, 3).astype(np.float64)
    processed = skipped = 0
    failures = []
    for stem in depth_stems(raw_dir):
        output_path = output_dir / f"{stem}.npz"
        if not args.overwrite and output_path.exists():
            skipped += 1
            continue
        image_path = image_dir / f"{stem}.png"
        if not image_path.exists():
            failures.append({"frame": stem, "error": "image not found"})
            continue
        image = read_rgb(image_path) if modality == "rgb" else read_thermal_legacy(image_path)
        height, width = image.shape[:2]
        sparse = load_depth(raw_dir / stem)
        if sparse.shape[:2] != (height, width):
            sparse = cv2.resize(sparse, (width, height), interpolation=cv2.INTER_NEAREST)
        sparse = np.nan_to_num(sparse, nan=0.0, posinf=0.0, neginf=0.0)
        try:
            with torch.no_grad():
                refined = infer(model, image, sparse.astype(np.float32), intrinsics, device, args.resolution_level)
        except Exception as error:
            failures.append({"frame": stem, "error": str(error)})
            LOGGER.error("[%s/%s/%s] %s", scene.name, modality, stem, error)
            continue
        refined = np.clip(np.nan_to_num(refined, nan=0.0, posinf=0.0, neginf=0.0), 0.0, args.max_depth)
        np.savez_compressed(output_path, refined)
        processed += 1
    return {"scene": scene.name, "modality": modality, "processed": processed, "skipped": skipped, "failures": failures}


def refine_anchored(model, scene: Path, modality: str, device, args) -> dict:
    image_name, default_raw_name, output_name, intrinsics_name, raw_key = MODALITIES[modality]
    metadata_path = scene / "preprocess_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    source_dataset = str(metadata.get("source_dataset", ""))
    if source_dataset not in ANCHORED_SOURCES:
        raise RuntimeError(f"{scene.name}: the anchored preset is defined for {sorted(ANCHORED_SOURCES)}, got {source_dataset!r}")
    if (
        not metadata.get("raw_depth_motion_compensated", False)
        or not metadata.get("raw_depth_intra_scan_deskewed", False)
        or metadata.get("pose_interpolation_bracket_policy") != POSE_BRACKET_POLICY
    ):
        raise RuntimeError(f"{scene.name} lacks motion-compensated raw depth; re-run its converter first")
    raw_name = str(metadata.get(raw_key, default_raw_name))
    if Path(raw_name).name != raw_name:
        raise ValueError(f"Unsafe {raw_key}={raw_name!r} in {metadata_path}")
    image_dir, raw_dir, output_dir = scene / image_name, scene / raw_name, scene / output_name
    intrinsics_path = scene / intrinsics_name
    for required in (image_dir, raw_dir, intrinsics_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing refinement input: {required}")
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = output_dir / "_lingbot_depth.json"
    incomplete_path = output_dir / "_lingbot_depth.incomplete.json"
    prior = json.loads(sidecar_path.read_text()) if sidecar_path.is_file() else None
    if prior is not None and not args.overwrite:
        if (prior.get("model"), prior.get("model_revision")) != (args.model, args.model_revision):
            raise RuntimeError(
                f"{output_dir} was generated by {prior.get('model')}@{prior.get('model_revision')}; use --overwrite"
            )

    intrinsics = np.loadtxt(intrinsics_path).reshape(3, 3).astype(np.float64)
    image_stems = {path.stem for path in image_dir.glob("*.png")}
    geometry_excluded = {str(stem) for stem in metadata.get("geometry_excluded_frames", [])}
    lingbot_excluded = {str(stem) for stem in metadata.get("lingbot_excluded_frames", [])}
    unknown = (geometry_excluded | lingbot_excluded) - image_stems
    if unknown:
        raise ValueError(f"exclusions contain unknown image stems: {sorted(unknown)[:10]}")
    raw_expected_stems = image_stems - geometry_excluded
    expected_stems = raw_expected_stems - lingbot_excluded
    raw_stems = set(depth_stems(raw_dir))
    if raw_expected_stems - raw_stems or raw_stems - image_stems:
        raise RuntimeError(
            f"Raw-depth/image mismatch in {scene.name}/{modality}: "
            f"missing={sorted(raw_expected_stems - raw_stems, key=int)[:10]} "
            f"extra={sorted(raw_stems - image_stems, key=int)[:10]}"
        )
    stems = sorted(expected_stems, key=int)
    if not stems:
        raise ValueError(f"No raw depth files in {raw_dir}")
    stale = sorted(set(depth_stems(output_dir)) - expected_stems, key=int)
    if stale:
        raise RuntimeError(f"{output_dir} holds {len(stale)} outputs for excluded/unknown frames (first={stale[:10]})")
    if (
        prior is not None
        and not args.overwrite
        and prior.get("geometry_valid_stem_sha256") == stem_digest(expected_stems)
        and set(depth_stems(output_dir)) == expected_stems
    ):
        return {**prior, "status": "verified_existing"}
    sidecar_path.unlink(missing_ok=True)
    incomplete_path.unlink(missing_ok=True)

    processed = skipped = 0
    statistics = {name: [] for name in ("input", "output", "ratio", "ratio_raw", "correlation", "log_error", "points")}
    corrections, failures, validated_existing = [], [], set()
    for stem in stems:
        output_path = output_dir / f"{stem}.npz"
        try:
            image_path = image_dir / f"{stem}.png"
            image = read_rgb(image_path) if modality == "rgb" else read_thermal_anchored(image_path)
            height, width = image.shape[:2]
            if not args.overwrite and output_is_valid(output_path, (height, width)):
                validated_existing.add(stem)
                skipped += 1
                continue
            sparse = load_depth(raw_dir / stem)
            if sparse is None:
                raise FileNotFoundError(f"Missing raw depth for {stem}")
            if sparse.shape != (height, width):
                sparse = cv2.resize(sparse, (width, height), interpolation=cv2.INTER_NEAREST)
            sparse = np.nan_to_num(sparse, nan=0.0, posinf=0.0, neginf=0.0)
            sparse[(sparse <= 0.0) | (sparse > args.max_depth)] = 0.0
            sparse_valid = sparse > 0
            sparse_point_count = int(sparse_valid.sum())
            if sparse_point_count < args.min_sparse_points:
                raise ValueError(f"only {sparse_point_count} valid sparse points (<{args.min_sparse_points})")

            refined = infer(model, image, sparse, intrinsics, device, args.resolution_level)
            if refined.shape != (height, width):
                raise ValueError(f"LingBot output shape {refined.shape} differs from {(height, width)}")
            refined = np.nan_to_num(refined, nan=0.0, posinf=0.0, neginf=0.0)
            refined = np.clip(refined, 0.0, args.max_depth).astype(np.float32)
            valid_fraction = float(np.mean(refined > 0))
            if valid_fraction < args.min_output_fraction:
                raise ValueError(f"dense output fraction {valid_fraction:.4f} below {args.min_output_fraction:.4f}")

            ratio_valid = sparse_valid & (refined > 0)
            raw_ratio = float(np.median(refined[ratio_valid] / sparse[ratio_valid]))
            if not np.isfinite(raw_ratio) or raw_ratio <= 0.0:
                raise ValueError(f"invalid sparse-point scale ratio {raw_ratio}")
            valid_indices = np.flatnonzero(ratio_valid)
            if len(valid_indices) > args.max_shape_gate_points:
                valid_indices = valid_indices[
                    np.linspace(0, len(valid_indices) - 1, args.max_shape_gate_points).astype(np.int64)
                ]
            predicted_samples = refined.reshape(-1)[valid_indices]
            sparse_samples = sparse.reshape(-1)[valid_indices]
            correlation = float(spearmanr(predicted_samples, sparse_samples).statistic)
            log_error_p90 = float(
                np.percentile(np.abs(np.log(np.maximum(predicted_samples / sparse_samples / raw_ratio, 1e-8))), 90)
            )
            if (
                not np.isfinite(correlation)
                or correlation < args.min_sparse_rank_correlation
                or log_error_p90 > args.max_aligned_log_error_p90
            ):
                raise ValueError(
                    f"dense-shape gate failed: spearman={correlation:.4f} (min={args.min_sparse_rank_correlation}), "
                    f"aligned_log_error_p90={log_error_p90:.4f} (max={args.max_aligned_log_error_p90})"
                )
            correction = 1.0
            if not args.min_sparse_scale_ratio <= raw_ratio <= args.max_sparse_scale_ratio:
                if not args.min_fallback_sparse_scale_ratio <= raw_ratio <= args.max_fallback_sparse_scale_ratio:
                    raise ValueError(
                        f"sparse-point scale ratio {raw_ratio:.4f} outside safe fallback "
                        f"[{args.min_fallback_sparse_scale_ratio}, {args.max_fallback_sparse_scale_ratio}]"
                    )
                correction = 1.0 / raw_ratio
                refined = np.clip(refined * correction, 0.0, args.max_depth).astype(np.float32)
                ratio_valid = sparse_valid & (refined > 0)
            ratio = float(np.median(refined[ratio_valid] / sparse[ratio_valid]))
            if not args.min_sparse_scale_ratio <= ratio <= args.max_sparse_scale_ratio:
                raise ValueError(
                    f"post-calibration sparse-point scale ratio {ratio:.4f} outside "
                    f"[{args.min_sparse_scale_ratio}, {args.max_sparse_scale_ratio}]"
                )
            refined[sparse_valid] = sparse[sparse_valid]
            ratio = float(np.median(refined[sparse_valid] / sparse[sparse_valid]))
            atomic_save_depth(output_path, refined)
            processed += 1
            statistics["points"].append(sparse_point_count)
            statistics["input"].append(float(np.mean(sparse_valid)))
            statistics["output"].append(valid_fraction)
            statistics["ratio"].append(ratio)
            statistics["ratio_raw"].append(raw_ratio)
            statistics["correlation"].append(correlation)
            statistics["log_error"].append(log_error_p90)
            if correction != 1.0:
                corrections.append(correction)
        except Exception as error:
            failures.append({"frame": stem, "error": str(error)})
            LOGGER.error("[%s/%s/%s] %s", scene.name, modality, stem, error)
            if len(failures) >= args.max_failures_per_task:
                break

    failed_stems = {row["frame"] for row in failures}
    missing = []
    for stem in stems:
        if stem in validated_existing and stem not in failed_stems:
            continue
        image = cv2.imread(str(image_dir / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if stem in failed_stems or image is None or not output_is_valid(output_dir / f"{stem}.npz", image.shape[:2]):
            missing.append(stem)
    extra_after = sorted(set(depth_stems(output_dir)) - expected_stems, key=int)

    def aggregate(values, reducer):
        return float(reducer(values)) if values else None

    report = {
        "source": SOURCE,
        "model": args.model,
        "model_revision": args.model_revision,
        "lingbot_git_commit": args.lingbot_git_commit,
        "attention_backend": args.lingbot_attention_backend,
        "scene": scene.name,
        "modality": modality,
        "raw_depth_directory": raw_name,
        "refined_depth_directory": output_name,
        "raw_depth_preserved_for_evaluation": True,
        "source_dataset": source_dataset,
        "geometry_contract_version": 1,
        "pose_interpolation_bracket_policy": metadata.get("pose_interpolation_bracket_policy"),
        "num_image_frames": len(image_stems),
        "num_geometry_excluded": len(geometry_excluded),
        "num_lingbot_excluded": len(lingbot_excluded),
        "lingbot_excluded_stem_sha256": stem_digest(lingbot_excluded),
        "geometry_valid_stem_sha256": stem_digest(expected_stems),
        "thermal_input_adapter": "raw percentile[1,99] + CLAHE + grayscale-to-3ch" if modality == "thermal" else None,
        "resolution_level": args.resolution_level,
        "max_depth_m": args.max_depth,
        "num_expected": len(stems),
        "num_processed_this_run": processed,
        "num_skipped_existing": skipped,
        "num_missing": len(missing),
        "num_extra": len(extra_after),
        "num_failures": len(failures),
        "extra_first": extra_after[:20],
        "missing_first": missing[:20],
        "failures_first": failures[:20],
        "input_valid_fraction_mean": aggregate(statistics["input"], np.mean),
        "output_valid_fraction_mean": aggregate(statistics["output"], np.mean),
        "sparse_point_scale_ratio_median": aggregate(statistics["ratio"], np.median),
        "sparse_point_scale_ratio_raw_median": aggregate(statistics["ratio_raw"], np.median),
        "sparse_rank_correlation_min": aggregate(statistics["correlation"], np.min),
        "sparse_rank_correlation_median": aggregate(statistics["correlation"], np.median),
        "aligned_log_error_p90_max": aggregate(statistics["log_error"], np.max),
        "aligned_log_error_p90_median": aggregate(statistics["log_error"], np.median),
        "dense_shape_gate": {
            "max_points": args.max_shape_gate_points,
            "min_sparse_rank_correlation": args.min_sparse_rank_correlation,
            "max_aligned_log_error_p90": args.max_aligned_log_error_p90,
        },
        "metric_scale_alignment_policy": ANCHORED_METRIC_SCALE_POLICY,
        "raw_measurements_hard_anchored": True,
        "metric_scale_nominal_range": [args.min_sparse_scale_ratio, args.max_sparse_scale_ratio],
        "metric_scale_safe_fallback_range": [args.min_fallback_sparse_scale_ratio, args.max_fallback_sparse_scale_ratio],
        "num_metric_scale_calibrated": len(corrections),
        "metric_scale_correction_median": float(np.median(corrections)) if corrections else None,
        "min_sparse_points_required": args.min_sparse_points,
        "processed_sparse_point_count_min": int(min(statistics["points"])) if statistics["points"] else None,
    }
    if not missing and not extra_after and not failures:
        atomic_write_json(sidecar_path, report)
    else:
        report["failures"] = failures
        atomic_write_json(incomplete_path, report)
    return report


def resolve_scenes(args) -> list[Path]:
    root = args.data_root.resolve()
    names = []
    for manifest in args.scenes_file or []:
        names += [
            line.strip()
            for line in manifest.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    names += list(args.scenes or [])
    if not names:
        names = sorted(path.name for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    scenes = [(Path(name) if Path(name).is_absolute() else root / name).resolve() for name in names]
    return list(dict.fromkeys(scenes))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Densify raw sensor depth into Depth_*_refined with LingBot-Depth ({SOURCE}) for training."
    )
    parser.add_argument(
        "--preset",
        required=True,
        choices=sorted(PRESETS),
        help="legacy: ViViD++/STheReO (v1.0-era refinement); anchored: OdomBeyondVision (v1.1, provenance sidecars)",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*")
    parser.add_argument("--scenes-file", type=Path, action="append", help="scene manifest file; its scene names are relative to --data-root")
    parser.add_argument("--modalities", nargs="+", choices=sorted(MODALITIES), default=sorted(MODALITIES))
    parser.add_argument("--model", help="default: the preset's checkpoint")
    parser.add_argument("--model-revision", help="default: the preset's pinned revision")
    parser.add_argument("--lingbot-path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution-level", type=int, default=9)
    parser.add_argument("--max-depth", type=float, default=200.0)
    parser.add_argument("--min-sparse-points", type=int, default=8)
    parser.add_argument("--min-output-fraction", type=float, default=0.25)
    parser.add_argument("--min-sparse-scale-ratio", type=float, default=0.5)
    parser.add_argument("--max-sparse-scale-ratio", type=float, default=2.0)
    parser.add_argument("--min-fallback-sparse-scale-ratio", type=float, default=0.1)
    parser.add_argument("--max-fallback-sparse-scale-ratio", type=float, default=10.0)
    parser.add_argument("--max-shape-gate-points", type=int, default=8192)
    parser.add_argument("--min-sparse-rank-correlation", type=float, default=0.6)
    parser.add_argument("--max-aligned-log-error-p90", type=float, default=0.7)
    parser.add_argument("--max-failures-per-task", type=int, default=10)
    parser.add_argument("--num-shards", type=int, default=1, help="split scene-modality tasks across processes")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("Require 0 <= shard-index < num-shards")
    args.model = args.model or PRESETS[args.preset]["model"]
    args.model_revision = args.model_revision or PRESETS[args.preset]["revision"]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lingbot_path = find_lingbot(args.lingbot_path)
    args.lingbot_git_commit = lingbot_commit(lingbot_path)
    sys.path.insert(0, str(lingbot_path))
    from mdm.model.v2 import MDMModel

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    LOGGER.info("Loading %s on %s", args.model, device)
    model = MDMModel.from_pretrained(args.model, revision=args.model_revision).to(device).eval()
    args.lingbot_attention_backend = (
        enable_exact_batch_one_native_sdpa(model) if args.preset == "anchored" else "lingbot default"
    )

    tasks = [(scene, modality) for scene in resolve_scenes(args) for modality in args.modalities]
    tasks = [task for index, task in enumerate(tasks) if index % args.num_shards == args.shard_index]
    LOGGER.info("Shard %d/%d owns %d scene-modality tasks", args.shard_index, args.num_shards, len(tasks))
    refine = refine_anchored if args.preset == "anchored" else refine_legacy
    failed = 0
    for scene, modality in tasks:
        if not scene.is_dir():
            failed += 1
            LOGGER.error("[%s] scene directory not found", scene)
            continue
        try:
            report = refine(model, scene, modality, device, args)
        except Exception as error:
            failed += 1
            LOGGER.exception("[%s/%s] task failed: %s", scene.name, modality, error)
            continue
        LOGGER.info("%s", json.dumps({key: report[key] for key in sorted(report) if not key.endswith("_first")}))
        failed += int(bool(report.get("failures")) or bool(report.get("num_missing")) or bool(report.get("num_extra")))
    if failed:
        raise SystemExit(f"{failed} refinement tasks are incomplete")


if __name__ == "__main__":
    main()

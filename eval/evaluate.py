import argparse
import io
import json
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path[0] = REPO_ROOT
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2
import numpy as np
import torch

from darkvggt.utils.calibration import prepare_calibration
from darkvggt.utils.load_fn import load_and_preprocess_images
from darkvggt.utils.pose_enc import pose_encoding_to_extri_intri

from eval import datasets, metrics


REPORT_COLUMNS = (
    ("abs_rel", "AbsRel", ".4f"),
    ("delta1", "d<1.25", ".4f"),
    ("ate", "ATE", ".4f"),
    ("AUC@30", "AUC@30", ".4f"),
    ("rpe_t", "RPE_t", ".4f"),
    ("rpe_r", "RPE_r", ".3f"),
    ("RRA@30", "RRA@30", ".4f"),
    ("RTA@30", "RTA@30", ".4f"),
)


def thermal_png_buffers(thermal_paths, rgb_paths):
    """
    Preprocess the thermal frames of a window as in training.

    Each frame gets a 1-99 % percentile stretch, CLAHE and the inferno colormap and is resized to the size of the
    RGB frames.

    Returns:
        In-memory PNG buffers for load_and_preprocess_images, or None if a frame is missing or unreadable.
    """
    target_hw = None
    for path in rgb_paths:
        if path and os.path.exists(path):
            image = cv2.imread(path)
            if image is not None:
                target_hw = image.shape[:2]
                break

    buffers = []
    for path in thermal_paths:
        if path is None or not os.path.exists(path):
            return None
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        img_f = raw.astype(np.float32)
        if len(img_f.shape) == 3:
            img_f = img_f[:, :, 0]
        lo, hi = np.percentile(img_f, (1, 99))
        if hi - lo < 1e-3:
            lo, hi = img_f.min(), img_f.max()
        if hi > lo:
            img_f = np.clip(img_f, lo, hi)
            img_f = (img_f - lo) / (hi - lo) * 255.0
        else:
            img_f = np.zeros_like(img_f)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img_f.astype(np.uint8))
        colored = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        if target_hw is not None and colored.shape[:2] != target_hw:
            colored = cv2.resize(colored, (target_hw[1], target_hw[0]))
        ok, encoded = cv2.imencode(".png", colored)
        if not ok:
            return None
        buffers.append(io.BytesIO(encoded.tobytes()))
    return buffers


@torch.no_grad()
def run_inference(model, rgb_paths, device, dtype, thermal_buffers=None, calibration=None):
    """
    Run the model on one window.

    Args:
        model: VGGT-1B or DarkVGGT model.
        rgb_paths: Paths of the S RGB frames.
        device: Inference device.
        dtype: Autocast dtype.
        thermal_buffers: Preprocessed thermal frames (see thermal_png_buffers), or None for RGB-only inference.
        calibration: Window calibration (see datasets.read_calibration); required by calibration-aware models.

    Returns:
        Tuple (depths, poses_c2w): S predicted depth maps [H, W] (empty without a depth head) and the predicted
        camera-to-world poses [S, 4, 4] (None without a camera head).
    """
    images = load_and_preprocess_images(rgb_paths).to(device)
    num_frames = images.shape[0]
    image_hw = images.shape[-2:]

    inputs = {}
    if thermal_buffers is not None:
        inputs["thermal_images"] = load_and_preprocess_images(thermal_buffers).to(device)
        calibration_inputs = None if calibration is None else prepare_calibration(calibration, num_frames, image_hw, device)
        if calibration_inputs is None and getattr(model.aggregator, "enable_calibration_aware_fusion", False):
            raise RuntimeError(
                "Calibration-aware checkpoint cannot run multimodal evaluation "
                "without cam_RGB.txt, cam_T.txt, and Tr_T2RGB.txt"
            )
        inputs.update(calibration_inputs or {})

    with torch.amp.autocast("cuda", dtype=dtype):
        predictions = model(images, **inputs)

    depths = []
    if "depth" in predictions:
        depth = predictions["depth"].squeeze(0).squeeze(-1)
        depths = [depth[i].float().cpu().numpy() for i in range(num_frames)]

    poses_c2w = None
    if "pose_enc" in predictions:
        extrinsics, _ = pose_encoding_to_extri_intri(predictions["pose_enc"], image_size_hw=image_hw)
        w2c = extrinsics.squeeze(0).float().cpu().numpy()
        poses_c2w = np.zeros((num_frames, 4, 4), dtype=np.float64)
        for i in range(num_frames):
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :] = w2c[i]
            try:
                poses_c2w[i] = np.linalg.inv(mat)
            except np.linalg.LinAlgError:
                poses_c2w[i] = np.eye(4)
    return depths, poses_c2w


def evaluate_window(model, window, device, dtype, use_thermal):
    """Metrics of one window (see metrics.window_metrics); None if a thermal frame is missing or nothing is scored."""
    thermal_buffers = None
    if use_thermal:
        thermal_buffers = thermal_png_buffers(window["thermal_paths"], window["rgb_paths"])
        if thermal_buffers is None:
            return None
    pred_depths, pred_poses = run_inference(
        model, window["rgb_paths"], device, dtype,
        thermal_buffers=thermal_buffers, calibration=window["calibration"],
    )
    gt_depths = [datasets.load_depth(path, window["depth_format"]) for path in window["depth_paths"]]
    result = metrics.window_metrics(pred_depths, gt_depths, pred_poses, window["poses"])
    return result or None


def summarize(scene_results):
    """
    Aggregate scene results.

    Returns:
        Dict with ``scenes``, ``datasets`` (mean over the scenes of each dataset), ``overall`` (mean over the
        datasets) and ``overall_scene_micro`` (mean over all scenes).
    """
    by_dataset = {}
    for key, result in scene_results.items():
        by_dataset.setdefault(key.split("/", 1)[0], []).append(result)
    dataset_means = {name: metrics.mean_metrics(results) for name, results in by_dataset.items()}
    return {
        "scenes": scene_results,
        "datasets": dataset_means,
        "overall": metrics.mean_metrics(list(dataset_means.values())),
        "overall_scene_micro": metrics.mean_metrics(
            [result for results in by_dataset.values() for result in results]
        ),
    }


def evaluate(
    model,
    benchmarks,
    roots,
    use_thermal=True,
    device=None,
    output_dir=None,
    tag="model",
    frame_check=False,
    return_windows=False,
):
    """
    Evaluate a model on a set of benchmarks.

    Every benchmark receives thermal input when ``use_thermal``.

    Args:
        model: VGGT-1B or DarkVGGT model, optionally wrapped in DDP.
        benchmarks: Benchmark names or presets (BENCHMARK_PRESETS).
        roots: Data roots keyed by benchmark name ("dark3r_zero_shot" uses "dark3r").
        use_thermal: Feed thermal frames on the RGB-T benchmarks.
        device: Inference device (default: the device of the model).
        output_dir: If set, write ``<tag>.json`` (summary and per-window metrics) and ``<tag>.txt`` (report).
        tag: Name of the run in logs and output files.
        frame_check: Compare the windows with eval/frames/<benchmark>.json (see datasets.check_frames).
        return_windows: Add the per-window metrics to the returned summary.

    Returns:
        Summary dict (see summarize).
    """
    model = getattr(model, "module", model)
    if device is None:
        device = next(model.parameters()).device
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    benchmarks = expand_benchmarks(benchmarks)

    loaded = []
    for name in benchmarks:
        root = roots.get(datasets.ROOT_KEYS.get(name, name))
        if not root:
            raise ValueError(f"No data root given for benchmark {name!r}")
        scenes = datasets.load_benchmark(name, root)
        if frame_check:
            datasets.check_frames(name, scenes)
        loaded.append((name, scenes))

    scene_results, window_results = {}, {}
    was_training = model.training
    model.eval()
    try:
        for name, scenes in loaded:
            for scene in scenes:
                key = f"{scene['dataset']}/{scene['scene']}"
                start = time.time()
                windows = []
                for window in scene["windows"]:
                    result = evaluate_window(model, window, device, dtype, use_thermal)
                    windows.append({
                        "window": window["window"],
                        "frames": [os.path.basename(p) for p in window["rgb_paths"]],
                        "metrics": result,
                    })
                evaluated = [w["metrics"] for w in windows if w["metrics"]]
                scene_results[key] = {
                    **metrics.scene_metrics(evaluated),
                    "windows": len(windows),
                    "windows_evaluated": len(evaluated),
                }
                window_results[key] = windows
                print(f"[eval] {tag} {key}: {len(evaluated)}/{len(windows)} windows, {time.time() - start:.1f}s", flush=True)
    finally:
        if was_training:
            model.train()

    summary = summarize(scene_results)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"{tag}.json"), "w") as handle:
            json.dump({**summary, "windows": _serializable_windows(window_results)}, handle, indent=2)
        with open(os.path.join(output_dir, f"{tag}.txt"), "w") as handle:
            handle.write(format_report(summary, tag) + "\n")
    if return_windows:
        summary["windows"] = window_results
    return summary


def expand_benchmarks(benchmarks):
    """Check the benchmark names, keeping the order and dropping duplicates."""
    names = []
    for name in benchmarks:
        if name not in datasets.BENCHMARKS:
            raise ValueError(f"Unknown benchmark {name!r}; expected one of {sorted(datasets.BENCHMARKS)}")
        if name not in names:
            names.append(name)
    if "dark3r" in names and "dark3r_zero_shot" in names:
        raise ValueError("dark3r and dark3r_zero_shot share their scenes; request one of them")
    return names


def _serializable_windows(window_results):
    out = {}
    for key, windows in window_results.items():
        out[key] = [
            {
                "window": w["window"],
                "frames": w["frames"],
                "metrics": None if w["metrics"] is None else {
                    k: float(v) for k, v in w["metrics"].items() if k != "pose_pair_errors" and v is not None
                },
            }
            for w in windows
        ]
    return out


def format_report(summary, tag):
    """Format a summary as a text table: every scene, the dataset means and the overall means."""
    header = f"  {'':<44}{'win':>6}" + "".join(f"{label:>10}" for _, label, _ in REPORT_COLUMNS)

    def row(label, values, windows=""):
        cells = "".join(
            f"{values[key]:>10{fmt}}" if values.get(key) is not None else f"{'--':>10}"
            for key, _, fmt in REPORT_COLUMNS
        )
        return f"  {label:<44}{windows:>6}" + cells

    lines = [f"== {tag}", header]
    for dataset, mean in summary["datasets"].items():
        for key, result in summary["scenes"].items():
            if key.split("/", 1)[0] == dataset:
                lines.append(row(key, result, f"{result['windows_evaluated']}/{result['windows']}"))
        lines.append(row(f"{dataset} mean", mean))
    lines.append(row("overall (dataset macro)", summary["overall"]))
    lines.append(row("overall (scene micro)", summary["overall_scene_micro"]))
    return "\n".join(lines)


def main():
    from eval.model import MODELS, build_model

    parser = argparse.ArgumentParser(description="Evaluate VGGT-1B or a DarkVGGT release model.")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--checkpoint", help="DarkVGGT release checkpoint (not needed for vggt-1b)")
    parser.add_argument("--vggt-checkpoint", required=True, help="VGGT-1B weights the release models build on")
    parser.add_argument(
        "--dataset", nargs="+", default=["vivid", "sthereo"],
        help=f"datasets to evaluate on, read from dataset/<name>: {sorted(datasets.BENCHMARKS)}",
    )
    parser.add_argument("--output-dir", default="eval_results")
    parser.add_argument("--no-frame-check", action="store_true", help="skip comparing windows with eval/frames/*.json")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    roots = {name: os.path.join(REPO_ROOT, datasets.DATA_DIR, name) for name in datasets.BENCHMARKS if name not in datasets.ROOT_KEYS}
    model = build_model(args.model, args.checkpoint, args.vggt_checkpoint, device=args.device)
    summary = evaluate(
        model, args.dataset, roots,
        use_thermal=args.model != "vggt-1b",
        device=torch.device(args.device),
        output_dir=args.output_dir,
        tag=args.model,
        frame_check=not args.no_frame_check,
    )
    print(format_report(summary, args.model))


if __name__ == "__main__":
    main()

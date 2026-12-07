import glob
import os
import tempfile

import torch
import yaml

from darkvggt.models.darkvggt import DarkVGGT
from darkvggt.utils.calibration import prepare_calibration, read_calibration
from darkvggt.utils.load_fn import load_and_preprocess_images
from darkvggt.utils.thermal import preprocess_thermal

EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG")
MODEL_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training", "config", "model")
VERSIONS = {
    "v1.0": "darkvggt_v1.0",
    "v1.1": "darkvggt_v1.1",
    "v1.1-calib": "darkvggt_v1.1_calib",
}
CALIBRATED_VERSIONS = ("v1.1-calib",)
LORA_RANK = 64
LORA_ALPHA = 128.0


def list_images(folder):
    paths = sorted(p for pattern in EXTENSIONS for p in glob.glob(os.path.join(folder, pattern)))
    if not paths:
        raise SystemExit(f"no images under {folder}")
    return paths


def load_thermal_images(thermal_dir, rgb_paths):
    """
    Load raw thermal frames the way the model saw them in training.

    Each frame is normalized, contrast-equalized with CLAHE, resized to the RGB resolution and then preprocessed
    like the RGB images.

    Args:
        thermal_dir (str): Folder of raw thermal frames, one per RGB frame.
        rgb_paths (list[str]): Paths of the paired RGB frames.

    Returns:
        torch.Tensor: Thermal images of shape [S, 3, H, W], in range [0, 1].
    """
    with tempfile.TemporaryDirectory(prefix="darkvggt-thermal-") as staging:
        paths = preprocess_thermal(list_images(thermal_dir), staging, rgb_paths)
        return load_and_preprocess_images(paths)


def load_calibration(scene_dir, rgb_paths, output_hw, device, thermal_dir=None):
    """
    Read the RGB-thermal rig calibration of a scene for the calibration-aware model (v1.1-calib).

    Args:
        scene_dir (str): Folder holding cam_RGB.txt, cam_T.txt and Tr_T2RGB.txt.
        rgb_paths (list[str]): Paths of the RGB frames, defining the sequence length S.
        output_hw (tuple[int, int]): Height and width of the preprocessed images.
        device: Device of the returned tensors.
        thermal_dir (str, optional): Folder of raw thermal frames. Defaults to ``scene_dir/thermal``.

    Returns:
        dict: ``rgb_intrinsics`` and ``thermal_intrinsics`` [1, S, 3, 3] in preprocessed-image pixels and
        ``thermal_to_rgb`` [1, S, 4, 4], to be passed to the model as keyword arguments.
    """
    thermal_paths = list_images(thermal_dir or os.path.join(scene_dir, "thermal"))
    calibration = read_calibration(scene_dir, rgb_paths[0], thermal_paths[0])
    return prepare_calibration(calibration, len(rgb_paths), output_hw, device)


def model_config(version):
    if version not in VERSIONS:
        raise SystemExit(f"unknown version {version!r}; expected one of {', '.join(VERSIONS)}")
    with open(os.path.join(MODEL_CONFIG_DIR, f"{VERSIONS[version]}.yaml")) as handle:
        config = yaml.safe_load(handle)
    config.pop("_target_", None)
    return config


def default_checkpoint(version):
    return os.path.join("checkpoints", f"{VERSIONS[version]}.pt")


def _load_state_dict(path, weights_only):
    state = torch.load(path, map_location="cpu", weights_only=weights_only)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    return state


def build_model(vggt_checkpoint, darkvggt_checkpoint, device, version="v1.0", enable_point=True):
    """
    Build DarkVGGT, or the RGB-only VGGT-1B baseline when ``darkvggt_checkpoint`` is None.

    The architecture of each version is read from ``training/config/model/<name>.yaml``. The model is initialized
    with the VGGT-1B weights, extended with the LoRA adapters and thermal modules, and then loaded from the
    DarkVGGT checkpoint.

    Args:
        vggt_checkpoint (str): VGGT-1B weights.
        darkvggt_checkpoint (str or None): DarkVGGT checkpoint of ``version``.
        device: Device of the returned model.
        version (str): "v1.0", "v1.1" or "v1.1-calib".
        enable_point (bool): Keep VGGT's point head for ``world_points`` outputs.

    Returns:
        DarkVGGT: The model in eval mode.
    """
    if darkvggt_checkpoint is None:
        model = DarkVGGT(enable_point=enable_point)
        model.load_state_dict(_load_state_dict(vggt_checkpoint, weights_only=True), strict=False)
        return model.to(device).eval()

    config = model_config(version)
    config["enable_point"] = enable_point
    model = DarkVGGT(**config)
    base = _load_state_dict(vggt_checkpoint, weights_only=True)
    filled = set(model.state_dict()) - set(model.load_state_dict(base, strict=False)[0])

    model.init_multimodal(lora_rank=LORA_RANK, lora_alpha=LORA_ALPHA)
    adapters = _load_state_dict(darkvggt_checkpoint, weights_only=False)
    missing, unexpected = model.load_state_dict(adapters, strict=False)

    if unexpected:
        raise SystemExit(
            f"{darkvggt_checkpoint} has {len(unexpected)} tensors the {version} model cannot hold; "
            f"check --version: {unexpected[:5]}"
        )
    never_filled = [k for k in missing if k not in filled]
    if never_filled:
        raise SystemExit(
            f"{len(never_filled)} parameters stayed at their random init because neither "
            f"checkpoint supplies them: {never_filled[:5]}"
        )
    return model.to(device).eval()

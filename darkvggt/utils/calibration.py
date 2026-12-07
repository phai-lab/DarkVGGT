import os

import cv2
import numpy as np
import torch

CALIBRATION_FILES = {
    "rgb_intrinsics": "cam_RGB.txt",
    "thermal_intrinsics": "cam_T.txt",
    "thermal_to_rgb": "Tr_T2RGB.txt",
}


def _image_hw(path):
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"cannot read {path}")
    return tuple(int(value) for value in image.shape[:2])


def read_calibration(scene_dir, rgb_path, thermal_path):
    """
    Read the RGB-T calibration of a scene, as needed by calibration-aware fusion.

    Args:
        scene_dir (str): Directory with cam_RGB.txt (3x3), cam_T.txt (3x3) and Tr_T2RGB.txt (4x4, thermal to RGB
            camera coordinates).
        rgb_path (str): An RGB frame of the scene, read for its resolution.
        thermal_path (str): A thermal frame of the scene, read for its resolution.

    Returns:
        dict: rgb_intrinsics, thermal_intrinsics and thermal_to_rgb (float32 arrays), and rgb_source_hw and
        thermal_source_hw ((H, W) of the source frames).
    """
    missing = [name for name in CALIBRATION_FILES.values() if not os.path.isfile(os.path.join(scene_dir, name))]
    if missing:
        raise FileNotFoundError(f"{scene_dir} lacks {', '.join(missing)} (needed by the calibration-aware model)")
    calibration = {
        key: np.loadtxt(os.path.join(scene_dir, name)).astype(np.float32)
        for key, name in CALIBRATION_FILES.items()
    }
    expected = {"rgb_intrinsics": (3, 3), "thermal_intrinsics": (3, 3), "thermal_to_rgb": (4, 4)}
    for key, shape in expected.items():
        if calibration[key].shape != shape:
            raise ValueError(f"{CALIBRATION_FILES[key]} must hold a {shape[0]}x{shape[1]} matrix")
    calibration["rgb_source_hw"] = _image_hw(rgb_path)
    calibration["thermal_source_hw"] = _image_hw(thermal_path)
    return calibration


def intrinsics_after_preprocessing(intrinsics, source_hw, output_hw, target_size=518, patch_size=14):
    """
    Map pixel intrinsics of a source frame to the output of load_and_preprocess_images(mode="crop").

    Follows the resize to width target_size (height rounded to a multiple of patch_size), the center crop of the
    height to target_size, and the centered padding to output_hw applied when frames of different shapes are
    batched.

    Args:
        intrinsics (array-like): 3x3 intrinsics of the source frame.
        source_hw (tuple): Source frame size (H, W).
        output_hw (tuple): Size (H, W) of the preprocessed images.
        target_size (int): Preprocessing width. Default: 518.
        patch_size (int): Patch size. Default: 14.

    Returns:
        np.ndarray: 3x3 float32 intrinsics of the preprocessed image.
    """
    source_h, source_w = int(source_hw[0]), int(source_hw[1])
    output_h, output_w = int(output_hw[0]), int(output_hw[1])
    resized_w = int(target_size)
    resized_h = round(source_h * (resized_w / source_w) / int(patch_size)) * int(patch_size)
    expected_h = min(resized_h, resized_w)
    if output_w < resized_w or output_h < expected_h:
        raise ValueError("unexpected preprocessing output shape")

    transformed = np.asarray(intrinsics, dtype=np.float32).copy()
    transformed[0, :] *= float(resized_w) / float(source_w)
    transformed[1, :] *= float(resized_h) / float(source_h)
    transformed[1, 2] -= float(max((resized_h - resized_w) // 2, 0))
    transformed[0, 2] += float((output_w - resized_w) // 2)
    transformed[1, 2] += float((output_h - expected_h) // 2)
    return transformed


def prepare_calibration(calibration, sequence_length, output_hw, device, target_size=518, patch_size=14):
    """
    Turn a calibration from read_calibration into the calibration inputs of DarkVGGT.forward.

    Thermal frames are expected to be resized to the RGB source resolution before preprocessing, so the thermal
    intrinsics are first rescaled to that resolution; both intrinsics are then mapped to the preprocessed images.

    Args:
        calibration (dict): Output of read_calibration; thermal_to_rgb may be static (4, 4) or per frame (S, 4, 4).
        sequence_length (int): Number of frames S.
        output_hw (tuple): Size (H, W) of the preprocessed images.
        device (torch.device): Target device.
        target_size (int): Preprocessing width. Default: 518.
        patch_size (int): Patch size. Default: 14.

    Returns:
        dict: rgb_intrinsics [1, S, 3, 3], thermal_intrinsics [1, S, 3, 3] and thermal_to_rgb [1, S, 4, 4].
    """
    rgb_hw = calibration["rgb_source_hw"]
    thermal_hw = calibration["thermal_source_hw"]
    k_rgb = np.asarray(calibration["rgb_intrinsics"], dtype=np.float32)
    k_thermal = np.asarray(calibration["thermal_intrinsics"], dtype=np.float32).copy()

    k_thermal[0, :] *= float(rgb_hw[1]) / float(thermal_hw[1])
    k_thermal[1, :] *= float(rgb_hw[0]) / float(thermal_hw[0])
    k_rgb = intrinsics_after_preprocessing(k_rgb, rgb_hw, output_hw, target_size, patch_size)
    k_thermal = intrinsics_after_preprocessing(k_thermal, rgb_hw, output_hw, target_size, patch_size)
    k_rgb = torch.from_numpy(k_rgb).to(device=device).view(1, 1, 3, 3)
    k_thermal = torch.from_numpy(k_thermal).to(device=device).view(1, 1, 3, 3)

    transform = np.asarray(calibration["thermal_to_rgb"], dtype=np.float32)
    if transform.shape == (4, 4):
        transform = transform[None]
    elif transform.shape != (sequence_length, 4, 4):
        raise ValueError(
            f"expected a static (4, 4) or per-frame ({sequence_length}, 4, 4) thermal_to_rgb, got {transform.shape}"
        )
    transform = torch.from_numpy(transform).to(device=device).view(1, -1, 4, 4)
    if transform.shape[1] == 1:
        transform = transform.expand(1, sequence_length, 4, 4)
    return {
        "rgb_intrinsics": k_rgb.expand(1, sequence_length, 3, 3),
        "thermal_intrinsics": k_thermal.expand(1, sequence_length, 3, 3),
        "thermal_to_rgb": transform,
    }

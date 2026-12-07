import torch
import torch.nn.functional as F

from darkvggt.utils.rotation import quat_to_mat

from .utils import infer_token_grid


def calibration_reprojection_loss(
    uncertainty_info,
    batch,
    min_valid_fraction: float = 0.02,
    huber_delta_patches: float = 0.5,
    eps: float = 1e-6,
):
    """
    Supervise the calibration-aware fusion sampling locations with the ground-truth RGB-to-thermal reprojection.

    Each RGB patch centre is back-projected with the patch-averaged metric ground-truth depth, transformed into the
    thermal camera with the inverse of Tr_T2RGB and projected with the thermal intrinsics. The sampling location
    predicted for every block is compared with this target in units of patches (smooth L1 with transition
    ``huber_delta_patches``) on patches with enough valid depth, a target inside the image and a valid aligner
    output.

    Args:
        uncertainty_info: Aggregator fusion outputs; ``calibration_predicted_grid`` lists the per-block sampling
            grids [B*S, P, 2] in normalized [-1, 1] image coordinates.
        batch: Batch with ``calibration_metric_depths`` (metric RGB depth before scale normalization) and
            ``point_masks``, both [B, S, H, W], ``intrinsics`` and ``thermal_intrinsics`` [B, S, 3, 3],
            ``Tr_T2RGB`` [B, 4, 4] or [B, S, 4, 4], and ``images``.
        min_valid_fraction: Minimum fraction of valid depth pixels in a patch.
        huber_delta_patches: Smooth L1 transition point, in patches.
        eps: Small constant for numerical stability.

    Returns:
        Tuple (loss averaged over blocks, stats with the valid fraction and the mean error in patches).
    """
    predicted_grid_entries = [
        (block_index, grid)
        for block_index, grid in enumerate(
            uncertainty_info.get("calibration_predicted_grid", [])
        )
        if torch.is_tensor(grid)
    ]
    if not predicted_grid_entries:
        zero = batch["depths"].detach().new_zeros(())
        return zero, {}
    if not 0.0 <= min_valid_fraction <= 1.0:
        raise ValueError("Calibration reprojection valid fraction must be in [0,1]")
    if huber_delta_patches <= 0.0:
        raise ValueError("Calibration reprojection Huber delta must be positive")
    required = (
        "calibration_metric_depths", "point_masks", "images", "intrinsics",
        "thermal_intrinsics", "Tr_T2RGB",
    )
    missing = [name for name in required if name not in batch]
    if missing:
        raise RuntimeError(
            "Calibration reprojection supervision is missing " + str(missing)
        )

    depth = batch["calibration_metric_depths"].detach().float()
    valid = batch["point_masks"].detach().bool()
    if depth.ndim == 5 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if valid.ndim == 5 and valid.shape[-1] == 1:
        valid = valid[..., 0]
    if depth.ndim != 4 or valid.shape != depth.shape:
        raise ValueError("Calibration depth/mask must be matching (B,S,H,W)")
    batch_size, frames, height, width = depth.shape
    batch_frames, num_tokens = predicted_grid_entries[0][1].shape[:2]
    if batch_frames != batch_size * frames:
        raise ValueError("Calibration grid and depth batch layouts differ")
    grid_h, grid_w = infer_token_grid(num_tokens, height, width)
    valid = valid & torch.isfinite(depth) & (depth > eps)
    safe_depth = torch.where(valid, depth, torch.zeros_like(depth))
    flat_valid = valid.reshape(batch_frames, 1, height, width).float()
    density = F.adaptive_avg_pool2d(flat_valid, (grid_h, grid_w))
    pooled_depth = F.adaptive_avg_pool2d(
        safe_depth.reshape(batch_frames, 1, height, width) * flat_valid,
        (grid_h, grid_w),
    ) / density.clamp_min(1.0 / float(height * width))
    pooled_depth = pooled_depth.flatten(2).transpose(1, 2)[..., 0]
    patch_depth_valid = density.flatten(2).transpose(1, 2)[..., 0]
    patch_depth_valid = patch_depth_valid >= min_valid_fraction

    def expand_matrix(value, matrix_size, name):
        value = value.detach().float()
        if value.ndim == 2:
            value = value.view(1, 1, matrix_size, matrix_size)
        elif value.ndim == 3:
            if value.shape[0] == batch_size:
                value = value[:, None]
            elif batch_size == 1 and value.shape[0] == frames:
                value = value[None]
            else:
                raise ValueError(f"Cannot align {name} shape {tuple(value.shape)}")
        if value.ndim != 4 or value.shape[-2:] != (matrix_size, matrix_size):
            raise ValueError(f"Invalid {name} shape {tuple(value.shape)}")
        if value.shape[0] != batch_size:
            raise ValueError(f"{name} batch mismatch")
        if value.shape[1] == 1:
            value = value.expand(batch_size, frames, matrix_size, matrix_size)
        elif value.shape[1] != frames:
            raise ValueError(f"{name} sequence mismatch")
        return value.reshape(batch_frames, matrix_size, matrix_size)

    k_rgb = expand_matrix(batch["intrinsics"], 3, "intrinsics")
    k_thr = expand_matrix(
        batch["thermal_intrinsics"], 3, "thermal_intrinsics"
    )
    thermal_to_rgb = expand_matrix(batch["Tr_T2RGB"], 4, "Tr_T2RGB")
    finite_calibration = (
        torch.isfinite(k_rgb).all(dim=(-2, -1))
        & torch.isfinite(k_thr).all(dim=(-2, -1))
        & torch.isfinite(thermal_to_rgb).all(dim=(-2, -1))
    )

    y = (
        torch.arange(grid_h, device=depth.device, dtype=torch.float32) + 0.5
    ) * (float(height) / grid_h) - 0.5
    x = (
        torch.arange(grid_w, device=depth.device, dtype=torch.float32) + 0.5
    ) * (float(width) / grid_w) - 0.5
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    pixels = torch.stack(
        [xx.reshape(-1), yy.reshape(-1), torch.ones(num_tokens, device=depth.device)],
        dim=-1,
    )
    rays_rgb = torch.einsum("nij,pj->npi", torch.linalg.inv(k_rgb), pixels)
    points_rgb = rays_rgb * pooled_depth[..., None]
    rgb_to_thermal = torch.linalg.inv(thermal_to_rgb)
    points_thr = (
        torch.einsum("nij,npj->npi", rgb_to_thermal[:, :3, :3], points_rgb)
        + rgb_to_thermal[:, None, :3, 3]
    )
    projected = torch.einsum("nij,npj->npi", k_thr, points_thr)
    z_thr = projected[..., 2]
    u_thr = projected[..., 0] / z_thr.clamp_min(eps)
    v_thr = projected[..., 1] / z_thr.clamp_min(eps)
    target_grid = torch.stack(
        [
            2.0 * (u_thr + 0.5) / float(width) - 1.0,
            2.0 * (v_thr + 0.5) / float(height) - 1.0,
        ],
        dim=-1,
    )
    target_valid = (
        patch_depth_valid
        & finite_calibration[:, None]
        & torch.isfinite(target_grid).all(dim=-1)
        & (z_thr > eps)
        & (target_grid[..., 0] >= -1.0)
        & (target_grid[..., 0] <= 1.0)
        & (target_grid[..., 1] >= -1.0)
        & (target_grid[..., 1] <= 1.0)
    )

    scale = target_grid.new_tensor([grid_w / 2.0, grid_h / 2.0])
    losses = []
    errors = []
    model_valid_masks = uncertainty_info.get("calibration_patch_valid", [])
    for block_index, predicted_grid in predicted_grid_entries:
        block_valid = target_valid
        if block_index < len(model_valid_masks) and torch.is_tensor(
            model_valid_masks[block_index]
        ):
            block_valid = block_valid & (
                model_valid_masks[block_index].detach().reshape(
                    batch_frames, num_tokens
                ) > 0.5
            )
        error_patches = (predicted_grid.float() - target_grid) * scale
        point_loss = F.smooth_l1_loss(
            error_patches,
            torch.zeros_like(error_patches),
            beta=huber_delta_patches,
            reduction="none",
        ).sum(dim=-1)
        weight = block_valid.to(point_loss.dtype)
        losses.append((point_loss * weight).sum() / weight.sum().clamp_min(1.0))
        if block_valid.any():
            errors.append(
                torch.linalg.vector_norm(error_patches.detach(), dim=-1)[block_valid]
            )
    loss = torch.stack(losses).mean()

    concatenated_error = (
        torch.cat(errors) if errors else target_grid.new_zeros(1)
    )
    return loss, {
        "valid_fraction": target_valid.float().mean().detach(),
        "error_patches_mean": concatenated_error.detach().float().mean(),
    }


def rig_pose_consistency_loss(
    predictions,
    batch,
    *,
    translation_huber_delta: float = 0.25,
    min_normalized_baseline: float = 0.01,
    rotation_weight: float = 1.0,
    translation_weight: float = 1.0,
):
    """
    Consistency of the predicted RGB-to-thermal relative pose with the ground-truth rig.

    From the last pose encodings of both streams, the relative pose R = R_rgb R_thr^T, t = t_rgb - R t_thr is
    compared with the same quantity of the ground-truth extrinsics: the rotation by 1 - cos(angle), the
    translation by a Huber loss after dividing both by the ground-truth baseline (at least
    ``min_normalized_baseline``). Frames need more than 100 valid RGB and thermal depth pixels, and the loss is
    zero unless both streams share the RGB normalization (``shared_rgb_thermal_normalization``).

    Args:
        predictions: Predictions with ``pose_enc_list`` and ``thr_pose_enc_list`` ([B, S, 9] per iteration).
        batch: Batch with ``extrinsics``, ``thermal_extrinsics`` [B, S, 3, 4], ``point_masks``,
            ``thermal_point_masks`` and ``shared_rgb_thermal_normalization``.
        translation_huber_delta: Huber delta of the normalized translation error.
        min_normalized_baseline: Lower bound of the baseline used for normalization.
        rotation_weight, translation_weight: Weights of the two terms.

    Returns:
        Tuple (weighted mean of the rotation and translation terms, stats).
    """
    if translation_huber_delta <= 0.0:
        raise ValueError("rig_pose_translation_huber_delta must be positive")
    if min_normalized_baseline <= 0.0:
        raise ValueError("rig_pose_min_normalized_baseline must be positive")
    if min(rotation_weight, translation_weight) < 0.0:
        raise ValueError("rig pose component weights must be non-negative")
    if rotation_weight + translation_weight <= 0.0:
        raise ValueError("at least one rig pose component weight must be positive")

    rgb_encoding = predictions["pose_enc_list"][-1].float()
    thermal_encoding = predictions["thr_pose_enc_list"][-1].float()
    zero = rgb_encoding.sum() * 0.0
    if rgb_encoding.shape != thermal_encoding.shape:
        raise ValueError(
            "RGB/thermal pose encoding shape mismatch: "
            f"{tuple(rgb_encoding.shape)} vs {tuple(thermal_encoding.shape)}"
        )

    shared_flag = batch.get("shared_rgb_thermal_normalization")
    if shared_flag is None:
        return zero, {"valid_fraction": zero.detach()}
    shared_flag = torch.as_tensor(
        shared_flag, device=rgb_encoding.device
    ).bool().reshape(-1)

    def encoding_to_w2c_components(encoding):
        quaternion = F.normalize(encoding[..., 3:7], dim=-1, eps=1e-6)
        return quat_to_mat(quaternion), encoding[..., :3]

    pred_rgb_r, pred_rgb_t = encoding_to_w2c_components(rgb_encoding)
    pred_thr_r, pred_thr_t = encoding_to_w2c_components(thermal_encoding)
    pred_rel_r = pred_rgb_r @ pred_thr_r.transpose(-1, -2)
    pred_rel_t = pred_rgb_t - (
        pred_rel_r @ pred_thr_t.unsqueeze(-1)
    ).squeeze(-1)

    gt_rgb = batch["extrinsics"].float()
    gt_thr = batch["thermal_extrinsics"].float()
    target_rel_r = gt_rgb[..., :3, :3] @ gt_thr[..., :3, :3].transpose(-1, -2)
    target_rel_t = gt_rgb[..., :3, 3] - (
        target_rel_r @ gt_thr[..., :3, 3].unsqueeze(-1)
    ).squeeze(-1)

    if shared_flag.numel() == 1:
        shared_flag = shared_flag.expand(rgb_encoding.shape[0])
    if shared_flag.shape != (rgb_encoding.shape[0],):
        raise ValueError(
            "shared_rgb_thermal_normalization must be scalar or shape (B,)"
        )
    shared_frames = shared_flag[:, None].expand(rgb_encoding.shape[:2])
    rgb_valid = batch["point_masks"].sum(dim=(-1, -2)) > 100
    thermal_valid = batch["thermal_point_masks"].sum(dim=(-1, -2)) > 100
    finite = (
        torch.isfinite(pred_rel_r).all(dim=(-1, -2))
        & torch.isfinite(pred_rel_t).all(dim=-1)
        & torch.isfinite(target_rel_r).all(dim=(-1, -2))
        & torch.isfinite(target_rel_t).all(dim=-1)
    )
    valid = shared_frames & rgb_valid & thermal_valid & finite

    rotation_cosine = (
        (pred_rel_r * target_rel_r).sum(dim=(-1, -2)) - 1.0
    ) * 0.5
    rotation_loss = 1.0 - rotation_cosine.clamp(-1.0, 1.0)

    target_baseline = target_rel_t.norm(dim=-1)
    translation_valid = valid & (target_baseline > 1e-6)
    baseline_unit = target_baseline.clamp_min(min_normalized_baseline)
    translation_loss = F.huber_loss(
        pred_rel_t / baseline_unit.unsqueeze(-1),
        target_rel_t / baseline_unit.unsqueeze(-1),
        reduction="none",
        delta=translation_huber_delta,
    ).mean(dim=-1)

    def masked_mean(value, mask):
        weights = mask.to(value.dtype)
        return (value * weights).sum() / weights.sum().clamp_min(1.0)

    rotation_mean = masked_mean(rotation_loss, valid)
    translation_mean = masked_mean(translation_loss, translation_valid)
    total = (
        float(rotation_weight) * rotation_mean
        + float(translation_weight) * translation_mean
    ) / float(rotation_weight + translation_weight)
    if not valid.any():
        total = zero

    return total, {
        "rotation_loss": rotation_mean.detach(),
        "translation_loss": translation_mean.detach(),
        "valid_fraction": valid.float().mean().detach(),
    }

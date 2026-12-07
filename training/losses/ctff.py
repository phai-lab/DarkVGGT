import torch
import torch.nn.functional as F


def ctff_sparsity_loss(uncertainty_info):
    """
    CTFF sparsity bias L_sparse = E[a_h], averaged over the fusion blocks.

    Args:
        uncertainty_info: Aggregator fusion outputs; ``eps_hat`` lists the content-preserving allocation
            weights a_c of each block, [B*S, P, 1], with a_h = 1 - a_c.

    Returns:
        Scalar loss (0 if no allocation weights are present).
    """
    eps_hat_list = uncertainty_info.get("eps_hat", [])
    if not eps_hat_list:
        return torch.tensor(0.0)

    return torch.stack([(1.0 - eh).mean() for eh in eps_hat_list]).mean()


def ctff_edge_target_geometry(uncertainty_info, geometry):
    """
    Resolve the camera ("rgb" or "thermal") whose ground-truth depth defines the L_edge target.

    "fusion" follows the grid of the fusion tokens: "rgb" when calibration-aware fusion produced sampling grids,
    else "thermal".
    """
    if geometry == "fusion":
        grids = uncertainty_info.get("calibration_sample_grid", [])
        return "rgb" if any(torch.is_tensor(grid) for grid in grids) else "thermal"
    return geometry


def ctff_edge_supervision_blocks(uncertainty_info, policy="all_blocks"):
    """
    Select the fusion blocks supervised by L_edge.

    Args:
        uncertainty_info: Aggregator fusion outputs.
        policy: "all_blocks" supervises every AA block; the other accepted policy (the default of
            MultimodalLossConfig.ctb_edge_block_policy) only the blocks that run GSTR.

    Returns:
        ``uncertainty_info`` with ``eps_hat`` restricted to the selected blocks.
    """
    if policy == "all_blocks":
        count = len(uncertainty_info.get("eps_hat", []))
        for key in ("calibration_sample_grid", "calibration_patch_valid"):
            values = uncertainty_info.get(key, [])
            if values and len(values) != count:
                raise ValueError(f"CTB block/grid mismatch: {count} allocations, {len(values)} {key}")
        return uncertainty_info
    if policy != "legacy_gstr_subset":
        raise ValueError(f"Unknown CTB edge block policy: {policy}")
    eps = [item["eps_hat"] for item in uncertainty_info.get("gstr_info", [])
           if torch.is_tensor(item.get("eps_hat"))]
    if eps:
        return {**uncertainty_info, "eps_hat": eps}
    return uncertainty_info


def _masked_gradient_magnitude_map(
    x: torch.Tensor,
    valid: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Forward-difference gradient magnitude of x [..., H, W], ignoring differences that touch invalid pixels."""
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    valid_dx = valid[..., :, 1:] * valid[..., :, :-1]
    valid_dy = valid[..., 1:, :] * valid[..., :-1, :]
    dx = F.pad(dx * valid_dx, (0, 1, 0, 0))
    dy = F.pad(dy * valid_dy, (0, 0, 0, 1))
    return torch.sqrt(dx.pow(2) + dy.pow(2) + eps)


def _singleton_channel_mask(mask):
    if mask.ndim == 5:
        if mask.shape[-1] == 1:
            return mask[..., 0]
        if mask.shape[2] == 1:
            return mask[:, :, 0]
        raise ValueError(f"Expected singleton mask channel, got {mask.shape}")
    return mask


def ctff_edge_loss(
    uncertainty_info,
    thermal_raw,
    gt_depth,
    point_masks,
    beta: float = 8.0,
    tau: float = 0.15,
    eps: float = 1e-6,
    min_valid_fraction: float = 0.5,
):
    """
    CTFF edge-disagreement loss L_edge = BCE(a_h, a_h_tar), averaged over the supervised fusion blocks.

    The soft target a_h_tar = sigmoid(beta * (E_thr - E_D - tau)) compares the patch-pooled gradient magnitudes of
    the thermal image (E_thr) and of the ground-truth depth (E_D), each divided by its mean over the valid patches
    of the frame. Patches with less than ``min_valid_fraction`` valid depth pixels are ignored. With
    calibration-aware fusion the thermal edges are resampled at the calibrated location of every RGB patch
    (see _calibrated_ctff_edge_loss).

    Args:
        uncertainty_info: Aggregator fusion outputs: ``eps_hat`` (a_c per block, [B*S, P, 1]), ``patch_grid_hw``
            and, with calibration-aware fusion, ``calibration_sample_grid`` and ``calibration_patch_valid``.
        thermal_raw: Single-band thermal images in [0, 1], [B, S, 1, H, W].
        gt_depth: Ground-truth depth, [B, S, H, W] or [B, S, H, W, 1].
        point_masks: Valid-depth masks, [B, S, H, W].
        beta: Target sharpness beta.
        tau: Disagreement margin tau.
        eps: Small constant for numerical stability.
        min_valid_fraction: Minimum fraction of valid pixels for a patch to be supervised.

    Returns:
        Scalar loss.
    """
    eps_hat_list = uncertainty_info.get("eps_hat", [])
    patch_grid_hw = uncertainty_info.get("patch_grid_hw")
    if not eps_hat_list or patch_grid_hw is None:
        return torch.tensor(0.0)

    if thermal_raw.dim() != 5:
        raise ValueError(f"Expected thermal_raw (B, S, 1, H, W), got {thermal_raw.shape}")

    grid_h, grid_w = patch_grid_hw
    bsz, seq, _, height, width = thermal_raw.shape

    t_map = thermal_raw[:, :, 0]

    if gt_depth.dim() == 5:
        d_map = gt_depth[..., 0].detach()
    else:
        d_map = gt_depth.detach()

    calibration_grids = uncertainty_info.get("calibration_sample_grid", [])
    calibration_valid_masks = uncertainty_info.get(
        "calibration_patch_valid", []
    )
    if calibration_grids and any(
        torch.is_tensor(grid) for grid in calibration_grids
    ):
        return _calibrated_ctff_edge_loss(
            eps_hat_list,
            t_map,
            d_map,
            point_masks,
            calibration_grids,
            calibration_valid_masks,
            grid_h,
            grid_w,
            beta,
            tau,
            eps,
            min_valid_fraction,
        )

    if d_map.shape[-2:] != (height, width):
        d_map = F.interpolate(
            d_map.reshape(bsz * seq, 1, *d_map.shape[-2:]),
            size=(height, width),
            mode="nearest",
        ).reshape(bsz, seq, height, width)

    valid = _singleton_channel_mask(point_masks.detach().float())
    if valid.dim() != 4:
        raise ValueError(
            f"Expected point_masks with shape (B,S,H,W), got {valid.shape}"
        )
    if valid.shape[-2:] != (height, width):
        valid = F.interpolate(
            valid.reshape(bsz * seq, 1, *valid.shape[-2:]),
            size=(height, width),
            mode="nearest",
        ).reshape(bsz, seq, height, width)
    valid = (
        (valid > 0)
        & torch.isfinite(t_map)
        & torch.isfinite(d_map)
        & (d_map > 0)
    ).float()

    t_edge = _masked_gradient_magnitude_map(t_map, valid)
    d_edge = _masked_gradient_magnitude_map(d_map, valid)
    valid_flat = valid.reshape(bsz * seq, 1, height, width)
    valid_fraction = F.adaptive_avg_pool2d(
        valid_flat, (grid_h, grid_w)
    )
    valid_patch = (valid_fraction >= min_valid_fraction).float()
    valid_patch = valid_patch.flatten(2).transpose(1, 2)

    def _masked_pool(x):
        pooled = F.adaptive_avg_pool2d(
            (x * valid).reshape(bsz * seq, 1, height, width),
            (grid_h, grid_w),
        )
        return (pooled / valid_fraction.clamp_min(eps)).flatten(2).transpose(1, 2)

    t_patch = _masked_pool(t_edge)
    d_patch = _masked_pool(d_edge)
    valid_count = valid_patch.sum(dim=1, keepdim=True).clamp_min(1.0)
    t_mean = (t_patch * valid_patch).sum(dim=1, keepdim=True) / valid_count
    d_mean = (d_patch * valid_patch).sum(dim=1, keepdim=True) / valid_count
    t_norm = t_patch / (t_mean + eps)
    d_norm = d_patch / (d_mean + eps)
    rho_target = torch.sigmoid(beta * (t_norm - d_norm - tau)).detach()

    loss = eps_hat_list[0].sum() * 0.0
    count = 0
    for eps_hat in eps_hat_list:
        rho_hat = 1.0 - eps_hat
        with torch.amp.autocast(device_type="cuda", enabled=False):
            bce = F.binary_cross_entropy(
                rho_hat.float(), rho_target.float(), reduction="none"
            )
        loss = loss + (bce * valid_patch.float()).sum() / valid_patch.sum().clamp_min(1.0)
        count += 1

    return loss / max(count, 1)


def _calibrated_ctff_edge_loss(
    eps_hat_list,
    t_map,
    d_map,
    point_masks,
    calibration_grids,
    calibration_valid_masks,
    grid_h,
    grid_w,
    beta,
    tau,
    eps,
    min_valid_fraction,
):
    """
    L_edge for calibration-aware fusion, where the fusion tokens live on the RGB patch grid.

    The patch-pooled thermal edge map is computed on the thermal image and resampled at each block's calibrated
    sampling grid ([B*S, P, 2] in normalized coordinates) before it is compared with the RGB depth edges. Patches
    whose sample falls outside the thermal image or that the aligner marks invalid are ignored.

    Returns:
        Scalar loss, averaged over the blocks with a sampling grid.
    """
    bsz, seq, height, width = t_map.shape
    if d_map.ndim != 4 or d_map.shape[:2] != (bsz, seq):
        raise ValueError(
            "Calibrated reflectivity expects depth shaped (B,S,H,W)"
        )
    depth_h, depth_w = d_map.shape[-2:]
    t_valid_pixel = torch.isfinite(t_map).float()
    t_clean = torch.where(
        t_valid_pixel.bool(), t_map.detach().float(), torch.zeros_like(t_map)
    )
    t_edge = _masked_gradient_magnitude_map(t_clean, t_valid_pixel)
    t_patch_native = F.adaptive_avg_pool2d(
        t_edge.reshape(bsz * seq, 1, height, width),
        (grid_h, grid_w),
    )
    t_valid_native = F.adaptive_avg_pool2d(
        t_valid_pixel.reshape(bsz * seq, 1, height, width),
        (grid_h, grid_w),
    )

    d_valid = _singleton_channel_mask(point_masks.detach())
    if d_valid.ndim != 4:
        raise ValueError(
            "Calibrated reflectivity expects mask shaped (B,S,H,W)"
        )
    if d_valid.shape[-2:] != (depth_h, depth_w):
        d_valid = F.interpolate(
            d_valid.float().reshape(bsz * seq, 1, *d_valid.shape[-2:]),
            size=(depth_h, depth_w),
            mode="nearest",
        ).reshape(bsz, seq, depth_h, depth_w) > 0.5
    d_valid = d_valid.bool() & torch.isfinite(d_map) & (d_map > 0)
    d_clean = torch.where(d_valid, d_map.float(), torch.zeros_like(d_map).float())
    d_valid_float = d_valid.float()
    d_edge = _masked_gradient_magnitude_map(d_clean, d_valid_float)
    d_valid_fraction = F.adaptive_avg_pool2d(
        d_valid_float.reshape(bsz * seq, 1, depth_h, depth_w),
        (grid_h, grid_w),
    )
    d_patch = F.adaptive_avg_pool2d(
        (d_edge * d_valid_float).reshape(
            bsz * seq, 1, depth_h, depth_w
        ),
        (grid_h, grid_w),
    ) / d_valid_fraction.clamp_min(eps)
    d_patch = d_patch.flatten(2).transpose(1, 2)
    depth_patch_valid = (
        d_valid_fraction >= min_valid_fraction
    ).flatten(2).transpose(1, 2)

    loss = eps_hat_list[0].sum() * 0.0
    count = 0
    for block_index, eps_hat in enumerate(eps_hat_list):
        if block_index >= len(calibration_grids):
            continue
        sample_grid = calibration_grids[block_index]
        if not torch.is_tensor(sample_grid):
            continue
        if sample_grid.shape != (bsz * seq, grid_h * grid_w, 2):
            raise ValueError(
                "Calibration sampling grid does not match Phys token grid"
            )
        spatial_grid = sample_grid.reshape(
            bsz * seq, grid_h, grid_w, 2
        ).float()
        t_patch = F.grid_sample(
            t_patch_native,
            spatial_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).flatten(2).transpose(1, 2)
        t_valid = F.grid_sample(
            t_valid_native,
            spatial_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).flatten(2).transpose(1, 2) >= min_valid_fraction
        block_valid = t_valid & depth_patch_valid
        if block_index < len(calibration_valid_masks):
            calibration_valid = calibration_valid_masks[block_index]
            if torch.is_tensor(calibration_valid):
                block_valid = block_valid & (
                    calibration_valid.reshape(bsz * seq, -1, 1) > 0.5
                )
        valid_float = block_valid.float()
        valid_count = valid_float.sum(dim=1, keepdim=True).clamp_min(1.0)
        t_mean = (t_patch * valid_float).sum(dim=1, keepdim=True) / valid_count
        d_mean = (d_patch * valid_float).sum(dim=1, keepdim=True) / valid_count
        t_norm = t_patch / (t_mean + eps)
        d_norm = d_patch / (d_mean + eps)
        rho_target = torch.sigmoid(
            beta * (t_norm - d_norm - tau)
        ).detach()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            bce = F.binary_cross_entropy(
                (1.0 - eps_hat).float(),
                rho_target.float(),
                reduction="none",
            )
        loss = loss + (
            (bce * valid_float).sum() / valid_float.sum().clamp_min(1.0)
        )
        count += 1
    return loss / max(count, 1)


def ctff_orthogonality_loss(uncertainty_info, eps: float = 1e-8):
    """
    CTFF orthogonality penalty L_ortho = E[cos^2(z_c, z_h)], averaged over the fusion blocks.

    Args:
        uncertainty_info: Aggregator fusion outputs; ``z_emit`` (z_c) and ``z_refl`` (z_h) list the
            content-preserving and high-frequency residual embeddings of each block, [B*S, P, C].

    Returns:
        Scalar loss (0 if the embeddings are absent).
    """
    z_emit_list = uncertainty_info.get("z_emit", [])
    z_refl_list = uncertainty_info.get("z_refl", [])
    if not z_emit_list or not z_refl_list:
        return torch.tensor(0.0)

    loss = 0.0
    count = 0
    for z_emit, z_refl in zip(z_emit_list, z_refl_list):
        z_emit_n = F.normalize(z_emit, dim=-1, eps=eps)
        z_refl_n = F.normalize(z_refl, dim=-1, eps=eps)
        cos_sim = (z_emit_n * z_refl_n).sum(dim=-1)
        loss = loss + (cos_sim ** 2).mean()
        count += 1

    return loss / max(count, 1)

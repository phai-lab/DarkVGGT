import torch
import torch.nn.functional as F

from .utils import infer_token_grid


def _pool_world_points_to_tokens(
    world_points,
    point_masks,
    num_tokens,
    min_valid_fraction: float = 0.5,
):
    """
    Average the valid ground-truth world points [B, S, H, W, 3] over the pixels of each token.

    Returns:
        Tuple (points [B, S, P, 3], valid [B, S, P], token grid (h, w)); a token is valid when at least
        ``min_valid_fraction`` of its pixels are.
    """
    with torch.no_grad():
        if not 0.0 <= min_valid_fraction <= 1.0:
            raise ValueError("GSTR MV min_valid_fraction must be in [0, 1]")
        points = world_points.detach().float()
        valid = point_masks.detach().bool()
        if points.ndim != 5 or points.shape[-1] != 3:
            raise ValueError(
                "GSTR multi-view consistency expects world_points (B,S,H,W,3)"
            )
        if valid.ndim == 5 and valid.shape[-1] == 1:
            valid = valid[..., 0]
        if valid.shape != points.shape[:-1]:
            raise ValueError("world_points / point_masks shape mismatch")
        batch, frames, height, width, _ = points.shape
        grid_h, grid_w = infer_token_grid(num_tokens, height, width)
        flat_points = points.permute(0, 1, 4, 2, 3).reshape(
            batch * frames, 3, height, width
        )
        flat_valid = valid.reshape(batch * frames, 1, height, width).float()
        denom = F.adaptive_avg_pool2d(flat_valid, (grid_h, grid_w))
        pooled = F.adaptive_avg_pool2d(
            flat_points * flat_valid, (grid_h, grid_w)
        ) / denom.clamp_min(1.0 / float(height * width))
        pooled = pooled.flatten(2).transpose(1, 2).reshape(
            batch, frames, num_tokens, 3
        )
        pooled_fraction = denom.flatten(2).transpose(1, 2).reshape(
            batch, frames, num_tokens
        )
        pooled_valid = (pooled_fraction >= min_valid_fraction).reshape(
            batch, frames, num_tokens
        )
        return pooled, pooled_valid, (grid_h, grid_w)


def _frame_pair_is_duplicate(
    ids,
    extrinsics,
    batch_index: int,
    src_frame: int,
    dst_frame: int,
    pose_tolerance: float,
):
    """True if two frames share their frame id or have (nearly) identical extrinsics."""
    if ids is not None:
        try:
            if torch.is_tensor(ids):
                same_id = bool(
                    (ids[batch_index, src_frame] == ids[batch_index, dst_frame])
                    .detach().item()
                )
            else:
                same_id = bool(
                    ids[batch_index][src_frame] == ids[batch_index][dst_frame]
                )
            if same_id:
                return True
        except (IndexError, TypeError):
            pass

    pose_delta = (
        extrinsics[batch_index, src_frame]
        - extrinsics[batch_index, dst_frame]
    ).detach().float().abs().max()
    return bool((pose_delta <= pose_tolerance).item())


def _project_world_to_image(points, extrinsic, intrinsic, eps: float = 1e-8):
    rotation = extrinsic[:3, :3].float()
    translation = extrinsic[:3, 3].float()
    camera = points.float() @ rotation.transpose(0, 1) + translation
    depth = camera[:, 2]
    safe_depth = depth.clamp_min(eps)
    u = intrinsic[0, 0].float() * camera[:, 0] / safe_depth + intrinsic[0, 2].float()
    v = intrinsic[1, 1].float() * camera[:, 1] / safe_depth + intrinsic[1, 2].float()
    return torch.stack([u, v], dim=-1), depth


def _build_multiview_matches(
    batch,
    num_tokens: int,
    max_samples: int,
    max_match_distance: float,
    min_valid_fraction: float,
    min_matches: int,
    duplicate_pose_tolerance: float,
    reprojection_threshold_patches: float,
    visibility_depth_relative_tolerance: float,
    adaptive_min_valid_floor: float,
    adaptive_density_ratio: float,
):
    """
    Match tokens across the frames of every sequence using the ground-truth geometry.

    For each frame pair, valid tokens are matched by mutual nearest neighbour of their pooled world points within
    ``max_match_distance``, then kept only if the source point reprojects into the destination frame within
    ``reprojection_threshold_patches`` patch diagonals of the matched token centre and with a depth that agrees
    within ``visibility_depth_relative_tolerance`` (visibility check). Pairs of duplicate frames are skipped, and
    at most ``max_samples`` source tokens are considered per pair. The token validity threshold adapts to sparse
    depth: min(min_valid_fraction, max(adaptive_min_valid_floor, adaptive_density_ratio * mask density)).

    Returns:
        Tuple (matches, pooled points [B, S, P, 3]). Each match holds the batch and frame indices, the matched
        token indices, their world points and a confidence exp(-d^2 / max_match_distance^2).
    """
    required = ("world_points", "point_masks", "extrinsics", "intrinsics")
    missing = [key for key in required if key not in batch]
    if missing:
        raise RuntimeError(
            "RGB-grid GSTR MV supervision is missing " + str(missing)
        )
    world_points = batch["world_points"]
    point_masks = batch["point_masks"]
    extrinsics = batch["extrinsics"]
    intrinsics = batch["intrinsics"]
    ids = batch.get("ids")

    if not 0.0 <= adaptive_min_valid_floor <= min_valid_fraction:
        raise ValueError(
            "Adaptive MV valid floor must lie in [0,min_valid_fraction]"
        )
    if adaptive_density_ratio <= 0.0:
        raise ValueError("Adaptive MV density ratio must be positive")
    raw_valid_density = float(point_masks.detach().bool().float().mean().item())
    effective_min_valid_fraction = min(
        float(min_valid_fraction),
        max(
            float(adaptive_min_valid_floor),
            float(adaptive_density_ratio) * raw_valid_density,
        ),
    )
    points, valid, grid_hw = _pool_world_points_to_tokens(
        world_points,
        point_masks,
        num_tokens,
        min_valid_fraction=effective_min_valid_fraction,
    )
    batch_size, frames = points.shape[:2]
    grid_h, grid_w = grid_hw
    image_h, image_w = world_points.shape[2:4]
    patch_diagonal = (
        (float(image_h) / grid_h) ** 2 + (float(image_w) / grid_w) ** 2
    ) ** 0.5
    max_reprojection_distance = (
        reprojection_threshold_patches * patch_diagonal
    )

    matches = []
    for batch_index in range(batch_size):
        for src_frame in range(frames):
            for dst_frame in range(src_frame + 1, frames):
                if _frame_pair_is_duplicate(
                    ids,
                    extrinsics,
                    batch_index,
                    src_frame,
                    dst_frame,
                    duplicate_pose_tolerance,
                ):
                    continue
                src_valid = torch.nonzero(
                    valid[batch_index, src_frame], as_tuple=False
                ).flatten()
                dst_valid = torch.nonzero(
                    valid[batch_index, dst_frame], as_tuple=False
                ).flatten()
                if src_valid.numel() < min_matches or dst_valid.numel() < min_matches:
                    continue
                if src_valid.numel() > max_samples:
                    selected = torch.linspace(
                        0,
                        src_valid.numel() - 1,
                        max_samples,
                        device=src_valid.device,
                    ).long()
                    src_valid = src_valid[selected]
                source_points = points[batch_index, src_frame, src_valid]
                destination_points = points[batch_index, dst_frame, dst_valid]
                distance_matrix = torch.cdist(source_points, destination_points)
                nearest_distance, nearest_destination = distance_matrix.min(dim=1)
                within_distance = nearest_distance <= max_match_distance
                reverse_nearest_source = distance_matrix.argmin(dim=0)
                source_row = torch.arange(
                    src_valid.numel(), device=src_valid.device
                )
                mutual = within_distance & (
                    reverse_nearest_source[nearest_destination] == source_row
                )
                if not mutual.any():
                    continue

                source_indices = src_valid[mutual]
                destination_indices = dst_valid[nearest_destination[mutual]]
                source_world = points[
                    batch_index, src_frame, source_indices
                ]
                destination_world = points[
                    batch_index, dst_frame, destination_indices
                ]
                destination_extrinsic = extrinsics[
                    batch_index, dst_frame
                ].detach()
                destination_intrinsic = intrinsics[
                    batch_index, dst_frame
                ].detach()
                projected_xy, projected_depth = _project_world_to_image(
                    source_world, destination_extrinsic, destination_intrinsic
                )
                _, destination_depth = _project_world_to_image(
                    destination_world,
                    destination_extrinsic,
                    destination_intrinsic,
                )
                destination_rows = torch.div(
                    destination_indices, grid_w, rounding_mode="floor"
                )
                destination_cols = destination_indices % grid_w
                destination_centers = torch.stack(
                    [
                        (destination_cols.float() + 0.5)
                        * (float(image_w) / grid_w),
                        (destination_rows.float() + 0.5)
                        * (float(image_h) / grid_h),
                    ],
                    dim=-1,
                )
                reprojection_error = (
                    projected_xy - destination_centers
                ).norm(dim=-1)
                depth_tolerance = visibility_depth_relative_tolerance * (
                    destination_depth.abs() + 1e-6
                )
                reprojected = (
                    torch.isfinite(projected_xy).all(dim=-1)
                    & torch.isfinite(projected_depth)
                    & (projected_depth > 0.0)
                    & (destination_depth > 0.0)
                    & (reprojection_error <= max_reprojection_distance)
                )
                depth_consistent = (
                    (projected_depth - destination_depth).abs()
                    <= depth_tolerance
                )
                visible = reprojected & depth_consistent
                if int(visible.sum().item()) < min_matches:
                    continue
                source_indices = source_indices[visible]
                destination_indices = destination_indices[visible]
                pair_distance = nearest_distance[mutual][visible]
                confidence = torch.exp(
                    -pair_distance.square() / (max_match_distance ** 2)
                )
                matches.append({
                    "batch": batch_index,
                    "src_frame": src_frame,
                    "dst_frame": dst_frame,
                    "src_idx": source_indices,
                    "dst_idx": destination_indices,
                    "src_world": source_world[visible],
                    "dst_world": destination_world[visible],
                    "confidence": confidence,
                })
    return matches, points


def _geometry_masked_symmetric_infonce(
    source_features,
    destination_features,
    source_world,
    destination_world,
    temperature: float,
    negative_min_distance: float,
):
    """
    Symmetric InfoNCE between matched features [N, D] with geometry-masked negatives.

    Row i of the source and destination features is the positive pair; only pairs whose world points are at least
    ``negative_min_distance`` apart serve as negatives. Features are centered by their joint mean and
    L2-normalized.
    """
    count = source_features.shape[0]
    zero = source_features.sum() * 0.0
    if count < 2:
        return zero
    source_input = source_features.float()
    destination_input = destination_features.float()
    common_mean = torch.cat(
        [source_input, destination_input], dim=0
    ).mean(dim=0, keepdim=True)
    source_input = source_input - common_mean
    destination_input = destination_input - common_mean
    source = F.normalize(source_input, dim=-1, eps=1e-8)
    destination = F.normalize(destination_input, dim=-1, eps=1e-8)
    logits = source @ destination.transpose(0, 1) / temperature
    geometry_distance = torch.cdist(source_world.float(), destination_world.float())
    identity = torch.eye(count, device=logits.device, dtype=torch.bool)
    valid_logits = identity | (geometry_distance >= negative_min_distance)
    row_has_negative = (valid_logits & ~identity).any(dim=1)
    col_has_negative = (valid_logits & ~identity).any(dim=0)
    masked_logits = logits.masked_fill(~valid_logits, torch.finfo(logits.dtype).min)
    labels = torch.arange(count, device=logits.device)
    losses = []
    if row_has_negative.any():
        losses.append(
            F.cross_entropy(masked_logits[row_has_negative], labels[row_has_negative])
        )
    if col_has_negative.any():
        losses.append(
            F.cross_entropy(
                masked_logits.transpose(0, 1)[col_has_negative],
                labels[col_has_negative],
            )
        )
    return torch.stack(losses).mean() if losses else zero


def _feature_variance_loss(features, variance_floor: float, huber_beta: float, eps: float = 1e-8):
    """Smooth L1 of the relative shortfall of the per-channel std of features [N, D] below ``variance_floor``."""
    if variance_floor < 0.0:
        raise ValueError("Feature variance floor must be non-negative")
    if huber_beta <= 0.0:
        raise ValueError("Feature variance Huber beta must be positive")
    if features.shape[0] < 2:
        return features.sum() * 0.0
    feature_std = features.float().std(dim=0, unbiased=False)
    variance_shortfall = F.relu(variance_floor - feature_std)
    relative_shortfall = variance_shortfall / max(float(variance_floor), eps)
    return F.smooth_l1_loss(
        relative_shortfall,
        torch.zeros_like(relative_shortfall),
        beta=float(huber_beta),
        reduction="none",
    ).mean()


def gstr_multiview_consistency_loss(
    gstr_list,
    batch,
    max_samples: int = 64,
    max_match_distance: float = 0.08,
    min_valid_fraction: float = 0.5,
    min_matches: int = 4,
    duplicate_pose_tolerance: float = 1e-6,
    reprojection_threshold_patches: float = 1.5,
    visibility_depth_relative_tolerance: float = 0.05,
    contrastive_temperature: float = 0.1,
    negative_min_distance: float = 0.2,
    contrastive_weight: float = 0.1,
    contrastive_max_pooled_samples: int = 1024,
    variance_floor: float = 0.25,
    variance_weight: float = 0.1,
    variance_huber_beta: float = 0.1,
    emissivity_charbonnier_delta: float = 0.02,
    adaptive_min_valid_floor: float = 0.05,
    adaptive_density_ratio: float = 0.5,
):
    """
    Multi-view consistency of the GSTR geometry-shared thermal features (calibration-aware fusion only).

    Tokens of different frames that observe the same 3D point (see _build_multiview_matches) should carry the
    same layer-normalized geometry-shared feature u_s. Per GSTR block, the shared loss combines
    - a confidence-weighted 1 - cos(u_s^i, u_s^j) over the matches,
    - ``contrastive_weight`` * a geometry-masked symmetric InfoNCE over the pooled matches of the block,
    - ``variance_weight`` * a per-channel std floor on the matched features, which prevents collapse.
    The allocation loss is a confidence-weighted Charbonnier penalty (``emissivity_charbonnier_delta``) on the
    difference of the content-preserving allocation weight a_c between matched tokens. Matches outside the
    calibrated thermal view (``calibration_patch_valid``) are dropped.

    Args:
        gstr_list: Per-block GSTR outputs on the RGB token grid with ``s_thr_norm`` [B*S, P, r_s],
            ``eps_hat`` (a_c, [B*S, P, 1]) and ``calibration_patch_valid``.
        batch: Batch with ``world_points`` [B, S, H, W, 3], ``point_masks`` [B, S, H, W], ``extrinsics``
            [B, S, 3, 4], ``intrinsics`` [B, S, 3, 3] and optionally ``ids``.
        Remaining arguments: matching thresholds and term weights, mirrored by the ``gstr_multiview_*`` fields of
            MultimodalLossConfig.

    Returns:
        Tuple (shared loss, allocation loss, stats with the match count and the three shared terms).
    """
    if (
        max_samples <= 0
        or max_match_distance <= 0.0
        or min_matches <= 0
        or duplicate_pose_tolerance < 0.0
        or reprojection_threshold_patches <= 0.0
        or visibility_depth_relative_tolerance <= 0.0
        or contrastive_temperature <= 0.0
        or negative_min_distance <= max_match_distance
        or contrastive_weight < 0.0
        or contrastive_max_pooled_samples < 2
        or variance_weight < 0.0
        or emissivity_charbonnier_delta <= 0.0
    ):
        raise ValueError("GSTR multi-view matching bounds must be positive")
    reference = gstr_list[0]["s_thr_norm"]
    batch_frames, num_tokens, _ = reference.shape
    if any(str(gstr.get("fusion_geometry", "thermal")) != "rgb" for gstr in gstr_list):
        raise RuntimeError(
            "GSTR multi-view consistency expects calibration-aligned RGB-grid tokens"
        )
    matches, pooled_points = _build_multiview_matches(
        batch,
        num_tokens,
        max_samples,
        max_match_distance,
        min_valid_fraction,
        min_matches,
        duplicate_pose_tolerance,
        reprojection_threshold_patches,
        visibility_depth_relative_tolerance,
        adaptive_min_valid_floor=adaptive_min_valid_floor,
        adaptive_density_ratio=adaptive_density_ratio,
    )
    batch_size, frames = pooled_points.shape[:2]
    if batch_size * frames != batch_frames:
        raise ValueError("GSTR MV token/geometry batch layout mismatch")

    positive_losses = []
    contrastive_losses = []
    variance_losses = []
    emissivity_losses = []
    for gstr in gstr_list:
        shared = gstr["s_thr_norm"]
        eps_hat = gstr.get("eps_hat")
        shared_view = shared.reshape(batch_size, frames, num_tokens, -1)
        eps_view = (
            eps_hat.reshape(batch_size, frames, num_tokens, 1)
            if torch.is_tensor(eps_hat) else None
        )
        calibration_patch_valid = gstr.get("calibration_patch_valid")
        calibration_valid_view = None
        if torch.is_tensor(calibration_patch_valid):
            calibration_valid_view = calibration_patch_valid.reshape(
                batch_size, frames, num_tokens
            ).bool()
        block_matched_features = []
        block_contrastive_pool = []
        for match in matches:
            batch_index = match["batch"]
            src_frame = match["src_frame"]
            dst_frame = match["dst_frame"]
            src_idx = match["src_idx"]
            dst_idx = match["dst_idx"]
            source_features = shared_view[
                batch_index, src_frame, src_idx
            ]
            destination_features = shared_view[
                batch_index, dst_frame, dst_idx
            ]
            confidence = match["confidence"].to(source_features.dtype)
            source_world = match["src_world"]
            destination_world = match["dst_world"]
            if calibration_valid_view is not None:
                pair_valid = (
                    calibration_valid_view[batch_index, src_frame, src_idx]
                    & calibration_valid_view[batch_index, dst_frame, dst_idx]
                )
                if not pair_valid.any():
                    continue
                source_features = source_features[pair_valid]
                destination_features = destination_features[pair_valid]
                confidence = confidence[pair_valid]
                source_world = source_world[pair_valid]
                destination_world = destination_world[pair_valid]
            positive_per_match = 1.0 - F.cosine_similarity(
                source_features,
                destination_features,
                dim=-1,
                eps=1e-8,
            )
            positive_losses.append(
                (positive_per_match * confidence).sum()
                / confidence.sum().clamp_min(1e-8)
            )
            block_contrastive_pool.append(
                (
                    source_features,
                    destination_features,
                    source_world,
                    destination_world,
                )
            )
            block_matched_features.extend(
                [source_features, destination_features]
            )
            if eps_view is not None:
                source_eps = eps_view[batch_index, src_frame, src_idx]
                destination_eps = eps_view[batch_index, dst_frame, dst_idx]
                if calibration_valid_view is not None:
                    source_eps = source_eps[pair_valid]
                    destination_eps = destination_eps[pair_valid]
                difference = source_eps - destination_eps
                robust = torch.sqrt(
                    difference.square() + emissivity_charbonnier_delta ** 2
                ) - emissivity_charbonnier_delta
                emissivity_losses.append(
                    (robust.squeeze(-1) * confidence).sum()
                    / confidence.sum().clamp_min(1e-8)
                )
        if block_contrastive_pool:
            pooled_source = torch.cat([e[0] for e in block_contrastive_pool], dim=0)
            pooled_destination = torch.cat(
                [e[1] for e in block_contrastive_pool], dim=0
            )
            pooled_source_world = torch.cat(
                [e[2] for e in block_contrastive_pool], dim=0
            )
            pooled_destination_world = torch.cat(
                [e[3] for e in block_contrastive_pool], dim=0
            )
            pooled_count = pooled_source.shape[0]
            if pooled_count > contrastive_max_pooled_samples:
                keep = torch.linspace(
                    0,
                    pooled_count - 1,
                    steps=contrastive_max_pooled_samples,
                    device=pooled_source.device,
                ).round().long().unique()
                pooled_source = pooled_source[keep]
                pooled_destination = pooled_destination[keep]
                pooled_source_world = pooled_source_world[keep]
                pooled_destination_world = pooled_destination_world[keep]
            contrastive_losses.append(
                _geometry_masked_symmetric_infonce(
                    pooled_source,
                    pooled_destination,
                    pooled_source_world,
                    pooled_destination_world,
                    contrastive_temperature,
                    negative_min_distance,
                )
            )
        if block_matched_features:
            variance_losses.append(
                _feature_variance_loss(
                    torch.cat(block_matched_features, dim=0),
                    variance_floor,
                    variance_huber_beta,
                )
            )

    zero = gstr_list[0]["w_gstr"].sum() * 0.0
    mean_or_zero = lambda values: torch.stack(values).mean() if values else zero
    positive_loss = mean_or_zero(positive_losses)
    contrastive_loss = mean_or_zero(contrastive_losses)
    variance_loss = mean_or_zero(variance_losses)
    shared_loss = (
        positive_loss
        + contrastive_weight * contrastive_loss
        + variance_weight * variance_loss
    )
    emissivity_loss = mean_or_zero(emissivity_losses)
    return shared_loss, emissivity_loss, {
        "num_matches": zero.detach().new_tensor(
            float(sum(match["src_idx"].numel() for match in matches))
        ),
        "shared_positive_loss": positive_loss.detach(),
        "shared_contrastive_loss": contrastive_loss.detach(),
        "shared_variance_loss": variance_loss.detach(),
    }

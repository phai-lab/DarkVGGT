from math import exp

import torch
import torch.nn.functional as F

from .utils import infer_token_grid


def gstr_reconstruction_loss(gstr_list, eps: float = 1e-6):
    """
    GSTR private reconstruction L_recon = MSE(W_rec u_p, sg[x_thr]) / (Var(sg[x_thr]) + eps).

    Args:
        gstr_list: Per-block GSTR outputs with ``x_thr_hat`` (W_rec u_p) and ``x_thr`` (thermal patch tokens),
            each [B*S, P, C].
        eps: Small constant for numerical stability.

    Returns:
        Scalar loss, averaged over the GSTR blocks.
    """
    block_losses = []
    for gstr in gstr_list:
        target = gstr["x_thr"].detach().float()
        prediction = gstr["x_thr_hat"].float()
        if prediction.shape != target.shape:
            raise ValueError(
                "Eq. (7) prediction/target shape mismatch: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        target_var = target.var(unbiased=False)
        mse = F.mse_loss(prediction, target)
        block_losses.append(mse / (target_var + eps))
    return torch.stack(block_losses).mean()


def gstr_shared_private_reconstruction_loss(
    gstr_list,
    full_weight: float = 1.0,
    shared_weight: float = 0.5,
    private_weight: float = 0.5,
    private_variance_floor_ratio: float = 0.05,
    eps: float = 1e-6,
):
    """
    Shared and private thermal reconstruction of cooperative routing.

    With m = (x_rgb + x_thr) / 2, the shared head reconstructs m from both u_s and v_s, the private head
    reconstructs the thermal residual x_thr - m from u_p, and their sum reconstructs x_thr. Each term is an MSE
    divided by the variance of its target (for the private term, at least ``private_variance_floor_ratio`` *
    Var(x_thr)); targets are detached.

    Args:
        gstr_list: Per-block GSTR outputs with ``x_thr``, ``x_rgb``, ``x_thr_shared_hat``, ``x_rgb_shared_hat``,
            ``x_thr_private_hat`` and ``x_thr_hat``, each [B*S, P, C].
        full_weight, shared_weight, private_weight: Weights of the full, shared and private terms.
        private_variance_floor_ratio: Floor of the private target variance relative to Var(x_thr).
        eps: Small constant for numerical stability.

    Returns:
        Tuple (weighted mean of the three terms averaged over blocks, dict of the detached per-term losses).
    """
    weights = (float(full_weight), float(shared_weight), float(private_weight))
    if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
        raise ValueError(
            "GSTR reconstruction component weights must be non-negative and "
            "not all zero"
        )
    if private_variance_floor_ratio < 0.0:
        raise ValueError(
            "GSTR private reconstruction variance floor must be non-negative"
        )

    totals = []
    full_losses = []
    shared_losses = []
    private_losses = []
    weight_sum = sum(weights)
    for gstr in gstr_list:
        target_thr = gstr["x_thr"].detach().float()
        target_rgb = gstr["x_rgb"].detach().float()
        shared_thr = gstr.get("x_thr_shared_hat")
        shared_rgb = gstr.get("x_rgb_shared_hat")
        private_thr = gstr.get("x_thr_private_hat")
        full_thr = gstr.get("x_thr_hat")
        if not all(torch.is_tensor(value) for value in (
            shared_thr, shared_rgb, private_thr, full_thr
        )):
            raise RuntimeError(
                "Residual shared/private reconstruction heads are unavailable"
            )
        predictions = (shared_thr, shared_rgb, private_thr, full_thr)
        if any(value.shape != target_thr.shape for value in predictions):
            raise ValueError(
                "GSTR residual reconstruction prediction/target shape mismatch"
            )
        if target_rgb.shape != target_thr.shape:
            raise ValueError("RGB/thermal reconstruction targets must align")

        shared_thr = shared_thr.float()
        shared_rgb = shared_rgb.float()
        private_thr = private_thr.float()
        full_thr = full_thr.float()
        common_target = 0.5 * (target_rgb + target_thr)
        private_target = target_thr - common_target

        thermal_var = target_thr.var(unbiased=False)
        common_var = common_target.var(unbiased=False)
        private_var = private_target.var(unbiased=False)
        private_denominator = torch.maximum(
            private_var,
            thermal_var * float(private_variance_floor_ratio),
        ) + eps
        full_loss = F.mse_loss(full_thr, target_thr) / (thermal_var + eps)
        shared_loss = 0.5 * (
            F.mse_loss(shared_thr, common_target)
            + F.mse_loss(shared_rgb, common_target)
        ) / (common_var + eps)
        private_loss = (
            F.mse_loss(private_thr, private_target) / private_denominator
        )
        total = (
            full_weight * full_loss
            + shared_weight * shared_loss
            + private_weight * private_loss
        ) / weight_sum
        totals.append(total)
        full_losses.append(full_loss.detach())
        shared_losses.append(shared_loss.detach())
        private_losses.append(private_loss.detach())

    mean = lambda values: torch.stack(values).mean()
    return mean(totals), {
        "full_loss": mean(full_losses),
        "shared_loss": mean(shared_losses),
        "private_loss": mean(private_losses),
    }


def gstr_distillation_loss(gstr_list, eps: float = 1e-8):
    """
    GSTR thermal routing supervision L_distill = E[1 - <v_s, sg[u_s]>].

    v_s and u_s are taken after their modality-specific projection heads and L2 normalization; the thermal
    branch is the stop-gradient teacher.

    Args:
        gstr_list: Per-block GSTR outputs with ``h_rgb_mi`` (projected v_s) and ``h_thr_mi`` (projected u_s),
            each [B*S, P, D].
        eps: Small constant for numerical stability.

    Returns:
        Scalar loss, averaged over the GSTR blocks.
    """
    loss = 0.0
    for gstr in gstr_list:
        h_rgb = F.normalize(gstr["h_rgb_mi"], dim=-1, eps=eps)
        h_thr = F.normalize(gstr["h_thr_mi"].detach(), dim=-1, eps=eps)
        cos_sim = (h_rgb * h_thr).sum(dim=-1)
        per_token = 1.0 - cos_sim
        loss = loss + per_token.mean()
    return loss / len(gstr_list)


def gstr_decorrelation_loss(gstr_list, eps: float = 1e-8):
    """
    GSTR cross-branch decorrelation L_decorr between the geometry-shared and thermal-private features.

    The N = B*S*P tokens of u_s [N, r_s] and u_p [N, r_p] are standardized per channel, and the loss is the mean
    squared entry of their cross-correlation matrix u_s^T u_p / N, i.e. ||u_s^T u_p||_F^2 / (N^2 r_s r_p).

    Args:
        gstr_list: Per-block GSTR outputs with ``s_thr`` (u_s) and ``p_thr`` (u_p).
        eps: Lower bound of the per-channel standard deviation.

    Returns:
        Scalar loss, averaged over the GSTR blocks.
    """
    loss = None
    for gstr in gstr_list:
        s = gstr["s_thr"]
        p = gstr["p_thr"]
        rank_s = s.shape[-1]
        rank_p = p.shape[-1]

        S = s.reshape(-1, rank_s)
        P = p.reshape(-1, rank_p)
        N = S.shape[0]
        if N < 2:
            continue

        S = S - S.mean(dim=0, keepdim=True)
        P = P - P.mean(dim=0, keepdim=True)
        S = S / S.std(dim=0, keepdim=True).clamp_min(eps)
        P = P / P.std(dim=0, keepdim=True).clamp_min(eps)

        C = (S.T @ P) / float(N)

        current = (C ** 2).mean()
        loss = current if loss is None else loss + current
    if loss is None:
        return gstr_list[0]["w_gstr"].sum() * 0.0
    return loss / len(gstr_list)


def gstr_injection_budget_loss(gstr_list, uncertainty_info, eps: float = 1e-8):
    """
    Budget on the GSTR correction: mean over blocks of (RMS(correction) / RMS(x_rgb))^2.

    Args:
        gstr_list: Per-block GSTR outputs with ``effective_inject`` (the correction added to the RGB tokens).
        uncertainty_info: Aggregator fusion outputs with ``raw_rgb``, the RGB patch tokens entering each block.
        eps: Small constant for numerical stability.

    Returns:
        Tuple (loss, detached mean ratio).
    """
    raw_rgb_list = uncertainty_info.get("raw_rgb", [])
    loss = 0.0
    ratio_sum = 0.0
    n = 0
    for i, gstr in enumerate(gstr_list):
        active_inject = gstr.get("effective_inject", gstr["inject"])
        inj_norm = (active_inject.pow(2).mean() + eps).sqrt()
        block_index = gstr.get("block_index", i)
        try:
            block_index = int(block_index)
        except (TypeError, ValueError):
            block_index = i
        rgb_ref = (
            raw_rgb_list[block_index]
            if 0 <= block_index < len(raw_rgb_list)
            else None
        )
        if rgb_ref is not None and rgb_ref.numel() > 0:
            rgb_norm = (rgb_ref.pow(2).mean() + eps).sqrt().clamp_min(eps)
            ratio = inj_norm / rgb_norm
        else:
            ratio = inj_norm
        loss = loss + (ratio ** 2)
        ratio_sum = ratio_sum + ratio.detach()
        n += 1
    return loss / max(n, 1), ratio_sum / max(n, 1)


def _masked_patch_log_depth_risk(
    prediction,
    target,
    valid_mask,
    num_tokens: int,
    eps: float,
):
    """
    Squared log-depth error of a prediction, averaged over the valid pixels of each token.

    Returns:
        Tuple (error, valid), each [B*S, P, 1].
    """
    with torch.no_grad():
        prediction = prediction.detach().float()
        target = target.detach().float()
        valid_mask = valid_mask.detach().bool()

        if prediction.ndim == 5 and prediction.shape[-1] == 1:
            prediction = prediction[..., 0]
        if target.ndim == 5 and target.shape[-1] == 1:
            target = target[..., 0]
        if valid_mask.ndim == 5 and valid_mask.shape[-1] == 1:
            valid_mask = valid_mask[..., 0]
        if prediction.ndim != 4 or target.ndim != 4:
            raise ValueError(
                "Geometry-calibrated GSTR expects depth tensors shaped "
                "(B,S,H,W[,1]), got "
                f"prediction={tuple(prediction.shape)}, "
                f"target={tuple(target.shape)}"
            )
        if prediction.shape != target.shape:
            raise ValueError(
                "Geometry-calibrated GSTR depth shape mismatch: "
                f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
            )
        if valid_mask.shape != target.shape:
            raise ValueError(
                "Geometry-calibrated GSTR mask shape mismatch: "
                f"{tuple(valid_mask.shape)} vs {tuple(target.shape)}"
            )

        batch, frames, height, width = prediction.shape
        grid_h, grid_w = infer_token_grid(
            num_tokens, height, width
        )
        valid = (
            valid_mask
            & torch.isfinite(prediction)
            & torch.isfinite(target)
            & (prediction > 0.0)
            & (target > 0.0)
        )
        log_residual_sq = (
            torch.log(prediction.clamp_min(eps))
            - torch.log(target.clamp_min(eps))
        ).square()

        flat_error = log_residual_sq.reshape(
            batch * frames, 1, height, width
        )
        flat_valid = valid.reshape(
            batch * frames, 1, height, width
        ).float()
        pooled_numerator = F.adaptive_avg_pool2d(
            flat_error * flat_valid, (grid_h, grid_w)
        )
        pooled_denominator = F.adaptive_avg_pool2d(
            flat_valid, (grid_h, grid_w)
        )
        patch_valid = pooled_denominator > 0.0
        patch_error = pooled_numerator / pooled_denominator.clamp_min(
            1.0 / float(height * width)
        )
        patch_error = patch_error.flatten(2).transpose(1, 2)
        patch_valid = patch_valid.flatten(2).transpose(1, 2)
        if patch_error.shape[1] != num_tokens:
            raise RuntimeError(
                "Geometry-calibrated GSTR token grid mismatch: "
                f"expected {num_tokens}, got {patch_error.shape[1]}"
            )
        return patch_error, patch_valid


def gstr_geometry_uncertainty_targets(predictions, batch, gstr_list, eps: float = 1e-4):
    """
    Per-token depth errors of the RGB and thermal streams, the targets of gstr_uncertainty_calibration_loss.

    Requires fusion tokens on the thermal grid (no calibration-aware fusion) and both depth predictions.

    Returns:
        Tuple (rgb_error, rgb_valid, thr_error, thr_valid), each [B*S, P, 1].
    """
    for key in ("depth", "thr_depth"):
        if key not in predictions:
            raise RuntimeError(
                "Geometry-calibrated GSTR requires RGB and thermal depth "
                f"predictions; missing {key!r}"
            )

    reference = gstr_list[0].get("log_var_gstr_rgb_cal")
    if not torch.is_tensor(reference) or reference.ndim != 3:
        raise RuntimeError(
            "Geometry-calibrated GSTR requires per-token calibration heads"
        )
    batch_frames, num_tokens, channels = reference.shape
    if channels != 1:
        raise ValueError(
            "GSTR uncertainty heads must produce one value per token, got "
            f"{channels}"
        )
    for gstr in gstr_list:
        current = gstr.get("log_var_gstr_rgb_cal")
        if not torch.is_tensor(current) or current.shape[:2] != (
            batch_frames,
            num_tokens,
        ):
            raise ValueError(
                "All active GSTR blocks must share the same token layout"
            )
    if any(str(gstr.get("fusion_geometry", "thermal")) != "thermal" for gstr in gstr_list):
        raise RuntimeError(
            "GSTR uncertainty calibration expects tokens on the thermal grid"
        )

    rgb_error, rgb_valid = _masked_patch_log_depth_risk(
        predictions["depth"],
        batch["depths"],
        batch["point_masks"],
        num_tokens,
        eps,
    )
    thr_error, thr_valid = _masked_patch_log_depth_risk(
        predictions["thr_depth"],
        batch["thermal_depths"],
        batch["thermal_point_masks"],
        num_tokens,
        eps,
    )
    if rgb_error.shape[0] != batch_frames or thr_error.shape[0] != batch_frames:
        raise ValueError(
            "Geometry target batch/frame layout does not match GSTR tokens: "
            f"rgb={tuple(rgb_error.shape)}, thr={tuple(thr_error.shape)}, "
            f"gstr={tuple(reference.shape)}"
        )
    return rgb_error, rgb_valid, thr_error, thr_valid


def gstr_uncertainty_calibration_loss(
    gstr_list,
    geometry_targets,
    logvar_min: float = -6.0,
    logvar_max: float = 4.0,
    error_max: float = 100.0,
    eps: float = 1e-4,
):
    """
    Gaussian NLL calibration of the GSTR log-variance heads that form the gate offset du_sp.

    The RGB head (on v_s) and the thermal head (on u_p) are evaluated on detached features, so only the heads
    are trained. For log-variance u and the per-token squared log-depth error e of the matching stream,
    NLL = 0.5 * (e * exp(-u) + u), with u clamped to [logvar_min, logvar_max] (straight-through gradient) and
    e clamped to [max(eps, exp(logvar_min)), min(error_max, exp(logvar_max))].

    Args:
        gstr_list: Per-block GSTR outputs with ``log_var_gstr_rgb_cal`` and ``log_var_gstr_thr_cal``, [B*S, P, 1].
        geometry_targets: Output of gstr_geometry_uncertainty_targets.
        logvar_min, logvar_max: Range of the log-variances.
        error_max: Upper bound of the error targets.
        eps: Lower bound of the error targets.

    Returns:
        Tuple (RGB NLL + thermal NLL, dict of the detached NLLs).
    """
    if eps <= 0.0:
        raise ValueError(f"Calibration epsilon must be positive, got {eps}")
    if logvar_max <= logvar_min:
        raise ValueError(
            "gstr_uncertainty_logvar_max must exceed min, got "
            f"{logvar_min} >= {logvar_max}"
        )
    if error_max <= eps:
        raise ValueError(
            f"gstr_uncertainty_error_max must exceed eps, got {error_max}"
        )

    rgb_nlls = []
    thr_nlls = []
    error_min = max(eps, exp(logvar_min))
    effective_error_max = min(error_max, exp(logvar_max))
    if effective_error_max <= error_min:
        raise ValueError(
            "Aligned GSTR uncertainty error range is empty: "
            f"[{error_min}, {effective_error_max}]"
        )
    e_rgb_raw, rgb_valid, e_thr_raw, thr_valid = geometry_targets

    for gstr in gstr_list:
        u_rgb = gstr.get("log_var_gstr_rgb_cal")
        u_thr = gstr.get("log_var_gstr_thr_cal")
        if not torch.is_tensor(u_rgb) or not torch.is_tensor(u_thr):
            raise RuntimeError(
                "GSTR uncertainty calibration is enabled, but detached-input "
                "log-variance outputs are missing from the model forward"
            )

        with torch.no_grad():
            if e_rgb_raw.shape != u_rgb.shape or e_thr_raw.shape != u_thr.shape:
                raise ValueError(
                    "GSTR calibration logvar/error shape mismatch: "
                    f"rgb={tuple(u_rgb.shape)}/{tuple(e_rgb_raw.shape)}, "
                    f"thr={tuple(u_thr.shape)}/{tuple(e_thr_raw.shape)}"
                )
            if rgb_valid.shape != e_rgb_raw.shape or thr_valid.shape != e_thr_raw.shape:
                raise ValueError("GSTR calibration validity-mask shape mismatch")
            if not rgb_valid.any() or not thr_valid.any():
                continue

            e_rgb = e_rgb_raw.clamp(
                min=error_min, max=effective_error_max
            )
            e_thr = e_thr_raw.clamp(
                min=error_min, max=effective_error_max
            )

        u_rgb_raw = u_rgb.float()
        u_thr_raw = u_thr.float()
        u_rgb_fp32 = u_rgb_raw + (
            u_rgb_raw.clamp(logvar_min, logvar_max) - u_rgb_raw
        ).detach()
        u_thr_fp32 = u_thr_raw + (
            u_thr_raw.clamp(logvar_min, logvar_max) - u_thr_raw
        ).detach()

        rgb_logvar_residual = u_rgb_fp32 - e_rgb.log()
        thr_logvar_residual = u_thr_fp32 - e_thr.log()
        rgb_precision_term = torch.exp(-rgb_logvar_residual[rgb_valid])
        thr_precision_term = torch.exp(-thr_logvar_residual[thr_valid])
        rgb_nll = 0.5 * (
            rgb_precision_term + u_rgb_fp32[rgb_valid]
        )
        thr_nll = 0.5 * (
            thr_precision_term + u_thr_fp32[thr_valid]
        )
        rgb_nlls.append(rgb_nll.mean())
        thr_nlls.append(thr_nll.mean())

    if not rgb_nlls or not thr_nlls:
        zero = gstr_list[0]["log_var_gstr_rgb_cal"].sum() * 0.0
        return zero, {}
    rgb_nll = torch.stack(rgb_nlls).mean()
    thr_nll = torch.stack(thr_nlls).mean()
    return rgb_nll + thr_nll, {
        "rgb_nll": rgb_nll.detach(),
        "thr_nll": thr_nll.detach(),
    }

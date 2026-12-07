# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

import torch

from .base_loss import compute_camera_loss, compute_depth_loss
from .calibration import calibration_reprojection_loss, rig_pose_consistency_loss
from .gstr import (
    gstr_decorrelation_loss,
    gstr_distillation_loss,
    gstr_geometry_uncertainty_targets,
    gstr_injection_budget_loss,
    gstr_reconstruction_loss,
    gstr_shared_private_reconstruction_loss,
    gstr_uncertainty_calibration_loss,
)
from .multiview import gstr_multiview_consistency_loss
from .ctff import (
    ctff_edge_target_geometry,
    ctff_orthogonality_loss,
    ctff_edge_loss,
    ctff_sparsity_loss,
    ctff_edge_supervision_blocks,
)
from .utils import WeightSchedule


@dataclass(frozen=True)
class MultimodalLossConfig:
    """
    Weights and options of the RGB-T loss terms, read from the ``loss.distillation`` config.

    A term is active when its target (or initial) weight is positive. For terms with ``*_warmup_start`` <
    ``*_warmup_end`` the weight follows a cosine ramp from ``weight_*_init`` (or 0 for terms without an ``_init``
    field) to ``weight_*``; ``weight_*_init = None`` keeps the weight constant.

    - weight_gt_depth, weight_gt_camera: scale the VGGT depth and camera losses of the RGB and thermal streams.
    - weight_reflect_sparse: CTFF sparsity bias L_sparse.
    - weight_reflect_edge: CTFF edge-disagreement loss L_edge (``reflect_edge_beta`` = beta,
      ``reflect_edge_tau`` = tau). ``reflectivity_target_geometry`` selects the depth used for the target
      ("rgb", "thermal", or "fusion": the grid the fusion tokens live on) and ``ctb_edge_block_policy`` the
      supervised blocks.
    - weight_ortho: CTFF orthogonality penalty L_ortho.
    - weight_gstr_distill: GSTR thermal routing supervision L_distill.
    - weight_gstr_recon: GSTR private reconstruction L_recon (``gstr_reconstruction_loss_mode`` "private_only"),
      or the shared and private thermal reconstruction of cooperative routing ("residual_shared_private").
    - weight_gstr_decorr: GSTR cross-branch decorrelation L_decorr.
    - weight_gstr_uncertainty_calibration: Gaussian NLL calibration of the GSTR log-variance heads against the
      per-patch log-depth error.
    - weight_gstr_budget: penalty on the magnitude of the GSTR correction relative to the RGB tokens.
    - weight_gstr_multiview_shared, weight_phys_multiview_emissivity: multi-view consistency of the
      geometry-shared thermal features and of the allocation weight a_c (calibration-aware fusion only).
    - weight_calibration_reprojection: supervision of the calibration-aware fusion sampling locations with the
      ground-truth RGB-to-thermal reprojection.
    - weight_rig_pose_consistency: consistency of the predicted RGB-to-thermal relative pose with the rig.

    L_drop (thermal dropout and RGB-prior preservation) and the LoRA trust region are added by the trainer.
    """

    weight_gt_depth: float = 1.0
    weight_gt_camera: float = 1.0

    weight_rig_pose_consistency: float = 0.0
    rig_pose_consistency_warmup_start: int = 0
    rig_pose_consistency_warmup_end: int = None
    rig_pose_translation_huber_delta: float = 0.25
    rig_pose_min_normalized_baseline: float = 0.01
    rig_pose_rotation_weight: float = 1.0
    rig_pose_translation_weight: float = 1.0

    weight_calibration_reprojection: float = 0.0
    weight_calibration_reprojection_init: float = None
    calibration_reprojection_warmup_start: int = 0
    calibration_reprojection_warmup_end: int = 0
    calibration_reprojection_min_valid_fraction: float = 0.02
    calibration_reprojection_huber_delta_patches: float = 0.5

    weight_reflect_sparse: float = 0.0
    weight_reflect_edge: float = 0.0
    reflectivity_target_geometry: str = "rgb"
    ctb_edge_block_policy: str = "legacy_gstr_subset"
    reflect_edge_beta: float = 8.0
    reflect_edge_tau: float = 0.15
    reflect_edge_min_valid_fraction: float = 0.5
    weight_ortho: float = 0.0

    weight_gstr_recon: float = 0.0
    weight_gstr_recon_init: float = None
    gstr_recon_warmup_start: int = 0
    gstr_recon_warmup_end: int = 0
    gstr_reconstruction_loss_mode: str = "private_only"
    gstr_reconstruction_full_weight: float = 1.0
    gstr_reconstruction_shared_weight: float = 0.5
    gstr_reconstruction_private_weight: float = 0.5
    gstr_reconstruction_private_variance_floor_ratio: float = 0.05

    weight_gstr_distill: float = 0.0
    weight_gstr_distill_init: float = None
    gstr_distill_warmup_start: int = 0
    gstr_distill_warmup_end: int = 0

    weight_gstr_uncertainty_calibration: float = 0.0
    weight_gstr_uncertainty_calibration_init: float = None
    gstr_uncertainty_calibration_warmup_start: int = 0
    gstr_uncertainty_calibration_warmup_end: int = 0
    gstr_uncertainty_calibration_eps: float = 1e-4
    gstr_uncertainty_logvar_min: float = -6.0
    gstr_uncertainty_logvar_max: float = 4.0
    gstr_uncertainty_error_max: float = 100.0

    weight_gstr_multiview_shared: float = 0.0
    weight_phys_multiview_emissivity: float = 0.0
    gstr_multiview_warmup_start: int = 0
    gstr_multiview_warmup_end: int = 0
    gstr_multiview_max_samples: int = 64
    gstr_multiview_max_match_distance: float = 0.08
    gstr_multiview_min_valid_fraction: float = 0.5
    gstr_multiview_min_matches: int = 4
    gstr_multiview_duplicate_pose_tolerance: float = 1e-6
    gstr_multiview_reprojection_threshold_patches: float = 1.5
    gstr_multiview_visibility_depth_relative_tolerance: float = 0.05
    gstr_multiview_contrastive_temperature: float = 0.1
    gstr_multiview_negative_min_distance: float = 0.2
    gstr_multiview_contrastive_weight: float = 0.1
    gstr_multiview_contrastive_max_pooled_samples: int = 1024
    gstr_multiview_variance_floor: float = 0.25
    gstr_multiview_variance_weight: float = 0.1
    gstr_multiview_variance_huber_beta: float = 0.1
    phys_multiview_charbonnier_delta: float = 0.02
    gstr_multiview_adaptive_min_valid_floor: float = 0.05
    gstr_multiview_adaptive_density_ratio: float = 0.5

    weight_gstr_decorr: float = 0.0
    gstr_decorr_warmup_start: int = 2000
    gstr_decorr_warmup_end: int = 4000

    weight_gstr_budget: float = 0.0

    @classmethod
    def from_config(cls, config):
        return cls(**dict(config))

    def schedule(self, name, start, end, init=0.0):
        """Cosine-ramped schedule of ``weight_{name}`` over steps [start, end], from ``init`` (None: no ramp)."""
        target = float(getattr(self, f"weight_{name}"))
        return WeightSchedule(target, target if init is None else float(init), int(start), int(end))


class MultitaskLoss(torch.nn.Module):
    """
    Multi-task loss module that combines different loss types for DarkVGGT.

    Supports:
    - Camera loss
    - Depth loss
    - RGB-T losses for multimodal forwards: the VGGT camera and depth losses on both the RGB and the thermal
      stream, the CTFF and GSTR auxiliary losses, and the calibration and rig terms (see MultimodalLossConfig)
    """
    def __init__(self, camera=None, depth=None, distillation=None):
        """
        Args:
            camera: Config of compute_camera_loss (with ``weight``).
            depth: Config of compute_depth_loss (with ``weight``).
            distillation: Fields of MultimodalLossConfig. None disables the RGB-T losses.
        """
        super().__init__()
        self.camera = camera
        self.depth = depth
        self.multimodal = None
        if distillation is not None:
            cfg = MultimodalLossConfig.from_config(distillation)
            if cfg.gstr_reconstruction_loss_mode not in ("private_only", "residual_shared_private"):
                raise ValueError(f"Unknown GSTR reconstruction loss mode {cfg.gstr_reconstruction_loss_mode!r}")
            if cfg.reflectivity_target_geometry not in ("fusion", "rgb", "thermal"):
                raise ValueError(
                    "reflectivity_target_geometry must be 'fusion', 'rgb' or 'thermal', "
                    f"got {cfg.reflectivity_target_geometry!r}"
                )
            self.multimodal = cfg
            rig_start = cfg.rig_pose_consistency_warmup_start
            rig_end = rig_start if cfg.rig_pose_consistency_warmup_end is None else cfg.rig_pose_consistency_warmup_end
            self.rig_pose_weight = cfg.schedule("rig_pose_consistency", rig_start, rig_end)
            self.calibration_weight = cfg.schedule(
                "calibration_reprojection",
                cfg.calibration_reprojection_warmup_start,
                cfg.calibration_reprojection_warmup_end,
                init=cfg.weight_calibration_reprojection_init,
            )
            self.recon_weight = cfg.schedule(
                "gstr_recon", cfg.gstr_recon_warmup_start, cfg.gstr_recon_warmup_end,
                init=cfg.weight_gstr_recon_init,
            )
            self.distill_weight = cfg.schedule(
                "gstr_distill", cfg.gstr_distill_warmup_start, cfg.gstr_distill_warmup_end,
                init=cfg.weight_gstr_distill_init,
            )
            self.uncertainty_weight = cfg.schedule(
                "gstr_uncertainty_calibration",
                cfg.gstr_uncertainty_calibration_warmup_start,
                cfg.gstr_uncertainty_calibration_warmup_end,
                init=cfg.weight_gstr_uncertainty_calibration_init,
            )
            self.multiview_shared_weight = cfg.schedule(
                "gstr_multiview_shared", cfg.gstr_multiview_warmup_start, cfg.gstr_multiview_warmup_end
            )
            self.multiview_emissivity_weight = cfg.schedule(
                "phys_multiview_emissivity", cfg.gstr_multiview_warmup_start, cfg.gstr_multiview_warmup_end
            )
            self.decorr_weight = cfg.schedule("gstr_decorr", cfg.gstr_decorr_warmup_start, cfg.gstr_decorr_warmup_end)

    def forward(self, predictions, batch) -> torch.Tensor:
        """
        Compute the total multi-task loss.
        
        Args:
            predictions: Dict containing model predictions for different tasks
            batch: Dict containing ground truth data and masks
            
        Returns:
            Dict containing individual losses and total objective
        """
        # RGB-only forwards (e.g. thermal-dropout steps) use the plain VGGT loss below
        if predictions.get("is_multimodal", False) and self.multimodal is not None:
            return self._multimodal_forward(predictions, batch)

        total_loss = 0
        loss_dict = {}

        # Camera pose loss - if pose encodings are predicted
        if "pose_enc_list" in predictions:
            camera_loss_dict = compute_camera_loss(predictions, batch, **self.camera)
            camera_loss = camera_loss_dict["loss_camera"] * self.camera["weight"]
            total_loss = total_loss + camera_loss
            loss_dict.update(camera_loss_dict)

        # Depth estimation loss - if depth maps are predicted
        if "depth" in predictions:
            depth_loss_dict = compute_depth_loss(predictions, batch, **self.depth)
            depth_loss = depth_loss_dict["loss_conf_depth"] + depth_loss_dict["loss_reg_depth"] + depth_loss_dict["loss_grad_depth"]
            depth_loss = depth_loss * self.depth["weight"]
            total_loss = total_loss + depth_loss
            loss_dict.update(depth_loss_dict)

        loss_dict["objective"] = total_loss

        return loss_dict

    def _multimodal_forward(self, predictions, batch):
        """
        Compute the RGB-T objective of a multimodal forward.

        The VGGT depth and camera losses are applied to the RGB predictions (``depth``, ``pose_enc_list``) and
        to the thermal predictions (``thr_depth``, ``thr_pose_enc_list``) against the ``thermal_*`` targets of
        the batch. The rig, calibration, CTFF and GSTR terms are added when enabled; the CTFF and GSTR terms
        read the per-block fusion outputs in ``predictions["uncertainty_info"]``.

        Returns:
            Dict containing individual losses, weighted losses, current ramp weights and total objective
        """
        cfg = self.multimodal
        step = int(batch.get("global_step", 0))
        total_loss = 0
        loss_dict = {}
        _check_thermal_supervision(predictions, batch)

        if "depth" in predictions:
            depth_terms = compute_depth_loss(predictions, batch, **self.depth)
            depth_loss = _depth_sum(depth_terms) * cfg.weight_gt_depth
            total_loss = total_loss + depth_loss
            loss_dict["loss_rgb_depth_weighted"] = depth_loss.detach()
            loss_dict.update(depth_terms)
            loss_dict.update({f"rgb_{k}": v for k, v in depth_terms.items()})

        if "pose_enc_list" in predictions:
            camera_terms = compute_camera_loss(predictions, batch, **self.camera)
            camera_loss = camera_terms["loss_camera"] * self.camera["weight"] * cfg.weight_gt_camera
            total_loss = total_loss + camera_loss
            loss_dict["loss_rgb_camera_weighted"] = camera_loss.detach()
            loss_dict.update(camera_terms)
            loss_dict.update({f"rgb_{k}": v for k, v in camera_terms.items()})

        if "thr_depth" in predictions:
            thermal_depth_terms = compute_depth_loss(
                {"depth": predictions["thr_depth"], "depth_conf": predictions["thr_depth_conf"]},
                {**batch, "depths": batch["thermal_depths"], "point_masks": batch["thermal_point_masks"]},
                **self.depth,
            )
            thermal_depth_loss = _depth_sum(thermal_depth_terms) * cfg.weight_gt_depth
            total_loss = total_loss + thermal_depth_loss
            loss_dict["loss_thermal_depth_weighted"] = thermal_depth_loss.detach()
            loss_dict.update({f"thr_{k}": v for k, v in thermal_depth_terms.items()})

        if "thr_pose_enc_list" in predictions:
            thermal_camera_terms = compute_camera_loss(
                {"pose_enc_list": predictions["thr_pose_enc_list"]},
                {
                    **batch,
                    "extrinsics": batch["thermal_extrinsics"],
                    "intrinsics": batch["thermal_intrinsics"],
                    "images": batch["thermal_images"],
                    "point_masks": batch["thermal_point_masks"],
                },
                **self.camera,
            )
            thermal_camera_loss = thermal_camera_terms["loss_camera"] * self.camera["weight"] * cfg.weight_gt_camera
            total_loss = total_loss + thermal_camera_loss
            loss_dict["loss_thermal_camera_weighted"] = thermal_camera_loss.detach()
            loss_dict.update({f"thr_{k}": v for k, v in thermal_camera_terms.items()})

        if self.rig_pose_weight.enabled and "pose_enc_list" in predictions and "thr_pose_enc_list" in predictions:
            weight, ramp = self.rig_pose_weight(step)
            rig_loss, rig_stats = rig_pose_consistency_loss(
                predictions,
                batch,
                translation_huber_delta=float(cfg.rig_pose_translation_huber_delta),
                min_normalized_baseline=float(cfg.rig_pose_min_normalized_baseline),
                rotation_weight=float(cfg.rig_pose_rotation_weight),
                translation_weight=float(cfg.rig_pose_translation_weight),
            )
            total_loss = total_loss + weight * rig_loss
            loss_dict["loss_rig_pose_consistency"] = rig_loss
            loss_dict["loss_rig_pose_consistency_weighted"] = rig_loss.detach() * weight
            loss_dict["rig_pose_consistency_ramp"] = float(ramp)
            loss_dict["rig_pose_consistency_weight"] = float(weight)
            loss_dict.update({f"rig_pose_{k}": v for k, v in rig_stats.items()})

        unc_info = predictions.get("uncertainty_info", {})
        if not (unc_info and len(unc_info.get("log_var_rgb", [])) > 0):
            loss_dict["objective"] = total_loss
            return loss_dict

        if self.calibration_weight.enabled:
            weight, ramp = self.calibration_weight(step)
            calibration_loss, calibration_stats = calibration_reprojection_loss(
                unc_info,
                batch,
                min_valid_fraction=float(cfg.calibration_reprojection_min_valid_fraction),
                huber_delta_patches=float(cfg.calibration_reprojection_huber_delta_patches),
            )
            total_loss = total_loss + weight * calibration_loss
            loss_dict["loss_calibration_reprojection"] = calibration_loss
            loss_dict["calibration_reprojection_weight"] = calibration_loss.detach().new_tensor(weight)
            loss_dict["calibration_reprojection_ramp"] = calibration_loss.detach().new_tensor(ramp)
            loss_dict.update({f"calibration_reprojection_{k}": v for k, v in calibration_stats.items()})

        if cfg.weight_reflect_sparse > 0:
            reflect_sparse = ctff_sparsity_loss(unc_info)
            total_loss = total_loss + cfg.weight_reflect_sparse * reflect_sparse
            loss_dict["loss_reflect_sparse"] = reflect_sparse

        thermal_raw = batch.get("thermal_raw")
        if ctff_edge_target_geometry(unc_info, cfg.reflectivity_target_geometry) == "thermal":
            edge_depths, edge_masks = batch.get("thermal_depths"), batch.get("thermal_point_masks")
        else:
            edge_depths, edge_masks = batch.get("depths"), batch.get("point_masks")
        if cfg.weight_reflect_edge > 0 and thermal_raw is not None and edge_depths is not None:
            reflect_edge = ctff_edge_loss(
                ctff_edge_supervision_blocks(unc_info, policy=str(cfg.ctb_edge_block_policy)),
                thermal_raw,
                edge_depths,
                edge_masks,
                beta=cfg.reflect_edge_beta,
                tau=cfg.reflect_edge_tau,
                min_valid_fraction=cfg.reflect_edge_min_valid_fraction,
            )
            total_loss = total_loss + cfg.weight_reflect_edge * reflect_edge
            loss_dict["loss_reflect_edge"] = reflect_edge

        if cfg.weight_ortho > 0:
            ortho_loss = ctff_orthogonality_loss(unc_info)
            total_loss = total_loss + cfg.weight_ortho * ortho_loss
            loss_dict["loss_ortho"] = ortho_loss

        gstr_list = unc_info.get("gstr_info") or []
        if gstr_list:
            total_loss = self._add_gstr_terms(total_loss, loss_dict, gstr_list, unc_info, predictions, batch, step)

        loss_dict["objective"] = total_loss
        return loss_dict

    def _add_gstr_terms(self, total_loss, loss_dict, gstr_list, unc_info, predictions, batch, step):
        """
        Add the enabled GSTR terms (L_recon, L_distill, L_decorr, uncertainty calibration, multi-view
        consistency, correction budget) to ``total_loss`` and log them in ``loss_dict``.

        Args:
            gstr_list: Per-block GSTR outputs of the final k AA blocks.
            unc_info: Aggregator fusion outputs.
            step: Global training step for the weight ramps.

        Returns:
            Updated total loss.
        """
        cfg = self.multimodal

        if self.recon_weight.enabled:
            weight, ramp = self.recon_weight(step)
            if self.recon_weight.ramped:
                loss_dict["gstr_recon_ramp"] = torch.tensor(ramp)
            if cfg.gstr_reconstruction_loss_mode == "private_only":
                recon, recon_stats = gstr_reconstruction_loss(gstr_list), {}
            else:
                recon, recon_stats = gstr_shared_private_reconstruction_loss(
                    gstr_list,
                    full_weight=float(cfg.gstr_reconstruction_full_weight),
                    shared_weight=float(cfg.gstr_reconstruction_shared_weight),
                    private_weight=float(cfg.gstr_reconstruction_private_weight),
                    private_variance_floor_ratio=float(cfg.gstr_reconstruction_private_variance_floor_ratio),
                )
            total_loss = total_loss + weight * recon
            loss_dict["loss_gstr_recon"] = recon
            loss_dict.update({f"gstr_reconstruction_{k}": v for k, v in recon_stats.items()})
            loss_dict["loss_gstr_recon_weighted"] = (weight * recon).detach()

        if self.distill_weight.enabled:
            weight, ramp = self.distill_weight(step)
            if self.distill_weight.ramped:
                loss_dict["gstr_distill_ramp"] = torch.tensor(ramp)
            distill = gstr_distillation_loss(gstr_list)
            total_loss = total_loss + weight * distill
            loss_dict["loss_gstr_distill"] = distill
            loss_dict["loss_gstr_distill_weighted"] = (weight * distill).detach()

        if self.uncertainty_weight.enabled:
            weight, ramp = self.uncertainty_weight(step)
            eps = float(cfg.gstr_uncertainty_calibration_eps)
            uncertainty_loss, uncertainty_stats = gstr_uncertainty_calibration_loss(
                gstr_list,
                gstr_geometry_uncertainty_targets(predictions, batch, gstr_list, eps=eps),
                logvar_min=float(cfg.gstr_uncertainty_logvar_min),
                logvar_max=float(cfg.gstr_uncertainty_logvar_max),
                error_max=float(cfg.gstr_uncertainty_error_max),
                eps=eps,
            )
            total_loss = total_loss + weight * uncertainty_loss
            loss_dict["loss_gstr_uncertainty_calibration"] = uncertainty_loss
            loss_dict["gstr_uncertainty_calibration_ramp"] = uncertainty_loss.detach().new_tensor(ramp)
            loss_dict["gstr_uncertainty_calibration_weight"] = uncertainty_loss.detach().new_tensor(weight)
            loss_dict.update({f"gstr_uncertainty_{k}": v for k, v in uncertainty_stats.items()})

        if self.multiview_shared_weight.enabled or self.multiview_emissivity_weight.enabled:
            shared_weight, ramp = self.multiview_shared_weight(step)
            emissivity_weight, _ = self.multiview_emissivity_weight(step)
            loss_dict["gstr_multiview_ramp"] = float(ramp)
            loss_dict["gstr_multiview_shared_weight"] = float(shared_weight)
            loss_dict["gstr_multiview_allocation_weight"] = float(emissivity_weight)
            if shared_weight > 0.0 or emissivity_weight > 0.0:
                shared_loss, emissivity_loss, multiview_stats = gstr_multiview_consistency_loss(
                    gstr_list,
                    batch,
                    max_samples=int(cfg.gstr_multiview_max_samples),
                    max_match_distance=float(cfg.gstr_multiview_max_match_distance),
                    min_valid_fraction=float(cfg.gstr_multiview_min_valid_fraction),
                    min_matches=int(cfg.gstr_multiview_min_matches),
                    duplicate_pose_tolerance=float(cfg.gstr_multiview_duplicate_pose_tolerance),
                    reprojection_threshold_patches=float(cfg.gstr_multiview_reprojection_threshold_patches),
                    visibility_depth_relative_tolerance=float(cfg.gstr_multiview_visibility_depth_relative_tolerance),
                    contrastive_temperature=float(cfg.gstr_multiview_contrastive_temperature),
                    negative_min_distance=float(cfg.gstr_multiview_negative_min_distance),
                    contrastive_weight=float(cfg.gstr_multiview_contrastive_weight),
                    contrastive_max_pooled_samples=int(cfg.gstr_multiview_contrastive_max_pooled_samples),
                    variance_floor=float(cfg.gstr_multiview_variance_floor),
                    variance_weight=float(cfg.gstr_multiview_variance_weight),
                    variance_huber_beta=float(cfg.gstr_multiview_variance_huber_beta),
                    emissivity_charbonnier_delta=float(cfg.phys_multiview_charbonnier_delta),
                    adaptive_min_valid_floor=float(cfg.gstr_multiview_adaptive_min_valid_floor),
                    adaptive_density_ratio=float(cfg.gstr_multiview_adaptive_density_ratio),
                )
                shared_weighted = shared_weight * shared_loss
                emissivity_weighted = emissivity_weight * emissivity_loss
                total_loss = total_loss + (shared_weighted + emissivity_weighted)
                loss_dict["loss_gstr_multiview_shared"] = shared_loss
                loss_dict["loss_phys_multiview_emissivity"] = emissivity_loss
                loss_dict["loss_gstr_multiview_shared_weighted"] = shared_weighted.detach()
                loss_dict["loss_phys_multiview_emissivity_weighted"] = emissivity_weighted.detach()
                loss_dict.update({f"gstr_multiview_{k}": v for k, v in multiview_stats.items()})

        if self.decorr_weight.enabled:
            weight, ramp = self.decorr_weight(step)
            decorr = gstr_decorrelation_loss(gstr_list)
            total_loss = total_loss + weight * decorr
            loss_dict["loss_gstr_decorr"] = decorr
            loss_dict["gstr_decorr_ramp"] = torch.tensor(ramp)

        if cfg.weight_gstr_budget > 0:
            budget, inject_ratio = gstr_injection_budget_loss(gstr_list, unc_info)
            total_loss = total_loss + cfg.weight_gstr_budget * budget
            loss_dict["loss_gstr_budget"] = budget
            loss_dict["gstr_inject_norm_ratio"] = inject_ratio

        return total_loss


def _depth_sum(depth_terms):
    return depth_terms["loss_conf_depth"] + depth_terms["loss_reg_depth"] + depth_terms["loss_grad_depth"]


def _check_thermal_supervision(predictions, batch):
    """Raise if the batch lacks the thermal targets of the predicted thermal outputs."""
    required = set()
    if "thr_depth" in predictions:
        required.update(("thermal_depths", "thermal_point_masks"))
    if "thr_pose_enc_list" in predictions:
        required.update(("thermal_extrinsics", "thermal_intrinsics", "thermal_images", "thermal_point_masks"))
    missing = sorted(key for key in required if key not in batch)
    if missing:
        raise RuntimeError(f"Strict thermal supervision is missing batch keys: {missing}")

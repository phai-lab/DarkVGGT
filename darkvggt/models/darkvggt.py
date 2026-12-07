# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from darkvggt.models.aggregator import Aggregator
from darkvggt.heads.camera_head import CameraHead
from darkvggt.heads.dpt_head import DPTHead
from darkvggt.layers.lora import apply_lora_to_module_list


class DarkVGGT(nn.Module, PyTorchModelHubMixin):
    """
    VGGT with RGB-T thermal guidance.

    Without thermal input the model runs the VGGT forward pass. With thermal input, RGB and thermal frames are
    processed as two token streams by the same AA blocks (shared LoRA adapters, modality-specific camera tokens),
    and before every AA block a ThermalFusionGate adds a thermal correction to the RGB patch tokens:
    Complementary Thermal Feature Factorization (CTFF) in every block and Geometry-Shared Thermal Routing (GSTR)
    in the final k blocks. Load the VGGT weights, call init_multimodal(), then load the DarkVGGT weights.

    Args:
        img_size (int): Image size in pixels. Default: 518.
        patch_size (int): Patch size of the patch embedding. Default: 14.
        embed_dim (int): Token dimension C. Default: 1024.
        enable_camera (bool): Build the camera head. Default: True.
        enable_point (bool): Build the point map head. Default: True.
        enable_depth (bool): Build the depth head. Default: True.
        **aggregator_config: Further Aggregator arguments. Besides the VGGT ones, these select the thermal fusion:
            - enable_gstr (bool), gstr_last_k_blocks (int): Build GSTR and run it in the final k AA blocks
              (all blocks if 0).
            - gstr_rank_s, gstr_rank_p, gstr_mi_dim, phys_refl_identity_init_gain, alpha_refl_logit_init,
              alpha_gstr_logit_init, alpha_gstr_min, gstr_gate_temperature, gstr_router_mode,
              gstr_reconstruction_mode, gstr_innovation_mode, gstr_innovation_rgb_weight_init,
              gstr_*_gradient_scale, gstr_joint_router_*, fusion_residual_gradient_firewall: Passed to every
              ThermalFusionGate (see its docstring). gstr_router_mode="cooperative_residual" selects cooperative
              routing.
            - thermal_lora_gradient_scale (float): Scale in [0, 1] of the gradient that the thermal stream sends
              into the shared AA LoRA adapters.
            - enable_calibration_aware_fusion (bool), calibration_fusion_*: Resample the thermal patch tokens
              onto the RGB patch grid with a CalibrationAwareAligner before every fusion gate. Requires the
              calibration inputs of forward().
            - dinov2_thermal_lora_rank, dinov2_thermal_lora_alpha, dinov2_thermal_lora_last_n_blocks,
              dinov2_thermal_lora_norm_eps: Thermal-only LoRA in the last DINOv2 blocks of the patch embedding
              (disabled if the rank is 0).
    """

    def __init__(self, img_size=518, patch_size=14, embed_dim=1024,
                 enable_camera=True, enable_point=True, enable_depth=True, **aggregator_config):
        super().__init__()

        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim, **aggregator_config)

        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1", patch_size=patch_size) if enable_point else None
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1", patch_size=patch_size) if enable_depth else None

    def forward(
        self,
        images: torch.Tensor,
        thermal_images: torch.Tensor = None,
        rgb_intrinsics: torch.Tensor = None,
        thermal_intrinsics: torch.Tensor = None,
        thermal_to_rgb: torch.Tensor = None,
        gstr_router_force_open: bool = False,
        gstr_router_open_value: float = 0.5,
    ):
        """
        Forward pass of the DarkVGGT model.

        Args:
            images (torch.Tensor): RGB images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            thermal_images (torch.Tensor, optional): Thermal images with the same shape as images, in range [0, 1].
                If None, the RGB-only VGGT forward pass is used. Default: None
            rgb_intrinsics (torch.Tensor, optional): RGB intrinsics for the [H, W] input images, shape [B, S, 3, 3]
                (see CalibrationAwareAligner for other accepted shapes). Required with calibration-aware fusion,
                unused otherwise. Default: None
            thermal_intrinsics (torch.Tensor, optional): Thermal intrinsics for the [H, W] thermal images, same
                layout as rgb_intrinsics. Default: None
            thermal_to_rgb (torch.Tensor, optional): Rigid transform from thermal to RGB camera coordinates,
                shape [B, S, 4, 4]. Default: None
            gstr_router_force_open (bool): Replace the GSTR gate g_s by the constant gstr_router_open_value.
                Default: False
            gstr_router_open_value (float): Constant gate value in [0, 1]. Default: 0.5

        Returns:
            dict: A dictionary containing the following predictions (each only if its head is enabled):
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - pose_enc_list (list[torch.Tensor]): Pose encodings of all iterations
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization (RGB-only, eval mode)

                With thermal_images, the predictions above come from the fused RGB stream, and the dictionary also
                contains:
                - thr_pose_enc, thr_pose_enc_list, thr_depth, thr_depth_conf: The same predictions decoded from
                  the thermal stream by the same heads
                - uncertainty_info (dict): Per-block fusion outputs, see Aggregator.forward_aa_multimodal
                - is_multimodal (bool): True
        """
        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        if thermal_images is not None:
            if len(thermal_images.shape) == 4:
                thermal_images = thermal_images.unsqueeze(0)
            return self._forward_multimodal(
                images,
                thermal_images,
                rgb_intrinsics=rgb_intrinsics,
                thermal_intrinsics=thermal_intrinsics,
                thermal_to_rgb=thermal_to_rgb,
                gstr_router_force_open=gstr_router_force_open,
                gstr_router_open_value=gstr_router_open_value,
            )
        return self._forward_standard(images)

    def _forward_standard(self, images):
        aggregated_tokens_list, patch_start_idx = self.aggregator(images)

        predictions = {}

        with torch.cuda.amp.autocast(enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                predictions["pose_enc_list"] = pose_enc_list

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

        if not self.training:
            predictions["images"] = images  # store the images for visualization during inference

        return predictions

    def _forward_multimodal(
        self,
        rgb_images,
        thermal_images,
        rgb_intrinsics=None,
        thermal_intrinsics=None,
        thermal_to_rgb=None,
        gstr_router_force_open=False,
        gstr_router_open_value=0.5,
    ):
        """RGB-T forward pass: encode both modalities, run the fused AA blocks and decode both token streams."""
        B, S = rgb_images.shape[:2]
        H, W = rgb_images.shape[-2:]

        f_rgb = self.aggregator.encode(rgb_images, modality="rgb")
        f_thermal = self.aggregator.encode(thermal_images, modality="thermal")

        tokens_list, thr_tokens_list, psi, uncertainty_info = self.aggregator.forward_aa_multimodal(
            f_rgb, f_thermal, B, S, H, W, rgb_images.device,
            gstr_router_force_open=gstr_router_force_open,
            gstr_router_open_value=gstr_router_open_value,
            rgb_intrinsics=rgb_intrinsics,
            thermal_intrinsics=thermal_intrinsics,
            thermal_to_rgb=thermal_to_rgb,
        )

        predictions = {}

        with torch.cuda.amp.autocast(enabled=False):
            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(tokens_list, images=rgb_images, patch_start_idx=psi)
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.camera_head is not None:
                pose_list = self.camera_head(tokens_list)
                predictions["pose_enc"] = pose_list[-1]
                predictions["pose_enc_list"] = pose_list

            if self.depth_head is not None:
                thr_depth, thr_depth_conf = self.depth_head(thr_tokens_list, images=thermal_images, patch_start_idx=psi)
                predictions["thr_depth"] = thr_depth
                predictions["thr_depth_conf"] = thr_depth_conf

            if self.camera_head is not None:
                thr_pose_list = self.camera_head(thr_tokens_list)
                predictions["thr_pose_enc"] = thr_pose_list[-1]
                predictions["thr_pose_enc_list"] = thr_pose_list

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(tokens_list, images=rgb_images, patch_start_idx=psi)
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

        predictions["uncertainty_info"] = uncertainty_info
        predictions["is_multimodal"] = True

        return predictions

    def set_gstr_alpha_runtime_scale(self, scale: float) -> None:
        """Scale the GSTR correction of every fusion gate by scale in [0, 1] (0 disables it); not saved."""
        self.aggregator.set_gstr_alpha_runtime_scale(scale)

    def init_multimodal(self, lora_rank: int = 64, lora_alpha: float = 128.0):
        """
        Prepare a model loaded with VGGT weights for RGB-T input.

        Initializes the thermal camera token from the RGB camera token, wraps the linear layers of all frame and
        global attention blocks with LoRA adapters shared by both streams, and adds the thermal-only DINOv2 LoRA
        if dinov2_thermal_lora_rank > 0.

        Args:
            lora_rank (int): Rank of the AA block adapters (no adapters if <= 0). Default: 64.
            lora_alpha (float): Adapter scaling numerator, scaling = lora_alpha / lora_rank. Default: 128.0.
        """
        with torch.no_grad():
            self.aggregator.thermal_camera_token.data.copy_(self.aggregator.camera_token.data)

        apply_lora_to_module_list(self.aggregator.frame_blocks, rank=lora_rank, alpha=lora_alpha)
        apply_lora_to_module_list(self.aggregator.global_blocks, rank=lora_rank, alpha=lora_alpha)
        self.aggregator.init_dinov2_thermal_lora()

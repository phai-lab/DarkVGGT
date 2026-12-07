# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Tuple, List, Dict

from darkvggt.layers import PatchEmbed
from darkvggt.layers.block import Block
from darkvggt.layers.lora import (
    apply_thermal_lora_to_dinov2_tail,
    lora_runtime_gradient_scale,
    lora_runtime_scale,
)
from darkvggt.layers.rope import RotaryPositionEmbedding2D, PositionGetter
from darkvggt.layers.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
from darkvggt.models.calibration_aligner import CalibrationAwareAligner
from darkvggt.models.fusion_gate import build_fusion_gate

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


def _run_block_with_lora_gradient_scale(
    block: nn.Module,
    tokens: torch.Tensor,
    position: torch.Tensor | None,
    gradient_scale: float,
) -> torch.Tensor:
    with lora_runtime_gradient_scale(block, gradient_scale):
        return block(tokens, pos=position)


class Aggregator(nn.Module):
    """
    The Aggregator applies alternating-attention over input frames,
    as described in VGGT: Visual Geometry Grounded Transformer.

    Remember to set model.train() to enable gradient checkpointing to reduce memory usage.

    Args:
        img_size (int): Image size in pixels.
        patch_size (int): Size of each patch for PatchEmbed.
        embed_dim (int): Dimension of the token embeddings.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of MLP hidden dim to embedding dim.
        num_register_tokens (int): Number of register tokens.
        block_fn (nn.Module): The block type used for attention (Block by default).
        qkv_bias (bool): Whether to include bias in QKV projections.
        proj_bias (bool): Whether to include bias in the output projection.
        ffn_bias (bool): Whether to include bias in MLP layers.
        patch_embed (str): Type of patch embed. e.g., "conv" or "dinov2_vitl14_reg".
        aa_order (list[str]): The order of alternating attention, e.g. ["frame", "global"].
        aa_block_size (int): How many blocks to group under each attention type before switching. If not necessary, set to 1.
        qk_norm (bool): Whether to apply QK normalization.
        rope_freq (int): Base frequency for rotary embedding. -1 to disable.
        init_values (float): Init scale for layer scale.
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="dinov2_vitl14_reg",
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
        enable_gstr=False,
        gstr_rank_s=64,
        gstr_rank_p=64,
        gstr_mi_dim=128,
        gstr_last_k_blocks=0,
        phys_refl_identity_init_gain=0.0,
        alpha_refl_logit_init=-2.0,
        alpha_gstr_logit_init=0.0,
        alpha_gstr_min=0.0,
        gstr_gate_temperature=1.0,
        gstr_router_mode="uncertainty",
        gstr_reconstruction_mode="private_only",
        gstr_innovation_mode="difference",
        gstr_innovation_rgb_weight_init=0.5,
        gstr_thermal_shared_geometry_gradient_scale=0.0,
        gstr_rgb_shared_geometry_gradient_scale=1.0,
        gstr_joint_router_temperature=1.0,
        gstr_joint_router_noop_bias=2.0,
        gstr_joint_router_hidden_dim=128,
        gstr_joint_router_geometry_gradient_scale=1.0,
        fusion_residual_gradient_firewall=False,
        thermal_lora_gradient_scale=1.0,
        enable_calibration_aware_fusion=False,
        calibration_fusion_rank=64,
        calibration_fusion_num_depths=7,
        calibration_fusion_min_depth=0.5,
        calibration_fusion_max_depth=80.0,
        calibration_fusion_depth_prior=20.0,
        calibration_fusion_depth_prior_log_sigma=1.0,
        calibration_fusion_max_offset_patches=1.5,
        calibration_fusion_attention_temperature=1.0,
        calibration_fusion_require_valid=False,
        calibration_fusion_max_disparity_px=float("inf"),
        dinov2_thermal_lora_rank=0,
        dinov2_thermal_lora_alpha=8.0,
        dinov2_thermal_lora_last_n_blocks=6,
        dinov2_thermal_lora_norm_eps=1e-6,
    ):
        super().__init__()

        self.__build_patch_embed__(patch_embed, img_size, patch_size, num_register_tokens, embed_dim=embed_dim)

        self.dinov2_thermal_lora_rank = int(dinov2_thermal_lora_rank)
        self.dinov2_thermal_lora_alpha = float(dinov2_thermal_lora_alpha)
        self.dinov2_thermal_lora_last_n_blocks = int(dinov2_thermal_lora_last_n_blocks)
        self.dinov2_thermal_lora_norm_eps = float(dinov2_thermal_lora_norm_eps)
        self.dinov2_thermal_lora_block_indices: tuple[int, ...] = ()
        self._dinov2_thermal_lora_initialized = False

        # Initialize rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.img_size = int(img_size)
        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})")

        self.aa_block_num = self.depth // self.aa_block_size

        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))

        # The patch tokens start after the camera and register tokens
        self.patch_start_idx = 1 + num_register_tokens

        # The thermal stream has its own camera token and shares the register tokens.
        # Its RoPE positions are shifted by a learned (y, x) offset.
        self.thermal_camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.thermal_rope_offset = nn.Parameter(torch.zeros(2))

        self.enable_gstr = bool(enable_gstr)
        self.gstr_last_k_blocks = int(gstr_last_k_blocks)
        self.gstr_router_mode = str(gstr_router_mode)
        self.gstr_reconstruction_mode = str(gstr_reconstruction_mode)
        self.gstr_innovation_mode = str(gstr_innovation_mode)
        self.gstr_thermal_shared_geometry_gradient_scale = float(gstr_thermal_shared_geometry_gradient_scale)
        self.gstr_rgb_shared_geometry_gradient_scale = float(gstr_rgb_shared_geometry_gradient_scale)
        self.gstr_joint_router_geometry_gradient_scale = float(gstr_joint_router_geometry_gradient_scale)
        self.fusion_residual_gradient_firewall = bool(fusion_residual_gradient_firewall)
        self.thermal_lora_gradient_scale = float(thermal_lora_gradient_scale)
        if not 0.0 <= self.thermal_lora_gradient_scale <= 1.0:
            raise ValueError(
                f"thermal_lora_gradient_scale must be in [0, 1], got {self.thermal_lora_gradient_scale}"
            )

        self.enable_calibration_aware_fusion = bool(enable_calibration_aware_fusion)
        self.calibration_aligner = (
            CalibrationAwareAligner(
                dim=embed_dim,
                rank=calibration_fusion_rank,
                num_depths=calibration_fusion_num_depths,
                min_depth=calibration_fusion_min_depth,
                max_depth=calibration_fusion_max_depth,
                depth_prior=calibration_fusion_depth_prior,
                depth_prior_log_sigma=calibration_fusion_depth_prior_log_sigma,
                max_offset_patches=calibration_fusion_max_offset_patches,
                attention_temperature=calibration_fusion_attention_temperature,
                require_valid_calibration=calibration_fusion_require_valid,
                max_disparity_px=calibration_fusion_max_disparity_px,
            )
            if self.enable_calibration_aware_fusion
            else None
        )

        self.fusion_gates = nn.ModuleList([
            build_fusion_gate(
                block_index=block_index,
                dim=embed_dim,
                enable_gstr=self.enable_gstr,
                rank_s=gstr_rank_s,
                rank_p=gstr_rank_p,
                mi_dim=gstr_mi_dim,
                phys_refl_identity_init_gain=phys_refl_identity_init_gain,
                alpha_refl_logit_init=alpha_refl_logit_init,
                alpha_gstr_logit_init=alpha_gstr_logit_init,
                alpha_gstr_min=alpha_gstr_min,
                gstr_gate_temperature=gstr_gate_temperature,
                gstr_router_mode=self.gstr_router_mode,
                gstr_reconstruction_mode=self.gstr_reconstruction_mode,
                gstr_innovation_mode=self.gstr_innovation_mode,
                gstr_innovation_rgb_weight_init=gstr_innovation_rgb_weight_init,
                gstr_thermal_shared_geometry_gradient_scale=self.gstr_thermal_shared_geometry_gradient_scale,
                gstr_rgb_shared_geometry_gradient_scale=self.gstr_rgb_shared_geometry_gradient_scale,
                gstr_joint_router_temperature=gstr_joint_router_temperature,
                gstr_joint_router_noop_bias=gstr_joint_router_noop_bias,
                gstr_joint_router_hidden_dim=gstr_joint_router_hidden_dim,
                gstr_joint_router_geometry_gradient_scale=self.gstr_joint_router_geometry_gradient_scale,
                fusion_residual_gradient_firewall=self.fusion_residual_gradient_firewall,
            )
            for block_index in range(self.aa_block_num)
        ])

        self.enforce_frozen_thermal_teacher_heads()
        self.enforce_router_parameter_contracts()
        self.enforce_inactive_gstr_parameters()

        # Initialize parameters with small values
        nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)
        nn.init.normal_(self.thermal_camera_token, std=1e-6)

        # Register normalization constants as buffers
        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

        self.use_reentrant = False # hardcoded to False

    def enforce_frozen_thermal_teacher_heads(self) -> list[str]:
        """
        Freeze the thermal L_distill teacher head of every fusion gate.

        Returns:
            list[str]: Names of the frozen parameters.
        """
        frozen = []
        for index, gate in enumerate(self.fusion_gates):
            for name in gate.enforce_frozen_thermal_teacher_head():
                frozen.append(f"fusion_gates.{index}.{name}")
        return frozen

    def enforce_router_parameter_contracts(self) -> list[str]:
        """
        Under cooperative routing, freeze the unused "uncertainty" gate parameters of every fusion gate.

        Returns:
            list[str]: Names of the frozen parameters.
        """
        frozen = []
        for index, gate in enumerate(self.fusion_gates):
            for name in gate.enforce_router_parameter_contract():
                frozen.append(f"fusion_gates.{index}.{name}")
        return frozen

    def enforce_inactive_gstr_parameters(self) -> list[str]:
        """
        Freeze the GSTR parameters of the fusion gates before the final gstr_last_k_blocks blocks.

        Returns:
            list[str]: Names of the frozen parameters (empty if GSTR runs in every block).
        """
        if not (self.enable_gstr and self.gstr_last_k_blocks > 0):
            return []
        first_active = max(0, self.aa_block_num - self.gstr_last_k_blocks)
        frozen = []
        for index, gate in enumerate(self.fusion_gates[:first_active]):
            for name in gate.freeze_gstr_parameters():
                frozen.append(f"fusion_gates.{index}.{name}")
        return frozen

    def set_gstr_alpha_runtime_scale(self, scale: float) -> None:
        """Scale the GSTR correction of every fusion gate by scale in [0, 1] (0 disables it); not saved."""
        if not self.enable_gstr:
            return
        for gate in self.fusion_gates:
            gate.set_gstr_alpha_runtime_scale(scale)

    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        block_chunks=0,
        init_values=1.0,
        embed_dim=1024,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """

        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                block_chunks=block_chunks,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

    def init_dinov2_thermal_lora(self) -> None:
        """
        Add the thermal-only LoRA to the last dinov2_thermal_lora_last_n_blocks DINOv2 blocks.

        Freezes the whole patch embedding and wraps the QKV projections of the adapted blocks with
        norm-preserving LoRA (PackedQKVNormPreservingLoRALinear). The adapters are active only when encoding
        thermal images. No-op if dinov2_thermal_lora_rank <= 0 or if already initialized.
        """
        if self.dinov2_thermal_lora_rank <= 0 or self._dinov2_thermal_lora_initialized:
            return
        for parameter in self.patch_embed.parameters():
            parameter.requires_grad_(False)
        self.dinov2_thermal_lora_block_indices, _ = apply_thermal_lora_to_dinov2_tail(
            self.patch_embed.blocks,
            last_n_blocks=self.dinov2_thermal_lora_last_n_blocks,
            rank=self.dinov2_thermal_lora_rank,
            alpha=self.dinov2_thermal_lora_alpha,
            eps=self.dinov2_thermal_lora_norm_eps,
        )
        self._dinov2_thermal_lora_initialized = True

    def _encode_dinov2_with_thermal_lora(self, images: torch.Tensor, modality: str) -> torch.Tensor:
        """
        DINOv2 patch tokens with the thermal-only LoRA.

        RGB images are encoded without gradient and with the adapters disabled. For thermal images, the frozen
        blocks before the first adapted block run without gradient and the adapted blocks run with the adapters
        enabled. Returns patch tokens [N, P, C] (class and register tokens removed).
        """
        encoder = self.patch_embed
        if modality == "rgb":
            with lora_runtime_scale(encoder, 0.0), torch.no_grad():
                output = encoder(images)
            return output["x_norm_patchtokens"]
        if modality != "thermal":
            raise ValueError(f"Expected modality 'rgb' or 'thermal', got {modality!r}")

        first_adapted = self.dinov2_thermal_lora_block_indices[0]
        with torch.no_grad():
            tokens = encoder.prepare_tokens_with_masks(images)
            for block in encoder.blocks[:first_adapted]:
                tokens = block(tokens)

        with lora_runtime_scale(encoder, 1.0):
            for block in encoder.blocks[first_adapted:]:
                if self.training:
                    tokens = checkpoint(block, tokens, use_reentrant=False)
                else:
                    tokens = block(tokens)
            tokens = encoder.norm(tokens)
        return tokens[:, encoder.num_register_tokens + 1 :]

    def _encode_patch_tokens(self, images: torch.Tensor, modality: str) -> torch.Tensor:
        if self._dinov2_thermal_lora_initialized:
            return self._encode_dinov2_with_thermal_lora(images, modality)
        patch_tokens = self.patch_embed(images)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]
        return patch_tokens

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], int]:
        """
        Args:
            images (torch.Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width

        Returns:
            (list[torch.Tensor], int):
                The list of outputs from the attention blocks,
                and the patch_start_idx indicating where patch tokens begin.
        """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self._encode_patch_tokens(images, modality="rgb")

        _, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        register_token = slice_expand_and_flatten(self.register_token, B, S)

        # Concatenate special tokens with patch tokens
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        _, P, C = tokens.shape

        frame_idx = 0
        global_idx = 0
        output_list = []

        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos
                    )
                elif attn_type == "global":
                    tokens, global_idx, global_intermediates = self._process_global_attention(
                        tokens, B, S, P, C, global_idx, pos=pos
                    )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates
        return output_list, self.patch_start_idx

    def encode(self, images: torch.Tensor, modality: str = "rgb") -> torch.Tensor:
        """
        Normalize images and compute their patch tokens with the patch embedding.

        Args:
            images (torch.Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
            modality (str): "rgb" or "thermal". Selects whether the thermal-only DINOv2 LoRA is applied; both
                modalities are encoded identically if it is not initialized. Default: "rgb".

        Returns:
            torch.Tensor: Patch tokens with shape [B*S, P, C], P = (H // patch_size) * (W // patch_size).
        """
        B, S, C_in, H, W = images.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")

        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(B * S, C_in, H, W)
        return self._encode_patch_tokens(images, modality=modality)

    def _align_thermal_patches(
        self, rgb_patches, thr_patches, rgb_intrinsics, thermal_intrinsics, thermal_to_rgb, B, S, H, W, grid_hw
    ):
        """
        Run the CalibrationAwareAligner (checkpointed in training).

        Under fusion_residual_gradient_firewall, the aligner inputs are detached in training.
        Returns the aligner outputs: aligned thermal patches [B*S, P, C], sampling grid [B*S, P, 2] and
        patch validity [B*S, P].
        """
        aligner = self.calibration_aligner
        if self.training and self.fusion_residual_gradient_firewall:
            rgb_patches = rgb_patches.detach()
            thr_patches = thr_patches.detach()
        aligner_args = (rgb_patches, thr_patches, rgb_intrinsics, thermal_intrinsics, thermal_to_rgb)
        if self.training:
            return checkpoint(
                lambda rgb, thr, k_rgb, k_thr, tr, module=aligner: module(
                    rgb,
                    thr,
                    k_rgb,
                    k_thr,
                    tr,
                    patch_grid_hw=grid_hw,
                    image_hw=(H, W),
                    batch_size=B,
                    sequence_length=S,
                ),
                *aligner_args,
                use_reentrant=self.use_reentrant,
            )
        return aligner(
            *aligner_args,
            patch_grid_hw=grid_hw,
            image_hw=(H, W),
            batch_size=B,
            sequence_length=S,
        )

    def forward_aa_multimodal(
        self,
        rgb_tokens: torch.Tensor,
        thermal_tokens: torch.Tensor,
        B: int,
        S: int,
        H: int,
        W: int,
        device: torch.device,
        gstr_router_force_open: bool = False,
        gstr_router_open_value: float = 0.5,
        rgb_intrinsics: torch.Tensor | None = None,
        thermal_intrinsics: torch.Tensor | None = None,
        thermal_to_rgb: torch.Tensor | None = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], int, Dict[str, List[torch.Tensor]]]:
        """
        Alternating attention over the RGB and thermal token streams with thermal-to-RGB fusion.

        Before every AA block, the fusion gate of that block adds the CTFF correction, and in the final
        gstr_last_k_blocks blocks also the GSTR correction, from the thermal patch tokens to the RGB patch tokens.
        With calibration-aware fusion, the thermal patch tokens are first resampled onto the RGB patch grid by the
        CalibrationAwareAligner; otherwise RGB and thermal patches are paired by grid position. Both streams then
        pass through the same frame and global attention blocks; the thermal stream is not modified by the fusion.

        Args:
            rgb_tokens (torch.Tensor): RGB patch tokens from encode, shape [B*S, P, C].
            thermal_tokens (torch.Tensor): Thermal patch tokens from encode, shape [B*S, P, C].
            B (int): Batch size.
            S (int): Sequence length.
            H (int): Image height in pixels.
            W (int): Image width in pixels.
            device (torch.device): Device of the position tensors.
            gstr_router_force_open (bool): Replace the GSTR gate g_s by gstr_router_open_value. Default: False
            gstr_router_open_value (float): Constant gate value in [0, 1]. Default: 0.5
            rgb_intrinsics (torch.Tensor, optional): RGB intrinsics for the [H, W] images, e.g. [B, S, 3, 3].
            thermal_intrinsics (torch.Tensor, optional): Thermal intrinsics for the [H, W] images, same layout.
            thermal_to_rgb (torch.Tensor, optional): Thermal-to-RGB camera transform, e.g. [B, S, 4, 4].
                The three calibration inputs are required with calibration-aware fusion and unused otherwise.

        Returns:
            (list[torch.Tensor], list[torch.Tensor], int, dict):
                - Outputs of every AA block for the fused RGB stream, each [B, S, patch_start_idx + P, 2C]
                - Outputs of every AA block for the thermal stream, same shapes
                - patch_start_idx
                - uncertainty_info, with one list entry per AA block unless noted:
                    - log_var_rgb, log_var_thr: log var_rgb and log var_thr of CTFF [B*S, P, 1]
                    - eps_hat: Allocation weight a_c [B*S, P, 1]
                    - gate_emit, gate_refl: Pathway gates g_c, g_h [B*S, P, C]
                    - w_thr: clamp(g_c + g_h, 0, 1) [B*S, P, C]
                    - z_emit, z_refl: Pathway features z_c, z_h [B*S, P, C]
                    - raw_rgb: RGB patch tokens before fusion, detached [B*S, P, C]
                    - gstr_info: One dict per block that ran GSTR, with the outputs of
                      ThermalFusionGate._forward_gstr, block_index, the detached fusion inputs x_rgb and x_thr,
                      eps_hat, log_var_gstr_rgb_cal / log_var_gstr_thr_cal (the du_sp log-variance heads evaluated
                      on detached features, training only), fusion_geometry ("rgb" if the thermal tokens were
                      resampled onto the RGB grid, else "thermal") and the calibration outputs of the block
                    - calibration_predicted_grid, calibration_sample_grid (detached): Sampling locations of the RGB
                      patches in the thermal image [B*S, P, 2]; calibration_patch_valid [B*S, P]. Empty lists
                      without calibration-aware fusion
                    - patch_grid_hw: (H // patch_size, W // patch_size)
        """
        P_single = rgb_tokens.shape[1]
        C = rgb_tokens.shape[2]
        psi = self.patch_start_idx
        P5 = P_single + psi

        cam_rgb = slice_expand_and_flatten(self.camera_token, B, S)
        cam_thr = slice_expand_and_flatten(self.thermal_camera_token, B, S)
        reg = slice_expand_and_flatten(self.register_token, B, S)

        rgb_tokens = torch.cat([cam_rgb, reg, rgb_tokens], dim=1)
        thr_tokens = torch.cat([cam_thr, reg, thermal_tokens], dim=1)

        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        patch_hw = (grid_h, grid_w)

        pos_rgb = None
        pos_thr = None
        if self.rope is not None:
            pos_patches = self.position_getter(B * S, grid_h, grid_w, device=device)
            pos_patches = pos_patches + 1

            pos_special = torch.zeros(B * S, psi, 2, device=device, dtype=pos_patches.dtype)
            pos_rgb = torch.cat([pos_special, pos_patches], dim=1)

            # Fractional positions; RoPE uses its continuous-position path for the thermal stream.
            pos_thr = pos_rgb + self.thermal_rope_offset

        if self.enable_calibration_aware_fusion and any(
            value is None for value in (rgb_intrinsics, thermal_intrinsics, thermal_to_rgb)
        ):
            raise ValueError(
                "Calibration-aware multimodal fusion requires RGB/thermal "
                "intrinsics and Tr_T2RGB for every forward"
            )
        preserve_aligner_gradient = self.enable_calibration_aware_fusion and self.fusion_residual_gradient_firewall

        frame_idx = 0
        global_idx = 0
        output_list: List[torch.Tensor] = []
        thr_output_list: List[torch.Tensor] = []
        all_log_var_rgb: List[torch.Tensor] = []
        all_log_var_thr: List[torch.Tensor] = []
        all_w_thr: List[torch.Tensor] = []
        all_eps_hat: List[torch.Tensor] = []
        all_gate_emit: List[torch.Tensor] = []
        all_gate_refl: List[torch.Tensor] = []
        all_z_emit: List[torch.Tensor] = []
        all_z_refl: List[torch.Tensor] = []
        all_raw_rgb: List[torch.Tensor] = []
        all_gstr_info: List[Dict[str, torch.Tensor]] = []
        all_calibration_sample_grids: List[torch.Tensor] = []
        all_calibration_predicted_grids: List[torch.Tensor] = []
        all_calibration_patch_valid: List[torch.Tensor] = []

        for block_i in range(self.aa_block_num):

            if rgb_tokens.shape[0] != B * S:
                rgb_tokens = rgb_tokens.view(B * S, P5, C)
            if thr_tokens.shape[0] != B * S:
                thr_tokens = thr_tokens.view(B * S, P5, C)

            rgb_patches = rgb_tokens[:, psi:, :]
            thr_patches = thr_tokens[:, psi:, :]
            fusion_thr_patches = thr_patches
            calibration_sample_grid = None
            calibration_predicted_grid = None
            calibration_patch_valid = None
            if self.enable_calibration_aware_fusion:
                fusion_thr_patches, calibration_predicted_grid, calibration_patch_valid = self._align_thermal_patches(
                    rgb_patches, thr_patches, rgb_intrinsics, thermal_intrinsics, thermal_to_rgb, B, S, H, W, patch_hw
                )
                calibration_sample_grid = calibration_predicted_grid.detach()
                calibration_patch_valid = calibration_patch_valid.detach()
                all_calibration_sample_grids.append(calibration_sample_grid)
                all_calibration_predicted_grids.append(calibration_predicted_grid)
                all_calibration_patch_valid.append(calibration_patch_valid)

            # GSTR runs only in the final gstr_last_k_blocks blocks (in all blocks if 0).
            enable_gstr_block = True
            if self.enable_gstr and self.gstr_last_k_blocks > 0:
                enable_gstr_block = block_i >= (self.aa_block_num - self.gstr_last_k_blocks)
            fusion_gate = self.fusion_gates[block_i]

            if self.training:
                result = checkpoint(
                    lambda rgb, thr, gate=fusion_gate, gstr_on=enable_gstr_block: gate(
                        rgb,
                        thr,
                        patch_hw,
                        enable_gstr_block=gstr_on,
                        gstr_router_force_open=gstr_router_force_open,
                        gstr_router_open_value=gstr_router_open_value,
                        preserve_firewall_thermal_gradient=preserve_aligner_gradient,
                    ),
                    rgb_patches, fusion_thr_patches,
                    use_reentrant=self.use_reentrant)
            else:
                result = fusion_gate(
                    rgb_patches,
                    fusion_thr_patches,
                    patch_hw,
                    enable_gstr_block=enable_gstr_block,
                    gstr_router_force_open=gstr_router_force_open,
                    gstr_router_open_value=gstr_router_open_value,
                    preserve_firewall_thermal_gradient=preserve_aligner_gradient,
                )

            (fused_rgb, lv_rgb, lv_thr, gate,
             eps_hat, gate_emit, gate_refl, z_emit, z_refl, gstr_outputs) = result
            if gstr_outputs is not None:
                log_var_gstr_rgb_cal = None
                log_var_gstr_thr_cal = None
                if self.training:
                    log_var_gstr_rgb_cal = fusion_gate.head_logvar_gstr_rgb(gstr_outputs["s_rgb_norm"].detach())
                    with torch.no_grad():
                        p_thr_norm_cal = fusion_gate.gstr_norm_thr_private(gstr_outputs["p_thr"].detach())
                    log_var_gstr_thr_cal = fusion_gate.head_logvar_gstr_private(p_thr_norm_cal)
                all_gstr_info.append({
                    "block_index": block_i,
                    **gstr_outputs,
                    "x_thr": fusion_thr_patches.detach(),
                    "x_rgb": rgb_patches.detach(),
                    "log_var_gstr_rgb_cal": log_var_gstr_rgb_cal,
                    "log_var_gstr_thr_cal": log_var_gstr_thr_cal,
                    "eps_hat": eps_hat,
                    "fusion_geometry": "rgb" if self.enable_calibration_aware_fusion else "thermal",
                    "calibration_sample_grid": calibration_sample_grid,
                    "calibration_predicted_grid": calibration_predicted_grid,
                    "calibration_patch_valid": calibration_patch_valid,
                })

            rgb_tokens = torch.cat([rgb_tokens[:, :psi, :], fused_rgb], dim=1)

            all_log_var_rgb.append(lv_rgb)
            all_log_var_thr.append(lv_thr)
            all_w_thr.append(gate)
            all_eps_hat.append(eps_hat)
            all_gate_emit.append(gate_emit)
            all_gate_refl.append(gate_refl)
            all_z_emit.append(z_emit)
            all_z_refl.append(z_refl)
            all_raw_rgb.append(rgb_patches.detach())

            for attn_type in self.aa_order:
                if attn_type == "frame":

                    if rgb_tokens.shape[0] != B * S:
                        rgb_tokens = rgb_tokens.view(B * S, P5, C)
                    if thr_tokens.shape[0] != B * S:
                        thr_tokens = thr_tokens.view(B * S, P5, C)

                    pos_frame_rgb = pos_rgb
                    pos_frame_thr = pos_thr
                    if pos_rgb is not None and pos_rgb.shape[0] != B * S:
                        pos_frame_rgb = pos_rgb.view(B * S, P5, 2)
                        pos_frame_thr = pos_thr.view(B * S, P5, 2)

                    for bi in range(self.aa_block_size):
                        idx = frame_idx + bi
                        block = self.frame_blocks[idx]
                        if self.training:
                            rgb_tokens = checkpoint(
                                block, rgb_tokens, pos_frame_rgb,
                                use_reentrant=self.use_reentrant)
                        else:
                            rgb_tokens = block(rgb_tokens, pos=pos_frame_rgb)

                        # Same block for the thermal stream; only the gradient into its LoRA adapters is scaled.
                        if self.training:
                            thr_tokens = checkpoint(
                                lambda tokens, position, active_block=block,
                                scale=self.thermal_lora_gradient_scale:
                                    _run_block_with_lora_gradient_scale(
                                        active_block, tokens, position, scale
                                    ),
                                thr_tokens, pos_frame_thr,
                                use_reentrant=self.use_reentrant)
                        else:
                            thr_tokens = _run_block_with_lora_gradient_scale(
                                block,
                                thr_tokens,
                                pos_frame_thr,
                                self.thermal_lora_gradient_scale,
                            )

                    frame_idx += self.aa_block_size
                    frame_inter = [rgb_tokens.view(B, S, P5, C)]
                    thr_frame_inter = [thr_tokens.view(B, S, P5, C)]

                elif attn_type == "global":

                    rgb_tokens, global_idx, global_inter =\
                        self._process_global_attention(
                            rgb_tokens, B, S, P5, C, global_idx, pos=pos_rgb)

                    thr_tokens, _, thr_global_inter =\
                        self._process_global_attention(
                            thr_tokens, B, S, P5, C, global_idx - self.aa_block_size,
                            pos=pos_thr,
                            lora_gradient_scale=self.thermal_lora_gradient_scale)

                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_inter)):
                output_list.append(
                    torch.cat([frame_inter[i], global_inter[i]], dim=-1))
                thr_output_list.append(
                    torch.cat([thr_frame_inter[i], thr_global_inter[i]], dim=-1))

        uncertainty_info = {
            "log_var_rgb": all_log_var_rgb,
            "log_var_thr": all_log_var_thr,
            "w_thr": all_w_thr,
            "eps_hat": all_eps_hat,
            "gate_emit": all_gate_emit,
            "gate_refl": all_gate_refl,
            "z_emit": all_z_emit,
            "z_refl": all_z_refl,
            "raw_rgb": all_raw_rgb,
            "patch_grid_hw": patch_hw,
            "gstr_info": all_gstr_info,
            "calibration_sample_grid": all_calibration_sample_grids,
            "calibration_predicted_grid": all_calibration_predicted_grids,
            "calibration_patch_valid": all_calibration_patch_valid,
        }
        return output_list, thr_output_list, self.patch_start_idx, uncertainty_info

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.training:
                tokens = checkpoint(self.frame_blocks[frame_idx], tokens, pos, use_reentrant=self.use_reentrant)
            else:
                tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None, lora_gradient_scale=1.0):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).
        """
        if tokens.shape != (B, S * P, C):
            tokens = tokens.view(B, S, P, C).view(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            block = self.global_blocks[global_idx]
            if self.training:
                tokens = checkpoint(
                    lambda current_tokens, current_pos, active_block=block, scale=lora_gradient_scale:
                        _run_block_with_lora_gradient_scale(active_block, current_tokens, current_pos, scale),
                    tokens,
                    pos,
                    use_reentrant=self.use_reentrant,
                )
            else:
                tokens = _run_block_with_lora_gradient_scale(block, tokens, pos, lora_gradient_scale)
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, global_idx, intermediates


def slice_expand_and_flatten(token_tensor, B, S):
    """
    Processes specialized tokens with shape (1, 2, X, C) for multi-frame processing:
    1) Uses the first position (index=0) for the first frame only
    2) Uses the second position (index=1) for all remaining frames (S-1 frames)
    3) Expands both to match batch size B
    4) Concatenates to form (B, S, X, C) where each sequence has 1 first-position token
       followed by (S-1) second-position tokens
    5) Flattens to (B*S, X, C) for processing

    Returns:
        torch.Tensor: Processed tokens with shape (B*S, X, C)
    """

    # Slice out the "query" tokens => shape (1, 1, ...)
    query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    # Slice out the "other" tokens => shape (1, S-1, ...)
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
    # Concatenate => shape (B, S, ...)
    combined = torch.cat([query, others], dim=1)

    # Finally flatten => shape (B*S, ...)
    combined = combined.view(B * S, *combined.shape[2:])
    return combined

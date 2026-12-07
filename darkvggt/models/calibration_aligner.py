import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CalibrationAwareAligner(nn.Module):
    """
    Calibration-aware fusion: resample thermal patch tokens onto the RGB patch grid.

    For every RGB patch, thermal features are sampled along the calibrated RGB-to-thermal epipolar line over a
    set of depth hypotheses: the patch center is back-projected with the RGB intrinsics, placed at num_depths
    log-spaced depths, transformed into the thermal camera and projected with the thermal intrinsics. Each
    candidate location is refined by a learned bounded offset. Attention between the RGB query (patch feature and
    ray embedding) and the candidates (sampled low-rank thermal feature and geometry embedding), plus a
    log-normal depth prior, gives weights over the hypotheses; the thermal tokens are bilinearly sampled at the
    weighted mean location and a weighted geometry embedding is added.

    Args:
        dim (int): Token dimension C.
        rank (int): Dimension of the attention features. Default: 64.
        num_depths (int): Number of depth hypotheses (>= 2). Default: 7.
        min_depth (float): Smallest depth hypothesis, in the units of the thermal_to_rgb translation. Default: 0.5.
        max_depth (float): Largest depth hypothesis. Default: 80.0.
        depth_prior (float): Center of the log-normal depth prior added to the attention logits. Default: 20.0.
        depth_prior_log_sigma (float): Standard deviation of the depth prior in log depth. Default: 1.0.
        max_offset_patches (float): Bound of the learned candidate offsets, in patches. Default: 1.5.
        attention_temperature (float): Softmax temperature over the depth hypotheses. Default: 1.0.
        require_valid_calibration (bool): Raise on an invalid calibration instead of passing the thermal tokens
            of that frame through unchanged. Default: False.
        max_disparity_px (float): Largest expected disparity in pixels. The smallest depth hypothesis of a frame
            is raised to focal * baseline / max_disparity_px, at most max_depth / 2. Default: inf.
    """

    def __init__(
        self,
        dim: int,
        rank: int = 64,
        num_depths: int = 7,
        min_depth: float = 0.5,
        max_depth: float = 80.0,
        depth_prior: float = 20.0,
        depth_prior_log_sigma: float = 1.0,
        max_offset_patches: float = 1.5,
        attention_temperature: float = 1.0,
        require_valid_calibration: bool = False,
        max_disparity_px: float = float("inf"),
    ) -> None:
        super().__init__()
        if dim <= 0 or rank <= 0:
            raise ValueError("Calibration aligner dimensions must be positive")
        if num_depths < 2:
            raise ValueError("num_depths must be >= 2")
        if not 0.0 < min_depth < max_depth:
            raise ValueError("Expected 0 < min_depth < max_depth")
        if not min_depth <= depth_prior <= max_depth:
            raise ValueError("depth_prior must lie inside the sampled range")
        if depth_prior_log_sigma <= 0.0:
            raise ValueError("depth_prior_log_sigma must be positive")
        if max_offset_patches < 0.0:
            raise ValueError("max_offset_patches must be non-negative")
        if attention_temperature <= 0.0:
            raise ValueError("attention_temperature must be positive")
        if not max_disparity_px > 0.0:
            raise ValueError("max_disparity_px must be positive")

        self.dim = int(dim)
        self.rank = int(rank)
        self.num_depths = int(num_depths)
        self.max_offset_patches = float(max_offset_patches)
        self.attention_temperature = float(attention_temperature)
        self.require_valid_calibration = bool(require_valid_calibration)
        self.max_disparity_px = float(max_disparity_px)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.depth_prior = float(depth_prior)
        self.depth_prior_log_sigma = float(depth_prior_log_sigma)

        self.query_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, rank, bias=False),
        )
        self.source_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, rank, bias=False),
        )
        self.ray_query = nn.Sequential(
            nn.Linear(3, rank),
            nn.GELU(),
            nn.Linear(rank, rank, bias=False),
        )
        self.ray_candidate = nn.Sequential(
            nn.Linear(9, rank),
            nn.GELU(),
            nn.Linear(rank, rank, bias=False),
        )
        self.offset_head = nn.Sequential(
            nn.LayerNorm(2 * rank),
            nn.Linear(2 * rank, rank),
            nn.GELU(),
            nn.Linear(rank, 2),
        )
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)
        self.ray_value = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.ray_value.weight)
        self.content_scale_logit = nn.Parameter(torch.tensor(-2.0))
        # Not used in forward; kept as a persistent buffer for checkpoint compatibility.
        self.register_buffer("alignment_blend_logit", torch.zeros(()), persistent=True)

    @staticmethod
    def _expand_temporal_calibration(
        value: torch.Tensor,
        batch_size: int,
        sequence_length: int,
        matrix_size: int,
        name: str,
    ) -> torch.Tensor:
        """
        Broadcast a calibration matrix to [B*S, M, M].

        Accepts [M, M] (B = 1), [B, M, M], [S, M, M] (B = 1), [B, 1, M, M] and [B, S, M, M].
        """
        if value.ndim == 2:
            if value.shape != (matrix_size, matrix_size) or batch_size != 1:
                raise ValueError(f"Invalid {name} shape {tuple(value.shape)}")
            value = value.view(1, 1, matrix_size, matrix_size)
        elif value.ndim == 3:
            if value.shape[-2:] != (matrix_size, matrix_size):
                raise ValueError(f"Invalid {name} shape {tuple(value.shape)}")
            if value.shape[0] == batch_size:
                value = value[:, None]
            elif batch_size == 1 and value.shape[0] == sequence_length:
                value = value[None]
            else:
                raise ValueError(f"Cannot align {name} shape {tuple(value.shape)}")
        elif value.ndim != 4 or value.shape[-2:] != (matrix_size, matrix_size):
            raise ValueError(f"Invalid {name} shape {tuple(value.shape)}")
        if value.shape[0] != batch_size:
            raise ValueError(
                f"{name} batch mismatch: {value.shape[0]} != {batch_size}"
            )
        if value.shape[1] == 1:
            value = value.expand(batch_size, sequence_length, matrix_size, matrix_size)
        elif value.shape[1] != sequence_length:
            raise ValueError(
                f"{name} sequence mismatch: {value.shape[1]} != {sequence_length}"
            )
        return value.reshape(batch_size * sequence_length, matrix_size, matrix_size)

    @staticmethod
    def _sample_map(feature_map: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        sampled = F.grid_sample(
            feature_map.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        return sampled.permute(0, 2, 3, 1)

    def forward(
        self,
        x_rgb: torch.Tensor,
        x_thr: torch.Tensor,
        rgb_intrinsics: torch.Tensor,
        thermal_intrinsics: torch.Tensor,
        thermal_to_rgb: torch.Tensor,
        patch_grid_hw: Tuple[int, int],
        image_hw: Tuple[int, int],
        batch_size: int,
        sequence_length: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Resample the thermal patch tokens onto the RGB patch grid.

        A frame's calibration is invalid if it is not finite, has a non-positive focal length, or thermal_to_rgb
        is not a rigid transform.

        Args:
            x_rgb (torch.Tensor): RGB patch tokens with shape [B*S, P, C], P = h * w.
            x_thr (torch.Tensor): Thermal patch tokens with shape [B*S, P, C], on the thermal patch grid.
            rgb_intrinsics (torch.Tensor): RGB intrinsics in pixels of the [H, W] image, e.g. [B, S, 3, 3]
                (see _expand_temporal_calibration for accepted shapes).
            thermal_intrinsics (torch.Tensor): Thermal intrinsics in pixels of the [H, W] thermal image, same layout.
            thermal_to_rgb (torch.Tensor): Rigid transform from thermal to RGB camera coordinates, e.g. [B, S, 4, 4].
            patch_grid_hw (Tuple[int, int]): Patch grid size (h, w).
            image_hw (Tuple[int, int]): Image size (H, W) in pixels, the same for both modalities.
            batch_size (int): B.
            sequence_length (int): S.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - Thermal tokens resampled onto the RGB patch grid [B*S, P, C]; zero for patches without a valid
                  candidate, and x_thr unchanged for frames with an invalid calibration
                - Sampling location of each RGB patch in the thermal image, in grid_sample coordinates
                  [B*S, P, 2]
                - Patch validity, 1.0 if at least one candidate lies inside the thermal image [B*S, P]
        """
        n, patch_count, channels = x_rgb.shape
        grid_h, grid_w = patch_grid_hw
        image_h, image_w = image_hw
        if x_thr.shape != x_rgb.shape:
            raise ValueError("RGB and thermal patch tensors must have equal shape")
        if n != batch_size * sequence_length or patch_count != grid_h * grid_w:
            raise ValueError("Patch/batch shape does not match calibration metadata")
        if channels != self.dim:
            raise ValueError(f"Expected token dim {self.dim}, got {channels}")

        k_rgb = self._expand_temporal_calibration(
            rgb_intrinsics, batch_size, sequence_length, 3, "rgb_intrinsics"
        ).float()
        k_thr = self._expand_temporal_calibration(
            thermal_intrinsics, batch_size, sequence_length, 3, "thermal_intrinsics"
        ).float()
        t_rgb_thr = self._expand_temporal_calibration(
            thermal_to_rgb, batch_size, sequence_length, 4, "thermal_to_rgb"
        ).float()
        finite = (
            torch.isfinite(k_rgb).all(dim=(-2, -1))
            & torch.isfinite(k_thr).all(dim=(-2, -1))
            & torch.isfinite(t_rgb_thr).all(dim=(-2, -1))
        )
        positive_focal = (
            (k_rgb[:, 0, 0] > 1e-6)
            & (k_rgb[:, 1, 1] > 1e-6)
            & (k_thr[:, 0, 0] > 1e-6)
            & (k_thr[:, 1, 1] > 1e-6)
        )
        rotation = t_rgb_thr[:, :3, :3]
        rotation_error = (
            rotation.transpose(1, 2) @ rotation
            - torch.eye(3, device=x_rgb.device, dtype=torch.float32)[None]
        ).abs().amax(dim=(-2, -1))
        determinant_error = (torch.linalg.det(rotation) - 1.0).abs()
        homogeneous_error = (
            t_rgb_thr[:, 3]
            - torch.tensor(
                [0.0, 0.0, 0.0, 1.0],
                device=x_rgb.device,
                dtype=torch.float32,
            )[None]
        ).abs().amax(dim=-1)
        calibration_valid = (
            finite
            & positive_focal
            & (rotation_error <= 5e-3)
            & (determinant_error <= 5e-3)
            & (homogeneous_error <= 1e-5)
        )
        if self.require_valid_calibration and not bool(calibration_valid.all()):
            invalid_count = int((~calibration_valid).sum().detach().item())
            raise ValueError(
                "Strict calibration fusion rejected "
                f"{invalid_count}/{calibration_valid.numel()} frame calibrations"
            )
        eye3 = torch.eye(3, device=x_rgb.device, dtype=torch.float32)
        safe_k_rgb = torch.where(
            calibration_valid[:, None, None], k_rgb, eye3[None]
        )
        safe_k_thr = torch.where(
            calibration_valid[:, None, None], k_thr, eye3[None]
        )
        safe_t = torch.where(
            calibration_valid[:, None, None],
            t_rgb_thr,
            torch.eye(4, device=x_rgb.device, dtype=torch.float32)[None],
        )

        # Rays through the RGB patch centers
        y = (torch.arange(grid_h, device=x_rgb.device, dtype=torch.float32) + 0.5)
        x = (torch.arange(grid_w, device=x_rgb.device, dtype=torch.float32) + 0.5)
        y = y * (float(image_h) / grid_h) - 0.5
        x = x * (float(image_w) / grid_w) - 0.5
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        pixels = torch.stack(
            [xx.reshape(-1), yy.reshape(-1), torch.ones(patch_count, device=x.device)],
            dim=-1,
        )
        inv_k_rgb = torch.linalg.inv(safe_k_rgb)
        rays_rgb = torch.einsum("nij,pj->npi", inv_k_rgb, pixels)
        ray_rgb_unit = F.normalize(rays_rgb, dim=-1, eps=1e-8)

        r_rgb_thr = safe_t[:, :3, :3]
        t_rgb_thr_vec = safe_t[:, :3, 3]
        r_thr_rgb = r_rgb_thr.transpose(1, 2)
        t_thr_rgb = -torch.einsum("nij,nj->ni", r_thr_rgb, t_rgb_thr_vec)
        # Log-spaced depth hypotheses per frame, projected into the thermal image (points on the epipolar line)
        focal = 0.5 * (safe_k_rgb[:, 0, 0] + safe_k_rgb[:, 1, 1])
        baseline = safe_t[:, :3, 3].norm(dim=-1)
        min_depth = torch.clamp(
            focal * baseline / self.max_disparity_px,
            min=self.min_depth,
        ).clamp(max=self.max_depth * 0.5)
        ratio = torch.linspace(
            0.0, 1.0, self.num_depths, device=x_rgb.device, dtype=torch.float32
        )
        log_lo = min_depth.log()[:, None]
        log_hi = torch.full_like(log_lo, math.log(self.max_depth))
        depths = torch.exp(log_lo + (log_hi - log_lo) * ratio[None, :])
        points_rgb = rays_rgb[:, :, None, :] * depths[:, None, :, None]
        points_thr = (
            torch.einsum("nij,npdj->npdi", r_thr_rgb, points_rgb)
            + t_thr_rgb[:, None, None, :]
        )
        projected = torch.einsum("nij,npdj->npdi", safe_k_thr, points_thr)
        z_thr = projected[..., 2]
        u_thr = projected[..., 0] / z_thr.clamp_min(1e-6)
        v_thr = projected[..., 1] / z_thr.clamp_min(1e-6)
        grid = torch.stack(
            [
                2.0 * (u_thr + 0.5) / float(image_w) - 1.0,
                2.0 * (v_thr + 0.5) / float(image_h) - 1.0,
            ],
            dim=-1,
        )
        base_valid = (
            calibration_valid[:, None, None]
            & (z_thr > 1e-5)
            & (grid[..., 0] >= -1.0)
            & (grid[..., 0] <= 1.0)
            & (grid[..., 1] >= -1.0)
            & (grid[..., 1] <= 1.0)
        )

        source_low = self.source_proj(x_thr)
        source_low_map = source_low.transpose(1, 2).reshape(
            n, self.rank, grid_h, grid_w
        )
        sampled_low = self._sample_map(source_low_map, grid)
        query = self.query_proj(x_rgb) + self.ray_query(ray_rgb_unit).to(x_rgb.dtype)

        # Candidate geometry: RGB ray, thermal ray in RGB coordinates, normalized log depth, thermal location
        ray_thr_unit = F.normalize(points_thr, dim=-1, eps=1e-8)
        ray_thr_in_rgb = torch.einsum(
            "nij,npdj->npdi", r_rgb_thr, ray_thr_unit
        )
        ray_rgb_candidates = ray_rgb_unit[:, :, None, :].expand(
            n, patch_count, self.num_depths, 3
        )
        log_depth = depths.log()
        log_depth = 2.0 * (
            (log_depth - log_depth[:, :1])
            / (log_depth[:, -1:] - log_depth[:, :1]).clamp_min(1e-6)
        ) - 1.0
        depth_feature = log_depth[:, None, :, None].expand(
            n, patch_count, self.num_depths, 1
        )
        geometry_input = torch.cat(
            [ray_rgb_candidates, ray_thr_in_rgb, depth_feature, grid], dim=-1
        )
        geometry = self.ray_candidate(geometry_input.to(x_rgb.dtype))
        query_candidates = query[:, :, None, :].expand_as(sampled_low)
        offsets_patch = torch.tanh(
            self.offset_head(torch.cat([query_candidates, sampled_low], dim=-1))
        ) * self.max_offset_patches
        offset_normalized = torch.stack(
            [
                offsets_patch[..., 0] * (2.0 / grid_w),
                offsets_patch[..., 1] * (2.0 / grid_h),
            ],
            dim=-1,
        )
        shifted_grid = grid + offset_normalized.float()
        shifted_valid = (
            base_valid
            & (shifted_grid[..., 0] >= -1.0)
            & (shifted_grid[..., 0] <= 1.0)
            & (shifted_grid[..., 1] >= -1.0)
            & (shifted_grid[..., 1] <= 1.0)
        )
        shifted_low = self._sample_map(source_low_map, shifted_grid)
        candidate_key = shifted_low + geometry
        content_scale = F.softplus(self.content_scale_logit)
        logits = (
            (query_candidates.float() * candidate_key.float()).sum(dim=-1)
            / (self.rank ** 0.5)
        ) * content_scale
        logits = logits / self.attention_temperature
        prior_logits = -0.5 * (
            (depths.log() - math.log(self.depth_prior))
            / self.depth_prior_log_sigma
        ).square()
        logits = logits + prior_logits[:, None, :]
        logits = logits.masked_fill(~shifted_valid, -1e4)
        weights = torch.softmax(logits, dim=-1) * shifted_valid.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        patch_valid = shifted_valid.any(dim=-1)
        expected_grid = (weights[..., None] * shifted_grid).sum(dim=-2)

        # Sample the full thermal tokens at the attention-weighted mean location
        thermal_map = x_thr.transpose(1, 2).reshape(n, channels, grid_h, grid_w)
        aligned = F.grid_sample(
            thermal_map.float(),
            expected_grid.reshape(n, grid_h, grid_w, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).reshape(n, channels, patch_count).transpose(1, 2)
        weighted_geometry = (weights[..., None] * geometry.float()).sum(dim=-2)
        aligned = aligned + self.ray_value(weighted_geometry.to(x_rgb.dtype)).float()
        aligned = torch.where(patch_valid[..., None], aligned, torch.zeros_like(aligned))
        aligned = torch.where(
            calibration_valid[:, None, None], aligned, x_thr.float()
        ).to(x_thr.dtype)
        return aligned, expected_grid, patch_valid.float()

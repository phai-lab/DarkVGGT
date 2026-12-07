import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Linear layer with a low-rank adapter: y = W x + b + (alpha / rank) * B A x.

    W and b are the parameters of the wrapped layer. A is Kaiming-initialized and B is zero, so the output is
    unchanged at initialization. runtime_scale multiplies the adapter term (0 disables it) and
    runtime_gradient_scale multiplies the gradient into A and B without changing the output; both are set with
    lora_runtime_scale and lora_runtime_gradient_scale. ||W||_F^2 is stored for the trust-region helpers.

    Args:
        original (nn.Linear): Layer to wrap.
        rank (int): Adapter rank. Default: 64.
        alpha (float): Scaling numerator, scaling = alpha / rank. Default: 128.0.
    """

    def __init__(self, original: nn.Linear, rank: int = 64, alpha: float = 128.0):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.rank = rank
        self.scaling = alpha / rank
        self.runtime_scale = 1.0
        self.runtime_gradient_scale = 1.0


        self.weight = original.weight
        self.bias = original.bias
        self.register_buffer(
            "_frozen_weight_energy",
            original.weight.detach().float().square().sum(),
            persistent=False,
        )


        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))


        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        out = F.linear(x, self.weight, self.bias)

        effective_scale = self.scaling * self.runtime_scale
        if effective_scale != 0.0:
            lora_A = self.lora_A
            lora_B = self.lora_B
            gradient_scale = float(self.runtime_gradient_scale)
            if gradient_scale != 1.0:
                detached_A = lora_A.detach()
                detached_B = lora_B.detach()
                lora_A = detached_A + gradient_scale * (lora_A - detached_A)
                lora_B = detached_B + gradient_scale * (lora_B - detached_B)
            out = out + F.linear(
                F.linear(x, lora_A), lora_B
            ) * effective_scale
        return out


class PackedQKVNormPreservingLoRALinear(LoRALinear):
    """
    LoRA on a packed QKV projection that preserves the norms of q, k and v.

    After the adapter term is added, the q, k and v parts of each output token are rescaled to the norms they
    have without the adapter, so the adapter only changes their directions. Used for the thermal-only LoRA in
    the last DINOv2 blocks.

    Args:
        original (nn.Linear): QKV projection with out_features == 3 * in_features.
        rank (int): Adapter rank. Default: 8.
        alpha (float): Scaling numerator, scaling = alpha / rank. Default: 8.0.
        eps (float): Lower bound of the norms used for the rescaling. Default: 1e-6.
    """

    def __init__(
        self,
        original: nn.Linear,
        rank: int = 8,
        alpha: float = 8.0,
        eps: float = 1e-6,
    ) -> None:
        if original.out_features != 3 * original.in_features:
            raise ValueError(
                "Packed QKV LoRA requires out_features == 3 * in_features, "
                f"got {original.in_features} -> {original.out_features}"
            )
        super().__init__(original=original, rank=rank, alpha=alpha)
        if eps <= 0.0:
            raise ValueError("Packed QKV norm-preservation epsilon must be positive")
        self.norm_preservation_eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        effective_scale = self.scaling * self.runtime_scale
        if effective_scale == 0.0:
            return base

        lora_A = self.lora_A
        lora_B = self.lora_B
        gradient_scale = float(self.runtime_gradient_scale)
        if gradient_scale != 1.0:
            detached_A = lora_A.detach()
            detached_B = lora_B.detach()
            lora_A = detached_A + gradient_scale * (lora_A - detached_A)
            lora_B = detached_B + gradient_scale * (lora_B - detached_B)

        adapted = base + F.linear(
            F.linear(x, lora_A), lora_B
        ) * effective_scale

        base_qkv = base.reshape(*base.shape[:-1], 3, self.in_features)
        adapted_qkv = adapted.reshape(
            *adapted.shape[:-1], 3, self.in_features
        )
        base_norm = torch.linalg.vector_norm(
            base_qkv.float(), dim=-1, keepdim=True
        ).clamp_min(self.norm_preservation_eps)
        adapted_norm = torch.linalg.vector_norm(
            adapted_qkv.float(), dim=-1, keepdim=True
        ).clamp_min(self.norm_preservation_eps)
        renorm = (base_norm / adapted_norm).to(dtype=adapted.dtype)
        return (adapted_qkv * renorm).reshape_as(adapted)


@contextmanager
def lora_runtime_scale(module: nn.Module, scale: float):
    """
    Context manager that sets runtime_scale of every LoRALinear in module and restores it on exit.

    Args:
        module (nn.Module): Module containing LoRALinear layers.
        scale (float): Non-negative multiplier of the adapter output; 0 disables the adapters.
    """
    scale = float(scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"LoRA runtime scale must be finite and non-negative, got {scale}")

    adapters = [submodule for submodule in module.modules()
                if isinstance(submodule, LoRALinear)]
    previous_scales = [adapter.runtime_scale for adapter in adapters]
    for adapter in adapters:
        adapter.runtime_scale = scale
    try:
        yield
    finally:
        for adapter, previous_scale in zip(adapters, previous_scales):
            adapter.runtime_scale = previous_scale


@contextmanager
def lora_runtime_gradient_scale(module: nn.Module, scale: float):
    """
    Context manager that sets runtime_gradient_scale of every LoRALinear in module and restores it on exit.

    Args:
        module (nn.Module): Module containing LoRALinear layers.
        scale (float): Non-negative multiplier of the gradient into the adapter weights; the output is unchanged.
    """
    scale = float(scale)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(
            "LoRA runtime gradient scale must be finite and non-negative, "
            f"got {scale}"
        )

    adapters = [
        submodule for submodule in module.modules()
        if isinstance(submodule, LoRALinear)
    ]
    previous_scales = [adapter.runtime_gradient_scale for adapter in adapters]
    for adapter in adapters:
        adapter.runtime_gradient_scale = scale
    try:
        yield
    finally:
        for adapter, previous_scale in zip(adapters, previous_scales):
            adapter.runtime_gradient_scale = previous_scale


def lora_effective_delta_proxy_ratio(
    module: nn.Module,
    eps: float = 1e-12,
    exclude_name_substrings: tuple[str, ...] = (),
) -> torch.Tensor:
    """
    Differentiable bound on the relative LoRA update, used as the trust-region measure.

    Computes sqrt(sum_i s_i^2 ||A_i||_F^2 ||B_i||_F^2 / sum_i ||W_i||_F^2 + eps) over the selected adapters, with
    s_i = alpha / rank. Since ||B A||_F <= ||B||_F ||A||_F, this bounds the relative update norm
    sqrt(sum_i ||Delta W_i||_F^2 / sum_i ||W_i||_F^2).

    Args:
        module (nn.Module): Module containing LoRALinear layers.
        eps (float): Numerical floor. Default: 1e-12.
        exclude_name_substrings (tuple[str, ...]): Skip adapters whose module name contains one of these.

    Returns:
        torch.Tensor: Scalar ratio; zero if there are no selected adapters.
    """
    adapters = [
        submodule
        for name, submodule in module.named_modules()
        if isinstance(submodule, LoRALinear)
        and not any(token in name for token in exclude_name_substrings)
    ]
    if not adapters:
        reference = next(module.parameters(), None)
        if reference is None:
            return torch.zeros((), dtype=torch.float32)
        return reference.sum() * 0.0

    numerator = None
    denominator = None
    for adapter in adapters:
        a_sq = adapter.lora_A.float().square().sum()
        b_sq = adapter.lora_B.float().square().sum()
        current_numerator = (float(adapter.scaling) ** 2) * a_sq * b_sq
        current_denominator = adapter._frozen_weight_energy.float()
        numerator = (
            current_numerator
            if numerator is None
            else numerator + current_numerator
        )
        denominator = (
            current_denominator
            if denominator is None
            else denominator + current_denominator
        )
    ratio_sq = numerator.clamp_min(0.0) / denominator.clamp_min(float(eps))
    return torch.sqrt(ratio_sq + float(eps))


@torch.no_grad()
def project_lora_effective_delta_proxy_(
    module: nn.Module,
    max_ratio: float,
    eps: float = 1e-12,
    exclude_name_substrings: tuple[str, ...] = (),
) -> dict[str, torch.Tensor]:
    """
    Project the adapters onto the trust region: rescale B in place so the proxy ratio is at most max_ratio.

    All selected adapters are multiplied by one common factor <= 1; nothing changes if the ratio is within
    the budget.

    Args:
        module (nn.Module): Module containing LoRALinear layers.
        max_ratio (float): Budget for lora_effective_delta_proxy_ratio.
        eps (float): Numerical floor. Default: 1e-12.
        exclude_name_substrings (tuple[str, ...]): Skip adapters whose module name contains one of these.

    Returns:
        dict[str, torch.Tensor]: ratio_before, ratio_after, the applied scale, and active (1.0 if B was rescaled).
    """
    max_ratio = float(max_ratio)
    if not math.isfinite(max_ratio) or max_ratio <= 0.0:
        raise ValueError(
            "LoRA projection max_ratio must be finite and positive, got "
            f"{max_ratio}"
        )
    if eps <= 0.0:
        raise ValueError("LoRA projection epsilon must be positive")

    adapters = [
        submodule
        for name, submodule in module.named_modules()
        if isinstance(submodule, LoRALinear)
        and not any(token in name for token in exclude_name_substrings)
    ]
    ratio_before = lora_effective_delta_proxy_ratio(
        module,
        eps=eps,
        exclude_name_substrings=exclude_name_substrings,
    ).detach()
    raw_ratio_sq = (ratio_before.square() - float(eps)).clamp_min(0.0)
    target_ratio_sq = ratio_before.new_tensor(
        max(max_ratio * max_ratio - float(eps), 0.0)
    )
    projection_scale = torch.sqrt(
        target_ratio_sq / raw_ratio_sq.clamp_min(float(eps))
    ).clamp(max=1.0)
    projection_scale = torch.where(
        raw_ratio_sq > target_ratio_sq,
        projection_scale,
        torch.ones_like(projection_scale),
    )
    for adapter in adapters:
        adapter.lora_B.mul_(projection_scale.to(
            device=adapter.lora_B.device,
            dtype=adapter.lora_B.dtype,
        ))
    ratio_after = torch.sqrt(
        raw_ratio_sq * projection_scale.square() + float(eps)
    )
    return {
        "ratio_before": ratio_before,
        "ratio_after": ratio_after,
        "scale": projection_scale,
        "active": (projection_scale < 1.0).to(ratio_before.dtype),
    }


def apply_lora_to_block(block: nn.Module, rank: int = 64, alpha: float = 128.0):
    """Wrap attn.qkv, attn.proj, mlp.fc1 and mlp.fc2 of a block with LoRALinear, in place. No-op if rank <= 0."""
    if rank <= 0:
        return

    if hasattr(block, 'attn'):
        attn = block.attn
        if hasattr(attn, 'qkv') and isinstance(attn.qkv, nn.Linear):
            attn.qkv = LoRALinear(attn.qkv, rank=rank, alpha=alpha)
        if hasattr(attn, 'proj') and isinstance(attn.proj, nn.Linear):
            attn.proj = LoRALinear(attn.proj, rank=rank, alpha=alpha)


    if hasattr(block, 'mlp'):
        mlp = block.mlp
        if hasattr(mlp, 'fc1') and isinstance(mlp.fc1, nn.Linear):
            mlp.fc1 = LoRALinear(mlp.fc1, rank=rank, alpha=alpha)
        if hasattr(mlp, 'fc2') and isinstance(mlp.fc2, nn.Linear):
            mlp.fc2 = LoRALinear(mlp.fc2, rank=rank, alpha=alpha)


def apply_lora_to_module_list(module_list: nn.ModuleList, rank: int = 64, alpha: float = 128.0):
    """
    Apply apply_lora_to_block to every block in module_list.

    Returns:
        int: Number of parameters in module_list that require gradients (0 if rank <= 0).
    """
    if rank <= 0:
        return 0
    for block in module_list:
        apply_lora_to_block(block, rank=rank, alpha=alpha)
    n_lora = sum(p.numel() for p in module_list.parameters() if p.requires_grad)
    return n_lora


def apply_thermal_lora_to_dinov2_tail(
    blocks: nn.ModuleList,
    last_n_blocks: int = 6,
    rank: int = 8,
    alpha: float = 8.0,
    eps: float = 1e-6,
) -> tuple[tuple[int, ...], int]:
    """
    Wrap the QKV projections of the last DINOv2 blocks with PackedQKVNormPreservingLoRALinear.

    Used for the thermal-only LoRA of the patch embedding. Blocks that are already wrapped are left as they are.

    Args:
        blocks (nn.ModuleList): DINOv2 blocks.
        last_n_blocks (int): Number of final blocks to adapt. Default: 6.
        rank (int): Adapter rank; nothing is wrapped if <= 0. Default: 8.
        alpha (float): Scaling numerator, scaling = alpha / rank. Default: 8.0.
        eps (float): Norm floor of PackedQKVNormPreservingLoRALinear. Default: 1e-6.

    Returns:
        (tuple[int, ...], int): Indices of the adapted blocks and the number of LoRA parameters.
    """
    if rank <= 0:
        return (), 0
    if last_n_blocks <= 0:
        raise ValueError("DINOv2 thermal LoRA last_n_blocks must be positive")
    if last_n_blocks > len(blocks):
        raise ValueError(
            "DINOv2 thermal LoRA tail exceeds encoder depth: "
            f"{last_n_blocks} > {len(blocks)}"
        )

    start = len(blocks) - int(last_n_blocks)
    block_indices = tuple(range(start, len(blocks)))
    for block_index in block_indices:
        block = blocks[block_index]
        qkv = getattr(getattr(block, "attn", None), "qkv", None)
        if isinstance(qkv, PackedQKVNormPreservingLoRALinear):
            continue
        if not isinstance(qkv, nn.Linear):
            raise TypeError(
                "Expected an nn.Linear DINOv2 QKV projection at block "
                f"{block_index}, got {type(qkv).__name__}"
            )
        block.attn.qkv = PackedQKVNormPreservingLoRALinear(
            qkv,
            rank=rank,
            alpha=alpha,
            eps=eps,
        )

    parameter_count = sum(
        parameter.numel()
        for block_index in block_indices
        for name, parameter in blocks[block_index].attn.qkv.named_parameters()
        if name in {"lora_A", "lora_B"}
    )
    return block_indices, parameter_count

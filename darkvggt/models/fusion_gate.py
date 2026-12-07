from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermalFusionGate(nn.Module):
    """
    Thermal-to-RGB fusion of one AA block: CTFF and, optionally, GSTR.

    Complementary Thermal Feature Factorization (CTFF) computes the joint RGB-T feature h = FFN([x_rgb; x_thr])
    (proj_rgb, proj_thr, trunk), the complementary allocation weights a_c = sigmoid(W_a h) and a_h = 1 - a_c,
    the content-preserving feature z_c = a_c * W_c x_thr and the high-frequency residual feature
    z_h = a_h * W_h HP(x_thr) with HP(x) = x - AvgPool3x3(x), and the pathway gates g_c = sigmoid(W_g,c h + du)
    and g_h = sigmoid(W_g,h h), where du = log var_rgb - log var_thr is predicted from h. In identifiers, `phys`
    refers to CTFF, `emit`/`emiss` to the content-preserving pathway (c) and `refl` to the high-frequency
    residual pathway (h).

    Geometry-Shared Thermal Routing (GSTR) decomposes the thermal tokens into geometry-shared and thermal-private
    parts [u_s; u_p] = W_sp x_thr (W_thr_gstr), projects RGB into the shared space v_s = W_rgb->s x_rgb
    (W_rgb_gstr_shared), and adds the gated shared-feature correction g_s * W_up(u_s - v_s) on the
    layer-normalized features. gstr_router_mode selects the gate g_s:
        - "uncertainty": g_s = sigmoid((W_g[v_s; u_s] + du_sp) / gstr_gate_temperature), where
          du_sp = W_rgb,sigma v_s - W_thr,sigma u_p.
        - "cooperative_residual": cooperative routing between the thermal and RGB pathways. A router MLP on the
          detached [h; v_s; u_s] chooses between a no-op and injecting the thermal residual, and g_s is the
          probability of injecting. During training, the u_s, u_p and v_s used for L_distill, the reconstruction
          and L_decorr are recomputed from detached tokens.

    The RGB patch tokens are updated as
        x_rgb + alpha_emit * g_c * z_c + alpha_refl * g_h * z_h + alpha_gstr * g_s * W_up(u_s - v_s),
    where alpha_emit, alpha_refl and alpha_gstr are learned scalar scales and the GSTR term is present only in
    blocks where GSTR runs.

    Args:
        dim (int): Token dimension C.
        rank (int): Dimension of the joint RGB-T feature h. Default: 64.
        enable_gstr (bool): Build the GSTR branch. Default: False.
        rank_s (int): Dimension of the geometry-shared space (u_s, v_s). Default: 64.
        rank_p (int): Dimension of the thermal-private space (u_p). Default: 64.
        mi_dim (int): Output dimension of the L_distill projection heads. Default: 128.
        phys_refl_identity_init_gain (float): If > 0, W_h is initialized to this multiple of the identity
            instead of zeros. Must be in [0, 1]. Default: 0.0.
        alpha_refl_logit_init (float): Initial logit of alpha_refl. Default: -2.0.
        alpha_gstr_logit_init (float): Initial logit of alpha_gstr. Default: 0.0.
        alpha_gstr_min (float): Lower bound of alpha_gstr. Default: 0.0.
        gstr_gate_temperature (float): Temperature of the "uncertainty" gate. Default: 1.0.
        gstr_router_mode (str): "uncertainty" or "cooperative_residual". Default: "uncertainty".
        gstr_reconstruction_mode (str): "private_only" reconstructs the thermal tokens as W_rec u_p;
            "residual_shared_private" reconstructs them as W_rec,s u_s + W_rec u_p with an additional shared
            decoder W_rec,s that is also applied to v_s (shared and private thermal reconstruction).
            Default: "private_only".
        gstr_innovation_mode (str): "difference" injects W_up(u_s - v_s); "adaptive_residual" injects
            W_up(u_s - w * v_s) with a learned per-channel weight w in (0, 1). Default: "difference".
        gstr_innovation_rgb_weight_init (float): Initial w, in (0, 1). Default: 0.5.
        gstr_thermal_shared_geometry_gradient_scale (float): Gradient scale in [0, 1] through u_s in the injected
            correction (0 gives sg[u_s]). Default: 0.0.
        gstr_rgb_shared_geometry_gradient_scale (float): Gradient scale in [0, 1] through v_s in the injected
            correction. Default: 1.0.
        gstr_joint_router_temperature (float): Softmax temperature of the cooperative router. Default: 1.0.
        gstr_joint_router_noop_bias (float): Initial no-op logit of the cooperative router (the inject logit
            starts at 0). Default: 2.0.
        gstr_joint_router_hidden_dim (int): Hidden dimension of the cooperative router. Default: 128.
        gstr_joint_router_geometry_gradient_scale (float): Gradient scale in [0, 1] from the injected correction
            into the cooperative router. Default: 1.0.
        fusion_residual_gradient_firewall (bool): Compute all corrections from detached input tokens, so that the
            fusion branch does not backpropagate into the incoming RGB and thermal tokens. Default: False.
    """

    # Lower bound of the CTFF pathway scales alpha_emit and alpha_refl.
    ALPHA_MIN = 0.05

    # Top-level submodules and parameters of the GSTR branch, see freeze_gstr_parameters.
    _GSTR_PARAMETER_ROOTS = frozenset({
        "W_thr_gstr",
        "W_rgb_gstr_shared",
        "proj_rgb_gstr",
        "proj_thr_gstr",
        "gstr_norm_rgb",
        "gstr_norm_thr",
        "recon_gstr",
        "recon_gstr_shared",
        "gstr_up",
        "gstr_innovation_rgb_logit",
        "alpha_gstr_logit",
        "head_logvar_gstr_rgb",
        "gstr_norm_thr_private",
        "head_logvar_gstr_private",
        "w_gstr_gate",
        "joint_residual_router",
    })

    def __init__(
        self,
        dim: int,
        rank: int = 64,
        enable_gstr: bool = False,
        rank_s: int = 64,
        rank_p: int = 64,
        mi_dim: int = 128,
        phys_refl_identity_init_gain: float = 0.0,
        alpha_refl_logit_init: float = -2.0,
        alpha_gstr_logit_init: float = 0.0,
        alpha_gstr_min: float = 0.0,
        gstr_gate_temperature: float = 1.0,
        gstr_router_mode: str = "uncertainty",
        gstr_reconstruction_mode: str = "private_only",
        gstr_innovation_mode: str = "difference",
        gstr_innovation_rgb_weight_init: float = 0.5,
        gstr_thermal_shared_geometry_gradient_scale: float = 0.0,
        gstr_rgb_shared_geometry_gradient_scale: float = 1.0,
        gstr_joint_router_temperature: float = 1.0,
        gstr_joint_router_noop_bias: float = 2.0,
        gstr_joint_router_hidden_dim: int = 128,
        gstr_joint_router_geometry_gradient_scale: float = 1.0,
        fusion_residual_gradient_firewall: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.enable_gstr = enable_gstr
        self.rank_s = rank_s
        self.rank_p = rank_p
        self.mi_dim = mi_dim
        self.alpha_gstr_min = float(alpha_gstr_min)
        self.gstr_gate_temperature = float(gstr_gate_temperature)

        self.gstr_router_mode = str(gstr_router_mode)
        if self.gstr_router_mode not in {"uncertainty", "cooperative_residual"}:
            raise ValueError(
                "gstr_router_mode must be 'uncertainty' or 'cooperative_residual', "
                f"got {self.gstr_router_mode!r}"
            )
        self.gstr_reconstruction_mode = str(gstr_reconstruction_mode)
        if self.gstr_reconstruction_mode not in {"private_only", "residual_shared_private"}:
            raise ValueError(
                "gstr_reconstruction_mode must be 'private_only' or "
                f"'residual_shared_private', got {self.gstr_reconstruction_mode!r}"
            )
        self.gstr_innovation_mode = str(gstr_innovation_mode)
        if self.gstr_innovation_mode not in {"difference", "adaptive_residual"}:
            raise ValueError(
                "gstr_innovation_mode must be 'difference' or "
                f"'adaptive_residual', got {self.gstr_innovation_mode!r}"
            )
        self.gstr_innovation_rgb_weight_init = float(gstr_innovation_rgb_weight_init)
        if not 0.0 < self.gstr_innovation_rgb_weight_init < 1.0:
            raise ValueError("gstr_innovation_rgb_weight_init must be strictly in (0, 1)")
        self.gstr_thermal_shared_geometry_gradient_scale = float(
            gstr_thermal_shared_geometry_gradient_scale
        )
        self.gstr_rgb_shared_geometry_gradient_scale = float(
            gstr_rgb_shared_geometry_gradient_scale
        )
        self.gstr_joint_router_geometry_gradient_scale = float(
            gstr_joint_router_geometry_gradient_scale
        )
        for gradient_name, gradient_scale in (
            ("gstr_thermal_shared_geometry_gradient_scale", self.gstr_thermal_shared_geometry_gradient_scale),
            ("gstr_rgb_shared_geometry_gradient_scale", self.gstr_rgb_shared_geometry_gradient_scale),
            ("gstr_joint_router_geometry_gradient_scale", self.gstr_joint_router_geometry_gradient_scale),
        ):
            if not 0.0 <= gradient_scale <= 1.0:
                raise ValueError(f"{gradient_name} must be in [0, 1], got {gradient_scale}")
        self.gstr_joint_router_temperature = float(gstr_joint_router_temperature)
        self.gstr_joint_router_noop_bias = float(gstr_joint_router_noop_bias)
        self.gstr_joint_router_hidden_dim = int(gstr_joint_router_hidden_dim)
        if self.gstr_joint_router_temperature <= 0.0:
            raise ValueError("gstr_joint_router_temperature must be positive")
        if self.gstr_joint_router_hidden_dim <= 0:
            raise ValueError("gstr_joint_router_hidden_dim must be positive")
        self.fusion_residual_gradient_firewall = bool(fusion_residual_gradient_firewall)
        self.phys_refl_identity_init_gain = float(phys_refl_identity_init_gain)
        if not 0.0 <= self.phys_refl_identity_init_gain <= 1.0:
            raise ValueError(
                "phys_refl_identity_init_gain must be in [0, 1], got "
                f"{self.phys_refl_identity_init_gain}"
            )
        self.alpha_refl_logit_init = float(alpha_refl_logit_init)

        self.proj_rgb = nn.Linear(dim, rank, bias=False)
        self.proj_thr = nn.Linear(dim, rank, bias=False)

        self.trunk = nn.Sequential(
            nn.LayerNorm(rank * 2),
            nn.Linear(rank * 2, rank),
            nn.GELU(),
        )

        self.head_gate_emit = nn.Linear(rank, dim)
        self.head_gate_refl = nn.Linear(rank, dim)
        self.head_emissivity = nn.Linear(rank, 1)

        self.proj_emit = nn.Linear(dim, dim, bias=False)
        self.proj_refl = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj_emit.weight)
        if self.phys_refl_identity_init_gain > 0.0:
            with torch.no_grad():
                nn.init.eye_(self.proj_refl.weight)
                self.proj_refl.weight.mul_(self.phys_refl_identity_init_gain)
        else:
            nn.init.zeros_(self.proj_refl.weight)

        self.head_logvar_rgb = nn.Linear(rank, 1)
        self.head_logvar_thr = nn.Linear(rank, 1)

        self.alpha_emit_logit = nn.Parameter(torch.tensor(0.0))
        self.alpha_refl_logit = nn.Parameter(torch.tensor(self.alpha_refl_logit_init))

        nn.init.constant_(self.head_emissivity.bias, 2.0)

        if self.enable_gstr:
            gstr_dim = rank_s + rank_p

            self.W_thr_gstr = nn.Linear(dim, gstr_dim, bias=False)
            self.W_rgb_gstr_shared = nn.Linear(dim, rank_s, bias=False)

            self.proj_rgb_gstr = nn.Linear(rank_s, mi_dim, bias=False)
            self.proj_thr_gstr = nn.Linear(rank_s, mi_dim, bias=False)
            self.enforce_frozen_thermal_teacher_head()

            self.gstr_norm_rgb = nn.LayerNorm(rank_s)
            self.gstr_norm_thr = nn.LayerNorm(rank_s)

            self.recon_gstr = nn.Linear(rank_p, dim, bias=False)
            nn.init.zeros_(self.recon_gstr.weight)
            if self.gstr_reconstruction_mode == "residual_shared_private":
                self.recon_gstr_shared = nn.Linear(rank_s, dim, bias=False)
                nn.init.zeros_(self.recon_gstr_shared.weight)

            self.gstr_up = nn.Linear(rank_s, dim, bias=False)
            nn.init.zeros_(self.gstr_up.weight)
            if self.gstr_innovation_mode == "adaptive_residual":
                initial_logit = torch.logit(torch.tensor(self.gstr_innovation_rgb_weight_init))
                self.gstr_innovation_rgb_logit = nn.Parameter(initial_logit.expand(rank_s).clone())

            self.alpha_gstr_logit = nn.Parameter(torch.tensor(float(alpha_gstr_logit_init)))
            self._alpha_gstr_runtime_scale = 1.0

            self.head_logvar_gstr_rgb = nn.Linear(rank_s, 1, bias=False)
            nn.init.zeros_(self.head_logvar_gstr_rgb.weight)
            self.gstr_norm_thr_private = nn.LayerNorm(rank_p)
            self.head_logvar_gstr_private = nn.Linear(rank_p, 1, bias=False)
            nn.init.zeros_(self.head_logvar_gstr_private.weight)
            self.w_gstr_gate = nn.Linear(2 * rank_s, 1, bias=False)
            nn.init.zeros_(self.w_gstr_gate.weight)

            if self.gstr_router_mode == "cooperative_residual":
                joint_input_dim = rank + 2 * rank_s
                self.joint_residual_router = nn.Sequential(
                    nn.LayerNorm(joint_input_dim),
                    nn.Linear(joint_input_dim, self.gstr_joint_router_hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.gstr_joint_router_hidden_dim, 2, bias=True),
                )
                joint_output = self.joint_residual_router[-1]
                nn.init.zeros_(joint_output.weight)
                with torch.no_grad():
                    joint_output.bias.copy_(torch.tensor(
                        [self.gstr_joint_router_noop_bias, 0.0],
                        dtype=joint_output.bias.dtype,
                    ))

            self.enforce_router_parameter_contract()

    @property
    def alpha_refl(self) -> torch.Tensor:
        """Learned scale of the high-frequency residual correction, in [ALPHA_MIN, 1]."""
        return self.ALPHA_MIN + (1.0 - self.ALPHA_MIN) * torch.sigmoid(self.alpha_refl_logit)

    @property
    def alpha_emit(self) -> torch.Tensor:
        """Learned scale of the content-preserving correction, in [ALPHA_MIN, 1]."""
        return self.ALPHA_MIN + (1.0 - self.ALPHA_MIN) * torch.sigmoid(self.alpha_emit_logit)

    @property
    def alpha_gstr_base(self) -> torch.Tensor:
        """Learned scale of the GSTR correction, in [alpha_gstr_min, 1]."""
        return self.alpha_gstr_min + (1.0 - self.alpha_gstr_min) * torch.sigmoid(self.alpha_gstr_logit)

    @property
    def alpha_gstr(self) -> torch.Tensor:
        """alpha_gstr_base multiplied by the runtime scale set with set_gstr_alpha_runtime_scale."""
        return self.alpha_gstr_base * self._alpha_gstr_runtime_scale

    def set_gstr_alpha_runtime_scale(self, scale: float) -> None:
        """Set a multiplier in [0, 1] on alpha_gstr (0 disables the GSTR correction); not saved in the state dict."""
        scale = float(scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError(f"GSTR alpha runtime scale must be in [0, 1], got {scale}")
        self._alpha_gstr_runtime_scale = scale

    def enforce_frozen_thermal_teacher_head(self) -> list[str]:
        """
        Freeze the thermal projection head, the stop-gradient teacher branch of L_distill.

        Returns:
            list[str]: Names of the frozen parameters (empty without GSTR).
        """
        if not self.enable_gstr:
            return []
        names = []
        for name, parameter in self.proj_thr_gstr.named_parameters():
            parameter.requires_grad_(False)
            names.append(f"proj_thr_gstr.{name}")
        return names

    def enforce_router_parameter_contract(self) -> list[str]:
        """
        With cooperative routing, freeze the "uncertainty" gate parameters, which are not used to compute g_s.

        Returns:
            list[str]: Names of the frozen parameters (empty unless gstr_router_mode is "cooperative_residual").
        """
        if not (self.enable_gstr and self.gstr_router_mode == "cooperative_residual"):
            return []
        frozen = []
        for module_name in (
            "head_logvar_gstr_rgb",
            "gstr_norm_thr_private",
            "head_logvar_gstr_private",
            "w_gstr_gate",
        ):
            for parameter_name, parameter in getattr(self, module_name).named_parameters():
                parameter.requires_grad_(False)
                frozen.append(f"{module_name}.{parameter_name}")
        return frozen

    def freeze_gstr_parameters(self) -> list[str]:
        """
        Freeze all GSTR parameters of this gate, for blocks in which GSTR does not run.

        Returns:
            list[str]: Names of the frozen parameters (empty without GSTR).
        """
        if not self.enable_gstr:
            return []
        names = []
        for name, parameter in self.named_parameters():
            if name.split(".", 1)[0] in self._GSTR_PARAMETER_ROOTS:
                parameter.requires_grad_(False)
                names.append(name)
        return names

    def _high_pass_tokens(
        self, x_thr: torch.Tensor, patch_grid_hw: Tuple[int, int]
    ) -> torch.Tensor:
        """HP(x) = x - AvgPool3x3(x) on the patch grid; [N, P, C] -> [N, P, C]."""
        h, w = patch_grid_hw
        bs, p, c = x_thr.shape
        if p != h * w:
            raise ValueError(f"Patch count mismatch: expected {h*w}, got {p}")

        x_map = x_thr.transpose(1, 2).reshape(bs, c, h, w)
        blur = F.avg_pool2d(x_map, kernel_size=3, stride=1, padding=1)
        high = x_map - blur
        return high.reshape(bs, c, p).transpose(1, 2)

    def forward(
        self,
        x_rgb: torch.Tensor,
        x_thr: torch.Tensor,
        patch_grid_hw: Tuple[int, int],
        enable_gstr_block: bool = True,
        gstr_router_force_open: bool = False,
        gstr_router_open_value: float = 0.5,
        preserve_firewall_thermal_gradient: bool = False,
    ):
        """
        Add the CTFF and (optionally) GSTR thermal corrections to the RGB patch tokens.

        Args:
            x_rgb (torch.Tensor): RGB patch tokens with shape [N, P, C], N = B*S.
            x_thr (torch.Tensor): Thermal patch tokens with shape [N, P, C], on the same patch grid.
            patch_grid_hw (Tuple[int, int]): Patch grid size (h, w), h * w = P.
            enable_gstr_block (bool): Run GSTR in this block; ignored without enable_gstr. Default: True.
            gstr_router_force_open (bool): Replace g_s by the constant gstr_router_open_value. Default: False.
            gstr_router_open_value (float): Constant g_s in [0, 1]. Default: 0.5.
            preserve_firewall_thermal_gradient (bool): Under fusion_residual_gradient_firewall, keep the gradient
                into x_thr (used when x_thr comes from the calibration-aware aligner). Default: False.

        Returns:
            tuple:
                - fused_rgb (torch.Tensor): Corrected RGB patch tokens [N, P, C]
                - log_var_rgb (torch.Tensor): log var_rgb [N, P, 1]
                - log_var_thr (torch.Tensor): log var_thr [N, P, 1]; du = log_var_rgb - log_var_thr offsets g_c
                - gate (torch.Tensor): clamp(g_c + g_h, 0, 1) [N, P, C]
                - eps_hat (torch.Tensor): Content-preserving allocation weight a_c [N, P, 1]; a_h = 1 - eps_hat
                - gate_emit (torch.Tensor): Content-preserving gate g_c [N, P, C]
                - gate_refl (torch.Tensor): High-frequency gate g_h [N, P, C]
                - z_emit (torch.Tensor): Content-preserving feature z_c [N, P, C]
                - z_refl (torch.Tensor): High-frequency residual feature z_h [N, P, C]
                - gstr (dict or None): Outputs of _forward_gstr plus r_phys (the scaled CTFF correction) and
                  effective_inject (alpha_gstr * inject); None if GSTR does not run in this block
        """
        if not 0.0 <= float(gstr_router_open_value) <= 1.0:
            raise ValueError(
                f"gstr_router_open_value must be in [0, 1], got {gstr_router_open_value}"
            )

        branch_rgb = x_rgb.detach() if self.fusion_residual_gradient_firewall else x_rgb
        branch_thr = (
            x_thr.detach()
            if self.fusion_residual_gradient_firewall and not preserve_firewall_thermal_gradient
            else x_thr
        )

        h_rgb = self.proj_rgb(branch_rgb)
        h_thr = self.proj_thr(branch_thr)
        h = self.trunk(torch.cat([h_rgb, h_thr], dim=-1))

        log_var_rgb = self.head_logvar_rgb(h)
        log_var_thr = self.head_logvar_thr(h)

        eps_hat = torch.sigmoid(self.head_emissivity(h))
        rho_hat = 1.0 - eps_hat

        unc_boost = log_var_rgb - log_var_thr
        gate_emit = torch.sigmoid(self.head_gate_emit(h) + unc_boost)
        gate_refl = torch.sigmoid(self.head_gate_refl(h))
        gate = torch.clamp(gate_emit + gate_refl, min=0.0, max=1.0)

        z_emit = eps_hat * self.proj_emit(branch_thr)
        z_refl = rho_hat * self.proj_refl(self._high_pass_tokens(branch_thr, patch_grid_hw))

        inject = torch.zeros_like(z_emit)
        gstr = None
        if self.enable_gstr and enable_gstr_block:
            gstr = self._forward_gstr(
                h, branch_rgb, branch_thr, gstr_router_force_open, gstr_router_open_value
            )
            inject = gstr["inject"]

        r_phys = (
            self.alpha_emit * (gate_emit * z_emit)
            + self.alpha_refl * (gate_refl * z_refl)
        )
        effective_inject = (
            self.alpha_gstr * inject
            if self.enable_gstr
            else torch.zeros_like(inject)
        )
        if gstr is not None:
            gstr["r_phys"] = r_phys
            gstr["effective_inject"] = effective_inject
        fused_rgb = x_rgb + r_phys + effective_inject

        return (fused_rgb,
                log_var_rgb, log_var_thr, gate,
                eps_hat, gate_emit, gate_refl,
                z_emit, z_refl, gstr)

    def _forward_gstr(self, h, branch_rgb, branch_thr, router_force_open, router_open_value):
        """
        GSTR branch: geometry-shared / thermal-private decomposition and gated shared-feature correction.

        Args:
            h (torch.Tensor): Joint RGB-T feature [N, P, rank].
            branch_rgb (torch.Tensor): RGB patch tokens [N, P, C].
            branch_thr (torch.Tensor): Thermal patch tokens [N, P, C].
            router_force_open (bool): Replace g_s by the constant router_open_value.
            router_open_value (float): Constant g_s in [0, 1].

        Returns:
            dict: Per-token tensors
                - s_thr, p_thr: u_s [N, P, rank_s] and u_p [N, P, rank_p]
                - s_rgb: v_s [N, P, rank_s]
                - s_thr_norm, s_rgb_norm: Layer-normalized u_s and v_s [N, P, rank_s]
                - h_rgb_mi, h_thr_mi: L2-normalized projection-head embeddings of v_s and u_s for L_distill
                  [N, P, mi_dim]; h_thr_mi is computed without gradient
                - x_thr_hat: Reconstruction of the thermal tokens [N, P, C]. With "residual_shared_private" also
                  x_thr_shared_hat (W_rec,s u_s), x_thr_private_hat (W_rec u_p) and x_rgb_shared_hat (W_rec,s v_s)
                - inject: g_s * W_up(u_s - v_s) on the normalized features (u_s - w * v_s with
                  "adaptive_residual") [N, P, C], before alpha_gstr
                - w_gstr: Gate g_s [N, P, 1]
                - log_var_gstr_rgb, log_var_gstr_thr: The two terms of du_sp [N, P, 1]
                - delta_u_gstr: du_sp = log_var_gstr_rgb - log_var_gstr_thr [N, P, 1]
                - innovation_rgb_weight, gstr_innovation_source: w and u_s - w * v_s ("adaptive_residual" only)
        """
        cooperative = self.gstr_router_mode == "cooperative_residual"
        gstr_raw = self.W_thr_gstr(branch_thr)
        s_rgb = self.W_rgb_gstr_shared(branch_rgb)
        s_rgb_norm = self.gstr_norm_rgb(s_rgb)

        s_thr = gstr_raw[..., :self.rank_s]
        p_thr = gstr_raw[..., self.rank_s:]
        s_thr_norm = self.gstr_norm_thr(s_thr)

        # With cooperative routing, the features for L_distill, the reconstruction and L_decorr are recomputed
        # from detached tokens, so these losses do not backpropagate into the RGB and thermal tokens.
        if cooperative and self.training:
            auxiliary_raw = self.W_thr_gstr(branch_thr.detach())
            s_thr = auxiliary_raw[..., :self.rank_s]
            p_thr = auxiliary_raw[..., self.rank_s:]
            s_rgb = self.W_rgb_gstr_shared(branch_rgb.detach())
            auxiliary_rgb_norm = self.gstr_norm_rgb(s_rgb)
            auxiliary_thr_norm = self.gstr_norm_thr(s_thr)
        else:
            auxiliary_rgb_norm, auxiliary_thr_norm = s_rgb_norm, s_thr_norm
        h_rgb_mi = F.normalize(self.proj_rgb_gstr(auxiliary_rgb_norm), dim=-1)
        with torch.no_grad():
            h_thr_mi = F.normalize(self.proj_thr_gstr(auxiliary_thr_norm), dim=-1)

        outputs = {}
        x_thr_private_hat = self.recon_gstr(p_thr)
        if self.gstr_reconstruction_mode == "residual_shared_private":
            outputs["x_thr_shared_hat"] = self.recon_gstr_shared(s_thr)
            outputs["x_rgb_shared_hat"] = self.recon_gstr_shared(s_rgb)
            outputs["x_thr_private_hat"] = x_thr_private_hat
            x_thr_hat = outputs["x_thr_shared_hat"] + x_thr_private_hat
        else:
            x_thr_hat = x_thr_private_hat

        # Forward values are unchanged; the gradient through u_s and v_s is multiplied by the configured scales.
        s_thr_geometry = (
            s_thr_norm.detach()
            + self.gstr_thermal_shared_geometry_gradient_scale
            * (s_thr_norm - s_thr_norm.detach())
        )
        s_rgb_geometry = (
            s_rgb_norm.detach()
            + self.gstr_rgb_shared_geometry_gradient_scale
            * (s_rgb_norm - s_rgb_norm.detach())
        )
        if self.gstr_innovation_mode == "adaptive_residual":
            innovation_rgb_weight = torch.sigmoid(self.gstr_innovation_rgb_logit).view(1, 1, -1)
            inject_source = s_thr_geometry - innovation_rgb_weight * s_rgb_geometry
            outputs["innovation_rgb_weight"] = innovation_rgb_weight.expand_as(s_thr_norm)
            outputs["gstr_innovation_source"] = inject_source
        else:
            inject_source = s_thr_geometry - s_rgb_geometry

        log_var_gstr_rgb = self.head_logvar_gstr_rgb(s_rgb_norm)
        p_thr_norm = self.gstr_norm_thr_private(p_thr)
        log_var_gstr_thr = self.head_logvar_gstr_private(p_thr_norm)
        h_gstr = torch.cat([s_rgb_norm, s_thr_norm], dim=-1)
        delta_u_gstr = log_var_gstr_rgb - log_var_gstr_thr

        if cooperative:
            # Router logits for [no-op, inject]; g_s is the inject probability.
            logits = self.joint_residual_router(torch.cat([h, h_gstr], dim=-1).detach())
            router_probs = torch.softmax(logits / self.gstr_joint_router_temperature, dim=-1)
            gate_probability = router_probs[..., 1:2]
            if router_force_open:
                w_gstr = torch.full_like(gate_probability, float(router_open_value))
            else:
                w_gstr = gate_probability.detach() + self.gstr_joint_router_geometry_gradient_scale * (
                    gate_probability - gate_probability.detach()
                )
        elif router_force_open:
            w_gstr = torch.full_like(delta_u_gstr, float(router_open_value))
        else:
            gate_logit = self.w_gstr_gate(h_gstr) + delta_u_gstr
            w_gstr = torch.sigmoid(gate_logit / max(self.gstr_gate_temperature, 1e-6))
        inject = w_gstr * self.gstr_up(inject_source)

        outputs.update(
            s_thr=s_thr, p_thr=p_thr, s_rgb=s_rgb,
            h_rgb_mi=h_rgb_mi, h_thr_mi=h_thr_mi,
            x_thr_hat=x_thr_hat, inject=inject,
            w_gstr=w_gstr, log_var_gstr_rgb=log_var_gstr_rgb, log_var_gstr_thr=log_var_gstr_thr,
            s_thr_norm=s_thr_norm, s_rgb_norm=s_rgb_norm, delta_u_gstr=delta_u_gstr,
        )
        return outputs


def build_fusion_gate(*, block_index, **kwargs):
    """
    Build the ThermalFusionGate of one AA block.

    With cooperative routing and GSTR, the CTFF parameters are drawn from the global RNG exactly as for a gate
    without GSTR, and the GSTR parameters from a separate generator seeded with torch.initial_seed() and
    block_index. The global RNG stream, and with it the initialization of all other modules, is therefore the
    same as for a model without GSTR.

    Args:
        block_index (int): Index of the AA block, used to seed the GSTR initialization.
        **kwargs: ThermalFusionGate arguments.

    Returns:
        ThermalFusionGate: The fusion gate.
    """
    if kwargs.get("gstr_router_mode") != "cooperative_residual" or not kwargs.get("enable_gstr"):
        return ThermalFusionGate(**kwargs)
    baseline = ThermalFusionGate(**{**kwargs, "enable_gstr": False})
    with torch.random.fork_rng(devices=[]):
        seed = (torch.initial_seed() + 104729 * (block_index + 1)) % (2**63 - 1)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.set_rng_state(generator.get_state())
        candidate = ThermalFusionGate(**kwargs)
    candidate.load_state_dict(baseline.state_dict(), strict=False)
    return candidate

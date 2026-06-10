"""Low-level hyperedge scoring kernels (implementation detail of ``compose.cues``).

* :class:`GeometricHyperedgeCue` -- legacy enumerate-then-prune scorer for the
  constraint-based score types (``epipolar``, ``sampson``, ``trifocal``). The
  hierarchical / "grown" path used by the default ``reprojection`` score type
  lives in :mod:`compose.hypergraph`.
* :class:`PhotometricHyperedgeCue` -- pairwise feature-distance scorer used by
  :class:`compose.cues.photometric.PhotometricCue` for re-ID / DinoV2 / future
  per-detection appearance embeddings.

End-user code should reach for the registry in :mod:`compose.cues` rather
than instantiating these kernels directly.
"""

import torch
import torch.nn as nn
from itertools import combinations

from compose.camera import world_3d_to_img_2d, get_camera_params, pixel_to_camera
from compose.triangulation import triangulate_midpoint

CAM_PARAMS_DIM = 51


def _skew(v: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix [v]_x. v: (*, 3) -> (*, 3, 3)"""
    zero = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([zero, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zero, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class GeometricHyperedgeCue(nn.Module):
    """
    Computes geometric cues for hyperedges based on multi-view geometry constraints.

    Supports multiple score types:
      - "reprojection": Average reprojection error (triangulate + reproject).
      - "epipolar": Average epipolar constraint |x'^T E x| over view pairs.
      - "sampson": Average Sampson error over view pairs.
      - "trifocal": Average trifocal constraint over view triples
                     (Sampson fallback for 2-view groups).

    Pipeline per (batch, hyperedge, joint) group:
      1) Group observations by hyperedge and joint.
      2) Compute geometric error based on score_type.
      3) Convert final error to exponential cues: exp(-λ * error / ν).

    Args:
        num_views: Number of camera views.
        lam: Lambda for exponential cue computation.
        pixel_threshold: Squared pixel error threshold for filtering.
                         Set to -1 to disable filtering. Only meaningful for "reprojection".
        score_type: One of "reprojection", "epipolar", "sampson", "trifocal".
    """

    VALID_SCORE_TYPES = ("reprojection", "epipolar", "sampson", "trifocal")

    def __init__(
        self,
        num_views: int,
        lam: float = 0.01,
        pixel_threshold: float = 64**2,
        score_joint_indices: list[int] | None = None,
        score_type: str = "reprojection",
    ):
        super().__init__()

        assert num_views >= 2, f"Need at least 2 views, got {num_views}"
        assert score_type in self.VALID_SCORE_TYPES, (
            f"Invalid score_type '{score_type}'. Must be one of {self.VALID_SCORE_TYPES}"
        )
        # NOTE: in the production pipeline this legacy enumerate-then-prune kernel
        # is only instantiated for the non-reprojection score types (epipolar /
        # sampson / trifocal); GeometricCue routes 'reprojection' to the grown
        # builder (compose.hypergraph.build_hyper_edges_grown). The reprojection
        # branches in forward() therefore exist for ablation / standalone use only.

        self.num_views = num_views
        self.lambda_reproj = lam
        self.pixel_threshold = pixel_threshold
        # [-1] or None means all joints; otherwise only average over specified joint indices
        self.score_joint_indices = score_joint_indices
        self.score_type = score_type

        # Precompute popcount LUT for view mask operations
        popcount_lut = torch.tensor(
            [bin(x).count("1") for x in range(1 << num_views)],
            dtype=torch.long,
        )
        self.register_buffer("popcount_lut", popcount_lut, persistent=False)

    @property
    def _do_threshold(self) -> bool:
        """Whether to apply pixel threshold filtering."""
        return self.pixel_threshold >= 0

    def _empty_result(self, device: torch.device, dtype: torch.dtype, inc_dtype: torch.dtype, bvnj_dtype: torch.dtype):
        return (
            torch.zeros((0,), device=device, dtype=dtype),
            torch.zeros((0,), device=device, dtype=dtype),
            torch.zeros((2, 0), device=device, dtype=inc_dtype),
            torch.zeros((0, 4), device=device, dtype=bvnj_dtype),
        )

    # ==================== Reprojection Error ====================

    def _compute_reprojection_error(
        self,
        X: torch.Tensor,  # (G, 3)
        cams: torch.Tensor,  # (G, M, 51)
        uv_meas: torch.Tensor,  # (G, M, 2)
        weights: torch.Tensor,  # (G, M)
        mask: torch.Tensor,  # (G, M)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute reprojection errors.

        Returns:
            sqerr: Per-view squared errors (G, M)
            d_view: Weighted per-view errors (G, M)
            d_geom: Weighted average error per group (G,)
        """
        G = X.shape[0]
        # Invalid points are set to (-1, -1)
        uv_pred, valid = world_3d_to_img_2d(X.view(G, 1, 1, 3), cams)
        uv_pred = uv_pred.view(G, -1, 2)
        valid = valid.view(G, -1)

        mask &= valid

        sqerr = (uv_pred - uv_meas).pow(2).sum(dim=2)
        w = weights.clamp_min(0.0) * mask
        d_view = w * sqerr
        d_geom = d_view.sum(dim=1) / w.sum(dim=1).clamp_min(1e-6)

        return sqerr, d_view, d_geom

    # ==================== Multi-View Constraint Errors ====================

    def _undistort_to_normalized(
        self,
        padded_uv: torch.Tensor,   # (G, M, 2)
        padded_cams: torch.Tensor,  # (G, M, 51)
        mask: torch.Tensor,         # (G, M)
    ) -> torch.Tensor:
        """Undistort pixel coords to homogeneous normalized camera coords.

        Returns:
            x_hom: (G, M, 3) with [x_norm, y_norm, 1] for valid views,
                   [0, 0, 1] for invalid views.
        """
        x_norm = pixel_to_camera(padded_uv, padded_cams)  # (G, M, 2)
        # Zero out invalid views to avoid NaN propagation
        x_norm = x_norm * mask.unsqueeze(-1).float()
        ones = torch.ones_like(x_norm[..., :1])
        x_hom = torch.cat([x_norm, ones], dim=-1)  # (G, M, 3)
        return x_hom

    def _to_pixel_homogeneous(
        self,
        padded_uv: torch.Tensor,   # (G, M, 2)
        padded_cams: torch.Tensor,  # (G, M, 51)
        mask: torch.Tensor,         # (G, M)
    ) -> torch.Tensor:
        """Convert pixel coords to homogeneous pixel coords.

        For Sampson / trifocal we work in pixel space
        so that the Euclidean distance interpretation of epipolar lines
        (and higher-order constraints) is correct.

        Returns:
            u_hom: (G, M, 3) with [u, v, 1] for valid views,
                   [0, 0, 1] for invalid views.
        """
        u = padded_uv * mask.unsqueeze(-1).float()
        ones = torch.ones_like(u[..., :1])
        u_hom = torch.cat([u, ones], dim=-1)  # (G, M, 3)
        return u_hom

    def _compute_epipolar_constraint(
        self,
        x_hom: torch.Tensor,    # (G, M, 3)
        R: torch.Tensor,         # (G, M, 3, 3) R_w2c
        t: torch.Tensor,         # (G, M, 3) T_w2c
        mask: torch.Tensor,      # (G, M)
        weights: torch.Tensor,   # (G, M)
    ) -> torch.Tensor:
        """Average absolute epipolar constraint |x'^T E x| over all view pairs.

        For each pair (a, b), computes the essential matrix E from the relative
        pose, then evaluates |x_b^T E x_a| in normalized camera coordinates.

        Returns: (G,) weighted average error per group.
        """
        G, M = mask.shape
        device, dtype = x_hom.device, x_hom.dtype

        total_error = torch.zeros(G, device=device, dtype=dtype)
        total_weight = torch.zeros(G, device=device, dtype=dtype)

        for a, b in combinations(range(M), 2):
            pair_valid = mask[:, a] & mask[:, b]  # (G,)
            if not pair_valid.any():
                continue

            # Essential matrix: E = [t_rel]_x @ R_rel
            R_rel = R[:, b] @ R[:, a].transpose(-1, -2)  # (G, 3, 3)
            t_rel = t[:, b] - (R_rel @ t[:, a].unsqueeze(-1)).squeeze(-1)  # (G, 3)
            E = _skew(t_rel) @ R_rel  # (G, 3, 3)

            x_a = x_hom[:, a]  # (G, 3)
            x_b = x_hom[:, b]  # (G, 3)

            # |x_b^T E x_a|
            Ex_a = (E @ x_a.unsqueeze(-1)).squeeze(-1)  # (G, 3)
            epi = (x_b * Ex_a).sum(dim=-1)  # (G,)
            error = epi.abs()

            w_pair = pair_valid.float() * weights[:, a] * weights[:, b]
            total_error = total_error + w_pair * error
            total_weight = total_weight + w_pair

        return total_error / total_weight.clamp_min(1e-6)

    def _compute_fundamental_matrix(
        self,
        R: torch.Tensor,       # (G, M, 3, 3) R_w2c
        t: torch.Tensor,       # (G, M, 3) T_w2c
        K: torch.Tensor,       # (G, M, 3, 3)
        K_inv: torch.Tensor,   # (G, M, 3, 3)
        a: int,
        b: int,
    ) -> torch.Tensor:
        """Compute fundamental matrix F for view pair (a, b).

        F = K_b^{-T} E K_a^{-1}  where E = [t_rel]_x @ R_rel.
        The Sampson error with F operates correctly in pixel space.

        Returns: F (G, 3, 3)
        """
        R_rel = R[:, b] @ R[:, a].transpose(-1, -2)  # (G, 3, 3)
        t_rel = t[:, b] - (R_rel @ t[:, a].unsqueeze(-1)).squeeze(-1)  # (G, 3)
        E = _skew(t_rel) @ R_rel  # (G, 3, 3)
        F = K_inv[:, b].transpose(-1, -2) @ E @ K_inv[:, a]  # (G, 3, 3)
        return F

    def _compute_sampson_error_constraint(
        self,
        u_hom: torch.Tensor,    # (G, M, 3) homogeneous pixel coords
        R: torch.Tensor,         # (G, M, 3, 3) R_w2c
        t: torch.Tensor,         # (G, M, 3) T_w2c
        K: torch.Tensor,         # (G, M, 3, 3)
        K_inv: torch.Tensor,     # (G, M, 3, 3)
        mask: torch.Tensor,      # (G, M)
        weights: torch.Tensor,   # (G, M)
    ) -> torch.Tensor:
        """Average Sampson error over all view pairs in pixel space.

        Uses the fundamental matrix F = K_b^{-T} E K_a^{-1} with
        homogeneous pixel coordinates so that the Sampson denominator
        correctly normalizes the geometric distance in pixels:
            sampson = (u_b^T F u_a)^2 / (l_a[0]^2 + l_a[1]^2 + l_b[0]^2 + l_b[1]^2)
        where l_a = F u_a, l_b = F^T u_b are epipolar lines in pixel space.

        Returns: (G,) weighted average Sampson error per group.
        """
        G, M = mask.shape
        device, dtype = u_hom.device, u_hom.dtype

        total_error = torch.zeros(G, device=device, dtype=dtype)
        total_weight = torch.zeros(G, device=device, dtype=dtype)

        for a, b in combinations(range(M), 2):
            pair_valid = mask[:, a] & mask[:, b]
            if not pair_valid.any():
                continue

            F = self._compute_fundamental_matrix(R, t, K, K_inv, a, b)

            u_a = u_hom[:, a]  # (G, 3)
            u_b = u_hom[:, b]  # (G, 3)

            Fu_a = (F @ u_a.unsqueeze(-1)).squeeze(-1)           # (G, 3)
            Ft_ub = (F.transpose(-1, -2) @ u_b.unsqueeze(-1)).squeeze(-1)  # (G, 3)
            epi = (u_b * Fu_a).sum(dim=-1)                       # (G,)

            # Sampson denominator: first two components of epipolar lines in pixel space
            denom = (
                Fu_a[:, :2].pow(2).sum(-1) + Ft_ub[:, :2].pow(2).sum(-1)
            ).clamp_min(1e-12)
            error = epi.pow(2) / denom

            w_pair = pair_valid.float() * weights[:, a] * weights[:, b]
            total_error = total_error + w_pair * error
            total_weight = total_weight + w_pair

        return total_error / total_weight.clamp_min(1e-6)

    def _trifocal_error_impl(
        self,
        x_hom: torch.Tensor,    # (G, M, 3) homogeneous normalized camera coords
        P_norm: torch.Tensor,    # (G, M, 3, 4) normalized projection matrices [R | t]
        mask: torch.Tensor,      # (G, M)
        weights: torch.Tensor,   # (G, M)
    ) -> torch.Tensor:
        """Average trifocal constraint error over all view triples.

        Uses normalized camera coordinates and normalized projection matrices
        P = [R | t] (no intrinsics) so that matrix entries are O(1) and
        determinants remain well-scaled.

        For each triple (a, b, c), computes the trifocal tensor T from
        P_a, P_b, P_c (3x4 each), then evaluates
        ||[x_b]_x (sum_s x_a[s] T_s) [x_c]_x||_F^2.

        Returns: (G,) weighted average trifocal error per group.
        """
        G, M = mask.shape
        device, dtype = x_hom.device, x_hom.dtype

        # Complement row indices and signs for trifocal tensor T_s^{qr}
        # T_s^{qr} = (-1)^s * det([P_b[q]; P_c[r]; P_a rows excluding row s])
        complement = [(1, 2), (0, 2), (0, 1)]
        signs = torch.tensor([1.0, -1.0, 1.0], device=device, dtype=dtype)
        sign_vec = signs.repeat_interleave(9)  # (27,)

        total_error = torch.zeros(G, device=device, dtype=dtype)
        total_weight = torch.zeros(G, device=device, dtype=dtype)

        for a, b, c in combinations(range(M), 3):
            triple_valid = mask[:, a] & mask[:, b] & mask[:, c]
            if not triple_valid.any():
                continue

            P_a = P_norm[:, a]  # (G, 3, 4)
            P_b = P_norm[:, b]
            P_c = P_norm[:, c]

            # Compute trifocal tensor: batch all 27 4x4 determinants
            mats = []
            for s in range(3):
                r1, r2 = complement[s]
                for q in range(3):
                    for r in range(3):
                        M_mat = torch.stack([
                            P_b[:, q], P_c[:, r], P_a[:, r1], P_a[:, r2]
                        ], dim=-2)  # (G, 4, 4)
                        mats.append(M_mat)

            all_mats = torch.stack(mats, dim=1)      # (G, 27, 4, 4)
            all_dets = torch.linalg.det(all_mats)     # (G, 27)
            T = (all_dets * sign_vec.unsqueeze(0)).view(G, 3, 3, 3)  # T[s, q, r]

            # Constraint: C = [x_b]_x @ (sum_s x_a[s] T_s) @ [x_c]_x = 0
            x_a = x_hom[:, a]  # (G, 3)
            x_b = x_hom[:, b]
            x_c = x_hom[:, c]

            # S = sum_s x_a_s * T_s  ->  (G, 3, 3)
            S = (x_a[:, :, None, None] * T).sum(dim=1)

            C = _skew(x_b) @ S @ _skew(x_c)  # (G, 3, 3)
            error = (C ** 2).sum(dim=(-1, -2))  # (G,)

            w_triple = triple_valid.float() * weights[:, a] * weights[:, b] * weights[:, c]
            total_error = total_error + w_triple * error
            total_weight = total_weight + w_triple

        return total_error / total_weight.clamp_min(1e-6)

    def _compute_trifocal_constraint(
        self,
        x_hom: torch.Tensor,    # (G, M, 3) homogeneous normalized camera coords
        P_norm: torch.Tensor,    # (G, M, 3, 4) normalized projection matrices [R | t]
        u_hom: torch.Tensor,    # (G, M, 3) homogeneous pixel coords
        R: torch.Tensor,         # (G, M, 3, 3)
        t: torch.Tensor,         # (G, M, 3)
        K: torch.Tensor,         # (G, M, 3, 3)
        K_inv: torch.Tensor,     # (G, M, 3, 3)
        mask: torch.Tensor,      # (G, M)
        weights: torch.Tensor,   # (G, M)
    ) -> torch.Tensor:
        """Average trifocal constraint error, with Sampson fallback for 2-view groups.

        2-view: Sampson error in pixel space (needs metric normalization).
        3+ view: Trifocal constraint in normalized camera coords (just checks == 0).

        Returns: (G,) error per group.
        """
        G, M = mask.shape
        device, dtype = x_hom.device, x_hom.dtype
        m_eff = mask.sum(dim=1)

        d_geom = torch.zeros(G, device=device, dtype=dtype)

        # 2-view groups: Sampson fallback in pixel space
        mask_2 = m_eff == 2
        if mask_2.any():
            d_geom[mask_2] = self._compute_sampson_error_constraint(
                u_hom[mask_2], R[mask_2], t[mask_2],
                K[mask_2], K_inv[mask_2],
                mask[mask_2], weights[mask_2],
            )

        # 3+ view groups: trifocal constraint in normalized coords
        mask_3plus = m_eff >= 3
        if mask_3plus.any():
            d_geom[mask_3plus] = self._trifocal_error_impl(
                x_hom[mask_3plus], P_norm[mask_3plus], mask[mask_3plus], weights[mask_3plus]
            )

        return d_geom

    # ==================== Forward ====================

    def forward(
        self,
        node_img_xys: torch.Tensor,  # (M_nodes, 3)
        global_hedge_inc: torch.Tensor,  # (2, E_inc)
        bvnj_lookup: torch.Tensor,  # (E_inc, 4)
        cam_params_vec: torch.Tensor,  # (B, V, 51)
    ):
        device, dtype = node_img_xys.device, node_img_xys.dtype
        E_inc = global_hedge_inc.shape[1]

        if E_inc == 0:
            return self._empty_result(device, dtype, global_hedge_inc.dtype, bvnj_lookup.dtype)

        V = cam_params_vec.shape[1]
        assert V == self.num_views, f"Input has {V} views but module expects {self.num_views}"

        inc_nodes = global_hedge_inc[0].long()
        inc_hids = global_hedge_inc[1].long()
        b_idx, v_idx, j_idx = bvnj_lookup[:, 0].long(), bvnj_lookup[:, 1].long(), bvnj_lookup[:, 3].long()

        H = int(inc_hids.max().item()) + 1

        # --- Group by (batch, hyperedge, joint) ---
        keys = torch.stack([b_idx, inc_hids, j_idx], dim=1)
        unique_keys, group_indices = torch.unique(keys, dim=0, return_inverse=True)
        G_all = unique_keys.shape[0]

        group_counts = torch.bincount(group_indices, minlength=G_all)
        valid_groups_mask = group_counts >= 2
        valid_group_ids = valid_groups_mask.nonzero(as_tuple=False).squeeze(1)

        if valid_group_ids.numel() == 0:
            return self._empty_result(device, dtype, global_hedge_inc.dtype, bvnj_lookup.dtype)

        G = valid_group_ids.numel()

        # --- Filter and remap indices ---
        valid_inc_mask = valid_groups_mask[group_indices]
        valid_inc_indices = valid_inc_mask.nonzero(as_tuple=False).squeeze(1)
        valid_b, valid_v = b_idx[valid_inc_indices], v_idx[valid_inc_indices]
        valid_nodes = inc_nodes[valid_inc_indices]

        new_group_idx = torch.full((G_all,), -1, device=device, dtype=torch.long)
        new_group_idx[valid_group_ids] = torch.arange(G, device=device)
        g_idx = new_group_idx[group_indices[valid_inc_indices]]

        # --- Compute slot indices ---
        pow2_v = (1 << valid_v).to(torch.long)
        group_view_mask = torch.zeros(G, dtype=torch.long, device=device)
        group_view_mask.index_add_(0, g_idx, pow2_v)

        prefix_pop = torch.zeros(G, V, dtype=torch.long, device=device)
        for v in range(V):
            prefix_pop[:, v] = self.popcount_lut[group_view_mask & ((1 << v) - 1)]
        m_idx = prefix_pop[g_idx, valid_v]

        # --- Build padded tensors ---
        M_MAX = self.num_views
        padded_weights = torch.zeros(G, M_MAX, 1, device=device, dtype=dtype)
        padded_cams = torch.zeros(G, M_MAX, CAM_PARAMS_DIM, device=device, dtype=dtype)
        padded_uv = torch.zeros(G, M_MAX, 2, device=device, dtype=dtype)
        mask = torch.zeros(G, M_MAX, device=device, dtype=torch.bool)

        padded_weights[g_idx, m_idx] = node_img_xys[valid_nodes, 2:3]
        padded_cams[g_idx, m_idx] = cam_params_vec[valid_b, valid_v]
        padded_uv[g_idx, m_idx] = node_img_xys[valid_nodes, :2]
        mask[g_idx, m_idx] = True

        # --- Compute weights (shared by all score types) ---
        weights = padded_weights.squeeze(-1).clamp_min(0.0) * mask

        if self.score_type == "reprojection":
            # --- Triangulate ---
            Xw, _ = triangulate_midpoint(
                padded_uv.transpose(0, 1),
                padded_cams.transpose(0, 1),
                padded_weights.transpose(0, 1).squeeze(-1),
            )
            Xw = Xw[..., :3]

            # --- Initial reprojection error ---
            sqerr, d_view, d_geom = self._compute_reprojection_error(Xw, padded_cams, padded_uv, weights, mask)

        elif self.score_type == "epipolar":
            # Epipolar works in normalized camera coordinates (no metric needed)
            x_hom = self._undistort_to_normalized(padded_uv, padded_cams, mask)
            R_w2c, T_w2c = get_camera_params(padded_cams, ["R_w2c", "T_w2c"])
            d_geom = self._compute_epipolar_constraint(x_hom, R_w2c, T_w2c, mask, weights)

        else:
            # --- Constraint-based score types ---
            # Extract camera parameters
            R_w2c, T_w2c, K, K_inv = get_camera_params(
                padded_cams, ["R_w2c", "T_w2c", "K", "K_inv"]
            )

            if self.score_type == "sampson":
                # Sampson needs pixel space only
                u_hom = self._to_pixel_homogeneous(padded_uv, padded_cams, mask)
                d_geom = self._compute_sampson_error_constraint(
                    u_hom, R_w2c, T_w2c, K, K_inv, mask, weights,
                )
            elif self.score_type == "trifocal":
                # Trifocal: normalized coords for 3+ views, pixel-space Sampson for 2-view
                x_hom = self._undistort_to_normalized(padded_uv, padded_cams, mask)
                u_hom = self._to_pixel_homogeneous(padded_uv, padded_cams, mask)
                P_norm = torch.cat([R_w2c, T_w2c.unsqueeze(-1)], dim=-1)  # (G, M, 3, 4)
                d_geom = self._compute_trifocal_constraint(
                    x_hom, P_norm, u_hom, R_w2c, T_w2c, K, K_inv, mask, weights,
                )

        # --- Compute cues ---
        # Count effective views
        m_eff = (weights > 0).sum(dim=1)

        # Calculate normalization factor nu
        nu = ((m_eff - 1) ** (self.num_views - 1)).clamp_min(1)

        # 1. Calculate the geometric consistency (0 to 1)
        geom_score = torch.exp(-self.lambda_reproj * d_geom / nu)

        # 2. Calculate average confidence for the group
        avg_confidence = weights.sum(dim=1) / m_eff.clamp_min(1.0)

        # 3. Combine them: Score = Geometry * Confidence
        c_all = geom_score * avg_confidence

        # Per-view cues
        if self.score_type == "reprojection":
            c_view = torch.exp(-self.lambda_reproj * d_view / nu.unsqueeze(-1))
            c_view = c_view * weights
        else:
            # No per-view error breakdown; distribute group score to each valid view
            c_view = geom_score.unsqueeze(1) * weights

        c_view = torch.where(mask, c_view, torch.zeros_like(c_view))

        hedge_inc_features = torch.zeros(E_inc, device=device, dtype=dtype)
        hedge_inc_features[valid_inc_indices] = c_view[g_idx, m_idx]

        hedge_ids = unique_keys[valid_group_ids][:, 1]
        joint_ids = unique_keys[valid_group_ids][:, 2]

        # Filter by score_joint_indices: [-1] or None means all joints
        use_all = self.score_joint_indices is None or self.score_joint_indices == [-1]
        if use_all:
            score_mask = torch.ones(hedge_ids.shape[0], device=device, dtype=torch.bool)
        else:
            allowed = torch.tensor(self.score_joint_indices, device=device, dtype=joint_ids.dtype)
            score_mask = (joint_ids.unsqueeze(1) == allowed.unsqueeze(0)).any(dim=1)

        out_hedge_features = torch.zeros(H, device=device, dtype=dtype)
        cnt = torch.zeros(H, device=device, dtype=dtype)
        out_hedge_features.index_add_(0, hedge_ids[score_mask], c_all[score_mask])
        cnt.index_add_(0, hedge_ids[score_mask], torch.ones_like(c_all[score_mask]))
        out_hedge_features = out_hedge_features / cnt.clamp_min(1.0)

        # --- Filter by threshold (only for reprojection score type) ---
        if not self._do_threshold or self.score_type != "reprojection":
            return (out_hedge_features, hedge_inc_features, global_hedge_inc, bvnj_lookup)

        hedge_d_sum = torch.zeros(H, device=device, dtype=dtype)
        hedge_d_cnt = torch.zeros(H, device=device, dtype=dtype)
        hedge_d_sum.index_add_(0, hedge_ids, d_geom)
        hedge_d_cnt.index_add_(0, hedge_ids, torch.ones_like(d_geom))

        keep_h = (hedge_d_sum / hedge_d_cnt.clamp_min(1.0)) <= self.pixel_threshold
        H_kept = int(keep_h.sum().item())

        if H_kept == 0:
            return self._empty_result(device, dtype, global_hedge_inc.dtype, bvnj_lookup.dtype)

        # --- Compact outputs ---
        new_hid = torch.full((H,), -1, device=device, dtype=torch.long)
        new_hid[keep_h] = torch.arange(H_kept, device=device)

        inc_keep = keep_h[inc_hids]
        global_hedge_inc_kept = global_hedge_inc[:, inc_keep].clone()
        global_hedge_inc_kept[1] = new_hid[global_hedge_inc_kept[1].long()]

        return (
            out_hedge_features[keep_h],
            hedge_inc_features[inc_keep],
            global_hedge_inc_kept,
            bvnj_lookup[inc_keep],
        )



class PhotometricHyperedgeCue(nn.Module):
    """Per-hyperedge cue from per-detection appearance embeddings.

    Generic over the kind of feature: pass ``reid_features``, ``dinov2_features``,
    or any other ``(B, V, N, D)`` per-detection embedding. For each hyperedge,
    gathers the per-detection features (one per linked view), computes pairwise
    distances under the chosen metric, reduces them with the chosen aggregation,
    and maps the reduced distance to a [0, 1] score via ``exp(-lam * dist)``.
    Hyperedges with fewer than two views get a score of 1.0 (the cue is
    uninformative).

    Args:
        num_views: Number of camera views (V).
        lam: Bandwidth for ``exp(-lam * dist)``.
        metric: ``"cosine"`` (1 - cos_sim on L2-normalized features) or
            ``"euclidean"`` (L2 distance in raw feature space).
        aggregation: ``"mean"`` over off-diagonal pairs, or ``"min"`` (the
            most pessimistic, bottleneck pair).
    """

    def __init__(
        self,
        num_views: int,
        lam: float = 4.0,
        metric: str = "cosine",
        aggregation: str = "mean",
    ):
        super().__init__()
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be 'cosine' or 'euclidean', got '{metric}'")
        if aggregation not in ("mean", "min"):
            raise ValueError(f"aggregation must be 'mean' or 'min', got '{aggregation}'")
        self.num_views = num_views
        self.lam = lam
        self.metric = metric
        self.aggregation = aggregation

    def compute_distance(
        self,
        features: torch.Tensor,          # (B, V, N, D)
        global_hedge_inc: torch.Tensor,  # (2, E_inc)
        bvnj_lookup: torch.Tensor,       # (E_inc, 4)
        num_hedges: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-hyperedge ``(reduced_distance, has_pair)``.

        ``reduced_distance[h]`` is the mean (or min) pairwise feature distance
        across the views in hyperedge ``h``; ``has_pair[h]`` is ``True`` iff at
        least two views were present (single-view hyperedges have undefined
        photometric distance and report 0.0 / ``has_pair=False``).

        Exposed as a public method so the pipeline's photometric prefilter can
        threshold on the raw distance directly, instead of the exp() score.
        """
        device = features.device
        dtype = features.dtype
        H = int(num_hedges)

        if H == 0 or global_hedge_inc.numel() == 0:
            zeros = torch.zeros(H, device=device, dtype=dtype)
            return zeros, torch.zeros(H, dtype=torch.bool, device=device)

        b = bvnj_lookup[:, 0].long()
        v = bvnj_lookup[:, 1].long()
        n = bvnj_lookup[:, 2].long()
        h = global_hedge_inc[1].long()

        V = self.num_views
        D = features.shape[-1]

        # Each hyperedge links at most one detection per view, so multiple
        # incidences with the same (h, v) share the same (b, n). Scattering
        # writes the same feature multiple times, which is fine.
        feat_per_inc = features[b, v, n]  # (E_inc, D)
        F = torch.zeros(H, V, D, device=device, dtype=dtype)
        mask = torch.zeros(H, V, device=device, dtype=torch.bool)
        F[h, v] = feat_per_inc
        mask[h, v] = True

        # Pairwise (V, V) distances per hyperedge.
        if self.metric == "cosine":
            feats_norm = F / F.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sim = torch.einsum("hvd,hud->hvu", feats_norm, feats_norm)
            # Clamp to [0, 2] to defend against float-precision drift (sim slightly > 1
            # for identical vectors would otherwise yield score > 1).
            dist = (1.0 - sim).clamp(min=0.0, max=2.0)
        else:
            diff = F.unsqueeze(2) - F.unsqueeze(1)  # (H, V, V, D)
            dist = diff.norm(dim=-1)

        pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1)
        eye = torch.eye(V, device=device, dtype=torch.bool)
        pair_valid = pair_valid & ~eye

        has_pair = pair_valid.flatten(1).any(dim=1)

        if self.aggregation == "mean":
            pair_count = pair_valid.sum(dim=(-1, -2)).clamp_min(1).to(dtype)
            pair_sum = (dist * pair_valid).sum(dim=(-1, -2))
            reduced = pair_sum / pair_count
        else:  # min
            dist_for_min = torch.where(pair_valid, dist, torch.full_like(dist, float("inf")))
            reduced = dist_for_min.flatten(1).min(dim=1).values
            reduced = torch.where(torch.isinf(reduced), torch.zeros_like(reduced), reduced)

        return reduced, has_pair

    def forward(
        self,
        features: torch.Tensor,          # (B, V, N, D)
        global_hedge_inc: torch.Tensor,  # (2, E_inc)
        bvnj_lookup: torch.Tensor,       # (E_inc, 4)
        num_hedges: int,
    ) -> torch.Tensor:
        H = int(num_hedges)
        if H == 0 or global_hedge_inc.numel() == 0:
            return torch.ones(H, device=features.device, dtype=features.dtype)
        reduced, has_pair = self.compute_distance(
            features, global_hedge_inc, bvnj_lookup, num_hedges,
        )
        score = torch.exp(-self.lam * reduced)
        # Single-view hyperedges have no pairwise distance and get score=1
        # (the photometric cue is uninformative for them).
        return torch.where(has_pair, score, torch.ones_like(score))

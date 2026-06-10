"""Multi-view 3D triangulation algorithms."""

from typing import Dict, Tuple

import torch

from compose.camera import camera_to_ray, get_camera_params, pixel_to_camera, world_3d_to_img_2d

__all__ = [
    "triangulate_midpoint",
    "triangulate_algebraic",
    "triangulate_final_poses_with_worst_view_dropout",
]


def triangulate_midpoint(
    img_xy: torch.Tensor,  # (V, *, 2)
    cam_params_vec: torch.Tensor,  # (V, *, 51)
    weights: torch.Tensor | None = None,  # (V, *)
    reg: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Weighted midpoint triangulation from multiple views.

    Solves A * X = b, where X is the 3D point that minimizes the
    weighted geometric error between the point and the camera rays.

    Args:
        img_xy:         (V, *, 2) observed 2D points in (distorted) image space
        cam_params_vec: (V, *, 51) camera parameters
        weights:        (V, *) per-view weights (>= 0), defaults to ones
        reg:            Regularization for numerical stability

    Returns:
        triang_xyzs_global: (*, 4) with (x, y, z, valid_flag)
        residual:           (*,) weighted geometric error
    """
    batch_shape = img_xy.shape[1:-1]
    device = img_xy.device
    dtype = img_xy.dtype

    # Undistort and convert to normalized camera coordinates
    norm_cc_xy = pixel_to_camera(img_xy, cam_params_vec)
    d_w = camera_to_ray(norm_cc_xy, cam_params_vec, normalize=True)
    C = get_camera_params(cam_params_vec, ["T_c2w"])[0]  # (V, *dims, 3)

    # Broadcast helpers
    shape_prefix = (1,) * len(batch_shape)
    I3_brd = torch.eye(3, device=device, dtype=dtype).view(shape_prefix + (3, 3))

    # Weights
    if weights is None:
        weights = torch.ones_like(img_xy[..., 0])
    W = weights.clamp_min(0.0)

    # Build A = sum_v w_v (I - d d^T)
    W_sum = W.sum(dim=0)
    A_term1 = W_sum[..., None, None] * I3_brd

    ddT = d_w.unsqueeze(-1) * d_w.unsqueeze(-2)
    A_term2 = (W[..., None, None] * ddT).sum(dim=0)

    A = A_term1 - A_term2

    # Build b = sum_v w_v (I - d d^T) C
    b_term1 = (W[..., None] * C).sum(dim=0)
    d_dot_C = (d_w * C).sum(dim=-1)
    b_term2 = ((W * d_dot_C)[..., None] * d_w).sum(dim=0)

    bvec = b_term1 - b_term2

    # Regularize & solve A X = b
    A_reg = A + reg * I3_brd

    try:
        X_triangulated = torch.linalg.solve(A_reg, bvec[..., None]).squeeze(-1)
        finite_solve = torch.isfinite(X_triangulated).all(dim=-1)
    except torch.linalg.LinAlgError:
        X_triangulated = torch.full(bvec.shape, float("nan"), device=device, dtype=dtype)
        finite_solve = torch.zeros(batch_shape, device=device, dtype=torch.bool)

    # Compute residual (weighted sum of squared distances to rays)
    X_expanded = X_triangulated.unsqueeze(0).expand_as(C)
    V_vec = X_expanded - C
    V_dot_d = (V_vec * d_w).sum(dim=-1, keepdim=True)
    projection = V_dot_d * d_w
    perpendicular = V_vec - projection
    sq_distances = (perpendicular**2).sum(dim=-1)
    residual = (W * sq_distances).sum(dim=0)

    # Validity
    tiny = torch.finfo(dtype).eps
    views_count = (W > tiny).sum(dim=0)
    valid_triangulation = (views_count >= 2) & finite_solve

    # Format output
    X_final = torch.where(valid_triangulation[..., None], X_triangulated, torch.zeros_like(X_triangulated))
    valid_f = valid_triangulation.to(dtype).unsqueeze(-1)
    triang_xyzs_global = torch.cat([X_final, valid_f], dim=-1)

    return triang_xyzs_global, residual


def triangulate_algebraic(
    img_xy: torch.Tensor,  # (V, *, 2)
    cam_params_vec: torch.Tensor,  # (V, *, 51)
    weights: torch.Tensor,  # (V, *)
) -> torch.Tensor:
    """Algebraic triangulation via Plücker least-squares in ray space.

    Stacks the per-view Plücker constraints and solves the resulting
    homogeneous system per point with a single batched SVD, then
    dehomogenizes to world coordinates.

    Args:
        img_xy:         (V, *, 2) observed 2D points in (distorted) image space.
        cam_params_vec: (V, *, 51) camera parameter vectors.
        weights:        (V, *) per-view weights (>= 0).

    Returns:
        X: (*, 3) triangulated 3D points in world coordinates.
    """
    dtype = img_xy.dtype

    V = img_xy.shape[0]
    mid_shape = img_xy.shape[1:-1]  # everything between V and the last dim
    M = img_xy[0].numel() // 2  # total number of points per view

    # Flatten middle dimensions: (V, *, 2) -> (V, M, 2)
    img_xy_flat = img_xy.reshape(V, M, 2)
    cam_params_flat = cam_params_vec.reshape(V, M, -1)
    weights_flat = weights.reshape(V, M)

    # Undistort and get rays in world coordinates
    norm_cc_xy = pixel_to_camera(img_xy_flat, cam_params_flat)  # (V, M, 2)
    d = camera_to_ray(norm_cc_xy, cam_params_flat, normalize=True)  # (V, M, 3)

    # Camera centers (for Plücker)
    C = get_camera_params(cam_params_flat, ["T_c2w"])[0]  # (V, M, 3)

    # Weights
    w_scaled = weights_flat.clamp_min(0.0).unsqueeze(-1)  # (V, M, 1)

    # Skew matrices [d]_x
    zeros = torch.zeros_like(d[..., 0])
    d_skew = torch.stack(
        [
            zeros,
            -d[..., 2],
            d[..., 1],
            d[..., 2],
            zeros,
            -d[..., 0],
            -d[..., 1],
            d[..., 0],
            zeros,
        ],
        dim=-1,
    ).view(V, M, 3, 3)  # (V, M, 3, 3)

    # Moments m = d x C
    m = torch.cross(d, C, dim=-1)  # (V, M, 3)

    # Per-view 3x4 block A_i
    A_block = torch.cat([d_skew, -m.unsqueeze(-1)], dim=-1)  # (V, M, 3, 4)
    A_block = A_block * w_scaled.unsqueeze(-1)  # (V, M, 3, 4)

    # Stack views: (V, M, 3, 4) -> (M, V, 3, 4) -> (M, 3V, 4)
    A_stacked = A_block.permute(1, 0, 2, 3)  # (M, V, 3, 4)
    A_final = A_stacked.reshape(M, V * 3, 4)  # (M, 3V, 4)

    # SVD solve: algebraic solution in homogeneous coordinates
    _, _, Vh = torch.linalg.svd(A_final, full_matrices=False)
    X_hom = Vh[..., -1, :].to(dtype)  # (M, 4)

    # Dehomogenize
    w_h = X_hom[..., 3:4]
    w_safe = torch.where(w_h.abs() < 1e-9, torch.ones_like(w_h), w_h)
    X_flat = X_hom[..., :3] / w_safe  # (M, 3)

    return X_flat.reshape(*mid_shape, 3)


def triangulate_final_poses_with_worst_view_dropout(
    keypoints_xys: torch.Tensor,
    cam_params_vec: torch.Tensor,
    match_map: Dict[Tuple[int, int], int],
    score_threshold: float = 0.3,
    min_error_threshold: float = 16.0**2,  # squared pixels: drop a view above (16 px)^2
    J: int = 15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched final 3D triangulation with worst-view dropout.

    All persons x joints are packed into (P*J, V, ...) tensors and processed
    with two batched SVD triangulations and one batched reprojection.

    Args:
        keypoints_xys:      (V, N, J, 3) — x, y, confidence score per detection.
        cam_params_vec:     (V, 51) or (1, V, 51) camera parameter vectors.
        match_map:          {(view_idx, det_idx): person_id} from ILP + Hungarian.
        score_threshold:    Minimum 2D confidence to include an observation.
        min_error_threshold: Squared pixel error above which the worst view is dropped.
        J:                  Number of joints.

    Returns:
        X_final:      (num_persons, J, 3) triangulated 3D coordinates.
        point_scores: (num_persons, J) mean confidence (0.0 if invalid).
    """
    device = keypoints_xys.device
    dtype = keypoints_xys.dtype
    V = keypoints_xys.shape[0]

    cam_V = cam_params_vec[0] if cam_params_vec.dim() == 3 else cam_params_vec
    assert cam_V.shape[0] == V

    if not match_map:
        return (
            keypoints_xys.new_zeros((0, J, 3)),
            torch.zeros((0, J), dtype=dtype, device=device),
        )

    num_persons = max(match_map.values()) + 1
    PJ = num_persons * J

    # --- Vectorized population of (PJ, V, 2) and (PJ, V) ---
    # 1. Lift the dict to flat (M,) tensors for v_idx, n_idx, p_id (one host->device transfer).
    # 2. Gather (M, J, 3) keypoints in one shot, then scatter all valid (m, j) entries
    #    into the padded buffers via a single index_put_ per buffer.
    items = list(match_map.items())
    v_arr = torch.tensor([k[0] for k, _ in items], device=device, dtype=torch.long)
    n_arr = torch.tensor([k[1] for k, _ in items], device=device, dtype=torch.long)
    p_arr = torch.tensor([p for _, p in items], device=device, dtype=torch.long)

    M = v_arr.shape[0]
    kp = keypoints_xys[v_arr, n_arr]                          # (M, J, 3)
    valid = kp[..., 2] >= score_threshold                     # (M, J)

    j_grid = torch.arange(J, device=device).unsqueeze(0).expand(M, J)
    flat_idx = p_arr.unsqueeze(1) * J + j_grid                # (M, J)
    v_grid = v_arr.unsqueeze(1).expand(M, J)                  # (M, J)

    obs_xy = torch.zeros((PJ, V, 2), device=device, dtype=dtype)
    obs_w = torch.zeros((PJ, V), device=device, dtype=dtype)

    fi = flat_idx[valid]
    vi = v_grid[valid]
    obs_xy[fi, vi] = kp[..., :2][valid]
    obs_w[fi, vi] = kp[..., 2][valid]

    cam_pj = cam_V.unsqueeze(0).expand(PJ, V, -1)  # (PJ, V, 51), no copy

    n_views = (obs_w > 0).sum(dim=1)  # (PJ,)
    valid_pj = n_views >= 2

    # Transpose to (V, PJ, ...) for triangulate_algebraic
    obs_xy_t = obs_xy.permute(1, 0, 2)
    obs_w_t = obs_w.permute(1, 0)
    cam_pj_t = cam_pj.permute(1, 0, 2)

    obs_w_t_masked = obs_w_t.clone()
    obs_w_t_masked[:, ~valid_pj] = 0.0

    # --- First triangulation (algebraic SVD) ---
    X_init = triangulate_algebraic(
        img_xy=obs_xy_t,
        cam_params_vec=cam_pj_t,
        weights=obs_w_t_masked,
    )  # (PJ, 3)

    # --- Batched reprojection for worst-view detection ---
    X_for_reproj = X_init.unsqueeze(0).unsqueeze(2)  # (1, PJ, 1, 3)
    cam_for_reproj = cam_V.unsqueeze(0)  # (1, V, 51)

    uv_reproj, _ = world_3d_to_img_2d(X_for_reproj, cam_for_reproj)
    uv_reproj = uv_reproj[0, :, :, 0, :]  # (V, PJ, 2)

    reproj_err2 = (uv_reproj - obs_xy_t).pow(2).sum(dim=-1)  # (V, PJ)
    reproj_err2[obs_w_t <= 0] = -1.0  # unobserved views can't be worst

    # --- Worst-view dropout ---
    worst_idx = reproj_err2.argmax(dim=0)  # (PJ,)
    worst_err = reproj_err2.gather(0, worst_idx.unsqueeze(0)).squeeze(0)

    obs_w_dropped = obs_w_t.clone()
    should_drop = (n_views > 2) & (worst_err >= min_error_threshold) & valid_pj

    if should_drop.any():
        pj_indices = torch.where(should_drop)[0]
        obs_w_dropped[worst_idx[should_drop], pj_indices] = 0.0

    # Revert if dropout left < 2 views
    revert = (obs_w_dropped > 0).sum(dim=0) < 2
    if revert.any():
        obs_w_dropped[:, revert] = obs_w_t[:, revert]

    obs_w_dropped[:, ~valid_pj] = 0.0

    # --- Second triangulation with dropped weights ---
    X_refined = triangulate_algebraic(
        img_xy=obs_xy_t,
        cam_params_vec=cam_pj_t,
        weights=obs_w_dropped,
    )  # (PJ, 3)

    # --- Reshape and compute scores ---
    X_final = X_refined.view(num_persons, J, 3)

    w_after = obs_w_dropped.permute(1, 0)  # (PJ, V)
    n_kept = (w_after > 0).sum(dim=1).clamp_min(1).float()
    mean_score = w_after.sum(dim=1) / n_kept
    mean_score[~valid_pj] = 0.0
    point_scores = mean_score.view(num_persons, J)

    X_final[point_scores == 0.0] = 0.0

    return X_final, point_scores

"""V-partite hypergraph construction over multi-view 2D detections.

Provides the masked enumerate-then-prune builder
(:func:`build_hyper_edges_masked`) and the hierarchical "grown" builder
(:func:`build_hyper_edges_grown`) used by the geometric reprojection cue.
Solvers that consume the resulting hypergraph live in :mod:`compose.solvers`.
"""

from itertools import combinations

import torch

from compose.camera import camera_to_ray, get_camera_params, pixel_to_camera, world_3d_to_img_2d
from compose.triangulation import triangulate_midpoint


def build_hyper_edges_masked(node_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Memory-efficient hyperedge generation that only creates incidences for
    base nodes (view, detection) with at least one valid joint.

    Avoids the O(N^V * J) memory cost of materializing the full combinatorial
    space before filtering.

    Args:
        node_mask: Boolean mask of valid nodes, shape ``(B, V, N, J)``.

    Returns:
        global_hedge_inc: ``LongTensor (2, H_inc)``
            Row 0 — compact node ids in ``[0, M-1]`` where ``M = node_mask.sum()``.
            Row 1 — compact hyperedge ids in ``[0, H-1]``.
        bvnj_lookup: ``LongTensor (H_inc, 4)``
            Columns ``(batch, view, n, joint)`` for each kept incidence.
    """
    B, V, N, J = node_mask.shape
    device = node_mask.device

    # Compact node ID offsets across batches
    mask_flat = node_mask.reshape(B, -1)
    valid_counts = mask_flat.sum(dim=1)
    node_offsets = torch.zeros(B, dtype=torch.long, device=device)
    if B > 1:
        node_offsets[1:] = torch.cumsum(valid_counts[:-1], dim=0)

    all_gnode: list[torch.Tensor] = []
    all_ghedge: list[torch.Tensor] = []
    all_bvnj: list[torch.Tensor] = []
    hedge_offset = 0

    for b in range(B):
        mask_b = node_mask[b]  # (V, N, J)

        num_valid = int(mask_b.sum().item())
        if num_valid == 0:
            continue

        # Build compact node ID map: (v, n, j) -> global compact id
        compact_ids = torch.full((V, N, J), -1, dtype=torch.long, device=device)
        vv, nn, jj = mask_b.nonzero(as_tuple=True)
        compact_ids[vv, nn, jj] = node_offsets[b] + torch.arange(num_valid, device=device)

        # Valid base nodes per view: detection indices with at least one valid joint
        has_any_joint = mask_b.any(dim=-1)  # (V, N)
        valid_base_per_view = [torch.nonzero(has_any_joint[v], as_tuple=False).view(-1) for v in range(V)]

        for k in range(2, V + 1):
            for view_combo in combinations(range(V), k):
                views = list(view_combo)
                ns_per_view = [valid_base_per_view[v] for v in views]

                # Skip if any participating view has no valid base nodes
                if any(ns.numel() == 0 for ns in ns_per_view):
                    continue

                # Cartesian product of valid base node indices across the k views
                base_combos = torch.cartesian_prod(*ns_per_view)
                if base_combos.dim() == 1:
                    base_combos = base_combos.unsqueeze(0)
                # base_combos: (C, k) — each row holds n-indices for the k views

                num_combos = base_combos.shape[0]

                for vi, v in enumerate(views):
                    ns = base_combos[:, vi]  # (C,)
                    joint_masks = mask_b[v][ns]  # (C, J)

                    combo_idx, j_idx = joint_masks.nonzero(as_tuple=True)
                    if combo_idx.numel() == 0:
                        continue

                    n_idx = ns[combo_idx]
                    node_ids = compact_ids[v, n_idx, j_idx]

                    all_gnode.append(node_ids)
                    all_ghedge.append(combo_idx.long() + hedge_offset)
                    all_bvnj.append(
                        torch.stack(
                            [
                                torch.full_like(combo_idx, b),
                                torch.full_like(combo_idx, v),
                                n_idx,
                                j_idx,
                            ],
                            dim=1,
                        )
                    )

                hedge_offset += num_combos

    if not all_gnode:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, 4), dtype=torch.long, device=device),
        )

    gnode_final = torch.cat(all_gnode)
    ghedge_final = torch.cat(all_ghedge)
    global_hedge_inc = torch.stack([gnode_final, ghedge_final], dim=0)
    bvnj_lookup = torch.cat(all_bvnj)

    return global_hedge_inc, bvnj_lookup


def augment_with_single_view_hyperedges(
    global_hedge_inc: torch.Tensor,
    bvnj_lookup: torch.Tensor,
    hedge_scores: torch.Tensor,
    node_mask: torch.Tensor,
    single_hedge_score: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Augment hyperedges with per-(view, person) hyperedges containing all visible joints.

    Args:
        global_hedge_inc: (2, E_inc) - existing hyperedge incidences
        bvnj_lookup: (E_inc, 4) - batch, view, n, joint lookup
        hedge_scores: (m,) - scores for existing hyperedges
        node_mask: (B, V, N, J) - validity mask for nodes
        single_hedge_score: score to assign to single-view hyperedges

    Returns:
        Updated global_hedge_inc, bvnj_lookup, and hedge_scores
    """
    device = node_mask.device
    mask_b = node_mask[0]  # (V, N, J) bool - assumes batch_size=1
    V_, N_, J_ = mask_b.shape

    # Build compact_id map: (v, n, j) -> node_id
    nonz = mask_b.nonzero(as_tuple=False)  # (M, 3) with columns [v, n, j]
    compact_id = torch.full((V_, N_, J_), -1, device=device, dtype=torch.long)
    compact_id[nonz[:, 0], nonz[:, 1], nonz[:, 2]] = torch.arange(nonz.shape[0], device=device)

    # Count existing hyperedges/incidences
    m_old = int(hedge_scores.shape[0])

    new_rows_node = []
    new_rows_hid = []
    new_bvnj = []

    new_hid = m_old
    for v in range(V_):
        for n in range(N_):
            # Collect all visible joints for this (v, n)
            joint_ids = compact_id[v, n, :]  # (J,)
            visible_mask = joint_ids >= 0
            if not torch.any(visible_mask):
                continue

            nodes_this_hp = joint_ids[visible_mask]

            # Add incidences
            k = int(nodes_this_hp.numel())
            new_rows_node.append(nodes_this_hp)
            new_rows_hid.append(torch.full((k,), new_hid, device=device, dtype=torch.long))

            js = torch.arange(J_, device=device)[visible_mask]
            bvnj_block = torch.stack(
                [
                    torch.zeros(k, device=device, dtype=torch.long),  # batch = 0
                    torch.full((k,), v, device=device, dtype=torch.long),
                    torch.full((k,), n, device=device, dtype=torch.long),
                    js.to(torch.long),
                ],
                dim=1,
            )
            new_bvnj.append(bvnj_block)

            new_hid += 1

    if new_rows_node:
        new_rows_node = torch.cat(new_rows_node, dim=0)
        new_rows_hid = torch.cat(new_rows_hid, dim=0)
        new_bvnj = torch.cat(new_bvnj, dim=0)

        # Concatenate to global_hedge_inc
        add_global_hedge_inc = torch.stack([new_rows_node, new_rows_hid], dim=0)
        global_hedge_inc = torch.cat([global_hedge_inc, add_global_hedge_inc], dim=1)

        # Concatenate to bvnj_lookup
        bvnj_lookup = torch.cat([bvnj_lookup, new_bvnj], dim=0)

        # Add hedge scores
        num_new_hedges = new_hid - m_old
        hedge_scores = torch.cat(
            [
                hedge_scores,
                torch.full((num_new_hedges,), single_hedge_score, device=device, dtype=hedge_scores.dtype),
            ],
            dim=0,
        )

    return global_hedge_inc, bvnj_lookup, hedge_scores


# ===========================================================================
# Lazy ("grown") hyperedge construction
# ===========================================================================
#
# The classical two-stage path -- enumerate all V-partite candidates with
# ``build_hyper_edges_masked`` then score-and-prune in ``GeometricHyperedgeCue``
# -- materialises an O(N^V) index tensor before the geometric threshold has any
# chance to fire, which OOMs on a 16 GB GPU somewhere around V = 8 with N = 10.
#
# ``build_hyper_edges_grown`` instead builds the graph one order at a time:
# start with the order-2 candidates, score them, drop those above the active
# pruning threshold, then extend each survivor to order 3 by adding one
# detection from a new view, score and prune again, and so on up to order V.
# Memory is bounded by the survivor count at each level rather than by the
# combinatorial space.


def _gather_per_candidate(
    view_combos: torch.Tensor,  # (G, k) view indices in 0..V-1
    n_combos: torch.Tensor,  # (G, k) detection indices in 0..N-1
    node_data_b: torch.Tensor,  # (V, N, J, 3)  [u, v, conf]
    node_mask_b: torch.Tensor,  # (V, N, J)
    cam_params_b: torch.Tensor,  # (V, 51)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (uv, conf, mask, cams) sliced for each candidate's k views.

    Shapes:
        uv:    (G, k, J, 2)
        conf:  (G, k, J)
        mask:  (G, k, J)
        cams:  (G, k, 51)
    """
    uv = node_data_b[view_combos, n_combos, :, :2]
    conf = node_data_b[view_combos, n_combos, :, 2]
    mask = node_mask_b[view_combos, n_combos, :]
    cams = cam_params_b[view_combos]
    return uv, conf, mask, cams


def _point_to_ray_errors(
    uv: torch.Tensor,
    weights: torch.Tensor,
    cams: torch.Tensor,
    points: torch.Tensor,
    world_to_meter_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return each forward-ray distance and the weighted RMS over views, in metres."""
    camera_vectors = cams.unsqueeze(-2)
    directions = camera_to_ray(pixel_to_camera(uv, camera_vectors), camera_vectors, normalize=True)
    (centers,) = get_camera_params(cams, ["T_c2w"])
    offset = points.unsqueeze(1) - centers.unsqueeze(-2)
    depth = (offset * directions).sum(dim=-1, keepdim=True).clamp_min(0)
    distances = torch.linalg.vector_norm(offset - depth * directions, dim=-1) * world_to_meter_scale
    valid = (weights > 0) & torch.isfinite(distances)
    distances = torch.where(valid, distances, 0)
    weights = torch.where(valid, weights, 0)
    mean_squared = (weights * distances.square()).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)
    return distances, mean_squared.sqrt()


def _score_candidates_per_joint(
    uv: torch.Tensor,  # (G, k, J, 2)
    conf: torch.Tensor,  # (G, k, J)
    mask: torch.Tensor,  # (G, k, J)
    cams: torch.Tensor,  # (G, k, 51)
    score_error_space: str,
    world_to_meter_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triangulate per-joint and compute per-(view, joint) reprojection error.

    A "joint group" is one of the (G, J) combinations of (candidate, joint
    index). Each group is triangulated from its k views using the per-joint
    confidence as the weight; views where the joint is invalid contribute zero.

    Returns:
        view_error, joint_error: residuals in the selected score space
        pixel_error: (G, J) weighted mean squared pixel error for pixel pruning
        weights: (G, k, J) view-joint weights actually used (conf masked by mask)
    """
    G, k, J = mask.shape

    # Per-(view,joint) weights -- zero out invalid joints.
    weights = conf.clamp_min(0.0) * mask  # (G, k, J)

    # Reshape to (k, G * J, 2/51) so triangulate_midpoint sees k views and
    # G*J independent points.
    uv_flat = uv.permute(1, 0, 2, 3).reshape(k, G * J, 2)
    cams_flat = cams.permute(1, 0, 2).unsqueeze(2).expand(k, G, J, 51).reshape(k, G * J, 51)
    w_flat = weights.permute(1, 0, 2).reshape(k, G * J)

    # Triangulate each (g, j) group. Views with zero weight are ignored.
    Xw, _ = triangulate_midpoint(uv_flat, cams_flat, w_flat)  # (G*J, 4)
    Xw_xyz = Xw[..., :3].reshape(G, J, 3)

    # Reproject the triangulated points to all k views and measure error.
    # world_3d_to_img_2d expects X (..., N, J, 3) and cam (..., V, 51); we
    # vectorise as batch=G, N=1, J=J, V=k. Output shape is (G, V, N, J, 2).
    X_in = Xw_xyz.unsqueeze(1)  # (G, 1, J, 3) -- treat each candidate as N=1
    uv_pred, valid = world_3d_to_img_2d(X_in, cams)
    uv_pred = uv_pred.squeeze(2)  # (G, k, J, 2)   was (G, k, 1, J, 2)
    valid = valid.squeeze(2).squeeze(-1)  # (G, k, J)      was (G, k, 1, J, 1)

    sqerr = (uv_pred - uv).pow(2).sum(dim=-1)  # (G, k, J)
    eff_mask = mask & valid  # (G, k, J)
    eff_w = weights * eff_mask  # zero out invalid

    # Per-joint geom error: weighted mean across views.
    w_sum_j = eff_w.sum(dim=1).clamp_min(1e-6)  # (G, J)
    d_geom_per_joint = (eff_w * sqerr).sum(dim=1) / w_sum_j  # (G, J)

    if score_error_space == "point_to_ray":
        view_error, joint_error = _point_to_ray_errors(uv, eff_w, cams, Xw_xyz, world_to_meter_scale)
        return view_error, joint_error, d_geom_per_joint, eff_w
    return sqerr, d_geom_per_joint, d_geom_per_joint, eff_w


def _per_candidate_geom_error(
    d_geom_per_joint: torch.Tensor,  # (G, J)
    eff_w: torch.Tensor,  # (G, k, J)
) -> torch.Tensor:
    """Average per-joint geometric error across joints with at least 2 views.

    Joints where fewer than 2 views are valid don't constrain the
    triangulation and are excluded from the per-candidate average (mirrors
    the >=2-view group filter used in ``GeometricHyperedgeCue``).
    """
    j_has_2views = (eff_w > 0).sum(dim=1) >= 2  # (G, J)
    j_count = j_has_2views.sum(dim=1).clamp_min(1)
    contributing = d_geom_per_joint * j_has_2views
    return contributing.sum(dim=1) / j_count


def _initial_candidates(
    valid_base_per_view: list[torch.Tensor],
    V: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return order-2 candidates as (view_combos (G, 2), n_combos (G, 2))."""
    view_rows: list[torch.Tensor] = []
    n_rows: list[torch.Tensor] = []
    for va, vb in combinations(range(V), 2):
        na, nb = valid_base_per_view[va], valid_base_per_view[vb]
        if na.numel() == 0 or nb.numel() == 0:
            continue
        prod = torch.cartesian_prod(na, nb)  # (na*nb, 2)
        if prod.dim() == 1:
            prod = prod.unsqueeze(0)
        n_rows.append(prod)
        view_rows.append(torch.tensor([[va, vb]], device=device).expand(prod.shape[0], 2))
    if not n_rows:
        return (
            torch.empty((0, 2), dtype=torch.long, device=device),
            torch.empty((0, 2), dtype=torch.long, device=device),
        )
    return torch.cat(view_rows, dim=0), torch.cat(n_rows, dim=0)


def _extend_one_view(
    view_combos: torch.Tensor,  # (G, k)
    n_combos: torch.Tensor,  # (G, k)
    valid_base_per_view: list[torch.Tensor],
    V: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extend each k-candidate by every (view, detection) not already in it.

    Only adds views with strictly larger index than the current maximum so
    that each (k+1)-view-set is generated exactly once (canonical ordering).
    """
    device = view_combos.device
    new_view_rows: list[torch.Tensor] = []
    new_n_rows: list[torch.Tensor] = []

    G = view_combos.shape[0]
    if G == 0:
        return view_combos.new_empty((0, view_combos.shape[1] + 1)), n_combos.new_empty((0, n_combos.shape[1] + 1))

    # Largest current view index per candidate: anchor for canonical extension.
    last_view = view_combos.max(dim=1).values  # (G,)

    for v_new in range(V):
        nb = valid_base_per_view[v_new]
        if nb.numel() == 0:
            continue
        # Only candidates whose max view < v_new can extend with v_new.
        eligible = (last_view < v_new).nonzero(as_tuple=False).view(-1)
        if eligible.numel() == 0:
            continue
        # For each eligible candidate, replicate by every n in nb.
        eg = eligible.numel()
        nb_n = nb.numel()
        ext_view = torch.cat(
            [
                view_combos[eligible].unsqueeze(1).expand(eg, nb_n, -1).reshape(eg * nb_n, -1),
                torch.full((eg * nb_n, 1), v_new, dtype=torch.long, device=device),
            ],
            dim=1,
        )
        ext_n = torch.cat(
            [
                n_combos[eligible].unsqueeze(1).expand(eg, nb_n, -1).reshape(eg * nb_n, -1),
                nb.unsqueeze(0).expand(eg, nb_n).reshape(eg * nb_n, 1),
            ],
            dim=1,
        )
        new_view_rows.append(ext_view)
        new_n_rows.append(ext_n)

    if not new_view_rows:
        return view_combos.new_empty((0, view_combos.shape[1] + 1)), n_combos.new_empty((0, n_combos.shape[1] + 1))
    return torch.cat(new_view_rows, dim=0), torch.cat(new_n_rows, dim=0)


def build_hyper_edges_grown(
    node_data: torch.Tensor,  # (B, V, N, J, 3)  [u, v, conf]
    node_mask: torch.Tensor,  # (B, V, N, J)
    cam_params: torch.Tensor,  # (B, V, 51)
    pixel_threshold: float,
    lam: float = 0.01,
    score_joint_indices: list[int] | None = None,
    score_error_space: str = "pixel",
    score_threshold: float | None = None,
    view_normalization: str = "legacy_power",
    world_to_meter_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lazy V-partite hyperedge construction with on-the-fly threshold pruning.
    """
    B, V, N, J, _ = node_data.shape
    device, dtype = node_data.device, node_data.dtype
    pruning_threshold = pixel_threshold if score_threshold is None else score_threshold
    use_all_joints = score_joint_indices is None or score_joint_indices == [-1]

    all_global_hedge_inc: list[torch.Tensor] = []
    all_bvnj_lookup: list[torch.Tensor] = []
    all_hedge_scores: list[torch.Tensor] = []
    all_hedge_inc_scores: list[torch.Tensor] = []

    # Compact node IDs are assigned over (b, v, n, j) tuples that survive the
    # node mask, in the same order as ``build_hyper_edges_masked``.
    mask_flat = node_mask.reshape(B, -1)
    valid_counts = mask_flat.sum(dim=1)
    node_offsets = torch.zeros(B, dtype=torch.long, device=device)
    if B > 1:
        node_offsets[1:] = torch.cumsum(valid_counts[:-1], dim=0)

    hedge_offset = 0

    for b in range(B):
        node_data_b = node_data[b]  # (V, N, J, 3)
        node_mask_b = node_mask[b]  # (V, N, J)
        cam_params_b = cam_params[b]  # (V, 51)

        if not node_mask_b.any():
            continue

        # Compact node ID lookup for this batch.
        compact_ids = torch.full((V, N, J), -1, dtype=torch.long, device=device)
        vv, nn, jj = node_mask_b.nonzero(as_tuple=True)
        compact_ids[vv, nn, jj] = node_offsets[b] + torch.arange(vv.numel(), device=device)

        # Base nodes per view = detections with at least one valid joint.
        has_any_joint = node_mask_b.any(dim=-1)
        valid_base_per_view = [torch.nonzero(has_any_joint[v], as_tuple=False).view(-1) for v in range(V)]

        # ---- Order 2 ----
        view_combos, n_combos = _initial_candidates(valid_base_per_view, V, device)
        if view_combos.shape[0] == 0:
            continue

        for k in range(2, V + 1):
            if view_combos.shape[0] == 0:
                break

            uv, conf, mask, cams = _gather_per_candidate(view_combos, n_combos, node_data_b, node_mask_b, cam_params_b)
            view_error, joint_error, pixel_error, eff_w = _score_candidates_per_joint(
                uv, conf, mask, cams, score_error_space, world_to_meter_scale
            )
            pruning_error = pixel_error if score_threshold is None else joint_error
            d_geom_per_cand = _per_candidate_geom_error(pruning_error, eff_w)

            if pruning_threshold >= 0:
                survivors = (d_geom_per_cand <= pruning_threshold) & torch.isfinite(d_geom_per_cand)
            else:
                survivors = torch.isfinite(d_geom_per_cand)

            keep_idx = survivors.nonzero(as_tuple=False).view(-1)
            if keep_idx.numel() == 0:
                view_combos = view_combos.new_empty((0, k))
                n_combos = n_combos.new_empty((0, k))
                continue

            # Emit incidences and scores for the surviving candidates of this order.
            view_combos_k = view_combos[keep_idx]
            n_combos_k = n_combos[keep_idx]
            view_error_k = view_error[keep_idx]  # (G_k, k, J)
            eff_w_k = eff_w[keep_idx]  # (G_k, k, J)
            mask_k = mask[keep_idx]  # (G_k, k, J)
            G_k = view_combos_k.shape[0]

            # Per-incidence: every (candidate, view, joint) where the joint is
            # valid in that view. Each incidence is a node connection.
            cand_idx, view_slot_idx, joint_idx = mask_k.nonzero(as_tuple=True)
            v_idx = view_combos_k[cand_idx, view_slot_idx]
            n_idx = n_combos_k[cand_idx, view_slot_idx]
            node_ids = compact_ids[v_idx, n_idx, joint_idx]
            hedge_ids = cand_idx + hedge_offset

            inc_pair = torch.stack([node_ids, hedge_ids], dim=0)
            bvnj = torch.stack(
                [torch.full_like(cand_idx, b), v_idx, n_idx, joint_idx],
                dim=1,
            )

            # Per-(view, joint) cue in the configured score space.
            m_eff = (eff_w_k > 0).sum(dim=1)  # (G_k, J)
            if view_normalization == "none":
                nu = torch.ones_like(m_eff, dtype=dtype)
            else:
                nu = ((m_eff - 1) ** (V - 1)).clamp_min(1).to(dtype)
            c_view_full = torch.exp(-lam * view_error_k / nu.unsqueeze(1)) * eff_w_k
            c_view_full = torch.where(mask_k, c_view_full, torch.zeros_like(c_view_full))
            c_view_inc = c_view_full[cand_idx, view_slot_idx, joint_idx]

            # Per-hyperedge cue: average c_all = c_geom_per_joint * avg_conf.
            # Restrict the joint-average to score_joint_indices.
            geom_score_per_joint = torch.exp(-lam * joint_error[keep_idx] / nu)  # (G_k, J)
            avg_conf_per_joint = eff_w_k.sum(dim=1) / m_eff.clamp_min(1.0).to(dtype)  # (G_k, J)
            c_all_per_joint = geom_score_per_joint * avg_conf_per_joint

            j_has_2views = m_eff >= 2
            if not use_all_joints:
                allowed = torch.tensor(score_joint_indices, device=device, dtype=torch.long)
                # Ignore out-of-range indices rather than clamping them to J-1.
                valid = (allowed >= 0) & (allowed < J)
                joint_mask_select = torch.zeros(J, dtype=torch.bool, device=device)
                joint_mask_select[allowed[valid]] = True
                contributing_joints = j_has_2views & joint_mask_select.unsqueeze(0)
            else:
                contributing_joints = j_has_2views
            j_count = contributing_joints.sum(dim=1).clamp_min(1).to(dtype)
            hedge_score_k = (c_all_per_joint * contributing_joints).sum(dim=1) / j_count

            all_global_hedge_inc.append(inc_pair)
            all_bvnj_lookup.append(bvnj)
            all_hedge_scores.append(hedge_score_k)
            all_hedge_inc_scores.append(c_view_inc)

            hedge_offset += G_k

            # ---- Extend to order k+1 (only if more views available) ----
            if k < V:
                view_combos, n_combos = _extend_one_view(
                    view_combos_k,
                    n_combos_k,
                    valid_base_per_view,
                    V,
                )
            else:
                view_combos = view_combos.new_empty((0, k + 1))
                n_combos = n_combos.new_empty((0, k + 1))

    if not all_global_hedge_inc:
        return (
            torch.empty((0,), dtype=dtype, device=device),
            torch.empty((0,), dtype=dtype, device=device),
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, 4), dtype=torch.long, device=device),
        )

    return (
        torch.cat(all_hedge_scores, dim=0),
        torch.cat(all_hedge_inc_scores, dim=0),
        torch.cat(all_global_hedge_inc, dim=1),
        torch.cat(all_bvnj_lookup, dim=0),
    )

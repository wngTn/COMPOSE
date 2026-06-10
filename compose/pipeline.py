"""Core per-frame processing pipeline for multi-view pose estimation.

Contains :func:`process_frame`, the orchestrator that runs every stage on a
single frame, plus the small helpers it composes (node masking, triangulation
input construction, unmatched-detection discovery).
"""

import logging
from typing import Dict, Tuple

import numpy as np
import torch

from compose.camera import world_3d_to_img_2d
from compose.config import PipelineConfig
from compose.cues import HyperedgeContext, HyperedgeCue, score_hyperedges
from compose.filtering import AnatomicalFilter
from compose.hypergraph import augment_with_single_view_hyperedges
from compose.matching import (
    hungarian_rematch_unmatched_detections,
    update_match_map_after_filtering,
)
from compose.output import (
    build_empty_frame_output,
    build_frame_output,
)
from compose.solvers import solve_hyperedge_bp_vectorized, solve_hyperedge_greedy, solve_hyperedge_ilp_single_objective
from compose.triangulation import triangulate_algebraic, triangulate_final_poses_with_worst_view_dropout

logger = logging.getLogger(__name__)

# Sequences whose subject has markedly atypical bone lengths (e.g. the toddler
# in CMU Panoptic's "ian" sequences) violate the per-skeleton anatomical priors,
# so the bone-length filter and rectifier are skipped when this substring appears
# in the sequence name.
_ATYPICAL_ANATOMY_SEQ_SUBSTR = "ian"


# ---------------------------------------------------------------------------
# Node Masks & Triangulation Input Construction
# ---------------------------------------------------------------------------


def prepare_node_masks(conf: torch.Tensor, config: PipelineConfig) -> torch.Tensor:
    """Create node mask based on confidence thresholds and validity criteria."""
    high_joint_mask = conf > config.hedge_conf_thresh
    joint_counts_high = high_joint_mask.sum(dim=-1)
    has_enough_high_joints = joint_counts_high >= 2

    if isinstance(config.root_id, int):
        root_conf_ok = conf[..., config.root_id] > config.root_min_conf
    else:
        root_conf_ok = conf[..., config.root_id].mean(-1) > config.root_min_conf

    valid_pose_mask = has_enough_high_joints & root_conf_ok
    return high_joint_mask & valid_pose_mask[..., None]


def build_triangulation_inputs(
    chosen_hedge_ids: torch.Tensor,
    global_hedge_inc: torch.Tensor,
    bvnj_lookup: torch.Tensor,
    node_img: torch.Tensor,
    node_img_masked: torch.Tensor,
    data_batch: dict,
    config: PipelineConfig,
    device: torch.device,
    m_total: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[tuple[int, int], int]]:
    """
    Build triangulation inputs from chosen hyperedges (vectorized).

    All indexing and scattering is done in tensor space; a single CPU
    transfer builds the match_map dict. ``m_total`` is the size of the
    solver's chosen_mask (i.e., the total hedge count) — passing it in
    avoids syncing on a tensor-side ``.max()`` to size the LUT.
    """
    N_tri = chosen_hedge_ids.numel()
    B, V_cur = data_batch["cam_params_vec"].shape[:2]
    assert B == 1

    J = config.J
    dtype = node_img.dtype

    # Single LUT carries both "is chosen" and "person id" (-1 = not chosen).
    # Replaces the O(E_inc * N_chosen) broadcast that materialised a bool grid.
    hedge_to_person_lut = torch.full((m_total,), -1, dtype=torch.long, device=device)
    hedge_to_person_lut[chosen_hedge_ids] = torch.arange(N_tri, device=device)

    hedge_ids_in_inc = global_hedge_inc[1].long()
    inc_person_full = hedge_to_person_lut[hedge_ids_in_inc]      # (E_inc,)
    chosen_inc_indices = torch.nonzero(inc_person_full >= 0, as_tuple=False).view(-1)

    inc_node_ids = global_hedge_inc[0, chosen_inc_indices]
    inc_bvnj = bvnj_lookup[chosen_inc_indices]
    inc_person = inc_person_full[chosen_inc_indices]

    inc_v = inc_bvnj[:, 1]
    inc_n = inc_bvnj[:, 2]
    inc_j = inc_bvnj[:, 3]

    # Build match_map with a single CPU transfer
    vn_person_cpu = torch.stack([inc_v, inc_n, inc_person], dim=1).cpu().numpy()
    solver_match_map: Dict[Tuple[int, int], int] = {}
    for row in vn_person_cpu:
        key = (int(row[0]), int(row[1]))
        if key not in solver_match_map:
            solver_match_map[key] = int(row[2])

    # Scatter masked node data into (V, N_tri, J, 3)
    node_img_xy_vnj = torch.zeros((V_cur, N_tri, J, 3), device=device, dtype=dtype)
    weights_vnj = torch.zeros((V_cur, N_tri, J), device=device, dtype=dtype)

    masked_data = node_img_masked[inc_node_ids]
    node_img_xy_vnj[inc_v, inc_person, inc_j] = masked_data
    weights_vnj[inc_v, inc_person, inc_j] = masked_data[:, 2].clamp_min(0.0)

    # Override with full keypoints for matched detections
    keypoints_xys = data_batch["keypoints_xys"][0].to(device=device, dtype=dtype, non_blocking=True)

    match_keys = list(solver_match_map.keys())
    if match_keys:
        match_v = torch.tensor([k[0] for k in match_keys], device=device, dtype=torch.long)
        match_n = torch.tensor([k[1] for k in match_keys], device=device, dtype=torch.long)
        match_p = torch.tensor([solver_match_map[k] for k in match_keys], device=device, dtype=torch.long)

        matched_kpts = keypoints_xys[match_v, match_n]  # (M, J, 3)
        matched_conf = matched_kpts[:, :, 2]  # (M, J)
        conf_mask = matched_conf >= config.triangulation_threshold

        matched_node_img = node_img[0, match_v, match_n]  # (M, J, 3)

        num_matches = match_v.shape[0]
        j_range = torch.arange(J, device=device).unsqueeze(0).expand(num_matches, J)
        v_exp = match_v.unsqueeze(1).expand(num_matches, J)
        p_exp = match_p.unsqueeze(1).expand(num_matches, J)

        node_img_xy_vnj[v_exp[conf_mask], p_exp[conf_mask], j_range[conf_mask]] = matched_node_img[conf_mask]
        weights_vnj[v_exp[conf_mask], p_exp[conf_mask], j_range[conf_mask]] = matched_conf[conf_mask]

    cam_params_vec = data_batch["cam_params_vec"].to(device=device, dtype=dtype, non_blocking=True)
    cam_params_vnj = cam_params_vec[0, :, None, None, :].expand(V_cur, N_tri, J, -1)

    return node_img_xy_vnj, weights_vnj, cam_params_vnj, solver_match_map


# ---------------------------------------------------------------------------
# Unmatched Detection Discovery
# ---------------------------------------------------------------------------


def find_unmatched_detections(
    all_keypoints_np: np.ndarray,
    match_map: dict[tuple[int, int], int],
    confidence_threshold: float,
) -> list[tuple[int, int]]:
    """Find all 2D detections not matched to any 3D person."""
    V_det, N_det = all_keypoints_np.shape[:2]
    unmatched: list[tuple[int, int]] = []

    for v_idx in range(V_det):
        for n_idx in range(N_det):
            key = (v_idx, n_idx)
            if key in match_map:
                continue
            if np.any(all_keypoints_np[v_idx, n_idx, :, 2] > confidence_threshold):
                unmatched.append(key)

    return unmatched


# ---------------------------------------------------------------------------
# Frame Processing
# ---------------------------------------------------------------------------


def process_frame(
    data_batch: dict,
    cues: list[HyperedgeCue],
    anatomical_filter: AnatomicalFilter,
    config: PipelineConfig,
    device: torch.device,
) -> tuple[np.ndarray, dict, dict[tuple[int, int], int], dict[tuple[int, int], int], np.ndarray]:
    """
    Process a single frame through the full pipeline.

    Returns:
        prediction:          (N_final, J, 4) array with [x, y, z, score].
        frame_output:        Dictionary with 2D and 3D pose data.
        solver_match_map:       {(view_idx, det_idx): person_id} from the matching solver.
        hungarian_matches:   Matches from Hungarian rematching.
        weights_filtered:    (V, N_final, J) weight array.
    """
    frame = data_batch["frame"][0]
    seq_name = data_batch["sequence"][0]

    cam_params_vec = data_batch["cam_params_vec"].to(device, non_blocking=True)
    node_img = data_batch["keypoints_xys"].to(device, non_blocking=True)  # (B, V, N, J, D)
    conf = node_img[..., -1]  # (B, V, N, J)

    all_keypoints_np = data_batch["keypoints_xys"].squeeze(0).cpu().numpy()
    V_det, N_det = all_keypoints_np.shape[:2]

    # === Step 1 + 2: Hyperedge construction + scoring via the cue chain. ===
    # The first cue (a graph builder, typically GeometricCue) constructs the
    # hypergraph; subsequent cues refine scores and / or apply prefilters.
    # See compose/cues/__init__.py for the strategy interface.
    node_mask = prepare_node_masks(conf, config)
    node_img_masked = node_img[node_mask]  # used downstream by build_triangulation_inputs

    feature_tensors = {
        key: data_batch[key].to(device=device, dtype=node_img.dtype, non_blocking=True)
        for key in data_batch
        if key.endswith("_features") and isinstance(data_batch[key], torch.Tensor)
    }
    ctx = HyperedgeContext(
        node_data=node_img,
        node_mask=node_mask,
        cam_params=cam_params_vec,
        feature_tensors=feature_tensors,
        device=device,
    )
    cue_result = score_hyperedges(cues, ctx)
    hedge_scores = cue_result.hedge_scores
    global_hedge_idx = cue_result.global_hedge_inc
    bvnj_lookup = cue_result.bvnj_lookup

    # Early exit: no valid hyperedges
    if hedge_scores.numel() == 0:
        logger.warning(f"Frame {frame.item()}: No hyperedges found, returning empty prediction.")
        empty_pred = np.zeros((0, config.J, 4), dtype=np.float32)
        empty_labels = build_empty_frame_output(config.cameras, config.J)
        empty_weights = np.zeros((len(config.cameras), 0, config.J), dtype=np.float32)
        return empty_pred, empty_labels, {}, {}, empty_weights

    # Augment with single-view hyperedges
    global_hedge_idx, bvnj_lookup, hedge_scores = augment_with_single_view_hyperedges(
        global_hedge_idx,
        bvnj_lookup,
        hedge_scores,
        node_mask,
        config.single_hedge_score,
    )

    # === Step 3: Correspondence Matching ===
    if config.matching_solver.lower() == "bp":
        chosen_mask, _, bp_info = solve_hyperedge_bp_vectorized(
            global_hedge_idx,
            hedge_scores,
            lam=config.lam,
            max_iters=config.bp_max_iters,
            damping=config.bp_damping,
            convergence_tol=config.bp_convergence_tol,
            extraction=config.bp_extraction,
            threshold=config.bp_threshold,
            temperature=config.bp_temperature,
            gpu_extraction=config.bp_gpu_extraction,
            max_product=config.bp_max_product,
        )
        logger.debug(
            f"BP info: converged={bp_info['converged']}, n_iters={bp_info['n_iters']}, "
            f"inference={bp_info.get('inference', 'sum_product')}"
        )
    elif config.matching_solver.lower() == "ilp":
        chosen_mask, _, ilp_info = solve_hyperedge_ilp_single_objective(global_hedge_idx, hedge_scores, config.lam)
    elif config.matching_solver.lower() == "greedy":
        chosen_mask, _, greedy_info = solve_hyperedge_greedy(
            global_hedge_idx, hedge_scores, config.lam, bvnj_lookup=bvnj_lookup,
        )
    else:
        raise ValueError(
            f"Unknown matching_solver='{config.matching_solver}'. "
            f"Expected one of: 'ilp', 'bp', 'greedy'."
        )

    chosen_hedge_ids = torch.nonzero(chosen_mask, as_tuple=False).view(-1)
    N_hat = chosen_hedge_ids.numel()

    if N_hat == 0:
        logger.warning(f"Frame {frame.item()}: No hyperedges chosen by {config.matching_solver.upper()}, returning empty prediction.")
        empty_pred = np.zeros((0, config.J, 4), dtype=np.float32)
        empty_labels = build_empty_frame_output(config.cameras, config.J)
        empty_weights = np.zeros((len(config.cameras), 0, config.J), dtype=np.float32)
        return empty_pred, empty_labels, {}, {}, empty_weights

    # Extract per-person beliefs for use as AP certainty score
    if config.matching_solver.lower() == "bp":
        person_beliefs = bp_info['beliefs'][chosen_hedge_ids]
    elif config.matching_solver.lower() == "ilp":
        person_beliefs = ilp_info['beliefs'][chosen_hedge_ids]
    elif config.matching_solver.lower() == "greedy":
        person_beliefs = greedy_info['beliefs'][chosen_hedge_ids]
    else:
        person_beliefs = None

    # === Step 4: Initial Triangulation (GPU) ===
    img_xy_vnj, weights_vnj, cam_params_vnj, solver_match_map = build_triangulation_inputs(
        chosen_hedge_ids,
        global_hedge_idx,
        bvnj_lookup,
        node_img,
        node_img_masked,
        data_batch,
        config,
        device,
        m_total=int(chosen_mask.shape[0]),
    )

    triang_xyz_initial = triangulate_algebraic(
        img_xy=img_xy_vnj[..., :2],
        cam_params_vec=cam_params_vnj,
        weights=weights_vnj,
    )

    # Compute joint validity and mean confidence
    view_counts = (weights_vnj > 0).sum(0)  # (N_hat, J)
    valid_joints = view_counts >= 2
    mean_conf = weights_vnj.sum(0) / view_counts.clamp_min(1)
    triang_s = valid_joints.unsqueeze(-1).float() * mean_conf.unsqueeze(-1)

    # Drop poses whose triangulated bone lengths fall far outside the
    # per-skeleton priors loaded by ``AnatomicalFilter``.
    if _ATYPICAL_ANATOMY_SEQ_SUBSTR in seq_name:
        limb_valid_mask = torch.ones((N_hat,), dtype=torch.bool, device=device)
    else:
        limb_valid_mask, _ = anatomical_filter(triang_xyz_initial, triang_s)

    if not torch.all(limb_valid_mask):
        n_filtered = (~limb_valid_mask).sum().item()
        logger.info(f"Frame {frame.item()}: dropping {n_filtered} pose(s) with implausible bone lengths")

        solver_match_map, _ = update_match_map_after_filtering(solver_match_map, limb_valid_mask)
        triang_xyz_initial = triang_xyz_initial[limb_valid_mask]
        triang_s = triang_s[limb_valid_mask]
        weights_vnj = weights_vnj[:, limb_valid_mask, :]
        N_hat = limb_valid_mask.sum().item()
        if person_beliefs is not None:
            person_beliefs = person_beliefs[limb_valid_mask]

    # === Step 5: Hungarian Re-matching of Unmatched Detections ===
    hungarian_matches: dict[tuple[int, int], int] = {}
    if N_hat > 0:
        unmatched_detections = find_unmatched_detections(
            all_keypoints_np,
            solver_match_map,
            config.confidence_threshold,
        )

        if unmatched_detections:
            cam_params_btv = cam_params_vec.unsqueeze(1)
            proj_uv, _ = world_3d_to_img_2d(triang_xyz_initial, cam_params_btv)
            proj_uv_np = proj_uv[0, 0].detach().cpu().numpy()
            valid_3d_np = triang_s.detach().cpu().numpy()[..., 0]

            hungarian_matches = hungarian_rematch_unmatched_detections(
                unmatched_detections,
                solver_match_map,
                all_keypoints_np,
                proj_uv_np,
                valid_3d_np,
                int(N_hat),
                config.confidence_threshold,
            )

    # === Step 6: Final Triangulation with Worst-View Dropout (GPU) ===
    all_matches_final = {**solver_match_map, **hungarian_matches}

    if N_hat > 0:
        keypoints_xys = data_batch["keypoints_xys"][0].to(device, non_blocking=True)
        cam_params_vec_single = data_batch["cam_params_vec"][0].to(device, non_blocking=True)

        # Final triangulation reuses the geometric cue's pixel_threshold as the
        # worst-view-dropout error cap. (The two are conceptually distinct but
        # numerically tied -- both encode "how much reprojection error is
        # tolerable" in the same units.)
        worst_view_drop_thresh = float(getattr(cues[0], "pixel_threshold", 1024.0))
        triang_xyz_final, triang_s_final = triangulate_final_poses_with_worst_view_dropout(
            keypoints_xys=keypoints_xys,
            cam_params_vec=cam_params_vec_single,
            match_map=all_matches_final,
            score_threshold=config.triangulation_threshold,
            min_error_threshold=worst_view_drop_thresh,
            J=config.J,
        )

        # Filter out persons with no valid joints
        triang_valid_final = triang_s_final.sum(-1) != 0
        triang_xyz_final = triang_xyz_final[triang_valid_final]
        triang_s_final = triang_s_final[triang_valid_final].unsqueeze(-1).float()
        N_final = int(triang_valid_final.sum())

        # Use probability of matching
        if person_beliefs is not None and N_final > 0:
            # Hungarian re-matching reuses existing person ids in range(N_hat), so it
            # never extends the person count beyond person_beliefs.
            assert triang_valid_final.shape[0] <= person_beliefs.shape[0]

            bp_scores = person_beliefs[triang_valid_final]  # (N_final,)
            valid_joint_mask = triang_s_final > 0  # (N_final, J, 1)

            # Compute mean 2D confidence per person (ignoring invalid joints)
            conf_values = triang_s_final.squeeze(-1)  # (N_final, J)
            valid_j = valid_joint_mask.squeeze(-1)  # (N_final, J)
            n_valid = valid_j.sum(dim=1).clamp_min(1).float()  # (N_final,)
            mean_2d_conf = (conf_values * valid_j.float()).sum(dim=1) / n_valid  # (N_final,)

            # Geometric mean of mean 2D confidence and person beliefs
            combined_scores = (mean_2d_conf * bp_scores).sqrt()  # (N_final,)

            triang_s_final = torch.where(
                valid_joint_mask,
                combined_scores.view(-1, 1, 1).expand_as(triang_s_final),
                triang_s_final,
            )

        # Snap surviving bone lengths back into their per-skeleton priors
        # (skip for atypical-anatomy sequences, whose priors don't fit).
        if N_final > 0 and _ATYPICAL_ANATOMY_SEQ_SUBSTR not in seq_name:
            triang_xyz_final = anatomical_filter.rectify(triang_xyz_final)

        # Remap person IDs after filtering
        valid_indices = torch.nonzero(triang_valid_final, as_tuple=False).view(-1).tolist()
        old_to_new_id = {old_id: new_id for new_id, old_id in enumerate(valid_indices)}

        all_matches_final = {k: old_to_new_id[p] for k, p in all_matches_final.items() if p in old_to_new_id}
        solver_match_map = {k: old_to_new_id[p] for k, p in solver_match_map.items() if p in old_to_new_id}
        hungarian_matches = {k: old_to_new_id[p] for k, p in hungarian_matches.items() if p in old_to_new_id}

        # Rebuild final weights (vectorized index_put_).
        weights_vnj_final = torch.zeros((V_det, N_final, config.J), device=device, dtype=keypoints_xys.dtype)
        if all_matches_final:
            keys = list(all_matches_final.items())
            v_t = torch.tensor([k[0] for k, _ in keys], device=device, dtype=torch.long)
            n_t = torch.tensor([k[1] for k, _ in keys], device=device, dtype=torch.long)
            p_t = torch.tensor([p for _, p in keys], device=device, dtype=torch.long)
            weights_vnj_final[v_t, p_t] = keypoints_xys[v_t, n_t, :, 2]
    else:
        triang_xyz_final = torch.zeros((0, config.J, 3), device=device)
        triang_s_final = torch.zeros((0, config.J, 1), device=device)
        weights_vnj_final = torch.zeros((V_det, 0, config.J), device=device)
        N_final = 0

    # --- Build output prediction array ---
    pred_with_scores = torch.zeros(N_final, config.J, 4, device=device, dtype=triang_xyz_final.dtype)
    if N_final > 0:
        pred_with_scores[:, :, :3] = triang_xyz_final
        pred_with_scores[:, :, 3:4] = triang_s_final

    prediction = pred_with_scores.detach().cpu().numpy()
    person_bbox = data_batch["bbox_xywhs"].squeeze(0).cpu().numpy()

    frame_output = build_frame_output(
        config.cameras,
        all_keypoints_np,
        person_bbox,
        all_matches_final,
        prediction,
        all_keypoints_np.shape[1],
        config.J,
        config.confidence_threshold,
    )

    return (
        prediction,
        frame_output,
        solver_match_map,
        hungarian_matches,
        weights_vnj_final.detach().cpu().numpy(),
    )



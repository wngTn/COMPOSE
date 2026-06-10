"""Matching utilities for associating 2D detections with 3D poses."""

import torch
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

# Pixel-distance cap for accepting a Hungarian re-association.
_HUNGARIAN_COST_THRESHOLD = 96.0


def hungarian_rematch_unmatched_detections(
    unmatched_detections: list[tuple[int, int]],
    ilp_match_map: dict[tuple[int, int], int],
    all_keypoints: np.ndarray,
    proj_uv_np: np.ndarray,
    valid_3d_np: np.ndarray,
    N_tri: int,
    confidence_threshold: float = 0.3,
    cost_threshold: float = _HUNGARIAN_COST_THRESHOLD,
) -> dict[tuple[int, int], int]:
    """
    Match unmatched 2D detections to available 3D people using Hungarian algorithm.

    Args:
        unmatched_detections: List of (view_idx, n_idx) tuples for unmatched detections
        ilp_match_map: Existing matches from ILP (to determine which 3D people are already matched)
        all_keypoints: (V, N, J, 3) - all 2D keypoints [x, y, conf]
        proj_uv_np: (V, P, J, 2) - reprojected 3D keypoints
        valid_3d_np: (P, J) - validity mask for 3D keypoints
        N_tri: Number of 3D people
        confidence_threshold: Minimum confidence for 2D keypoints
        cost_threshold: Maximum cost to accept a match

    Returns:
        Dictionary mapping (view_idx, n_idx) to person_id for new matches
    """
    if len(unmatched_detections) == 0 or N_tri == 0:
        return {}

    # Group unmatched detections by view
    unmatched_by_view = defaultdict(list)
    for v_idx, n_idx in unmatched_detections:
        unmatched_by_view[v_idx].append(n_idx)

    hungarian_matches = {}

    # For each view, run Hungarian matching
    for v_idx, n_indices in unmatched_by_view.items():
        # Find which 3D people are already matched in this view
        already_matched = set()
        for key, person_id in ilp_match_map.items():
            if key[0] == v_idx:
                already_matched.add(person_id)

        available_persons = [p for p in range(N_tri) if p not in already_matched]

        if len(available_persons) == 0:
            continue

        num_unmatched = len(n_indices)
        num_available = len(available_persons)
        cost_matrix = np.full((num_unmatched, num_available), 1e9)

        for row_idx, n_idx in enumerate(n_indices):
            person_kps = all_keypoints[v_idx, n_idx]
            pts_2d = person_kps[:, :2]
            valid_2d_mask = person_kps[:, 2] > confidence_threshold

            for col_idx, person_id in enumerate(available_persons):
                reproj_kps = proj_uv_np[v_idx, person_id]
                valid_3d_mask = valid_3d_np[person_id] > 0.5

                common_mask = valid_2d_mask & valid_3d_mask

                if np.sum(common_mask) == 0:
                    continue

                pts_2d_common = pts_2d[common_mask]
                pts_reproj_common = reproj_kps[common_mask]

                distances = np.linalg.norm(pts_2d_common - pts_reproj_common, axis=1)
                avg_dist = distances.mean()
                cost_matrix[row_idx, col_idx] = avg_dist

        # Run Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Store matches (only if cost is reasonable)
        for row_idx, col_idx in zip(row_ind, col_ind):
            if cost_matrix[row_idx, col_idx] < cost_threshold:
                n_idx = n_indices[row_idx]
                person_id = available_persons[col_idx]
                hungarian_matches[(v_idx, n_idx)] = person_id

    return hungarian_matches


def update_match_map_after_filtering(
    ilp_match_map: dict[tuple[int, int], int],
    limb_valid_mask: np.ndarray | torch.Tensor,
) -> tuple[dict[tuple[int, int], int], list[tuple[int, int]]]:
    """
    Update match map after filtering out poses with invalid limb lengths.

    Args:
        ilp_match_map: Current match map
        limb_valid_mask: (N_tri,) boolean mask - True for valid poses

    Returns:
        new_match_map: Updated match map
        unmatched_detections: List of newly unmatched (view_idx, n_idx) tuples
    """
    if isinstance(limb_valid_mask, np.ndarray):
        limb_valid_mask = torch.from_numpy(limb_valid_mask)

    N_tri = limb_valid_mask.shape[0]

    # Build mapping from old person_id to new person_id (or -1 if filtered)
    old_to_new_person_id = torch.full((N_tri,), -1, dtype=torch.long)
    old_to_new_person_id[limb_valid_mask] = torch.arange(limb_valid_mask.sum())

    new_ilp_match_map = {}
    unmatched_detections = []

    for key, old_person_id in ilp_match_map.items():
        new_person_id = old_to_new_person_id[old_person_id].item()
        if new_person_id >= 0:
            new_ilp_match_map[key] = new_person_id
        else:
            unmatched_detections.append(key)

    return new_ilp_match_map, unmatched_detections

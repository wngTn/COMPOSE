"""
Standalone evaluation script for estimated poses.

Loads a poses pickle file and evaluates against ground truth.

Optionally visualizes ground truth and prediction reprojections in multi-view images.

Usage:
    python tools/evaluate.py --run_dir <run_dir>
    python tools/evaluate.py --run_dir <run_dir> --visualize
"""

import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from compose.camera import world_3d_to_img_2d
from compose.config import sequence_slug
from compose.data import get_frame_cameras, get_image_path
from compose.visualization import (
    add_frame_info_to_image,
    aggregate_multiview_images,
    get_color_palette,
    save_image,
)

# PCP evaluation limbs (same as in ShelfDataset.evaluate)
PCP_LIMBS = [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8], [9, 10], [10, 11], [12, 13]]


def load_poses(pkl_path: Path) -> dict:
    """Load estimated poses from pickle file."""
    print(f"Loading poses from: {pkl_path}")

    if not pkl_path.exists():
        raise FileNotFoundError(f"Pickle file not found: {pkl_path}")

    with open(pkl_path, "rb") as f:
        pose_data = pickle.load(f)

    print(f"Loaded poses for {len(pose_data)} sequences")

    total_frames = 0
    total_poses = 0
    for seq_name, seq_data in pose_data.items():
        n_frames = len(seq_data)
        n_poses = sum(len(frame_data["3D"]["person_ids"]) for frame_data in seq_data.values())
        total_frames += n_frames
        total_poses += n_poses
        print(f"  {seq_name}: {n_frames} frames, {n_poses} poses")

    print(f"Total: {total_frames} frames, {total_poses} poses")

    return pose_data


def convert_to_predictions_list(pose_data: dict, dataset) -> list[np.ndarray]:
    """Convert pose data dictionary to predictions list format."""
    predictions = []

    print("\nConverting poses to predictions format...")

    for idx in range(len(dataset)):
        data_item = dataset[idx]
        seq_name = data_item["sequence"]
        frame_num = int(data_item["frame"])

        if seq_name in pose_data and frame_num in pose_data[seq_name]:
            frame_data = pose_data[seq_name][frame_num]
            predictions_frame = frame_data["3D"]["triangulated_keypoints_xyzs"]  # (N, J, 4)

            predictions.append(predictions_frame)
        else:
            predictions.append(np.zeros((0, dataset.J, 4), dtype=np.float32))

    print(f"Converted {len(predictions)} frames")

    return predictions


def load_multiview_images(
    dataset_name: str,
    dataset_path: Path,
    seq_name: str,
    frame_num: int,
    cameras: list,
    dataset=None,
) -> np.ndarray:
    """Load multi-view images for a frame."""
    mv_images = []
    for cam in cameras:
        img_path = get_image_path(dataset_name, dataset_path, seq_name, cam, frame_num)
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        mv_images.append(img)

    if dataset is not None:
        mv_images = dataset.prepare_visualization_images(mv_images, seq_name, cameras)
    return np.array(mv_images)


def get_dataset_limbs(dataset_name: str) -> list:
    """Get limb definitions for a dataset (from the shared JOINT_CONVENTIONS)."""
    from compose.skeleton import JOINT_CONVENTIONS

    return JOINT_CONVENTIONS.get(dataset_name, [])


def hungarian_match_gt_to_pred(
    gt_poses_3d: np.ndarray,  # (N_gt, J, 3)
    pred_poses_3d: np.ndarray,  # (N_pred, J, 3)
    max_distance: float = 500.0,  # in the pose coordinate units
) -> dict[int, int]:
    """
    Match GT poses to predictions using Hungarian algorithm based on MPJPE.

    Returns:
        Dictionary mapping gt_idx -> pred_idx for matched pairs.
        Unmatched GT/predictions are not included.
    """
    N_gt = gt_poses_3d.shape[0]
    N_pred = pred_poses_3d.shape[0]

    if N_gt == 0 or N_pred == 0:
        return {}

    # Compute MPJPE cost matrix (N_gt x N_pred)
    cost_matrix = np.zeros((N_gt, N_pred), dtype=np.float32)
    for gt_idx in range(N_gt):
        gt_pose = gt_poses_3d[gt_idx]
        visible = gt_pose[:, 3] > 0.1 if gt_pose.shape[-1] == 4 else slice(None)
        for pred_idx in range(N_pred):
            errors = np.linalg.norm(gt_pose[visible, :3] - pred_poses_3d[pred_idx][visible, :3], axis=-1)
            cost_matrix[gt_idx, pred_idx] = errors.mean() if errors.size else max_distance

    # Hungarian algorithm
    gt_indices, pred_indices = linear_sum_assignment(cost_matrix)

    # Filter matches by max distance threshold
    matches = {}
    for gt_idx, pred_idx in zip(gt_indices, pred_indices):
        if cost_matrix[gt_idx, pred_idx] < max_distance:
            matches[int(gt_idx)] = int(pred_idx)

    return matches


def compute_pcp_for_person(
    gt_pose: np.ndarray,  # (J, 3)
    pred_pose: np.ndarray,  # (J, 3)
    alpha: float = 0.5,
) -> tuple[float, list[bool], float]:
    """
    Compute PCP (Percentage of Correct Parts) for a single person.

    Returns:
        pcp: Overall PCP score (0-100)
        limb_correct: List of booleans for each limb
        mpjpe: Mean per-joint position error in mm
    """
    limb_correct = []

    for j1, j2 in PCP_LIMBS:
        error_s = np.linalg.norm(pred_pose[j1, :3] - gt_pose[j1, :3])
        error_e = np.linalg.norm(pred_pose[j2, :3] - gt_pose[j2, :3])
        limb_length = np.linalg.norm(gt_pose[j1, :3] - gt_pose[j2, :3])

        is_correct = (error_s + error_e) / 2.0 <= alpha * limb_length
        limb_correct.append(is_correct)

    # Add torso check (mid-hip to head_bottom)
    pred_hip = (pred_pose[2, :3] + pred_pose[3, :3]) / 2.0
    gt_hip = (gt_pose[2, :3] + gt_pose[3, :3]) / 2.0
    error_s = np.linalg.norm(pred_hip - gt_hip)
    error_e = np.linalg.norm(pred_pose[12, :3] - gt_pose[12, :3])
    limb_length = np.linalg.norm(gt_hip - gt_pose[12, :3])
    torso_correct = (error_s + error_e) / 2.0 <= alpha * limb_length
    limb_correct.append(torso_correct)

    pcp = 100.0 * sum(limb_correct) / len(limb_correct)
    mpjpe = np.mean(np.linalg.norm(pred_pose[:, :3] - gt_pose[:, :3], axis=-1))

    return pcp, limb_correct, mpjpe


def compute_frame_metrics(
    gt_poses_3d: np.ndarray,  # (N_gt, J, 3)
    pred_poses_3d: np.ndarray,  # (N_pred, J, 3) - already converted to dataset format
    gt_person_ids: np.ndarray,
    gt_to_pred_match: dict[int, int],
) -> dict:
    """
    Compute per-frame metrics for all matched GT-prediction pairs.

    Returns:
        Dictionary with metrics per person and frame summary.
    """
    metrics = {
        "per_person": {},  # gt_idx -> {person_id, pcp, mpjpe, limb_correct, matched}
        "frame_pcp": 0.0,
        "frame_mpjpe": 0.0,
        "n_gt": len(gt_person_ids),
        "n_pred": pred_poses_3d.shape[0] if pred_poses_3d.shape[0] > 0 else 0,
        "n_matched": len(gt_to_pred_match),
    }

    if len(gt_person_ids) == 0:
        return metrics

    total_pcp = 0.0
    total_mpjpe = 0.0
    n_evaluated = 0

    for gt_idx, person_id in enumerate(gt_person_ids):
        person_id = int(person_id)

        if gt_idx in gt_to_pred_match:
            pred_idx = gt_to_pred_match[gt_idx]
            pcp, limb_correct, mpjpe = compute_pcp_for_person(gt_poses_3d[gt_idx], pred_poses_3d[pred_idx])
            metrics["per_person"][gt_idx] = {
                "person_id": person_id,
                "pcp": pcp,
                "mpjpe": mpjpe,
                "limb_correct": limb_correct,
                "matched": True,
                "pred_idx": pred_idx,
            }
            total_pcp += pcp
            total_mpjpe += mpjpe
            n_evaluated += 1
        else:
            # Unmatched GT
            metrics["per_person"][gt_idx] = {
                "person_id": person_id,
                "pcp": 0.0,
                "mpjpe": float("inf"),
                "limb_correct": [False] * 10,
                "matched": False,
                "pred_idx": None,
            }

    if n_evaluated > 0:
        metrics["frame_pcp"] = total_pcp / n_evaluated
        metrics["frame_mpjpe"] = total_mpjpe / n_evaluated

    return metrics


def draw_metrics_panel(
    img: np.ndarray,
    metrics: dict,
    palette_bgr: list,
    panel_width: int = 320,
) -> np.ndarray:
    """
    Draw a metrics panel on the right side of the image.

    Returns:
        Image with metrics panel added.
    """
    h, w = img.shape[:2]

    # Create panel
    panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
    panel[:] = (40, 40, 40)  # Dark gray background

    # Fonts and colors
    font = cv2.FONT_HERSHEY_SIMPLEX
    white = (255, 255, 255)
    gray = (180, 180, 180)
    green = (0, 220, 0)
    red = (0, 0, 220)
    yellow = (0, 220, 220)

    y_offset = 30
    line_height = 28
    small_line_height = 22

    # Title
    cv2.putText(panel, "Frame Metrics", (10, y_offset), font, 0.7, white, 2, cv2.LINE_AA)
    y_offset += line_height + 5

    # Separator line
    cv2.line(panel, (10, y_offset), (panel_width - 10, y_offset), gray, 1)
    y_offset += 15

    # Frame summary
    n_gt = metrics["n_gt"]
    n_pred = metrics["n_pred"]
    n_matched = metrics["n_matched"]
    frame_pcp = metrics["frame_pcp"]
    frame_mpjpe = metrics["frame_mpjpe"]

    cv2.putText(
        panel, f"GT: {n_gt}  Pred: {n_pred}  Match: {n_matched}", (10, y_offset), font, 0.5, gray, 1, cv2.LINE_AA
    )
    y_offset += small_line_height

    # Frame average PCP with color coding
    pcp_color = green if frame_pcp >= 80 else (yellow if frame_pcp >= 50 else red)
    cv2.putText(panel, "Avg PCP: ", (10, y_offset), font, 0.55, gray, 1, cv2.LINE_AA)
    cv2.putText(panel, f"{frame_pcp:.1f}%", (100, y_offset), font, 0.55, pcp_color, 2, cv2.LINE_AA)
    y_offset += small_line_height

    if frame_mpjpe < float("inf"):
        cv2.putText(panel, f"Avg MPJPE: {frame_mpjpe:.1f}mm", (10, y_offset), font, 0.5, gray, 1, cv2.LINE_AA)
    y_offset += line_height

    # Separator
    cv2.line(panel, (10, y_offset), (panel_width - 10, y_offset), gray, 1)
    y_offset += 15

    # Per-person metrics
    cv2.putText(panel, "Per-Person PCP", (10, y_offset), font, 0.6, white, 1, cv2.LINE_AA)
    y_offset += line_height

    for gt_idx, person_metrics in metrics["per_person"].items():
        person_id = person_metrics["person_id"]
        pcp = person_metrics["pcp"]
        mpjpe = person_metrics["mpjpe"]
        matched = person_metrics["matched"]

        # Get color for this person
        color = palette_bgr[person_id % len(palette_bgr)]

        # Draw color indicator
        cv2.rectangle(panel, (10, y_offset - 12), (25, y_offset + 2), color, -1)
        cv2.rectangle(panel, (10, y_offset - 12), (25, y_offset + 2), white, 1)

        if matched:
            # PCP with color coding
            pcp_color = green if pcp >= 80 else (yellow if pcp >= 50 else red)
            text = f"GT{person_id}: {pcp:.1f}%"
            cv2.putText(panel, text, (32, y_offset), font, 0.5, pcp_color, 1, cv2.LINE_AA)

            # MPJPE
            mpjpe_text = f"({mpjpe:.0f}mm)"
            cv2.putText(panel, mpjpe_text, (160, y_offset), font, 0.4, gray, 1, cv2.LINE_AA)
        else:
            cv2.putText(panel, f"GT{person_id}: No match", (32, y_offset), font, 0.5, red, 1, cv2.LINE_AA)

        y_offset += small_line_height

        # Draw limb breakdown (compact) using actual circles
        if matched and y_offset < h - 100:
            limb_correct = person_metrics["limb_correct"]
            x_pos = 32
            circle_radius = 5
            circle_spacing = 14

            for i, correct in enumerate(limb_correct):
                # Add gap between body part groups
                if i == 4 or i == 8:
                    x_pos += 8

                center = (x_pos, y_offset - 4)
                if correct:
                    # Filled circle for correct
                    cv2.circle(panel, center, circle_radius, green, -1)
                else:
                    # Hollow circle for incorrect
                    cv2.circle(panel, center, circle_radius, red, 1)

                x_pos += circle_spacing

            y_offset += small_line_height - 4

        y_offset += 5

        if y_offset > h - 50:
            cv2.putText(panel, "...", (10, y_offset), font, 0.5, gray, 1, cv2.LINE_AA)
            break

    # Legend at bottom
    y_legend = h - 45
    cv2.line(panel, (10, y_legend - 10), (panel_width - 10, y_legend - 10), gray, 1)
    cv2.putText(panel, "Limbs: Legs | Arms | Head+Torso", (10, y_legend + 5), font, 0.35, gray, 1, cv2.LINE_AA)

    # Draw legend circles
    cv2.circle(panel, (10, y_legend + 22), 5, green, -1)
    cv2.putText(panel, "correct", (20, y_legend + 26), font, 0.35, gray, 1, cv2.LINE_AA)
    cv2.circle(panel, (90, y_legend + 22), 5, red, 1)
    cv2.putText(panel, "incorrect", (100, y_legend + 26), font, 0.35, gray, 1, cv2.LINE_AA)

    # Combine image and panel
    combined = np.hstack([img, panel])

    return combined


def visualize_frame_with_gt_and_pred(
    mv_images: np.ndarray,
    gt_poses_3d: np.ndarray,  # (N_gt, J_dataset, 3) - in dataset convention
    gt_person_ids: np.ndarray,  # (N_gt,)
    pred_poses_3d: np.ndarray,  # (N_pred, J_coco, 3) - in COCO 17-joint format
    cam_params_vec: np.ndarray,  # (V, 51)
    dataset_name: str,
    convert_func=None,
    line_thickness: int = 4,
    keypoint_radius: int = 6,
) -> np.ndarray:
    """
    Visualize ground truth and prediction reprojections on multi-view images.
    """
    V = mv_images.shape[0]
    output_images = mv_images.copy()

    # Get color palette
    palette_bgr = get_color_palette(max(10, len(gt_person_ids) + 1))
    # EgoHumans identities are Aria camera names.
    gt_colors = [palette_bgr[(i if isinstance(pid, str) else int(pid)) % len(palette_bgr)]
                 for i, pid in enumerate(gt_person_ids)]
    UNMATCHED_COLOR = (255, 255, 255)  # White

    device = torch.device("cpu")
    cam_params_t = torch.from_numpy(cam_params_vec).float().to(device)
    limbs = get_dataset_limbs(dataset_name)

    # Process ground truth poses
    N_gt = gt_poses_3d.shape[0]
    gt_reproj_np = None
    gt_valid = None
    if N_gt > 0:
        gt_poses_t = torch.from_numpy(gt_poses_3d).float().to(device)
        gt_reproj, visible = world_3d_to_img_2d(gt_poses_t[..., :3], cam_params_t)
        gt_reproj_np = gt_reproj.cpu().numpy()
        gt_valid = visible[..., 0].cpu().numpy()
        if gt_poses_3d.shape[-1] == 4:
            gt_valid &= gt_poses_3d[None, ..., 3] > 0.1

    # Process prediction poses
    N_pred = pred_poses_3d.shape[0]
    pred_reproj_np = None
    pred_valid = None
    pred_converted_np = None

    if N_pred > 0:
        pred_poses_t = torch.from_numpy(pred_poses_3d).float().to(device)
        if convert_func is not None:
            pred_converted = convert_func(pred_poses_t)
        else:
            pred_converted = pred_poses_t

        pred_converted_np = pred_converted.cpu().numpy()
        pred_reproj, visible = world_3d_to_img_2d(pred_converted[..., :3], cam_params_t)
        pred_reproj_np = pred_reproj.cpu().numpy()
        pred_valid = visible[..., 0].cpu().numpy()
        if pred_converted_np.shape[-1] == 4:
            pred_valid &= pred_converted_np[None, ..., 3] > 0

    # Hungarian matching
    gt_to_pred_match = {}
    pred_to_gt_match = {}

    if N_gt > 0 and N_pred > 0:
        max_distance = 0.5 if dataset_name == "ego_humans" else 500.0
        gt_to_pred_match = hungarian_match_gt_to_pred(gt_poses_3d, pred_converted_np, max_distance=max_distance)
        pred_to_gt_match = {v: k for k, v in gt_to_pred_match.items()}

    # Draw on each view
    for v_idx in range(V):
        img = output_images[v_idx]

        # Draw predictions first
        if N_pred > 0:
            for pred_idx in range(N_pred):
                if pred_idx in pred_to_gt_match:
                    gt_idx = pred_to_gt_match[pred_idx]
                    color = gt_colors[gt_idx]
                else:
                    color = UNMATCHED_COLOR

                draw_skeleton_prediction(
                    img,
                    pred_reproj_np[v_idx, pred_idx],
                    pred_valid[v_idx, pred_idx],
                    limbs,
                    color,
                    line_thickness=max(2, line_thickness // 2),
                    keypoint_radius=max(3, keypoint_radius // 2),
                    label=f"P{pred_idx}",
                    label_joint_priority=[13, 12, 8, 9, 0],
                )

        # Draw ground truth
        if N_gt > 0:
            for gt_idx in range(N_gt):
                person_id = gt_person_ids[gt_idx]
                color = gt_colors[gt_idx]

                draw_skeleton_gt(
                    img,
                    gt_reproj_np[v_idx, gt_idx],
                    gt_valid[v_idx, gt_idx],
                    limbs,
                    color,
                    line_thickness=line_thickness,
                    keypoint_radius=keypoint_radius,
                    label=f"GT{person_id}",
                    label_joint_priority=[13, 12, 8, 9, 0],
                )

    # Aggregate multi-view images
    combined = aggregate_multiview_images(list(output_images))

    if dataset_name == "ego_humans":
        return combined  # The PCP panel uses Shelf's limb definitions.
    metrics = compute_frame_metrics(
        gt_poses_3d, pred_converted_np if N_pred else np.zeros((0, 14, 3)), gt_person_ids, gt_to_pred_match
    )
    return draw_metrics_panel(combined, metrics, palette_bgr)


def draw_skeleton_gt(
    img: np.ndarray,
    reproj_keypoints: np.ndarray,
    valid_mask: np.ndarray,
    limbs: list,
    color: tuple[int, int, int],
    line_thickness: int,
    keypoint_radius: int,
    label: str | None = None,
    label_joint_priority: list[int] | None = None,
) -> None:
    """Draw ground truth skeleton: solid lines, filled circles."""
    J = reproj_keypoints.shape[0]

    for j1, j2 in limbs:
        if j1 >= J or j2 >= J:
            continue
        if not (valid_mask[j1] and valid_mask[j2]):
            continue
        x1, y1 = reproj_keypoints[j1]
        x2, y2 = reproj_keypoints[j2]
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, line_thickness)

    for j_idx in range(J):
        if not valid_mask[j_idx]:
            continue
        x, y = reproj_keypoints[j_idx]
        cv2.circle(img, (int(x), int(y)), keypoint_radius, color, -1)

    if label is not None:
        label_pos = _find_label_position(reproj_keypoints, valid_mask, J, label_joint_priority)
        if label_pos is not None:
            x, y = label_pos
            text_pos = (int(x) + 15, int(y) - 15)
            _draw_label_with_background(img, label, text_pos, color, font_scale=0.7, thickness=2)


def draw_skeleton_prediction(
    img: np.ndarray,
    reproj_keypoints: np.ndarray,
    valid_mask: np.ndarray,
    limbs: list,
    color: tuple[int, int, int],
    line_thickness: int,
    keypoint_radius: int,
    label: str | None = None,
    label_joint_priority: list[int] | None = None,
) -> None:
    """Draw prediction skeleton: thinner lines, hollow circles."""
    J = reproj_keypoints.shape[0]

    for j1, j2 in limbs:
        if j1 >= J or j2 >= J:
            continue
        if not (valid_mask[j1] and valid_mask[j2]):
            continue
        x1, y1 = reproj_keypoints[j1]
        x2, y2 = reproj_keypoints[j2]
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, line_thickness)

    ring_thickness = max(1, keypoint_radius // 3)
    for j_idx in range(J):
        if not valid_mask[j_idx]:
            continue
        x, y = reproj_keypoints[j_idx]
        cv2.circle(img, (int(x), int(y)), keypoint_radius, color, ring_thickness)

    if label is not None:
        label_pos = _find_label_position(reproj_keypoints, valid_mask, J, label_joint_priority)
        if label_pos is not None:
            x, y = label_pos
            text_pos = (int(x) - 40, int(y) + 25)
            _draw_label_with_background(img, label, text_pos, color, font_scale=0.6, thickness=1)


def _find_label_position(
    reproj_keypoints: np.ndarray,
    valid_mask: np.ndarray,
    J: int,
    label_joint_priority: list[int] | None,
) -> tuple[float, float] | None:
    """Find a valid joint position for placing a label."""
    if label_joint_priority:
        for j_idx in label_joint_priority:
            if j_idx < J and valid_mask[j_idx]:
                return (reproj_keypoints[j_idx, 0], reproj_keypoints[j_idx, 1])

    for j_idx in range(J):
        if valid_mask[j_idx]:
            return (reproj_keypoints[j_idx, 0], reproj_keypoints[j_idx, 1])

    return None


def _draw_label_with_background(
    img: np.ndarray,
    label: str,
    text_pos: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float = 0.7,
    thickness: int = 2,
) -> None:
    """Draw a label with a dark background for better visibility."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    padding = 3
    cv2.rectangle(
        img,
        (text_pos[0] - padding, text_pos[1] - text_h - padding),
        (text_pos[0] + text_w + padding, text_pos[1] + baseline + padding),
        (0, 0, 0),
        -1,
    )

    cv2.putText(img, label, text_pos, font, font_scale, color, thickness, cv2.LINE_AA)


def visualize_poses(
    pkl_path: Path,
    dataset,
    dataset_name: str,
    dataset_path: Path,
    output_dir: Path,
    cameras: list,
    save_interval: int = 1,
) -> None:
    """Visualize estimated poses with GT and prediction reprojections."""
    pose_data = load_poses(pkl_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving visualizations to: {output_dir}")

    for idx in range(len(dataset)):
        if idx % save_interval != 0:
            continue

        data_item = dataset[idx]
        seq_name = data_item["sequence"]
        frame_num = int(data_item["frame"])

        # Get ground truth
        frame_data = dataset.data[idx]
        gt_poses_3d = frame_data["gt_keypoints_xyzs"]
        gt_person_ids = frame_data["person_ids"]

        # Get predictions
        if seq_name in pose_data and frame_num in pose_data[seq_name]:
            pred_frame = pose_data[seq_name][frame_num]
            pred_poses_3d = pred_frame["3D"]["triangulated_keypoints_xyzs"]
        else:
            J = dataset.J if hasattr(dataset, "J") else 17
            pred_poses_3d = np.zeros((0, J, 3), dtype=np.float32)

        # Load images
        try:
            mv_images = load_multiview_images(
                dataset_name, dataset_path, seq_name, frame_num, get_frame_cameras(data_item, cameras), dataset
            )
        except FileNotFoundError as e:
            print(f"Skipping frame {frame_num}: {e}")
            continue

        cam_params_vec = data_item["cam_params_vec"]

        if len(gt_poses_3d) == 0 and pred_poses_3d.shape[0] == 0:
            continue

        # Create visualization with metrics
        combined = visualize_frame_with_gt_and_pred(
            mv_images,
            gt_poses_3d,
            gt_person_ids,
            pred_poses_3d,
            cam_params_vec,
            dataset_name,
            convert_func=dataset.convert if hasattr(dataset, "convert") else None,
            line_thickness=4,
            keypoint_radius=6,
        )

        # Add frame info
        add_frame_info_to_image(combined, frame_num, font_scale=2.0, thickness=2)

        # Save
        out_path = output_dir / f"{sequence_slug(seq_name)}_{frame_num:08d}.jpg"
        save_image(combined, out_path, jpeg_quality=85)

        if idx % 50 == 0:
            print(f"  Processed frame {idx}/{len(dataset)}: {out_path.name}")

    print(f"Visualization complete. Saved to {output_dir}")


def evaluate_poses(
    pkl_path: Path,
    dataset,
    sequences: list[str] | None = None,
) -> dict:
    """Evaluate estimated poses against ground truth."""
    pose_data = load_poses(pkl_path)

    if sequences is None:
        sequences = list(pose_data.keys())
        print(f"\nEvaluating sequences from pickle file: {sequences}")
    else:
        print(f"\nEvaluating specified sequences: {sequences}")

    predictions = convert_to_predictions_list(pose_data, dataset)

    msg = dataset.evaluate(predictions).strip()
    print(msg)
    return msg


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Evaluate estimated poses against ground truth",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        "--run_dir",
        dest="run_dir",
        type=str,
        required=True,
        help="Run directory containing the poses pickle (./output/<dataset>/<run_dir>).",
    )
    parser.add_argument(
        "--sequences",
        type=str,
        nargs="+",
        default=None,
        help="Sequences to evaluate; defaults to all of the run's sequences.",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Frame interval override; defaults to the run's saved interval, else 12.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Enable visualization of GT and prediction reprojections",
    )
    parser.add_argument(
        "--vis-dir",
        "--vis_dir",
        dest="vis_dir",
        type=str,
        default=None,
        help="Directory to save visualizations; defaults to <run_dir>/eval_vis.",
    )
    parser.add_argument(
        "--vis-interval",
        "--vis_interval",
        dest="vis_interval",
        type=int,
        default=1,
        help="Save visualization every N frames.",
    )

    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    pkl_candidates = sorted(run_dir.glob("poses_*.pkl"))
    if not pkl_candidates:
        raise FileNotFoundError(f"No poses_*.pkl found in {run_dir}")
    pkl_path = pkl_candidates[0]

    with (run_dir / "config.json").open("r") as f:
        config = json.load(f)

    dataset_name = config["dataset"]
    sequences = config["sequences"]
    dataset_path = Path(config["dataset_path"])
    detections_path = Path(config.get("detections_path", config.get("pseudo_label_path", "")))
    cameras = config.get("cameras", [0, 1, 2, 3, 4])

    # Narrow evaluation to the requested subset of the run's sequences.
    if args.sequences:
        sequences = args.sequences

    print(f"\nInitializing dataset: {dataset_name}")
    from compose.config import PipelineConfig
    dummy_config = PipelineConfig(
        dataset=dataset_name,
        dataset_path=dataset_path,
        detections_path=str(detections_path),
        sequences=sequences,
        interval=args.interval if args.interval is not None else config.get("interval", 12),
        cameras=cameras,
    )
    from compose.data import load_dataset
    dataset = load_dataset(dummy_config)

    print(f"Dataset loaded: {len(dataset)} frames")

    if args.visualize:
        vis_dir = Path(args.vis_dir) if args.vis_dir else run_dir / "eval_vis"
        visualize_poses(
            pkl_path=pkl_path,
            dataset=dataset,
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            output_dir=vis_dir,
            cameras=cameras,
            save_interval=args.vis_interval,
        )

    evaluate_poses(
        pkl_path=pkl_path,
        dataset=dataset,
        sequences=args.sequences,
    )

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()

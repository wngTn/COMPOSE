#!/usr/bin/env python3
"""
Camera Parameter Verification Script

This script verifies the camera parameters of a dataset by:
1. Loading ground-truth 3D human poses from a frame (when available)
2. Creating a 3D plot showing camera positions and 3D human poses
3. Reprojecting 3D poses to all camera views and visualizing on RGB images
4. Triangulating the 2D detections and reprojecting them back

It is driven by the same experiment configs as ``tools/generate.py`` via
``--config``, so it works for any configured dataset — the built-in ones
(panoptic, shelf, campus, ego_humans) and your own custom datasets.

Usage:
    # Built-in dataset (shorthand for --config experiments/<dataset>.yaml)
    python tools/verify.py --dataset panoptic
    python tools/verify.py --dataset shelf --frame-idx 5

    # Any config (custom datasets included)
    python tools/verify.py --config experiments/panoptic.yaml --split test
    python tools/verify.py --config experiments/my_dataset.yaml --sequence my_seq

    # Override the detections pickle / a single sequence
    python tools/verify.py --dataset campus --set detections_path=./data/detections/campus_test.pkl

Ground truth is optional: if the dataset frame has no ``gt_keypoints_xyzs``,
the GT plot/reprojection steps are skipped and only the triangulation check is
run (which is enough to validate the camera parameters).
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from compose.camera import get_camera_params, world_3d_to_img_2d
from compose.config import PipelineConfig, sequence_slug
from compose.data import get_frame_cameras, get_image_path, load_dataset
from compose.skeleton import JOINT_CONVENTIONS
from compose.triangulation import triangulate_midpoint
from compose.visualization import aggregate_multiview_images


def get_color_palette_rgb(n_colors: int) -> list[tuple[float, float, float]]:
    """Get a color palette in RGB format (0-1 range) for matplotlib."""
    return sns.color_palette("bright", n_colors=max(1, n_colors))


def get_color_palette_bgr(n_colors: int) -> list[tuple[int, int, int]]:
    """Get a color palette in BGR format (0-255 range) for OpenCV."""
    palette_rgb = get_color_palette_rgb(n_colors)
    return [(int(c[2] * 255), int(c[1] * 255), int(c[0] * 255)) for c in palette_rgb]


def get_limbs(dataset_name: str, dataset_obj=None) -> list[tuple[int, int]]:
    """Get limb connections for skeleton drawing.

    Prefers the dataset's own ``limbs`` (all dataset classes define it), falling
    back to the shared ``JOINT_CONVENTIONS`` table by dataset name.
    """
    if dataset_obj is not None and hasattr(dataset_obj, "limbs"):
        return [tuple(limb) for limb in dataset_obj.limbs]
    return [tuple(limb) for limb in JOINT_CONVENTIONS.get(dataset_name, JOINT_CONVENTIONS["panoptic"])]


def get_detection_limbs(dataset_obj, gt_limbs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Limbs for the 2D detections, from the dataset's 2D convention.

    Detections may follow a different skeleton than the GT (e.g. shelf/campus
    detections are COCO-17 while GT is 14/15 joints). Datasets expose this as
    ``convention_2d``; fall back to the GT limbs when it is unavailable.
    """
    conv = getattr(dataset_obj, "convention_2d", None)
    if conv in JOINT_CONVENTIONS:
        return [tuple(limb) for limb in JOINT_CONVENTIONS[conv]]
    return gt_limbs


def get_cam_names(cameras: list, dataset_name: str) -> list[str]:
    """Human-readable camera labels, generic over datasets.

    Panoptic cameras use ``(panel, node)`` pairs.
    """
    names = []
    for c in cameras:
        if isinstance(c, (tuple, list)):
            names.append(f"{int(c[0]):02d}_{int(c[1]):02d}")
        elif isinstance(c, str):
            names.append(c)
        else:
            names.append(f"Camera{c}")
    return names


def plot_3d_scene(
    gt_poses_3d: np.ndarray,
    cam_positions: np.ndarray,
    cam_names: list[str],
    output_path: Path,
    limbs: list[tuple[int, int]],
    dataset_name: str,
) -> None:
    """
    Create a 3D plot showing camera positions and 3D human poses.

    Args:
        gt_poses_3d: (P, J, 3 or 4) ground truth 3D poses [x, y, z, (conf)] in dataset units
        cam_positions: (V, 3) camera center positions in world coordinates
        cam_names: List of camera names for labeling
        output_path: Path to save the plot
        limbs: List of (joint1, joint2) tuples defining skeleton connections
        dataset_name: Name of the dataset
    """
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Get color palette for persons
    n_persons = gt_poses_3d.shape[0]
    person_colors = get_color_palette_rgb(max(n_persons, 1))

    # Determine if poses have confidence values
    has_confidence = gt_poses_3d.shape[-1] == 4

    for p_idx in range(n_persons):
        pose = gt_poses_3d[p_idx]  # (J, 3 or 4)
        color = person_colors[p_idx % len(person_colors)]

        # Get xyz coordinates
        xyz = pose[:, :3]

        # Get valid mask (confidence > 0.1 if available, else all valid)
        if has_confidence:
            valid_mask = pose[:, 3] > 0.1
        else:
            valid_mask = np.ones(pose.shape[0], dtype=bool)

        # Plot joints
        valid_joints = xyz[valid_mask]
        if len(valid_joints) > 0:
            ax.scatter(
                valid_joints[:, 0],
                valid_joints[:, 1],
                valid_joints[:, 2],
                c=[color],
                s=50,
                alpha=0.8,
                label=f"Person {p_idx}" if p_idx < 5 else None,
            )

        # Plot limbs
        for j1, j2 in limbs:
            if j1 < pose.shape[0] and j2 < pose.shape[0]:
                if valid_mask[j1] and valid_mask[j2]:
                    pts = xyz[[j1, j2], :]
                    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], c=color, linewidth=2, alpha=0.7)

    # Plot camera positions
    ax.scatter(
        cam_positions[:, 0],
        cam_positions[:, 1],
        cam_positions[:, 2],
        c="red",
        s=200,
        marker="^",
        label="Cameras",
        edgecolors="black",
        linewidths=1,
    )

    coordinate_unit = "m" if dataset_name == "ego_humans" else "mm"
    label_offset = 0.1 if coordinate_unit == "m" else 100.0
    # Add camera labels
    for i, name in enumerate(cam_names):
        ax.text(
            cam_positions[i, 0],
            cam_positions[i, 1],
            cam_positions[i, 2] + label_offset,
            name,
            fontsize=9,
            ha="center",
        )

    # Set labels and title
    ax.set_xlabel(f"X ({coordinate_unit})", fontsize=12)
    ax.set_ylabel(f"Y ({coordinate_unit})", fontsize=12)
    ax.set_zlabel(f"Z ({coordinate_unit})", fontsize=12)
    ax.set_title(f"3D Scene: Camera Positions and Human Poses ({dataset_name})", fontsize=14, fontweight="bold")

    # Add legend
    ax.legend(loc="upper right", fontsize=10)

    # Adjust view angle for better visualization
    ax.view_init(elev=20, azim=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved 3D scene plot to {output_path}")


def draw_skeleton_on_image(
    img: np.ndarray,
    keypoints_2d: np.ndarray,
    color: tuple[int, int, int],
    limbs: list[tuple[int, int]],
    line_thickness: int = 3,
    keypoint_radius: int = 5,
    label: str | None = None,
) -> None:
    """Draw 2D skeleton on image (in-place)."""
    J = keypoints_2d.shape[0]

    # Draw limbs
    for j1, j2 in limbs:
        if j1 >= J or j2 >= J:
            continue
        x1, y1 = int(keypoints_2d[j1, 0]), int(keypoints_2d[j1, 1])
        x2, y2 = int(keypoints_2d[j2, 0]), int(keypoints_2d[j2, 1])

        # Check if points are valid (not at origin or out of bounds)
        if 0 < x1 < img.shape[1] and 0 < y1 < img.shape[0]:
            if 0 < x2 < img.shape[1] and 0 < y2 < img.shape[0]:
                cv2.line(img, (x1, y1), (x2, y2), color, line_thickness)

    # Draw keypoints
    for j_idx in range(J):
        x, y = int(keypoints_2d[j_idx, 0]), int(keypoints_2d[j_idx, 1])
        if 0 < x < img.shape[1] and 0 < y < img.shape[0]:
            cv2.circle(img, (x, y), keypoint_radius, color, -1)

    # Add label if provided
    if label is not None:
        label_pos = None
        # Find a valid joint for label placement
        for j_idx in range(min(3, J)):
            x, y = int(keypoints_2d[j_idx, 0]), int(keypoints_2d[j_idx, 1])
            if 0 < x < img.shape[1] and 0 < y < img.shape[0]:
                label_pos = (x + 10, y - 10)
                break

        if label_pos is not None:
            cv2.putText(
                img,
                label,
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
                cv2.LINE_AA,
            )


def visualize_reprojection(
    images: list[np.ndarray],
    reproj_2d: np.ndarray,
    cam_names: list[str],
    output_path: Path,
    limbs: list[tuple[int, int]],
    title_prefix: str = "GT Reprojection",
) -> None:
    """
    Visualize reprojected 3D poses on multi-view images.

    Args:
        images: List of V RGB images
        reproj_2d: (V, P, J, 2) reprojected 2D keypoints
        cam_names: List of camera names
        output_path: Path to save the visualization
        limbs: List of (joint1, joint2) tuples defining skeleton connections
        title_prefix: Title prefix for the visualization
    """
    V, P, J, _ = reproj_2d.shape
    person_colors = get_color_palette_bgr(max(P, 1))

    output_images = []
    for v_idx in range(V):
        img = images[v_idx].copy()

        # Draw reprojected skeletons for each person
        for p_idx in range(P):
            color = person_colors[p_idx % len(person_colors)]
            keypoints = reproj_2d[v_idx, p_idx]  # (J, 2)

            # Check if the person has valid keypoints in this view
            if np.any(keypoints > 0):
                draw_skeleton_on_image(
                    img,
                    keypoints,
                    color,
                    limbs,
                    label=f"P{p_idx}",
                    line_thickness=4,
                    keypoint_radius=6,
                )

        # Add camera name label
        cv2.putText(
            img,
            f"{cam_names[v_idx]}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )

        output_images.append(img)

    # Aggregate multi-view images
    combined = aggregate_multiview_images(output_images, top_row_count=min(3, V))

    # Add title
    title_img = np.zeros((80, combined.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        title_img,
        title_prefix,
        (30, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    combined = np.vstack([title_img, combined])

    cv2.imwrite(str(output_path), combined, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Saved reprojection visualization to {output_path}")


def load_images(
    dataset_path: Path,
    sequence: str,
    frame: int,
    cameras: list,
    dataset_name: str,
) -> list[np.ndarray]:
    """Load RGB images for all camera views via the shared path resolver."""
    images = []
    for cam in cameras:
        img_path = get_image_path(dataset_name, Path(dataset_path), sequence, cam, frame)
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not load image {img_path}")
            img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        images.append(img)
    return images


def _triangulate_joints(xy: torch.Tensor, conf: torch.Tensor, cam_params_tensor: torch.Tensor) -> torch.Tensor:
    """Triangulate one person joint-by-joint. xy: (V, J, 2), conf: (V, J) -> (J, 4)."""
    J = xy.shape[1]
    pose_3d = torch.zeros(J, 4)
    for j in range(J):
        weights = (conf[:, j] > 0.1).float() * conf[:, j]
        if weights.sum() >= 2:  # need at least two views
            tri, _ = triangulate_midpoint(xy[:, j, :], cam_params_tensor, weights)
            pose_3d[j, :3] = tri[:3]
            pose_3d[j, 3] = tri[3]
    return pose_3d


def per_slot_triangulation(detections_2d: np.ndarray, cam_params_tensor: torch.Tensor) -> list[torch.Tensor]:
    """Triangulate each detection slot independently — WITHOUT cross-view association.

    Only meaningful if the detections happen to be ordered consistently across
    views; in general the result is wrong, because associating detections across
    views is the problem COMPOSE solves. Used only as a fallback when no GT is
    available to drive the association.
    """
    det_xy = torch.from_numpy(detections_2d[:, :, :, :2]).float()
    det_conf = torch.from_numpy(detections_2d[:, :, :, 2]).float()
    N = detections_2d.shape[1]
    poses = []
    for n in range(N):
        if not torch.any(det_conf[:, n, :] > 0):
            continue
        pose_3d = _triangulate_joints(det_xy[:, n], det_conf[:, n], cam_params_tensor)
        if torch.any(pose_3d[:, 3] > 0):
            poses.append(pose_3d)
    return poses


def gt_guided_triangulation(
    reproj_2d: np.ndarray,
    detections_2d: np.ndarray,
    cam_params_tensor: torch.Tensor,
    images: list[np.ndarray],
) -> list[torch.Tensor]:
    """Associate detections to GT persons, then triangulate each person.

    For every GT person we take its reprojected pose in each view, match it to
    the nearest (unused) detection in that view by centroid distance, and
    triangulate the matched detections across views. This yields the 3D pose the
    *real* detections imply for each person — a meaningful check that detections
    and cameras are consistent (it should land close to the GT).
    """
    V, P = reproj_2d.shape[0], reproj_2d.shape[1]
    N, J_det = detections_2d.shape[1], detections_2d.shape[2]
    H, W = images[0].shape[:2]
    det_xy = detections_2d[:, :, :, :2]   # (V, N, J_det, 2)
    det_conf = detections_2d[:, :, :, 2]  # (V, N, J_det)

    # Detection centroids per view (mean of confident joints).
    det_centroids = np.full((V, N, 2), np.nan, dtype=np.float32)
    for v in range(V):
        for n in range(N):
            mask = det_conf[v, n] > 0.1
            if mask.sum() > 0:
                det_centroids[v, n] = det_xy[v, n][mask].mean(axis=0)

    poses = []
    used = [set() for _ in range(V)]  # one detection -> at most one person, per view
    for p in range(P):
        corr_xy = np.zeros((V, J_det, 2), dtype=np.float32)
        corr_conf = np.zeros((V, J_det), dtype=np.float32)
        for v in range(V):
            gt = reproj_2d[v, p]  # (J_gt, 2)
            inb = (gt[:, 0] > 0) & (gt[:, 0] < W) & (gt[:, 1] > 0) & (gt[:, 1] < H)
            if inb.sum() == 0:
                continue
            gt_centroid = gt[inb].mean(axis=0)
            dist = np.linalg.norm(det_centroids[v] - gt_centroid, axis=1)  # (N,)
            dist = np.where(np.isnan(dist), np.inf, dist)
            for n in used[v]:
                dist[n] = np.inf
            n = int(np.argmin(dist))
            if np.isfinite(dist[n]) and dist[n] < 0.18 * W:  # sane proximity gate
                used[v].add(n)
                corr_xy[v] = det_xy[v, n]
                corr_conf[v] = det_conf[v, n]
        pose_3d = _triangulate_joints(
            torch.from_numpy(corr_xy).float(), torch.from_numpy(corr_conf).float(), cam_params_tensor
        )
        if torch.any(pose_3d[:, 3] > 0):
            poses.append(pose_3d)
    return poses


def verify_camera_params(
    dataset,
    frame_idx: int,
    output_dir: Path,
    dataset_name: str,
    dataset_path: Path,
) -> None:
    """
    Main verification routine. Ground truth is optional: when the frame has no
    ``gt_keypoints_xyzs`` the GT plot/reprojection steps are skipped and only
    the triangulation reprojection (which validates the camera parameters
    without any 3D labels) is produced.

    Args:
        dataset: Dataset instance built by ``load_dataset``.
        frame_idx: Index of the frame to verify.
        output_dir: Directory to save output visualizations.
        dataset_name: Name of the dataset (for image-path resolution / labels).
        dataset_path: Root path of the dataset (for image-path resolution).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get frame data
    frame_data = dataset.data[frame_idx]
    sequence = frame_data["sequence"]
    frame_num = frame_data["frame"]
    output_stem = f"{sequence_slug(sequence)}_{frame_num:08d}"
    person_ids = frame_data.get("person_ids")

    # Ground truth is optional.
    gt_raw = frame_data.get("gt_keypoints_xyzs")
    gt_poses_3d = np.asarray(gt_raw) if gt_raw is not None else np.empty((0,))
    has_gt = gt_poses_3d.ndim == 3 and gt_poses_3d.shape[0] > 0
    P = int(gt_poses_3d.shape[0]) if has_gt else 0

    print(f"\n{'=' * 60}")
    print(f"Verifying frame {frame_num} from sequence {sequence}")
    print(f"Dataset: {dataset_name}")
    if has_gt:
        print(f"Number of persons in ground truth: {P}")
        print(f"Person IDs: {person_ids}")
        print(f"GT pose shape: {gt_poses_3d.shape}")
    else:
        print("Ground truth: not available — running triangulation check only.")
    print(f"{'=' * 60}\n")

    # Get data batch (includes 2D detections and camera params)
    data_batch = dataset[frame_idx]
    cam_params_vec = data_batch["cam_params_vec"]  # (V, 51)
    keypoints_xys = data_batch["keypoints_xys"]  # (V, N, J, 3)

    cameras = get_frame_cameras(data_batch, dataset.cameras)
    cam_names = get_cam_names(cameras, dataset_name)
    V = len(cameras)

    # Limbs for GT skeletons and for the (possibly different) 2D detections.
    limbs = get_limbs(dataset_name, dataset)
    det_limbs = get_detection_limbs(dataset, limbs)

    # Extract camera positions (T_c2w is camera center in world coordinates)
    cam_params_tensor = torch.from_numpy(cam_params_vec).float()
    T_c2w_list = get_camera_params(cam_params_tensor, ["T_c2w"])[0]  # (V, 3)
    cam_positions = T_c2w_list.numpy()

    coordinate_unit = "m" if dataset_name == "ego_humans" else "mm"
    print(f"Camera positions (world coordinates, {coordinate_unit}):")
    for i, name in enumerate(cam_names):
        print(f"  {name}: {cam_positions[i]}")

    # Load images once (shared by all reprojection steps).
    images = load_images(dataset_path, sequence, frame_num, cameras, dataset_name)
    images = dataset.prepare_visualization_images(images, sequence, cameras)

    # =========================================================================
    # Step 1 + 2 (GT only): 3D scene plot and GT reprojection
    # =========================================================================
    reproj_2d = None
    if has_gt:
        print("\n[Step 1] Creating 3D scene plot...")
        plot_3d_output = output_dir / f"{output_stem}_3d_scene.png"
        plot_3d_scene(gt_poses_3d, cam_positions, cam_names, plot_3d_output, limbs, dataset_name)

        print("\n[Step 2] Reprojecting GT 3D poses to all views...")
        gt_poses_xyz = gt_poses_3d[:, :, :3]  # (P, J, 3)
        gt_poses_tensor = torch.from_numpy(gt_poses_xyz).float().unsqueeze(0)  # (1, P, J, 3)
        reproj, _ = world_3d_to_img_2d(gt_poses_tensor, cam_params_tensor.unsqueeze(0))
        reproj_2d = reproj.squeeze(0).numpy()  # (V, P, J, 2)

        reproj_output = output_dir / f"{output_stem}_gt_reprojection.jpg"
        visualize_reprojection(
            images,
            reproj_2d,
            cam_names,
            reproj_output,
            limbs,
            title_prefix=f"GT 3D Reprojection - {sequence} Frame {frame_num}",
        )
    else:
        # No GT: still draw the camera rig on its own so the geometry is visible.
        print("\n[Step 1] Creating 3D camera-rig plot (no GT poses)...")
        plot_3d_output = output_dir / f"{output_stem}_3d_scene.png"
        plot_3d_scene(np.empty((0, 1, 4)), cam_positions, cam_names, plot_3d_output, limbs, dataset_name)

    # =========================================================================
    # Step 3: Triangulate 2D detections and reproject
    # =========================================================================
    print("\n[Step 3] Triangulating 2D detections and reprojecting...")

    detections_2d = keypoints_xys  # (V, N, J_det, 3) where 3 = (x, y, conf)
    N = detections_2d.shape[1]

    print(f"2D detections shape: {detections_2d.shape}")
    print(f"Max detections per view: {N}")

    for v_idx in range(V):
        valid_count = sum(
            1 for n_idx in range(N) if np.any(detections_2d[v_idx, n_idx, :, 2] > 0)
        )
        print(f"  {cam_names[v_idx]}: {valid_count} detections")

    # Cross-view association before triangulation: raw detections are not ordered
    # consistently across views, so triangulating slot-by-slot mixes people. When
    # GT is available we associate detections to GT persons; otherwise we fall back
    # to the (generally wrong) per-slot triangulation, clearly labelled.
    if has_gt and reproj_2d is not None:
        triangulated_poses = gt_guided_triangulation(reproj_2d, detections_2d, cam_params_tensor, images)
        tri_label = "GT-associated"
    else:
        triangulated_poses = per_slot_triangulation(detections_2d, cam_params_tensor)
        tri_label = "per-slot, NOT cross-view associated"
        print(
            "  Note: no GT to associate with — detections are triangulated per slot, which is\n"
            "  only correct if slots are ordered consistently across views (cross-view\n"
            "  association is what COMPOSE solves). Run the full pipeline for real predictions."
        )

    if not triangulated_poses:
        print("Warning: No valid triangulations produced")
        print(f"\n{'=' * 60}\nVerification complete!\nOutput files saved to: {output_dir}\n{'=' * 60}\n")
        return

    triangulated_poses = torch.stack(triangulated_poses)  # (P_tri, J_det, 4)
    print(f"Successfully triangulated {len(triangulated_poses)} persons")

    tri_xyz = triangulated_poses[:, :, :3].unsqueeze(0)  # (1, P_tri, J_det, 3)
    reproj, _ = world_3d_to_img_2d(tri_xyz, cam_params_tensor.unsqueeze(0))
    reproj_tri_2d = reproj.squeeze(0).numpy()  # (V, P_tri, J_det, 2)

    tri_output = output_dir / f"{output_stem}_triangulated_reprojection.jpg"
    visualize_reprojection(
        images,
        reproj_tri_2d,
        cam_names,
        tri_output,
        det_limbs,
        title_prefix=f"Triangulated Detections ({tri_label}) - {sequence} Frame {frame_num}",
    )

    # =========================================================================
    # Step 4 (GT only): GT vs triangulated comparison
    # =========================================================================
    if has_gt and reproj_2d is not None:
        print("\n[Step 4] Creating comparison visualization...")
        comparison_images = []
        gt_colors = get_color_palette_bgr(max(P, 1))
        tri_colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

        for v_idx in range(V):
            img = images[v_idx].copy()

            # Draw GT reprojections (thick)
            for p_idx in range(P):
                color = gt_colors[p_idx % len(gt_colors)]
                keypoints = reproj_2d[v_idx, p_idx]
                if np.any(keypoints > 0):
                    draw_skeleton_on_image(
                        img, keypoints, color, limbs, label=f"GT{p_idx}", line_thickness=4, keypoint_radius=6
                    )

            # Draw triangulated reprojections (thin)
            for p_idx in range(len(triangulated_poses)):
                color = tri_colors[p_idx % len(tri_colors)]
                keypoints = reproj_tri_2d[v_idx, p_idx]
                if np.any(keypoints > 0):
                    draw_skeleton_on_image(
                        img, keypoints, color, det_limbs, label=f"Tri{p_idx}", line_thickness=2, keypoint_radius=4
                    )

            cv2.putText(
                img, f"{cam_names[v_idx]}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 3, cv2.LINE_AA
            )
            comparison_images.append(img)

        combined = aggregate_multiview_images(comparison_images, top_row_count=min(3, V))
        title_img = np.zeros((80, combined.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            title_img,
            f"Comparison: GT (thick) vs Triangulated ({tri_label}, thin) - {sequence} Frame {frame_num}",
            (30, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        combined = np.vstack([title_img, combined])

        comparison_output = output_dir / f"{output_stem}_comparison.jpg"
        cv2.imwrite(str(comparison_output), combined, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"Saved comparison visualization to {comparison_output}")

    print(f"\n{'=' * 60}")
    print("Verification complete!")
    print(f"Output files saved to: {output_dir}")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Verify camera parameters by reprojecting GT and triangulated poses. "
        "Config-driven like tools/generate.py, so it works for custom datasets too.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to an experiment YAML (e.g. experiments/panoptic.yaml). "
        "Use this for custom datasets.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Built-in dataset shorthand for --config experiments/<dataset>.yaml "
        "(panoptic, shelf, campus, ego_humans).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Config split to load (its sequences/detections are used).",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="Restrict to a single sequence (must exist in the detections). "
        "Defaults to the split's sequences.",
    )
    parser.add_argument("--frame-idx", type=int, default=0, help="Frame index in the dataset to process")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory (default: <config output_dir>/verification)")
    parser.add_argument("--interval", type=int, default=None, help="Frame interval override for dataset loading")
    parser.add_argument(
        "--set",
        nargs="*",
        default=None,
        metavar="KEY=VALUE",
        help="Extra config overrides, e.g. --set detections_path=./data/detections/panoptic_test.pkl",
    )

    args = parser.parse_args()

    # Resolve the config path: explicit --config wins, else --dataset shorthand.
    if args.config is not None:
        config_path = Path(args.config)
    elif args.dataset is not None:
        config_path = Path("experiments") / f"{args.dataset}.yaml"
    else:
        parser.error("provide either --config <yaml> or --dataset <name>")

    if not config_path.exists():
        parser.error(f"config not found: {config_path}")

    overrides = PipelineConfig.build_overrides(
        sequences=[args.sequence] if args.sequence else None,
        interval=args.interval,
        set=args.set,
    )

    print(f"Loading config {config_path} (split={args.split})...")
    config = PipelineConfig.from_yaml(config_path, split=args.split, overrides=overrides or None)

    print(f"Loading {config.dataset} dataset...")
    dataset = load_dataset(config)

    if len(dataset) == 0:
        print("Error: Dataset is empty. Check the config paths, split, and sequence name.")
        return

    print(f"Loaded {len(dataset)} frames")

    if args.frame_idx >= len(dataset):
        print(f"Error: frame_idx {args.frame_idx} is out of range (0-{len(dataset) - 1})")
        return

    output_dir = Path(args.output_dir) if args.output_dir else (Path(config.output_dir) / "verification")

    verify_camera_params(
        dataset,
        args.frame_idx,
        output_dir,
        config.dataset,
        Path(config.dataset_path),
    )


if __name__ == "__main__":
    main()

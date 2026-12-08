"""Visualization utilities for multi-view pose estimation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import seaborn as sns

from compose.skeleton import JOINT_CONVENTIONS

if TYPE_CHECKING:
    from compose.config import PipelineConfig


def get_color_palette(n_colors: int) -> list[tuple[int, int, int]]:
    """Get a color palette in BGR format for visualization."""
    palette_rgb = sns.color_palette("bright", n_colors=max(1, n_colors))
    palette_bgr = [(int(c[2] * 255), int(c[1] * 255), int(c[0] * 255)) for c in palette_rgb]
    return palette_bgr


def draw_skeleton_2d(
    img: np.ndarray,
    keypoints: np.ndarray,
    dataset: str,
    color: tuple[int, int, int],
    valid_mask: np.ndarray | None = None,
    confidence_threshold: float = 0.3,
    line_thickness: int = 5,
    keypoint_radius: int = 8,
) -> None:
    """Draw skeleton on image (in-place).

    Args:
        keypoints: Shape (J, 2) for reprojected or (J, 3) for 2D with confidence.
        valid_mask: If provided, use this instead of confidence thresholding.
    """
    J = keypoints.shape[0]
    has_confidence = keypoints.shape[1] == 3

    # Build validity mask
    if valid_mask is None:
        if has_confidence:
            valid_mask = keypoints[:, 2] > confidence_threshold
        else:
            valid_mask = np.ones(J, dtype=bool)

    # Draw limbs
    for j1, j2 in JOINT_CONVENTIONS[dataset]:
        if j1 >= J or j2 >= J:
            continue
        if not (valid_mask[j1] and valid_mask[j2]):
            continue
        x1, y1 = keypoints[j1, :2]
        x2, y2 = keypoints[j2, :2]
        if not (
            0 <= x1 < img.shape[1] and 0 <= y1 < img.shape[0] and 0 <= x2 < img.shape[1] and 0 <= y2 < img.shape[0]
        ):
            continue
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, line_thickness)

    # Draw keypoints
    for j_idx in range(J):
        if not valid_mask[j_idx]:
            continue
        x, y = keypoints[j_idx, :2]
        if not (0 <= x < img.shape[1] and 0 <= y < img.shape[0]):
            continue
        cv2.circle(img, (int(x), int(y)), keypoint_radius, color, -1)


def draw_reprojected_skeleton(
    img: np.ndarray,
    keypoints: np.ndarray,
    valid_mask: np.ndarray,
    dataset: str,
    color: tuple[int, int, int],
    line_thickness: int = 5,
    keypoint_radius: int = 8,
) -> None:
    """Draw a reprojected 3D skeleton ``(J, 2)`` onto an image, in-place.

    Thin wrapper over :func:`draw_skeleton_2d` for reprojected poses, which
    carry an explicit per-joint ``valid_mask`` rather than a confidence column.
    """
    draw_skeleton_2d(
        img,
        keypoints,
        dataset,
        color,
        valid_mask=valid_mask,
        line_thickness=line_thickness,
        keypoint_radius=keypoint_radius,
    )


def draw_skeleton_with_label(
    img: np.ndarray,
    keypoints: np.ndarray,
    match_id: int,
    color: tuple[int, int, int],
    dataset: str,
    confidence_threshold: float = 0.3,
    line_thickness: int = 10,
    keypoint_radius: int = 16,
    font_scale: float = 3.0,
    font_thickness: int = 2,
    text_offset_x: int = 10,
    text_offset_y: int = -10,
    neck_joint_idx: int = 0,
) -> None:
    """Draw 2D skeleton with the ID label near the panoptic neck joint (index 0)."""
    J = keypoints.shape[0]

    draw_skeleton_2d(
        img,
        keypoints,
        dataset,
        color,
        None,
        confidence_threshold,
        line_thickness,
        keypoint_radius,
    )

    if neck_joint_idx < J:
        x, y, conf = keypoints[neck_joint_idx]
        if conf > confidence_threshold:
            label = str(match_id) if match_id != -1 else "?"
            text_pos = (int(x) + text_offset_x, int(y) + text_offset_y)
            cv2.putText(
                img,
                label,
                text_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                font_thickness,
                cv2.LINE_AA,
            )


def aggregate_multiview_images(images: list[np.ndarray], top_row_count: int = 3) -> np.ndarray:
    """Aggregate multi-view images into a single visualization."""
    num_images = len(images)
    if num_images == 0:
        raise ValueError("Input list of images cannot be empty.")

    if num_images == 1:
        return images[0]

    if num_images <= top_row_count:
        return cv2.hconcat(images)

    img_c = images[0].shape[2]
    img_dtype = images[0].dtype

    top_row = cv2.hconcat(images[:top_row_count])
    bottom_images = cv2.hconcat(images[top_row_count:])

    h_top, w_top, _ = top_row.shape
    h_bottom, w_bottom, _ = bottom_images.shape

    # Pad the shorter row to match the width of the longer row
    if w_top > w_bottom:
        pad_width = w_top - w_bottom
        left_pad_w = pad_width // 2
        right_pad_w = pad_width - left_pad_w
        left_pad = np.zeros((h_bottom, left_pad_w, img_c), dtype=img_dtype)
        right_pad = np.zeros((h_bottom, right_pad_w, img_c), dtype=img_dtype)
        bottom_row = cv2.hconcat([left_pad, bottom_images, right_pad])
    elif w_bottom > w_top:
        pad_width = w_bottom - w_top
        left_pad_w = pad_width // 2
        right_pad_w = pad_width - left_pad_w
        left_pad = np.zeros((h_top, left_pad_w, img_c), dtype=img_dtype)
        right_pad = np.zeros((h_top, right_pad_w, img_c), dtype=img_dtype)
        top_row = cv2.hconcat([left_pad, top_row, right_pad])
        bottom_row = bottom_images
    else:
        bottom_row = bottom_images

    return cv2.vconcat([top_row, bottom_row])


def add_frame_info_to_image(
    img: np.ndarray,
    frame_num: int,
    objective_value: float | None = None,
    font_scale: float = 5.0,
    thickness: int = 3,
    margin: int = 50,
) -> None:
    """Add frame number and optional objective value to bottom right of image (in-place)."""
    text = f"{frame_num:08d}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (255, 255, 255)

    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    img_h, img_w, _ = img.shape

    org_x = img_w - text_w - margin
    org_y = img_h - margin
    org = (org_x, org_y)

    cv2.putText(img, text, org, font, font_scale, color, thickness, cv2.LINE_AA)

    if objective_value is not None:
        obj_text = f"{objective_value:.4f}"
        cv2.putText(
            img,
            obj_text,
            (org[0], org[1] - 200),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


class VideoWriterManager:
    """Manager for video writing, supporting single output video."""

    def __init__(self, video_path: Path, fps: int = 15, codec: str = "mp4v"):
        self.video_path = video_path
        self.fps = fps
        self.fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer: cv2.VideoWriter | None = None
        self.size: tuple[int, int] | None = None

    def write_frame(self, frame: np.ndarray) -> None:
        """Write a frame to the video."""
        h, w = frame.shape[:2]

        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.video_path), self.fourcc, self.fps, (w, h))
            self.size = (w, h)
        else:
            if (w, h) != self.size:
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_LINEAR)

        self.writer.write(frame)

    def release(self) -> Path | None:
        """Release the video writer and return path if video was created."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            return self.video_path
        return None


def save_image(img: np.ndarray, output_path: Path, jpeg_quality: int = 20) -> None:
    """Save image as JPEG."""
    cv2.imwrite(str(output_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])


def visualize_frame(
    mv_images: np.ndarray,
    all_keypoints: np.ndarray,
    ilp_match_map: dict[tuple[int, int], int],
    hungarian_matches: dict[tuple[int, int], int],
    proj_uv_np: np.ndarray,
    valid_3d_np: np.ndarray,
    weights_vnj: np.ndarray | None,
    num_3d_people: int,
    config: "PipelineConfig",
    skeleton_type: str | None = None,
) -> np.ndarray:
    """Create visualization of 2D detections and reprojected 3D skeletons."""
    V_det, N_det, J, _ = all_keypoints.shape
    if skeleton_type is None:
        skeleton_type = "coco" if J == 17 else "panoptic"

    palette_bgr = get_color_palette(max(1, 10))
    output_images = mv_images.copy()
    all_matches = {**ilp_match_map, **hungarian_matches}

    for v_idx in range(V_det):
        img = output_images[v_idx]

        for n_idx in range(N_det):
            key = (v_idx, n_idx)
            person_kps = all_keypoints[v_idx, n_idx].copy()

            if not np.any(person_kps[:, 2] > config.confidence_threshold):
                continue

            if key in all_matches:
                match_id = all_matches[key]
                color = palette_bgr[match_id]
                if weights_vnj is not None:
                    person_kps[weights_vnj[v_idx, match_id] == 0, 2] = 0.0
            else:
                match_id = -1
                color = config.unmatched_color

            draw_skeleton_with_label(
                img,
                person_kps,
                match_id,
                color,
                skeleton_type,
                config.confidence_threshold,
                config.line_thickness,
                config.keypoint_radius,
                config.font_scale,
                config.font_thickness,
                config.text_offset_x,
                config.text_offset_y,
            )

    for v_idx in range(V_det):
        img = output_images[v_idx]
        for match_id in range(num_3d_people):
            draw_skeleton_2d(
                img,
                proj_uv_np[v_idx, match_id],
                skeleton_type,
                palette_bgr[match_id],
                valid_3d_np[match_id] > 0.5,
                0.3,
                max(1, config.line_thickness // 2),
                max(1, config.keypoint_radius // 2),
            )

    combined = aggregate_multiview_images(list(output_images))
    height, width = combined.shape[:2]
    scale = min(1.0, (config.visualization_max_width or width) / width,
                (config.visualization_max_height or height) / height)
    if scale < 1:
        combined = cv2.resize(combined, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return combined

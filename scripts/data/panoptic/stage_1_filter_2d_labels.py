import pickle
from pathlib import Path

import cv2  # Added for video creation
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon, box
from tqdm import tqdm

from compose.skeleton import JOINT_CONVENTIONS

# --- Configuration ---
INPUT_LABELS_FILE = Path("data", "panoptic", "pseudo_labels", "stage_0_labels_test.pkl")
OUTPUT_FILTERED_LABELS_FILE = Path("data", "panoptic", "pseudo_labels", "stage_1_labels_test.pkl")
OUTPUT_VISUALIZATION_DIR = Path("data", "panoptic", "pseudo_labels", "visualization", "stage_1_filtering")
PATH_TO_DATA = Path("data", "panoptic")  # Path to the original image data
CONTAINMENT_THRESHOLD = 0.95  # Threshold for removing a smaller bbox inside a larger one
IMAGE_HALF_SIZE = True  # Flag to half the size of images for visualization
JPEG_QUALITY = 85  # JPEG quality for optimized saving
VIDEO_FPS = 30  # Frames per second for the output video
CLEANUP_IMAGES_AFTER_VIDEO = True  # Set to True to delete JPGs after creating video
OKS_THRESHOLD = 0.65  # how similar two poses must be to be considered the same person
KP_VIS_THRESH = 0.20  # minimum keypoint score to count as “visible” in OKS

# Create output directories
OUTPUT_VISUALIZATION_DIR.mkdir(exist_ok=True, parents=True)

# COCO 17 keypoint sigmas (official) divided by 10
_COCO_SIGMAS = (
    np.array(
        [0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89],
        dtype=np.float32,
    )
    / 10.0
)
_COCO_SIGMAS2 = _COCO_SIGMAS**2


def oks_between_coco17(a_kps: np.ndarray, b_kps: np.ndarray, ref_area: float, vis_thresh: float) -> float:
    """
    a_kps, b_kps: (17,3) with (x,y,score). COCO order.
    ref_area: scalar area used as 's' in OKS (use the larger bbox area of the pair).
    vis_thresh: keypoint score threshold to consider a joint visible.

    Returns: OKS in [0,1].
    """
    if ref_area <= 0:
        return 0.0

    a_xy = a_kps[:, :2]
    b_xy = b_kps[:, :2]
    a_v = a_kps[:, 2] >= vis_thresh
    b_v = b_kps[:, 2] >= vis_thresh
    vis = a_v & b_v

    if not np.any(vis):
        return 0.0

    d2 = np.sum((a_xy - b_xy) ** 2, axis=1).astype(np.float32)  # (17,)
    denom = 2.0 * ref_area * _COCO_SIGMAS2  # (17,)

    # Avoid /0 for joints with extremely small variances (not expected here but safe)
    denom = np.maximum(denom, 1e-12)

    e = np.exp(-d2 / denom)  # (17,)
    oks = float(e[vis].mean())
    return oks


# --- Helper function for BBox calculation ---
def _calculate_intersection_area(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculates the intersection area of two bounding boxes in [x, y, w, h] format."""
    box1_x1, box1_y1, box1_x2, box1_y2 = box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]
    box2_x1, box2_y1, box2_x2, box2_y2 = box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]
    inter_x1, inter_y1 = max(box1_x1, box2_x1), max(box1_y1, box2_y1)
    inter_x2, inter_y2 = min(box1_x2, box2_x2), min(box1_y2, box2_y2)
    inter_width, inter_height = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    return inter_width * inter_height


def filter_contained_bboxes_with_pose(
    bboxes: np.ndarray,  # (N,5) [x,y,w,h,score]
    kps_coco17: np.ndarray,  # (N,17,3) COCO (x,y,score)
    contain_thresh: float,  # e.g., 0.95
    oks_thresh: float,  # e.g., 0.60
    kp_vis_thresh: float,  # e.g., 0.20
) -> np.ndarray:
    """
    Remove a smaller box only if:
      1) The intersection covers > contain_thresh of the smaller box's area, and
      2) The two poses are similar (OKS >= oks_thresh).

    Returns:
      is_kept_mask: (N,) bool
    """
    N = bboxes.shape[0]
    if N < 2:
        return np.ones(N, dtype=bool)

    areas = bboxes[:, 2] * bboxes[:, 3]
    areas = np.where(areas > 0, areas, 1e-6).astype(np.float32)
    is_kept = np.ones(N, dtype=bool)

    for i in range(N):
        if not is_kept[i]:
            continue
        for j in range(i + 1, N):
            if not is_kept[j]:
                continue

            inter = _calculate_intersection_area(bboxes[i], bboxes[j])
            # identify smaller
            if areas[i] < areas[j]:
                smaller, bigger = i, j
            else:
                smaller, bigger = j, i

            cover = inter / areas[smaller]
            if cover <= contain_thresh:
                continue

            # poses must also overlap (same person)
            ref_area = max(areas[i], areas[j])
            oks = oks_between_coco17(kps_coco17[i], kps_coco17[j], ref_area, kp_vis_thresh)

            if oks >= oks_thresh:
                is_kept[smaller] = False  # drop the smaller duplicate

    return is_kept


# --- Filter Definition ---
class FilterBBoxByPosition:
    """
    Filters predictions where the bounding box is FULLY WITHIN
    a defined "forbidden" polygon area (edge-inclusive).
    """

    def __init__(self):
        self.config = {
            "00_03": [
                (0.00, 946.70),
                (80.70, 901.30),
                (172.83, 851.70),
                (335.78, 800.69),
                (527.10, 768.10),
                (403.80, 340.20),
                (137.40, 259.40),
                (0.00, 289.20),
            ],
            "00_12": [
                (821.80, 537.10),
                (933.74, 513.04),
                (1115.12, 505.96),
                (1191.63, 521.54),
                (1224.22, 294.83),
                (1235.56, 144.63),
                (1085.30, 0.00),
                (857.20, 0.00),
                (777.90, 158.80),
                (749.54, 348.67),
            ],
            "00_13": [
                (1484.95, 282.08),
                (1646.50, 374.20),
                (1802.35, 565.47),
                (1833.52, 673.16),
                (1920.00, 549.90),
                (1920.00, 0.00),
                (1712.70, 0.00),
                (1551.50, 0.00),
            ],
            "00_06": [],
            "00_23": [],
            "00_02": [
                (624.70, 0.00),
                (612.07, 62.54),
                (725.41, 256.16),
                (980.42, 218.38),
                (1024.49, 100.32),
                (1040.00, 0.00),
                (907.17, 0.00),
            ],
            "00_04": [
                (0.00, 66.92),
                (210.67, 142.82),
                (276.78, 481.26),
                (53.25, 726.82),
                (0.00, 683.04),
            ],
            "00_07": [
                (382.25, 153.84),
                (372.80, 347.46),
                (549.10, 509.60),
                (760.10, 445.00),
                (821.43, 221.53),
                (651.42, 59.39),
            ],
            "00_18": [
                (0.00, 295.38),
                (235.85, 479.69),
                (265.80, 786.60),
                (0.00, 989.70),
            ],
            "00_01": [],
            "00_10": [],
            "00_16": [],
            "00_19": [],
            "00_22": [
                (369.70, 268.80),
                (314.60, 481.30),
                (434.20, 696.90),
                (711.20, 652.80),
                (767.90, 407.30),
                (626.20, 231.00),
            ],
            "00_30": [],
        }
        # Pre-build shapely polygons for speed
        self.polys = {k: (Polygon(v) if v else None) for k, v in self.config.items()}

    def _is_fully_within(self, person_box_xywh: np.ndarray, poly: Polygon | None) -> bool:
        if poly is None:
            return False
        x, y, w, h = map(float, person_box_xywh[:4])
        if w <= 0 or h <= 0:
            return False
        rect = box(x, y, x + w, y + h)  # rectangle geometry
        return poly.covers(rect)  # edge-inclusive (covers includes boundary)

    def __call__(self, bbox_xywh: np.ndarray, camera_view: str) -> bool:
        """
        Returns True if this bbox should be KEPT, False if it should be filtered out.
        """
        # NOTE: If a dynamic camera is found that isn't in config, get() returns None
        # and _is_fully_within correctly handles it by returning False (keeps the bbox).
        poly = self.polys.get(camera_view)
        return not self._is_fully_within(bbox_xywh, poly)


# --- Keypoint Conversion ---
class Convert2DKeypoints:
    """Converts 2D Keypoints from COCO format to Panoptic format."""

    def __init__(self):
        self.PANOPTIC = [
            "neck",
            "nose",
            "mid-hip",
            "left_shoulder",
            "left_elbow",
            "left_wrist",
            "left_hip",
            "left_knee",
            "left_ankle",
            "right_shoulder",
            "right_elbow",
            "right_wrist",
            "right_hip",
            "right_knee",
            "right_ankle",
        ]
        self.COCO17 = [
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ]
        self.mapping = [-1] * len(self.PANOPTIC)
        for i, p_kp in enumerate(self.PANOPTIC):
            if p_kp in self.COCO17:
                self.mapping[i] = self.COCO17.index(p_kp)
        self.coco_indices = {
            name: self.COCO17.index(name) for name in ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
        }
        self.panoptic_indices = {name: self.PANOPTIC.index(name) for name in ["neck", "mid-hip"]}

    def __call__(self, kps: np.ndarray) -> np.ndarray:
        num_persons = kps.shape[0]
        if num_persons == 0:
            return np.zeros((0, 15, 3), dtype=kps.dtype)
        xy, s = kps[:, :, :2], kps[:, :, 2]
        panoptic_xy = np.zeros((num_persons, 15, 2), dtype=xy.dtype)
        panoptic_s = np.zeros((num_persons, 15), dtype=s.dtype)
        panoptic_xy[:, self.panoptic_indices["neck"]] = (
            xy[:, self.coco_indices["left_shoulder"]] + xy[:, self.coco_indices["right_shoulder"]]
        ) / 2.0
        panoptic_s[:, self.panoptic_indices["neck"]] = np.minimum(
            s[:, self.coco_indices["left_shoulder"]], s[:, self.coco_indices["right_shoulder"]]
        )
        panoptic_xy[:, self.panoptic_indices["mid-hip"]] = (
            xy[:, self.coco_indices["left_hip"]] + xy[:, self.coco_indices["right_hip"]]
        ) / 2.0
        panoptic_s[:, self.panoptic_indices["mid-hip"]] = np.minimum(
            s[:, self.coco_indices["left_hip"]], s[:, self.coco_indices["right_hip"]]
        )
        for p_idx, c_idx in enumerate(self.mapping):
            if c_idx != -1:
                panoptic_xy[:, p_idx], panoptic_s[:, p_idx] = xy[:, c_idx], s[:, c_idx]
        return np.dstack((panoptic_xy, panoptic_s))


# --- Visualization Functions ---
def draw_predictions_on_image(
    image: Image.Image, kps: np.ndarray, bboxes: np.ndarray, convention: str, title: str = ""
):
    draw = ImageDraw.Draw(image)
    try:
        font, title_font = ImageFont.truetype("arial.ttf", 15), ImageFont.truetype("arial.ttf", 20)
    except IOError:
        font, title_font = ImageFont.load_default(), ImageFont.load_default()
    if title:
        draw.text((5, 5), title, fill="yellow", font=title_font)
    for i in range(bboxes.shape[0]):
        keypoints, scores, bbox = kps[i, :, :2], kps[i, :, 2], bboxes[i, :4]
        x, y, w, h, score = bbox[0], bbox[1], bbox[2], bbox[3], bboxes[i, 4]
        draw.rectangle([x, y, x + w, y + h], outline="lime", width=2)
        text = f"Score: {score:.2f}"
        try:
            text_bbox = draw.textbbox((x, y - 20), text, font=font)
        except AttributeError:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            text_bbox = (x, y - 20, x + tw, y - 20 + th)
        draw.rectangle(text_bbox, fill="lime")
        draw.text((text_bbox[0], text_bbox[1]), text, fill="black", font=font)
        if convention in JOINT_CONVENTIONS:
            for start, end in JOINT_CONVENTIONS[convention]:
                if scores[start] > 0.3 and scores[end] > 0.3:
                    draw.line([tuple(keypoints[start]), tuple(keypoints[end])], fill="cyan", width=1)


def create_multi_view_comparison_visualization(
    img_paths,
    kps_before,
    bboxes_before,
    kps_after,
    bboxes_after,
    out_path,
    frame_title,
    half_size,
    quality,
    camera_views_order,
):
    first_path = next(iter(img_paths.values()), None)
    if not first_path or not first_path.exists():
        return
    base_w, base_h = Image.open(first_path).size
    target_w, target_h = (base_w // 2, base_h // 2) if half_size else (base_w, base_h)
    scale = 0.5 if half_size else 1.0

    # Dynamic Layout Logic: Try to fit up to 3 columns per side
    num_cams = len(camera_views_order)
    cols = min(3, num_cams) if num_cams > 0 else 1
    rows = int(np.ceil(num_cams / cols)) if num_cams > 0 else 1

    comp_w, comp_h = target_w * cols * 2, target_h * rows + 60
    comp_img = Image.new("RGB", (comp_w, comp_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(comp_img)

    try:
        main_font = ImageFont.truetype("arial.ttf", 30)
    except IOError:
        main_font = ImageFont.load_default()

    draw.text((target_w * cols / 2, 5), "Before Filtering", fill="white", font=main_font, anchor="mm")
    draw.text((target_w * (cols + cols / 2), 5), "After Filtering", fill="white", font=main_font, anchor="mm")

    for idx, cam_view in enumerate(camera_views_order):
        if cam_view not in img_paths or not img_paths[cam_view].exists():
            continue

        orig_img = Image.open(img_paths[cam_view]).convert("RGB")
        if half_size:
            orig_img = orig_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

        img_before = orig_img.copy()
        img_after = orig_img.copy()

        kps_before_view = kps_before.get(cam_view, np.zeros((0, 17, 3))).copy()
        bboxes_before_view = bboxes_before.get(cam_view, np.zeros((0, 5))).copy()
        kps_after_view = kps_after.get(cam_view, np.zeros((0, 15, 3))).copy()
        bboxes_after_view = bboxes_after.get(cam_view, np.zeros((0, 5))).copy()

        if scale != 1.0:
            if kps_before_view.shape[0] > 0:
                kps_before_view[:, :, :2] *= scale
            if bboxes_before_view.shape[0] > 0:
                bboxes_before_view[:, :4] *= scale
            if kps_after_view.shape[0] > 0:
                kps_after_view[:, :, :2] *= scale
            if bboxes_after_view.shape[0] > 0:
                bboxes_after_view[:, :4] *= scale

        draw_predictions_on_image(img_before, kps_before_view, bboxes_before_view, "coco", f"View {cam_view}")
        draw_predictions_on_image(img_after, kps_after_view, bboxes_after_view, "panoptic", f"View {cam_view}")

        col = idx % cols
        row = idx // cols

        before_x, before_y = col * target_w, row * target_h + 50
        after_x = (col + cols) * target_w
        after_y = before_y

        comp_img.paste(img_before, (before_x, before_y))
        comp_img.paste(img_after, (after_x, after_y))

    if frame_title:
        draw.text((comp_w / 2, 10), frame_title, fill="red", font=main_font, anchor="mt")
    comp_img.save(out_path, optimize=True, quality=quality)


# --- Video Creation Function ---
def create_video_from_frames(image_dir: Path, sequence_name: str, fps: int, cleanup_images: bool):
    """Creates a video from the generated visualization frames for a sequence."""
    print(f"\nCreating video for sequence: {sequence_name}...")
    image_files = sorted(image_dir.glob(f"filter_vis_{sequence_name}_frame_*.jpg"))
    if not image_files:
        print(f"Warning: No image files found for sequence {sequence_name}. Skipping video creation.")
        return
    first_frame = cv2.imread(str(image_files[0]))
    if first_frame is None:
        print(f"Error: Could not read first frame from {image_files[0]}. Skipping video creation.")
        return
    height, width, _ = first_frame.shape
    video_path = image_dir / f"{sequence_name}_visualization.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    video = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    for img_path in tqdm(image_files, desc=f"Compiling video for {sequence_name}", leave=False):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Warning: Could not read frame from {img_path}. Skipping.")
            continue
        frame_num_str = img_path.stem.split("_")[-1]
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_position = (width - 300, height - 30)
        cv2.putText(frame, f"Frame: {int(frame_num_str)}", text_position, font, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
        video.write(frame)
    video.release()
    print(f"Successfully created video: {video_path}")
    if cleanup_images:
        print("Cleaning up individual image files...")
        for img_path in image_files:
            try:
                img_path.unlink()
            except OSError as e:
                print(f"Error deleting file {img_path}: {e}")
        print("Cleanup complete.")


# --- Main Processing Function ---
def filter_and_visualize_predictions():
    """Loads pose data, applies filters, saves data, and creates visualizations and videos."""
    if not INPUT_LABELS_FILE.exists():
        print(f"Error: Input file not found: {INPUT_LABELS_FILE}")
        return
    with INPUT_LABELS_FILE.open("rb") as f:
        data = pickle.load(f)

    # --- DYNAMIC CAMERA EXTRACTION ---
    camera_views_set = set()
    for frames in data.values():
        for frame_data in frames.values():
            if "2D" in frame_data:
                camera_views_set.update(frame_data["2D"].keys())

    camera_views_order = sorted(list(camera_views_set))
    print(f"Detected {len(camera_views_order)} unique camera views: {camera_views_order}")

    bbox_filter, kps_converter, filtered_data = FilterBBoxByPosition(), Convert2DKeypoints(), {}
    print("Starting Stage 2: Filtering, converting, and visualizing...")
    for sequence_name, frames in data.items():
        filtered_data[sequence_name] = {}
        sequence_image_dir = PATH_TO_DATA / sequence_name / "hdImgs"
        for frame_num, frame_data in tqdm(frames.items(), desc=f"Processing {sequence_name}", leave=False):
            filtered_data[sequence_name][frame_num] = {"2D": {}}
            frame_kps_before, frame_bboxes_before = {}, {}
            frame_kps_after, frame_bboxes_after, frame_img_paths = {}, {}, {}

            for cam_view in camera_views_order:
                view_data = frame_data["2D"].get(cam_view)
                frame_img_paths[cam_view] = sequence_image_dir / cam_view / f"{cam_view}_{frame_num:08d}.jpg"
                if not view_data:
                    frame_kps_before[cam_view], frame_bboxes_before[cam_view] = np.zeros((0, 17, 3)), np.zeros((0, 5))
                    frame_kps_after[cam_view], frame_bboxes_after[cam_view] = np.zeros((0, 15, 3)), np.zeros((0, 5))
                    continue
                kps_before, bboxes_before = view_data["keypoints_xys"], view_data["bbox_xywhs"]
                if bboxes_before.shape[0] > 0:
                    bboxes_before = bboxes_before.copy()
                    bboxes_before[:, 0] = np.clip(bboxes_before[:, 0], 0, 1919)
                    bboxes_before[:, 1] = np.clip(bboxes_before[:, 1], 0, 1079)
                    bboxes_before[:, 2] = np.clip(bboxes_before[:, 2], 1, 1920 - bboxes_before[:, 0])
                    bboxes_before[:, 3] = np.clip(bboxes_before[:, 3], 1, 1080 - bboxes_before[:, 1])
                indices_pos = [i for i, bbox in enumerate(bboxes_before) if bbox_filter(bbox, cam_view)]
                kps_after_pos, bboxes_after_pos = kps_before[indices_pos], bboxes_before[indices_pos]
                containment_mask = (
                    filter_contained_bboxes_with_pose(
                        bboxes_after_pos,
                        kps_after_pos,  # still COCO here (before conversion)
                        CONTAINMENT_THRESHOLD,
                        OKS_THRESHOLD,
                        KP_VIS_THRESH,
                    )
                    if bboxes_after_pos.shape[0] > 1
                    else np.ones(bboxes_after_pos.shape[0], dtype=bool)
                )

                kps_after_containment, bboxes_after_final = (
                    kps_after_pos[containment_mask],
                    bboxes_after_pos[containment_mask],
                )
                kps_after_panoptic = kps_converter(kps_after_containment)
                filtered_data[sequence_name][frame_num]["2D"][cam_view] = {
                    "keypoints_xys": kps_after_panoptic,
                    "bbox_xywhs": bboxes_after_final,
                }
                frame_kps_before[cam_view], frame_bboxes_before[cam_view] = kps_before, bboxes_before
                frame_kps_after[cam_view], frame_bboxes_after[cam_view] = kps_after_panoptic, bboxes_after_final

            # Note: I've updated the signature below to pass camera_views_order for when you uncomment it
            out_vis_path = OUTPUT_VISUALIZATION_DIR / f"filter_vis_{sequence_name}_frame_{frame_num:06d}.jpg"
            create_multi_view_comparison_visualization(
                frame_img_paths,
                frame_kps_before,
                frame_bboxes_before,
                frame_kps_after,
                frame_bboxes_after,
                out_vis_path,
                f"{sequence_name} - Frame {frame_num:06d}",
                IMAGE_HALF_SIZE,
                JPEG_QUALITY,
                camera_views_order # Passed dynamically here
            )
        create_video_from_frames(OUTPUT_VISUALIZATION_DIR, sequence_name, VIDEO_FPS, CLEANUP_IMAGES_AFTER_VIDEO)
    try:
        with OUTPUT_FILTERED_LABELS_FILE.open("wb") as f:
            pickle.dump(filtered_data, f)
        print(f"\nSuccessfully filtered data and saved to {OUTPUT_FILTERED_LABELS_FILE}")
        print(f"Sequence videos are saved in {OUTPUT_VISUALIZATION_DIR}")
    except IOError as e:
        print(f"Error saving filtered data: {e}")


if __name__ == "__main__":
    filter_and_visualize_predictions()

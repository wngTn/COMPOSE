"""Filter EgoHumans COCO-17 2D pseudo-labels."""

from __future__ import annotations

import argparse
import math
import pickle
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon, box
from tqdm import tqdm

from compose.config import sequence_slug
from compose.data.base import atomic_pickle_dump
from compose.data.detection_filter import oks_between_coco17
from compose.data.ego_humans import STAGE_0_LABELS, TEST_DETECTIONS
from compose.skeleton import JOINT_CONVENTIONS


DEFAULT_IMAGE_SIZE = (3840, 2160)
# Exclusion polygons in the original 3840 × 2160 fencing camera images.
FENCING_REGIONS = {
    "cam01": [
        (1327.20, 528.00), (1305.20, 1353.00), (1987.60, 1341.10), (1993.20, 558.30),
    ],
    "cam02": [
        (0.00, 22.70), (1009.50, 218.30), (988.40, 1307.50), (0.00, 1466.20),
    ],
    "cam05": [
        (295.10, 220.40), (1113.90, 364.20), (1094.10, 1303.70), (221.30, 1367.40),
    ],
    "cam11": [
        (2937.30, 0.00), (2996.30, 1325.90), (3840.00, 1561.30), (3840.00, 0.00), (3082.96, 0.00),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply duplicate and camera-region filtering to EgoHumans COCO-17 stage 0 labels."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/ego_humans"),
        help="EgoHumans dataset root containing the activity folders.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help=f"Stage 0 labels (default: <data-root>/{STAGE_0_LABELS}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TEST_DETECTIONS,
        help=f"Filtered detections (default: {TEST_DETECTIONS}).",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        help="Override the built-in fencing regions with a custom CVAT XML file.",
    )
    parser.add_argument("--containment-threshold", type=float, default=0.95)
    parser.add_argument("--oks-threshold", type=float, default=0.65)
    parser.add_argument("--keypoint-visibility-threshold", type=float, default=0.20)
    parser.add_argument(
        "--visualization-dir",
        type=Path,
        help="Montage directory (default: <data-root>/detections/previews/stage_1).",
    )
    parser.add_argument(
        "--visualize-every",
        type=int,
        default=0,
        help="Save before/after montages every N frames per sequence; 0 disables it.",
    )
    parser.add_argument(
        "--visualization-scale",
        type=float,
        default=0.2,
        help="Scale of each 3840x2160 camera image in a montage.",
    )
    args = parser.parse_args()
    args.input = args.input or args.data_root / STAGE_0_LABELS
    args.visualization_dir = args.visualization_dir or args.data_root / "detections/previews/stage_1"
    for name in (
        "containment_threshold",
        "oks_threshold",
        "keypoint_visibility_threshold",
    ):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.visualize_every < 0:
        parser.error("--visualize-every cannot be negative")
    if args.visualization_scale <= 0:
        parser.error("--visualization-scale must be positive")
    return args


class ForbiddenRegions:
    """Image regions where detections are excluded for each fencing camera."""

    def __init__(
        self,
        polygons: dict[str, list[Polygon]],
        image_sizes: dict[str, tuple[int, int]],
    ) -> None:
        self.polygons = polygons
        self.image_sizes = image_sizes

    @classmethod
    def from_cvat(cls, annotation_path: Path) -> ForbiddenRegions:
        root = ET.parse(annotation_path).getroot()
        polygons: dict[str, list[Polygon]] = defaultdict(list)
        image_sizes: dict[str, tuple[int, int]] = {}

        for image in root.findall("image"):
            image_name = Path(image.attrib["name"]).name
            match = re.match(r"^(cam\d+)_", image_name)
            if not match:
                continue
            camera = match.group(1)
            image_sizes[camera] = (
                int(image.attrib["width"]),
                int(image.attrib["height"]),
            )
            for polygon_node in image.findall("polygon"):
                if polygon_node.attrib.get("label") != "Filter":
                    continue
                points = [
                    tuple(float(value) for value in point.split(","))
                    for point in polygon_node.attrib["points"].split(";")
                ]
                polygon = Polygon(points)
                if not polygon.is_valid:
                    polygon = polygon.buffer(0)
                if not polygon.is_empty:
                    polygons[camera].append(polygon)

        if not polygons:
            raise ValueError(f"No 'Filter' polygons were found in {annotation_path}")
        return cls(dict(polygons), image_sizes)

    def image_size(self, camera: str) -> tuple[int, int]:
        return self.image_sizes.get(camera, DEFAULT_IMAGE_SIZE)

    def keep(self, sequence: str, camera: str, bbox_xywh: np.ndarray) -> bool:
        if not (sequence.startswith("03_fencing/") or sequence.endswith("_fencing")):
            return True
        x, y, width, height = map(float, bbox_xywh[:4])
        if width <= 0 or height <= 0:
            return False
        detection_box = box(x, y, x + width, y + height)
        return not any(polygon.covers(detection_box) for polygon in self.polygons.get(camera, []))


def intersection_area(first: np.ndarray, second: np.ndarray) -> float:
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(
        float(first[0] + first[2]),
        float(second[0] + second[2]),
    )
    bottom = min(
        float(first[1] + first[3]),
        float(second[1] + second[3]),
    )
    return max(right - left, 0.0) * max(bottom - top, 0.0)


def duplicate_keep_mask(
    bboxes: np.ndarray,
    keypoints: np.ndarray,
    containment_threshold: float,
    oks_threshold: float,
    visibility_threshold: float,
) -> np.ndarray:
    count = bboxes.shape[0]
    keep = np.ones(count, dtype=bool)
    if count < 2:
        return keep

    areas = np.maximum(bboxes[:, 2] * bboxes[:, 3], 1e-6)
    for first_index in range(count):
        if not keep[first_index]:
            continue
        for second_index in range(first_index + 1, count):
            if not keep[second_index]:
                continue
            smaller = first_index if areas[first_index] < areas[second_index] else second_index
            coverage = intersection_area(bboxes[first_index], bboxes[second_index]) / areas[smaller]
            if coverage <= containment_threshold:
                continue
            oks = oks_between_coco17(
                keypoints[first_index],
                keypoints[second_index],
                float(max(areas[first_index], areas[second_index])),
                visibility_threshold,
            )
            if oks >= oks_threshold:
                keep[smaller] = False
                if smaller == first_index:
                    break
    return keep


def clip_detections(
    keypoints: np.ndarray,
    bboxes: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3):
        raise ValueError(f"Invalid keypoint shape: {keypoints.shape}")
    if bboxes.ndim != 2 or bboxes.shape[1] != 5:
        raise ValueError(f"Invalid bbox shape: {bboxes.shape}")
    if keypoints.shape[0] != bboxes.shape[0]:
        raise ValueError("Keypoint and bbox detection counts do not match")
    if bboxes.shape[0] == 0:
        return (
            keypoints.astype(np.float32, copy=False),
            bboxes.astype(np.float32, copy=False),
        )

    width, height = image_size
    clipped = bboxes.astype(np.float32, copy=True)
    x1 = np.clip(clipped[:, 0], 0, width)
    y1 = np.clip(clipped[:, 1], 0, height)
    x2 = np.clip(clipped[:, 0] + clipped[:, 2], 0, width)
    y2 = np.clip(clipped[:, 1] + clipped[:, 3], 0, height)
    clipped[:, 0] = x1
    clipped[:, 1] = y1
    clipped[:, 2] = x2 - x1
    clipped[:, 3] = y2 - y1
    valid = (clipped[:, 2] > 0) & (clipped[:, 3] > 0)
    return (
        keypoints[valid].astype(np.float32, copy=False),
        clipped[valid],
    )


def empty_filtered_view() -> dict[str, np.ndarray]:
    return {
        "keypoints_xys": np.empty((0, 17, 3), dtype=np.float32),
        "bbox_xywhs": np.empty((0, 5), dtype=np.float32),
    }


def filter_view(
    sequence: str,
    camera: str,
    view_data: dict,
    regions: ForbiddenRegions,
    containment_threshold: float,
    oks_threshold: float,
    visibility_threshold: float,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    keypoints = np.asarray(view_data["keypoints_xys"], dtype=np.float32)
    bboxes = np.asarray(view_data["bbox_xywhs"], dtype=np.float32)
    keypoints, bboxes = clip_detections(
        keypoints,
        bboxes,
        regions.image_size(camera),
    )
    initial_count = bboxes.shape[0]

    position_indices = np.asarray(
        [index for index, bbox in enumerate(bboxes) if regions.keep(sequence, camera, bbox)],
        dtype=np.int64,
    )
    keypoints = keypoints[position_indices]
    bboxes = bboxes[position_indices]
    after_position_count = bboxes.shape[0]

    keep_duplicates = duplicate_keep_mask(
        bboxes,
        keypoints,
        containment_threshold,
        oks_threshold,
        visibility_threshold,
    )
    keypoints = keypoints[keep_duplicates]
    bboxes = bboxes[keep_duplicates]
    result = {
        "keypoints_xys": keypoints.astype(np.float32, copy=False),
        "bbox_xywhs": bboxes.astype(np.float32, copy=False),
    }
    stats = {
        "input": initial_count,
        "position_removed": initial_count - after_position_count,
        "duplicate_removed": after_position_count - bboxes.shape[0],
        "output": bboxes.shape[0],
    }
    return result, stats


def draw_predictions(
    image: Image.Image,
    keypoints: np.ndarray,
    bboxes: np.ndarray,
    convention: str,
    polygons: list[Polygon],
    scale: float,
) -> None:
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    for polygon in polygons:
        points = [(round(x * scale), round(y * scale)) for x, y in polygon.exterior.coords]
        draw.line(points, fill="orange", width=3, joint="curve")

    for person_index, bbox in enumerate(bboxes):
        x, y, width, height, score = bbox
        draw.rectangle(
            (x, y, x + width, y + height),
            outline="lime",
            width=2,
        )
        draw.text(
            (x, max(y - 16, 0)),
            f"{score:.2f}",
            fill="lime",
            font=font,
        )
        person_keypoints = keypoints[person_index]
        for start, end in JOINT_CONVENTIONS[convention]:
            if person_keypoints[start, 2] > 0.3 and person_keypoints[end, 2] > 0.3:
                draw.line(
                    (
                        tuple(person_keypoints[start, :2]),
                        tuple(person_keypoints[end, :2]),
                    ),
                    fill="cyan",
                    width=2,
                )


def create_comparison(
    data_root: Path,
    sequence: str,
    frame: int,
    before: dict[str, dict[str, np.ndarray]],
    after: dict[str, dict[str, np.ndarray]],
    regions: ForbiddenRegions,
    output_path: Path,
    scale: float,
) -> None:
    cameras = sorted(before)
    if not cameras:
        return
    target_width = round(DEFAULT_IMAGE_SIZE[0] * scale)
    target_height = round(DEFAULT_IMAGE_SIZE[1] * scale)
    camera_columns = min(3, len(cameras))
    rows = math.ceil(len(cameras) / camera_columns)
    header_height = 40
    montage = Image.new(
        "RGB",
        (
            2 * camera_columns * target_width,
            header_height + rows * target_height,
        ),
        (28, 28, 28),
    )
    montage_draw = ImageDraw.Draw(montage)
    montage_draw.text(
        (camera_columns * target_width // 2, 10),
        "Before filtering",
        fill="white",
        anchor="ma",
    )
    montage_draw.text(
        (3 * camera_columns * target_width // 2, 10),
        "After filtering",
        fill="white",
        anchor="ma",
    )

    for index, camera in enumerate(cameras):
        image_path = data_root / sequence / "exo" / camera / "images" / f"{frame:05d}.jpg"
        if not image_path.is_file():
            continue
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize(
                (target_width, target_height),
                Image.Resampling.LANCZOS,
            )
        before_image = image.copy()
        after_image = image.copy()

        before_keypoints = before[camera]["keypoints_xys"].copy()
        before_bboxes = before[camera]["bbox_xywhs"].copy()
        after_keypoints = after[camera]["keypoints_xys"].copy()
        after_bboxes = after[camera]["bbox_xywhs"].copy()
        before_keypoints[:, :, :2] *= scale
        before_bboxes[:, :4] *= scale
        after_keypoints[:, :, :2] *= scale
        after_bboxes[:, :4] *= scale
        polygons = regions.polygons.get(camera, []) if sequence.startswith("03_fencing/") else []
        draw_predictions(
            before_image,
            before_keypoints,
            before_bboxes,
            "coco",
            polygons,
            scale,
        )
        draw_predictions(
            after_image,
            after_keypoints,
            after_bboxes,
            "coco",
            polygons,
            scale,
        )

        column = index % camera_columns
        row = index // camera_columns
        y = header_height + row * target_height
        montage.paste(before_image, (column * target_width, y))
        montage.paste(
            after_image,
            ((camera_columns + column) * target_width, y),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(output_path, quality=88)


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    input_path = args.input.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Stage 0 labels not found: {input_path}")
    with input_path.open("rb") as handle:
        source_data = pickle.load(handle)

    if args.annotations is None:
        regions = ForbiddenRegions(
            polygons={camera: [Polygon(vertices)] for camera, vertices in FENCING_REGIONS.items()},
            image_sizes={},
        )
    else:
        regions = ForbiddenRegions.from_cvat(args.annotations)
    print("Loaded fencing filters for cameras: " + ", ".join(sorted(regions.polygons)))
    filtered_data: dict = {}
    totals = {
        "input": 0,
        "position_removed": 0,
        "duplicate_removed": 0,
        "output": 0,
    }
    position_removals_by_camera: dict[str, int] = defaultdict(int)

    for sequence, frames in source_data.items():
        filtered_frames = {}
        for frame_index, (frame, frame_data) in enumerate(
            tqdm(
                sorted(frames.items()),
                desc=f"Filtering {sequence}",
                leave=False,
            )
        ):
            before_views = frame_data.get("2D", {})
            after_views = {}
            for camera, view_data in before_views.items():
                if view_data is None:
                    after_views[camera] = empty_filtered_view()
                    continue
                filtered_view, stats = filter_view(
                    sequence,
                    camera,
                    view_data,
                    regions,
                    args.containment_threshold,
                    args.oks_threshold,
                    args.keypoint_visibility_threshold,
                )
                after_views[camera] = filtered_view
                for name, value in stats.items():
                    totals[name] += value
                position_removals_by_camera[camera] += stats["position_removed"]

            filtered_frames[frame] = {"2D": after_views}
            if args.visualize_every > 0 and frame_index % args.visualize_every == 0:
                create_comparison(
                    data_root,
                    sequence,
                    int(frame),
                    before_views,
                    after_views,
                    regions,
                    args.visualization_dir.resolve() / sequence_slug(sequence) / f"frame_{int(frame):05d}.jpg",
                    args.visualization_scale,
                )
        filtered_data[sequence] = filtered_frames

    atomic_pickle_dump(filtered_data, args.output.resolve())
    print(
        f"Saved stage 1 labels to {args.output.resolve()}\n"
        f"Detections: {totals['input']} input, "
        f"{totals['position_removed']} removed by fencing regions, "
        f"{totals['duplicate_removed']} duplicate removals, "
        f"{totals['output']} output"
    )
    summary = ", ".join(
        f"{camera}={count}" for camera, count in sorted(position_removals_by_camera.items()) if count > 0
    )
    if summary:
        print(f"Fencing-region removals by camera: {summary}")


if __name__ == "__main__":
    main()

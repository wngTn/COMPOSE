"""Create COCO-17 2D pseudo-labels for EgoHumans exocentric images."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    RTDetrImageProcessor,
    RTDetrV2ForObjectDetection,
    VitPoseForPoseEstimation,
)

from compose.config import sequence_slug
from compose.data.base import atomic_pickle_dump
from compose.data.ego_humans import ACTIVITY_GROUPS, STAGE_0_LABELS
from compose.skeleton import JOINT_CONVENTIONS


RTDETR_MODEL_NAME = "PekingU/rtdetr_v2_r101vd"
VITPOSE_MODEL_NAME = "usyd-community/vitpose-plus-huge"
NUM_KEYPOINTS = 17
NUM_DEFAULT_CAMERAS = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RT-DETR and ViTPose++ on EgoHumans exocentric views.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/ego_humans"),
        help="EgoHumans dataset root containing the activity folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=f"Output pickle path (default: <data-root>/{STAGE_0_LABELS}).",
    )
    parser.add_argument(
        "--visualization-dir",
        type=Path,
        help="Overlay directory (default: <data-root>/detections/previews/stage_0).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=8,
        help=(
            "Process every Nth fitted-GT frame. The default yields 2.5 labeled "
            "frames/s from native 20 FPS data, matching Panoptic's 30/12 rate."
        ),
    )
    parser.add_argument(
        "--sequences",
        nargs="*",
        help="Optional relative sequence names, e.g. 03_fencing/001_fencing.",
    )
    parser.add_argument(
        "--cameras",
        nargs="*",
        help=(
            "Optional camera override, e.g. cam01 cam02. By default, use the "
            "first eight cameras present for every sequence in an activity."
        ),
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Maximum processed frames per sequence, useful for validation.",
    )
    parser.add_argument(
        "--visualize-every",
        type=int,
        default=0,
        help="Save a prediction overlay every N processed frames; 0 disables it.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing output pickle and skip completed frames.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved sequences, cameras, and frame counts without inference.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "float32", "float16"),
        default="auto",
        help="Inference precision; auto uses float16 on CUDA and float32 on CPU.",
    )
    args = parser.parse_args()
    args.output = args.output or args.data_root / STAGE_0_LABELS
    args.visualization_dir = args.visualization_dir or args.data_root / "detections/previews/stage_0"
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.visualize_every < 0:
        parser.error("--visualize-every cannot be negative")
    return args


def discover_sequences(data_root: Path) -> list[str]:
    sequences: list[str] = []
    for group in ACTIVITY_GROUPS:
        group_dir = data_root / group
        if not group_dir.is_dir():
            continue
        sequences.extend(
            f"{group}/{path.name}" for path in sorted(group_dir.iterdir()) if path.is_dir() and path.name[:1].isdigit()
        )
    return sequences


def camera_sort_key(camera: str) -> tuple[int, str]:
    suffix = camera.removeprefix("cam")
    return (int(suffix), camera) if suffix.isdigit() else (10_000, camera)


def cameras_available_throughout(sequence_dir: Path) -> set[str]:
    required_frames = {path.stem for path in (sequence_dir / "processed_data" / "fit_poses3d").glob("*.npy")}
    exo_dir = sequence_dir / "exo"
    if not exo_dir.is_dir() or not required_frames:
        return set()
    cameras = set()
    for camera_dir in exo_dir.iterdir():
        image_dir = camera_dir / "images"
        if not camera_dir.is_dir() or not image_dir.is_dir():
            continue
        available_frames = {path.stem for path in image_dir.glob("*.jpg")}
        if required_frames <= available_frames:
            cameras.add(camera_dir.name)
    return cameras


def build_camera_plan(
    data_root: Path,
    sequences: list[str],
) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
    available_by_sequence = {sequence: cameras_available_throughout(data_root / sequence) for sequence in sequences}
    default_by_group: dict[str, list[str]] = {}
    for group in ACTIVITY_GROUPS:
        group_sequences = [sequence for sequence in sequences if sequence.startswith(f"{group}/")]
        if not group_sequences:
            continue
        common = set.intersection(*(available_by_sequence[sequence] for sequence in group_sequences))
        selected = sorted(common, key=camera_sort_key)[:NUM_DEFAULT_CAMERAS]
        if len(selected) < NUM_DEFAULT_CAMERAS:
            raise RuntimeError(
                f"{group} has only {len(selected)} cameras available throughout every sequence: {selected}"
            )
        default_by_group[group] = selected
    return available_by_sequence, default_by_group


def resolve_cameras(
    sequence: str,
    available_by_sequence: dict[str, set[str]],
    default_by_group: dict[str, list[str]],
    requested_cameras: set[str] | None,
) -> list[str]:
    available = available_by_sequence[sequence]
    if requested_cameras is not None:
        return sorted(available & requested_cameras, key=camera_sort_key)
    group = sequence.split("/", maxsplit=1)[0]
    return default_by_group[group]


def sampled_pose_files(
    sequence_dir: Path,
    interval: int,
    max_frames: int | None,
) -> list[Path]:
    files = sorted((sequence_dir / "processed_data" / "fit_poses3d").glob("*.npy"))[::interval]
    return files[:max_frames] if max_frames is not None else files


def empty_view() -> dict[str, np.ndarray]:
    return {
        "keypoints_xys": np.empty((0, NUM_KEYPOINTS, 3), dtype=np.float32),
        "bbox_xywhs": np.empty((0, 5), dtype=np.float32),
    }


class PoseEstimator:
    """RT-DETR person detector followed by COCO-17 ViTPose++."""

    def __init__(
        self,
        device: str,
        precision: str = "auto",
        rtdetr_model_name: str = RTDETR_MODEL_NAME,
        vitpose_model_name: str = VITPOSE_MODEL_NAME,
    ) -> None:
        self.device = torch.device(device)
        if precision == "float16" and self.device.type != "cuda":
            raise ValueError("float16 inference requires a CUDA device")
        self.dtype = (
            torch.float16
            if precision == "float16" or (precision == "auto" and self.device.type == "cuda")
            else torch.float32
        )
        print(f"Using device: {self.device}, precision: {self.dtype}")
        self.person_processor = RTDetrImageProcessor.from_pretrained(
            rtdetr_model_name,
            use_fast=True,
        )
        self.person_model = RTDetrV2ForObjectDetection.from_pretrained(
            rtdetr_model_name,
            dtype=self.dtype,
        ).to(self.device)  # type: ignore[arg-type]
        self.pose_processor = AutoImageProcessor.from_pretrained(
            vitpose_model_name,
            backend="torchvision",
        )
        self.pose_model = VitPoseForPoseEstimation.from_pretrained(
            vitpose_model_name,
            dtype=self.dtype,
        ).to(self.device)  # type: ignore[arg-type]
        self.person_model.eval()
        self.pose_model.eval()

    def predict(self, image: Image.Image) -> dict[str, np.ndarray]:
        detector_inputs = self.person_processor(
            images=image,
            return_tensors="pt",
        ).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            detector_outputs = self.person_model(**detector_inputs)

        result = self.person_processor.post_process_object_detection(
            detector_outputs,
            target_sizes=torch.tensor([image.size[::-1]]),  # type: ignore[arg-type]
            threshold=0.5,
        )[0]
        person_mask = result["labels"] == 0
        person_boxes = result["boxes"][person_mask]
        person_scores = result["scores"][person_mask]
        if person_boxes.shape[0] == 0:
            return empty_view()

        boxes_xywh = person_boxes.detach().cpu().numpy().astype(np.float32, copy=True)
        boxes_xywh[:, 2:] -= boxes_xywh[:, :2]

        pose_inputs = self.pose_processor(
            images=image,
            boxes=[boxes_xywh.tolist()],
            return_tensors="pt",
        ).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            pose_outputs = self.pose_model(
                **pose_inputs,
                dataset_index=torch.tensor([0], device=self.device),
            )
        if pose_outputs.heatmaps is not None:
            pose_outputs.heatmaps = pose_outputs.heatmaps.float()
        pose_results = self.pose_processor.post_process_pose_estimation(
            pose_outputs,
            boxes=[boxes_xywh.tolist()],
        )[0]

        keypoints: list[np.ndarray] = []
        bboxes: list[np.ndarray] = []
        detection_scores = person_scores.detach().cpu().numpy()
        for index, prediction in enumerate(pose_results):
            xy = np.asarray(prediction["keypoints"], dtype=np.float32)
            scores = np.asarray(prediction["scores"], dtype=np.float32)
            if xy.shape[0] < NUM_KEYPOINTS or scores.shape[0] < NUM_KEYPOINTS:
                continue
            keypoints.append(np.column_stack((xy[:NUM_KEYPOINTS], scores[:NUM_KEYPOINTS])))
            bboxes.append(np.append(boxes_xywh[index], detection_scores[index]).astype(np.float32))

        if not keypoints:
            return empty_view()
        return {
            "keypoints_xys": np.stack(keypoints).astype(np.float32),
            "bbox_xywhs": np.stack(bboxes).astype(np.float32),
        }


def visualize_predictions(
    image: Image.Image,
    view_data: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()

    keypoints = view_data["keypoints_xys"]
    bboxes = view_data["bbox_xywhs"]
    for person_index, bbox in enumerate(bboxes):
        x, y, width, height, score = bbox
        draw.rectangle(
            (x, y, x + width, y + height),
            outline="lime",
            width=5,
        )
        draw.text((x, max(y - 28, 0)), f"{score:.2f}", fill="lime", font=font)
        person_keypoints = keypoints[person_index]
        for start, end in JOINT_CONVENTIONS["coco"]:
            if person_keypoints[start, 2] > 0.3 and person_keypoints[end, 2] > 0.3:
                draw.line(
                    (
                        tuple(person_keypoints[start, :2]),
                        tuple(person_keypoints[end, :2]),
                    ),
                    fill="cyan",
                    width=4,
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=90)


def process_sequence(
    data_root: Path,
    sequence: str,
    cameras: list[str],
    pose_files: list[Path],
    estimator: PoseEstimator,
    processed_frames: dict,
    visualization_dir: Path,
    visualize_every: int,
) -> None:
    sequence_dir = data_root / sequence
    for sampled_index, pose_path in enumerate(tqdm(pose_files, desc=f"Processing {sequence}")):
        frame = int(pose_path.stem)
        if frame in processed_frames:
            continue

        poses = np.load(pose_path, allow_pickle=True).item()
        frame_data = {
            "3D": {human_name: {"joints17": np.asarray(pose, dtype=np.float32)} for human_name, pose in poses.items()},
            "2D": {},
        }

        for camera in cameras:
            image_path = sequence_dir / "exo" / camera / "images" / f"{frame:05d}.jpg"
            if not image_path.is_file():
                print(f"Warning: image not found: {image_path}")
                frame_data["2D"][camera] = empty_view()
                continue

            try:
                with Image.open(image_path) as source_image:
                    image = source_image.convert("RGB")
            except OSError as error:
                print(f"Warning: failed to process {image_path}: {error}")
                frame_data["2D"][camera] = empty_view()
                continue

            view_data = estimator.predict(image)
            frame_data["2D"][camera] = view_data
            if visualize_every > 0 and sampled_index % visualize_every == 0:
                output_name = f"{sequence_slug(sequence)}__{camera}__{frame:05d}.jpg"
                visualize_predictions(
                    image,
                    view_data,
                    visualization_dir / output_name,
                )

        processed_frames[frame] = frame_data


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    output_path = args.output.resolve()
    all_sequences = discover_sequences(data_root)
    available_by_sequence, default_by_group = build_camera_plan(
        data_root,
        all_sequences,
    )
    for group, cameras in default_by_group.items():
        print(f"{group} common cameras: {', '.join(cameras)}")

    sequences = all_sequences
    if args.sequences:
        requested = set(args.sequences)
        unknown = requested - set(sequences)
        if unknown:
            raise ValueError(f"Unknown EgoHumans sequences: {sorted(unknown)}")
        sequences = [sequence for sequence in sequences if sequence in requested]

    requested_cameras = set(args.cameras) if args.cameras else None
    work: dict[str, tuple[list[str], list[Path]]] = {}
    for sequence in sequences:
        sequence_dir = data_root / sequence
        cameras = resolve_cameras(
            sequence,
            available_by_sequence,
            default_by_group,
            requested_cameras,
        )
        pose_files = sampled_pose_files(
            sequence_dir,
            args.interval,
            args.max_frames,
        )
        if not cameras or not pose_files:
            print(f"Warning: skipping {sequence}: {len(cameras)} cameras, {len(pose_files)} frames")
            continue
        work[sequence] = (cameras, pose_files)

    for sequence, (cameras, pose_files) in work.items():
        print(f"{sequence}: {len(cameras)} cameras, {len(pose_files)} frames ({', '.join(cameras)})")
    if args.dry_run:
        print(f"Dry run complete: {len(work)} sequences")
        return
    if not work:
        raise RuntimeError("No EgoHumans sequence/camera/frame work was found")

    processed_data: dict = {}
    if args.resume and output_path.is_file():
        with output_path.open("rb") as handle:
            processed_data = pickle.load(handle)
        print(f"Resuming from {output_path}")

    estimator = PoseEstimator(args.device, args.precision)
    for sequence, (cameras, pose_files) in work.items():
        sequence_frames = processed_data.setdefault(sequence, {})
        process_sequence(
            data_root,
            sequence,
            cameras,
            pose_files,
            estimator,
            sequence_frames,
            args.visualization_dir.resolve(),
            args.visualize_every,
        )
        atomic_pickle_dump(processed_data, output_path)
        print(f"Checkpointed {sequence} to {output_path}")

    print(f"Saved stage 0 labels to {output_path}")


if __name__ == "__main__":
    main()

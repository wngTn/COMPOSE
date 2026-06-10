"""
Visualize pose estimation results from pickle file.

Located at tools/visualize.py

Generates per-sequence videos and compressed images showing:
- Multi-view 2D detections with match IDs
- Reprojected 3D poses
- Frame layout: 3 views on top row, 2 views on bottom row

Details:
- Image loading and processing (single worker by default)
- Video encoding via OpenCV (mp4v codec by default)
- Pre-allocated buffers to reduce memory allocation

Usage examples:
    # Visualize the most recent run for a dataset:
    python tools/visualize.py --dataset panoptic

    # Visualize a specific run directory:
    python tools/visualize.py --run-dir ./output/panoptic/<run_dir>

    # Point at an explicit pickle:
    python tools/visualize.py --pickle-path ./output/panoptic/<run_dir>/poses_<timestamp>.pkl

    # Adjust visualization parameters:
    python tools/visualize.py --run-dir <run_dir> --confidence-threshold 0.5 --line-thickness 8

    # Specify cameras (panel,node pairs):
    python tools/visualize.py --run-dir <run_dir> --cameras 0,3 0,6 0,12 0,13 0,23
"""

import argparse
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
from tqdm import tqdm

import json
import torch

from compose.camera import world_3d_to_img_2d
from compose.visualization import (
    VideoWriterManager,
    add_frame_info_to_image,
    draw_reprojected_skeleton,
    draw_skeleton_with_label,
    get_color_palette,
)


class MultiSequenceVideoManager:
    """Manages multiple VideoWriterManager instances, one per sequence."""

    def __init__(self, output_dir: Path, fps: int = 30, codec: str = "avc1"):
        self.output_dir = output_dir
        self.fps = fps
        self.codec = codec
        self.writers: dict[str, VideoWriterManager] = {}

    def write_frame(self, seq_name: str, frame: np.ndarray) -> None:
        """Write a frame to the appropriate sequence video."""
        if seq_name not in self.writers:
            video_path = self.output_dir / f"{seq_name}.mp4"
            self.writers[seq_name] = VideoWriterManager(video_path, fps=self.fps, codec=self.codec)
        self.writers[seq_name].write_frame(frame)

    def release_all(self) -> list[Path]:
        """Release all video writers and return list of created video paths."""
        paths = []
        for seq_name, writer in self.writers.items():
            path = writer.release()
            if path is not None:
                paths.append(path)
        self.writers.clear()
        return paths


class PanopticDatasetCamera:
    """
    Camera class for Panoptic dataset that loads and stores camera parameters.
    """

    def __init__(self, sequence_name: str, panel: int, node: int, root_dir: Path | None = None):
        if root_dir is None:
            root_dir = Path("data/panoptic")

        self.sequence_name = sequence_name
        self.panel = panel
        self.node = node
        self.camera_name = f"{panel:02d}_{node:02d}"

        sequence_path = root_dir / sequence_name
        cal_path = sequence_path / f"calibration_{sequence_name}.json"

        with cal_path.open("r") as f:
            calibration_data = json.load(f)

        cam_calib = next(
            (x for x in calibration_data.get("cameras", []) if x.get("name") == self.camera_name),
            None,
        )

        if cam_calib is None:
            raise ValueError(f"Camera {self.camera_name} not found in calibration file")

        M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        R_c2w_raw = np.asarray(cam_calib["R"], dtype=np.float32)
        t_w2c_raw = np.asarray(cam_calib["t"], dtype=np.float32)

        R_w2c = R_c2w_raw @ M
        R_c2w = R_w2c.T

        t_w2c = t_w2c_raw.copy()
        t_w2c *= 10.0

        t_c2w = -(R_w2c.T @ t_w2c)

        K = np.array(cam_calib["K"], dtype=np.float32)
        K_inv = np.linalg.inv(K)

        distCoef = np.array(cam_calib["distCoef"], dtype=np.float32)
        k = distCoef[[0, 1, 4]]
        p = distCoef[[2, 3]]

        self.R_w2c = R_w2c
        self.R_c2w = R_c2w
        self.t_w2c = t_w2c
        self.t_c2w = t_c2w
        self.K = K
        self.K_inv = K_inv
        self.k = k
        self.p = p
        self.distCoef = distCoef
        self.R = R_w2c
        self.t = t_w2c

    def to_vector(self, cam_idx: int = 0) -> np.ndarray:
        cam_vec = np.hstack(
            [
                self.R_w2c.flatten(),
                self.R_c2w.flatten(),
                self.t_w2c.flatten(),
                self.t_c2w.flatten(),
                self.K.flatten(),
                self.K_inv.flatten(),
                self.k.flatten(),
                self.p.flatten(),
                cam_idx,
            ]
        )
        return cam_vec.astype(np.float32)


# Image dimensions (Panoptic HD)
IMG_HEIGHT = 1080
IMG_WIDTH = 1920
BLANK_IMAGE = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)

# Unmatched detection color
UNMATCHED_COLOR = (128, 128, 128)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Visualize pose estimation results from pickle file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python tools/visualize.py --dataset panoptic                 # most recent run
  python tools/visualize.py --run-dir ./output/panoptic/<run_dir>
  python tools/visualize.py --pickle-path <path>/poses_<ts>.pkl
  python tools/visualize.py --run-dir <run_dir> --cameras 0,3 0,6 0,12 0,13 0,23
""",
    )

    # Dataset / path configuration
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Run directory under ./output/<dataset>/ (its poses_*.pkl is visualized).",
    )
    parser.add_argument(
        "--label-id",
        type=str,
        default=None,
        help="Run directory NAME under ./output/<dataset>/ (alternative to --run-dir).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="panoptic",
        choices=["panoptic"],
        help="Dataset name. Only 'panoptic' is supported: camera/image loading is "
             "panoptic-specific (hdImgs layout + PanopticDatasetCamera).",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to the dataset root (default: data/<dataset>)",
    )
    parser.add_argument(
        "--pickle-path",
        type=str,
        default=None,
        help="Path to the poses pickle file (default: auto-derived from dataset and label-id)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for videos and images (default: auto-derived from dataset and label-id)",
    )

    # Camera configuration
    parser.add_argument(
        "--cameras",
        type=str,
        nargs="+",
        default=["0,3", "0,6", "0,12", "0,13", "0,23"],
        help="Camera panel,node pairs (default: 0,3 0,6 0,12 0,13 0,23)",
    )

    # Visualization parameters
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.3,
        help="Confidence threshold for keypoint visibility (default: 0.3)",
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=10,
        help="Line thickness for skeleton drawing (default: 10)",
    )
    parser.add_argument(
        "--keypoint-radius",
        type=int,
        default=16,
        help="Keypoint circle radius (default: 16)",
    )
    parser.add_argument(
        "--font-scale",
        type=float,
        default=3.0,
        help="Font scale for text labels (default: 3.0)",
    )
    parser.add_argument(
        "--font-thickness",
        type=int,
        default=2,
        help="Font thickness for text labels (default: 2)",
    )
    parser.add_argument(
        "--text-offset-x",
        type=int,
        default=10,
        help="Horizontal text offset for labels (default: 10)",
    )
    parser.add_argument(
        "--text-offset-y",
        type=int,
        default=-10,
        help="Vertical text offset for labels (default: -10)",
    )

    # Video / output settings
    parser.add_argument(
        "--video-fps",
        type=int,
        default=30,
        help="Video frames per second (default: 30)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=20,
        help="JPEG compression quality 0-100 (default: 20)",
    )
    parser.add_argument(
        "--jpeg-save-interval",
        type=int,
        default=120,
        help="Save a JPEG snapshot every N frames (default: 120)",
    )

    # Parallelization
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Number of workers for parallel image loading (default: 1)",
    )

    args = parser.parse_args()

    # Derive default paths if not explicitly provided
    if args.dataset_path is None:
        args.dataset_path = str(Path("data", args.dataset))
    # Resolve which run to visualize: --pickle-path > --run-dir > --label-id > latest run.
    run_dir = None
    if args.pickle_path is None:
        if args.run_dir is not None:
            run_dir = Path(args.run_dir)
        elif args.label_id is not None:
            run_dir = Path("./output", args.dataset, args.label_id)
        else:
            base = Path("./output", args.dataset)
            runs = sorted((d for d in base.glob("*") if d.is_dir()), key=lambda d: d.stat().st_mtime) if base.exists() else []
            if not runs:
                raise FileNotFoundError(
                    f"No runs found under {base}. Pass --run-dir, --label-id, or --pickle-path."
                )
            run_dir = runs[-1]
            print(f"Visualizing most recent run: {run_dir}")
        matches = sorted(run_dir.glob("poses_*.pkl"))
        if not matches:
            raise FileNotFoundError(
                f"No poses_*.pkl found in {run_dir}; pass --pickle-path explicitly."
            )
        args.pickle_path = str(matches[0])
    if args.output_dir is None:
        out_base = run_dir if run_dir is not None else Path(args.pickle_path).parent
        args.output_dir = str(Path(out_base, "visualization"))

    # Convert to Path objects
    args.dataset_path = Path(args.dataset_path)
    args.pickle_path = Path(args.pickle_path)
    args.output_dir = Path(args.output_dir)

    # Parse camera tuples
    args.cameras = [tuple(int(x) for x in cam_str.split(",")) for cam_str in args.cameras]
    args.num_cameras = len(args.cameras)

    # Pre-compute color palette
    args.color_palette = get_color_palette(10)

    return args


def load_single_image(load_args: tuple) -> np.ndarray:
    """Load a single image (for parallel execution)."""
    img_path, use_blank = load_args
    if use_blank or not img_path.exists():
        return BLANK_IMAGE.copy()
    return cv2.imread(str(img_path), cv2.IMREAD_COLOR)


def load_images_parallel(
    seq_name: str,
    frame_num: int,
    executor: ThreadPoolExecutor,
    args: argparse.Namespace,
) -> list[np.ndarray]:
    """Load images for all cameras in parallel."""
    tasks = []
    for cam in args.cameras:
        img_path = (
            args.dataset_path
            / seq_name
            / "hdImgs"
            / f"{cam[0]:02d}_{cam[1]:02d}"
            / f"{cam[0]:02d}_{cam[1]:02d}_{frame_num:08d}.jpg"
        )
        tasks.append((img_path, False))

    results = list(executor.map(load_single_image, tasks))
    return results


@lru_cache(maxsize=32)
def load_camera_parameters_cached(seq_name: str, cameras: tuple) -> tuple:
    """Load and cache camera parameters for a sequence."""
    camera_dict = {}
    cam_params_list = []

    for cam_idx, cam in enumerate(cameras):
        cam_obj = PanopticDatasetCamera(seq_name, cam[0], cam[1])
        camera_dict[cam] = cam_obj
        cam_params_list.append(cam_obj.to_vector(cam_idx=cam_idx))

    cam_params = np.array(cam_params_list, dtype=np.float32)
    cam_params_torch = torch.from_numpy(cam_params)

    return camera_dict, cam_params, cam_params_torch


def extract_3d_poses(frame_data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract 3D poses from frame data."""
    data_3d = frame_data.get("3D", {})

    if "triangulated_keypoints_xyzs" not in data_3d:
        return np.zeros((0, 15, 3), dtype=np.float32), np.zeros((0, 15), dtype=bool)

    poses_3d = data_3d["triangulated_keypoints_xyzs"]
    valid_mask = np.ones((poses_3d.shape[0], poses_3d.shape[1]), dtype=bool)

    return poses_3d, valid_mask


def extract_2d_annotations(
    frame_data: dict,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict]:
    """Extract 2D annotations for all cameras."""
    data_2d = frame_data.get("2D", {})

    if not data_2d:
        return np.zeros((args.num_cameras, 0, 15, 3), dtype=np.float32), {}

    max_detections = 0
    num_joints = 15

    for cam in args.cameras:
        cam_key = f"{cam[0]:02d}_{cam[1]:02d}"
        if cam_key in data_2d:
            keypoints_xys = data_2d[cam_key]["keypoints_xys"]
            max_detections = max(max_detections, keypoints_xys.shape[0])
            num_joints = keypoints_xys.shape[1]

    if max_detections == 0:
        return np.zeros((args.num_cameras, 0, num_joints, 3), dtype=np.float32), {}

    keypoints_2d = np.zeros((args.num_cameras, max_detections, num_joints, 3), dtype=np.float32)
    match_map = {}

    for v_idx, cam in enumerate(args.cameras):
        cam_key = f"{cam[0]:02d}_{cam[1]:02d}"

        if cam_key not in data_2d:
            continue

        cam_data = data_2d[cam_key]
        keypoints_xys = cam_data["keypoints_xys"]
        person_ids = cam_data["person_ids"]

        N = keypoints_xys.shape[0]
        keypoints_2d[v_idx, :N] = keypoints_xys

        for n_idx in range(N):
            person_id = int(person_ids[n_idx])
            if person_id != -1:
                match_map[(v_idx, n_idx)] = person_id

    return keypoints_2d, match_map


def reproject_3d_poses_fast(
    poses_3d: np.ndarray,
    cam_params_torch: torch.Tensor,
) -> np.ndarray:
    """Reproject 3D poses to 2D using pre-converted torch tensor."""
    if poses_3d.shape[0] == 0:
        V = cam_params_torch.shape[0]
        return np.zeros((V, 0, poses_3d.shape[1], 2), dtype=np.float32)

    poses_3d_t = torch.from_numpy(poses_3d[..., :3])
    proj_uv, _ = world_3d_to_img_2d(poses_3d_t, cam_params_torch)
    return proj_uv.numpy()


def aggregate_multiview_images_fast(images: list[np.ndarray]) -> np.ndarray:
    """
    Aggregate multi-view images into a single visualization.
    Optimized version with pre-allocated output buffer.
    """
    # For 5 cameras: 3 top, 2 bottom centered
    top_row_count = 3
    img_h, img_w = images[0].shape[:2]

    # Top row: 3 images = 3*1920 = 5760 width
    top_width = top_row_count * img_w
    # Bottom row: 2 images = 2*1920 = 3840 width
    bottom_width = (len(images) - top_row_count) * img_w

    # Output dimensions
    out_h = 2 * img_h
    out_w = top_width

    # Pre-allocate output
    output = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # Place top row images
    for i in range(top_row_count):
        output[0:img_h, i * img_w : (i + 1) * img_w] = images[i]

    # Place bottom row images (centered)
    pad_left = (top_width - bottom_width) // 2
    for i, img_idx in enumerate(range(top_row_count, len(images))):
        x_start = pad_left + i * img_w
        output[img_h:out_h, x_start : x_start + img_w] = images[img_idx]

    return output


def draw_all_annotations(
    images: list[np.ndarray],
    keypoints_2d: np.ndarray,
    match_map: dict,
    proj_2d: np.ndarray,
    valid_3d: np.ndarray,
    args: argparse.Namespace,
) -> None:
    """Draw all annotations on images in-place."""
    V, N_max, J, _ = keypoints_2d.shape
    num_people = proj_2d.shape[1] if proj_2d.shape[0] > 0 else 0

    # Draw 2D detections
    for v_idx in range(V):
        img = images[v_idx]

        for n_idx in range(N_max):
            keypoints = keypoints_2d[v_idx, n_idx]

            if not np.any(keypoints[:, 2] > args.confidence_threshold):
                continue

            key = (v_idx, n_idx)
            if key in match_map:
                person_id = match_map[key]
                color = args.color_palette[person_id % 10]
            else:
                person_id = -1
                color = UNMATCHED_COLOR

            draw_skeleton_with_label(
                img,
                keypoints,
                person_id,
                color,
                args.dataset,
                args.confidence_threshold,
                args.line_thickness,
                args.keypoint_radius,
                args.font_scale,
                args.font_thickness,
                args.text_offset_x,
                args.text_offset_y,
            )

    # Draw reprojected 3D skeletons
    if num_people > 0:
        half_line = max(1, args.line_thickness // 2)
        half_radius = max(1, args.keypoint_radius // 2)

        for v_idx in range(V):
            img = images[v_idx]

            for person_id in range(num_people):
                color = args.color_palette[person_id]
                reproj_kps = proj_2d[v_idx, person_id]
                valid_mask = valid_3d[person_id]

                draw_reprojected_skeleton(
                    img,
                    reproj_kps,
                    valid_mask,
                    args.dataset,
                    color,
                    half_line,
                    half_radius,
                )


def process_frame(
    seq_name: str,
    frame_num: int,
    frame_data: dict,
    cam_params_torch: torch.Tensor,
    executor: ThreadPoolExecutor,
    args: argparse.Namespace,
) -> np.ndarray:
    """Process a single frame and return the combined visualization."""
    # Load images in parallel
    images = load_images_parallel(seq_name, frame_num, executor, args)

    # Extract data
    poses_3d, valid_3d = extract_3d_poses(frame_data)
    keypoints_2d, match_map = extract_2d_annotations(frame_data, args)

    # Reproject 3D poses
    if poses_3d.shape[0] > 0:
        proj_2d = reproject_3d_poses_fast(poses_3d, cam_params_torch)
    else:
        proj_2d = np.zeros((args.num_cameras, 0, 15, 2), dtype=np.float32)

    # Draw annotations in-place
    draw_all_annotations(images, keypoints_2d, match_map, proj_2d, valid_3d, args)

    # Aggregate views
    combined_image = aggregate_multiview_images_fast(images)

    # Add frame info
    add_frame_info_to_image(combined_image, frame_num)

    return combined_image


def main():
    """Main execution function."""
    args = parse_args()

    print("Loading poses from pickle file...")
    with open(args.pickle_path, "rb") as f:
        pose_data = pickle.load(f)

    print(f"Loaded data for {len(pose_data)} sequences")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    video_manager = MultiSequenceVideoManager(
        args.output_dir,
        fps=args.video_fps,
        codec="mp4v",
    )

    # Convert cameras list to tuple for lru_cache hashability
    cameras_tuple = tuple(args.cameras)

    # Thread pool for parallel image loading
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        for seq_name in tqdm(sorted(pose_data.keys()), desc="Processing sequences"):

            print(f"\nProcessing sequence: {seq_name}")

            seq_data = pose_data[seq_name]
            frame_numbers = sorted(seq_data.keys())

            # Load camera parameters (cached)
            _, _, cam_params_torch = load_camera_parameters_cached(seq_name, cameras_tuple)

            for frame_idx, frame_num in enumerate(tqdm(frame_numbers, desc="  Frames", leave=False)):

                frame_data = seq_data[frame_num]

                # Process frame
                combined_image = process_frame(
                    seq_name,
                    frame_num,
                    frame_data,
                    cam_params_torch,
                    executor,
                    args,
                )

                # Write video frame
                video_manager.write_frame(seq_name, combined_image)

                # Save JPEG periodically
                if frame_idx % args.jpeg_save_interval == 0:
                    img_path = args.output_dir / f"{seq_name}_frame_{frame_num:08d}.jpg"
                    cv2.imwrite(
                        str(img_path),
                        combined_image,
                        [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality],
                    )

    # Release all videos
    print("\nFinalizing videos...")
    video_paths = video_manager.release_all()

    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETE")
    print("=" * 80)
    print(f"\nOutput directory: {args.output_dir.resolve()}")
    print(f"\nVideos created ({len(video_paths)}):")
    for video_path in video_paths:
        print(f"  - {video_path.name}")
    print(f"\nJPEG images saved every {args.jpeg_save_interval} frames at {args.jpeg_quality}% quality")
    print("=" * 80)


if __name__ == "__main__":
    main()

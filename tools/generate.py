"""Estimate multi-view 3D poses from 2D detections.

Pipeline:
    1. Hypergraph construction over valid 2D detections
    2. Cue scoring (geometric / photometric)
    3. Correspondence matching (ILP or BP)
    4. Triangulation
    5. (Optional) Hungarian rematching of leftover detections
    6. Final triangulation with worst-view dropout
    7. Write visualization / prediction output

Usage:
    python tools/generate.py --config experiments/panoptic.yaml --split test
    python tools/generate.py --config experiments/panoptic.yaml --split test --matching-solver bp
    python tools/generate.py --config experiments/panoptic.yaml --split test --set pixel_threshold=1024 bp_damping=0.3
"""

import argparse
import logging
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from compose.camera import world_3d_to_img_2d
from compose.config import PipelineConfig, ResultsLogger, RunManager, sequence_slug
from compose.data import get_frame_cameras, get_image_path, load_dataset
from compose.cues import build_cues
from compose.filtering import AnatomicalFilter
from compose.pipeline import process_frame
from compose.visualization import (
    VideoWriterManager,
    add_frame_info_to_image,
    save_image,
    visualize_frame,
)

np.set_printoptions(suppress=True)
torch.set_printoptions(sci_mode=False)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="COMPOSE: Estimate multi-view 3D poses from 2D detections.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (only 'test' is shipped).")
    parser.add_argument("--name", type=str, default=None, help="Custom run name suffix for the output directory.")

    # --- Config overrides (applied on top of YAML + split) ---
    g = parser.add_argument_group("config overrides")
    g.add_argument("--matching-solver", choices=["ilp", "bp", "greedy"], default=None, help="Matching solver.")
    g.add_argument("--save-video", action=argparse.BooleanOptionalAction, default=None, help="Save output video.")
    g.add_argument("--sequences", nargs="+", default=None, help="Override sequences to process.")
    g.add_argument("--cameras", type=str, default=None, help="Camera preset name (e.g. CMU0, Shelf5).")
    g.add_argument("--interval", type=int, default=None, help="Frame sampling interval.")
    g.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count.")
    g.add_argument("--batch-size", type=int, default=None, help="DataLoader batch size.")
    g.add_argument("--output-dir", type=Path, default=None, help="Root output directory (default: ./output).")
    g.add_argument("--lam", type=float, default=None, help="Matching penalty per chosen hyperedge.")
    g.add_argument("--pixel-threshold", type=float, default=None, help="Geometric pixel threshold (px^2).")
    g.add_argument("--set", nargs="+", metavar="KEY=VALUE", default=None,
                    help="Set arbitrary config values (e.g. --set bp_damping=0.3 hedge_conf_thresh=0.5).")
    return parser.parse_args()


def setup_logger(log_path: Path) -> logging.Logger:
    """Setup logger that writes to file only (console output via tqdm)."""
    _logger = logging.getLogger("compose")
    _logger.setLevel(logging.DEBUG)
    _logger.handlers.clear()

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    _logger.addHandler(file_handler)
    _logger.propagate = False

    return _logger


def main():
    args = parse_args()

    # Build overrides from CLI flags (None values are dropped automatically)
    overrides = PipelineConfig.build_overrides(
        matching_solver=args.matching_solver,
        save_video=args.save_video,
        sequences=args.sequences,
        cameras=args.cameras,
        interval=args.interval,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        lam=args.lam,
        pixel_threshold=args.pixel_threshold,
        set=args.set,
    )

    config = PipelineConfig.from_yaml(args.config, split=args.split, overrides=overrides or None)
    run_name = args.name if args.name is not None else "_".join(map(sequence_slug, config.sequences))
    run = RunManager(base_dir=config.output_dir / config.dataset, name=run_name)

    logger = setup_logger(run.run_dir / "pipeline.log")
    run.save_config(config)

    logger.info("=" * 60)
    logger.info("POSE ESTIMATION PIPELINE STARTED")
    logger.info("=" * 60)
    logger.info(f"Config file: {args.config}")
    logger.info(f"Sequences: {config.sequences} ({len(config.sequences)} sequences)")
    logger.info(f"Cameras: {config.cameras}")
    logger.info(f"Run directory: {run.run_dir}")
    logger.info(f"Save video: {config.save_video}")

    dataset = load_dataset(config)
    config.root_id = dataset.root_id

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(config.num_workers > 0),
    )
    logger.info(f"Using device: {device}")

    cues = build_cues(config.cues, num_views=config.V, device=device)
    logger.info("Cue chain: " + " -> ".join(f"{c.name}({type(c).__name__})" for c in cues))

    anatomical_filter = AnatomicalFilter(
        config.dataset, convention_2d=dataset.convention_2d, convert=dataset.convert,
    ).to(device)

    logger.info(f"Using mask-aware hyperedge builder (V={config.V}, N={config.N}, J={config.J})")

    video_manager = None
    if config.save_video:
        video_manager = VideoWriterManager(run.video_path, fps=config.video_fps, codec=config.video_codec)

    pose_data: dict[str, dict[int, dict]] = {}
    predictions: list[np.ndarray] = []

    for idx, data_batch in enumerate(tqdm(loader, desc="Processing frames")):
        frame = data_batch["frame"][0]
        seq_name = data_batch["sequence"][0]

        prediction, frame_output, ilp_matches, hungarian_matches, weights_filtered = process_frame(
            data_batch,
            cues,
            anatomical_filter,
            config,
            device,
        )

        num_3d_people = prediction.shape[0]
        predictions.append(prediction)

        frame_num = int(frame.item())
        pose_data.setdefault(seq_name, {})[frame_num] = frame_output

        # --- Visualization ---
        save_preview = config.save_image_interval > 0 and idx % config.save_image_interval == 0
        if num_3d_people and (save_preview or config.save_video):
            cameras = get_frame_cameras(data_batch, config.cameras)
            img_paths = [get_image_path(config.dataset, config.dataset_path, seq_name, cam, frame_num) for cam in cameras]
            mv_imgs = [cv2.imread(str(p)) for p in img_paths]
            missing = [str(p) for p, im in zip(img_paths, mv_imgs) if im is None]
            if missing:
                raise FileNotFoundError(
                    f"Could not read {len(missing)} view image(s), e.g. {missing[0]}. "
                    f"Have the dataset images been downloaded and extracted? See the README Data section."
                )
            mv_images = np.array(dataset.prepare_visualization_images(mv_imgs, seq_name, cameras))

            cam_params_vec = data_batch["cam_params_vec"].to(device)
            Xw_people_viz = torch.from_numpy(prediction[:, :, :3]).to(device)
            cam_params_btv = cam_params_vec.unsqueeze(1)
            proj_uv_viz, mask = world_3d_to_img_2d(Xw_people_viz, cam_params_btv)
            proj_uv_viz[~mask.squeeze(-1)] = -1.0
            proj_uv_np_viz = proj_uv_viz[0, 0].detach().cpu().numpy()
            valid_3d_np_viz = prediction[:, :, -1]
            all_keypoints_np = data_batch["keypoints_xys"].squeeze(0).cpu().numpy()

            combined_image = visualize_frame(
                mv_images,
                all_keypoints_np,
                ilp_matches,
                hungarian_matches,
                proj_uv_np_viz,
                valid_3d_np_viz,
                weights_filtered if num_3d_people > 0 else None,
                num_3d_people,
                config,
                skeleton_type=dataset.convention_2d,
            )

            add_frame_info_to_image(
                combined_image,
                frame_num,
                None,
                font_scale=config.font_scale,
                thickness=config.font_thickness,
            )

            if config.save_video and video_manager is not None:
                video_manager.write_frame(combined_image)

            if save_preview:
                save_image(combined_image, run.get_image_path(seq_name, frame_num), config.jpeg_quality)

    # --- Finalize ---
    if config.save_video and video_manager is not None:
        video_path = video_manager.release()
        if video_path:
            logger.info(f"Video saved: {video_path}")

    with open(run.pickle_path, "wb") as f:
        pickle.dump(pose_data, f)

    logger.info(f"Poses saved to: {run.pickle_path.resolve()}")

    eval_msg = dataset.evaluate(predictions).strip()

    results_logger = ResultsLogger(run.results_path)
    results_logger.log(eval_msg)
    results_logger.log(f"\nResults saved to: {run.results_path}")
    results_logger.save()

    logger.info(eval_msg)
    logger.info("PIPELINE COMPLETED")

    print(f"\nRun complete -> {run.run_dir}")
    print("Next steps:")
    print(f"  uv run python tools/evaluate.py --run-dir {run.run_dir}")
    if config.dataset == "panoptic":
        print(f"  uv run python tools/visualize.py --run-dir {run.run_dir} --dataset {config.dataset}")
    elif config.dataset == "ego_humans":
        print(f"  uv run python tools/evaluate.py --run-dir {run.run_dir} --visualize --vis-interval 128")


if __name__ == "__main__":
    main()

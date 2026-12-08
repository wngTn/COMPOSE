import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

from compose.data.pose_estimator import PoseEstimator as RTDetrPoseEstimator

PANOPTIC_SEQUENCES_TRAIN = [
    # "160422_ultimatum1", # Train
    # "160224_haggling1", # Train
    # "160226_haggling1", # Train
    # "161202_haggling1", # Train
    # "160906_ian1", # Train
    # "160906_ian2", # Train
    # "160906_ian3", # Train
    # "160906_band1", # Train
    # "160906_band2", # Train
    "160906_pizza1",
    "160422_haggling1",
    "160906_ian5",
    "160906_band4",
]

# Target HD Camera Views
# TARGET_VIEWS = {1, 2, 3, 4, 6, 7, 10, 12, 13, 16, 18, 19, 22, 23, 30} # All Views
TARGET_VIEWS = {3, 6, 12, 13, 23} # Default Views

# Frame processing interval
INTERVAL = 12

OUTPUT_VISUALIZATION = Path("preparation", "data", "stage_0_visualization")
OUTPUT_VISUALIZATION.mkdir(exist_ok=True, parents=True)

# Output Path
OUTPUT_2D_POSE_FILE = Path("data", "panoptic", "pseudo_labels", "stage_0_labels_test.pkl")
OUTPUT_2D_POSE_FILE.parent.mkdir(exist_ok=True, parents=True)

VITPOSE_MODEL_NAME = "usyd-community/vitpose-plus-huge"
RTDETR_MODEL_NAME = "PekingU/rtdetr_v2_r101vd"
PATH_TO_DATA = Path("data", "panoptic")


class PoseEstimator(RTDetrPoseEstimator):
    """Use Panoptic's original RT-DETR loader with the v2 checkpoint."""

    @staticmethod
    def _load_detector(model_name):
        processor = RTDetrImageProcessor.from_pretrained(model_name, use_fast=True)
        return processor, RTDetrForObjectDetection.from_pretrained(model_name)


def process_panoptic_train_data(
    data_root: Path, output_path: Path, sequences_to_process: list, interval: int = 12
) -> None:
    """Write 2D detections and 3D ground truth for the selected Panoptic sequences."""
    processed_data = {}
    pose_estimator = PoseEstimator(
        output_dir=OUTPUT_VISUALIZATION, rtdetr_model_name=RTDETR_MODEL_NAME, vitpose_model_name=VITPOSE_MODEL_NAME
    )
    num_keypoints = len(pose_estimator.pose_model.config.label2id)

    for sequence_path in sorted(data_root.iterdir()):
        if sequence_path.name not in sequences_to_process:
            continue

        processed_data[sequence_path.name] = {}
        annotation_3d_path = sequence_path / "hdPose3d_stage1_coco19"
        hd_imgs_path = sequence_path / "hdImgs"

        if not annotation_3d_path.exists() or not hd_imgs_path.exists():
            print(f"Warning: Data paths missing for {sequence_path.name}. Skipping.")
            continue

        # Get sorted list of annotation files and slice it by the interval
        annotation_files_to_process = sorted(annotation_3d_path.iterdir())[::interval]

        for annotation_file in tqdm(annotation_files_to_process, desc=f"Processing {sequence_path.name}"):
            if not annotation_file.is_file():
                continue

            try:
                frame_num = int(annotation_file.stem.split("_")[-1])
                with annotation_file.open("r", encoding="utf-8") as f:
                    annotation_3d = json.load(f)
            except (ValueError, json.JSONDecodeError, IndexError) as e:
                print(f"Error processing annotation {annotation_file.name}: {e}. Skipping.")
                continue

            body_dicts_3d = annotation_3d.get("bodies", [])
            joints_3d_data = {}
            if body_dicts_3d:
                for body_dict in body_dicts_3d:
                    person_id = body_dict.get("id")
                    joints_3d = body_dict.get("joints19")
                    if person_id is not None and joints_3d is not None:
                        joints_3d_data[person_id] = {"joints19": joints_3d}

            joints_2d_data = {}
            for view_path in sorted(hd_imgs_path.iterdir()):
                cam_view = view_path.name

                # Extract the integer camera ID (handles '00_16', '00_01', etc.)
                try:
                    cam_id = int(cam_view.split("_")[-1])
                except ValueError:
                    continue  # Skip files/folders that don't match the expected naming convention

                # Filter out views that are not in our target list
                if cam_id not in TARGET_VIEWS:
                    continue

                img_path = view_path / f"{cam_view}_{frame_num:08d}.jpg"

                if not img_path.exists():
                    print(f"Image not found: {img_path}. Skipping.")
                    joints_2d_data[cam_view] = {
                        "keypoints_xys": np.empty((0, num_keypoints, 3), dtype=np.float32),
                        "bbox_xywhs": np.empty((0, 5), dtype=np.float32),
                    }
                    continue

                try:
                    image = Image.open(img_path).convert("RGB")
                    pose_predictions_2d = pose_estimator.get_2d_pose_predictions(image)

                    if pose_predictions_2d:
                        all_keypoints_xys = []
                        all_bbox_xywhs = []

                        for person_pose in pose_predictions_2d:
                            # Create (J, 3) array for (x, y, score)
                            keypoints_xy = person_pose["keypoints"]
                            scores = person_pose["scores"][:, np.newaxis]
                            keypoints_xys = np.concatenate((keypoints_xy, scores), axis=1)
                            all_keypoints_xys.append(keypoints_xys)

                            # Create (5,) array for (x, y, w, h, score)
                            bbox_xywh = person_pose["bbox"]
                            bbox_score = person_pose["bbox_score"]
                            bbox_xywhs = np.append(bbox_xywh, bbox_score)
                            all_bbox_xywhs.append(bbox_xywhs)

                        # Stack into final (N, J, 3) and (N, 5) numpy arrays
                        joints_2d_data[cam_view] = {
                            "keypoints_xys": np.stack(all_keypoints_xys, axis=0),
                            "bbox_xywhs": np.stack(all_bbox_xywhs, axis=0),
                        }

                        # Optional visualization
                        if frame_num % 128 == 0:
                            output_image_name = f"pose_vis_{sequence_path.name}_{cam_view}_{frame_num:08d}.jpg"
                            output_image_path = pose_estimator.output_dir / output_image_name
                            pose_estimator._visualize_pose_predictions(
                                image.copy(), pose_predictions_2d, output_image_path
                            )

                    else:  # No persons detected
                        joints_2d_data[cam_view] = {
                            "keypoints_xys": np.empty((0, num_keypoints, 3), dtype=np.float32),
                            "bbox_xywhs": np.empty((0, 5), dtype=np.float32),
                        }
                except Exception as e:
                    print(f"Error processing image {img_path}: {e}. Storing empty 2D data.")
                    joints_2d_data[cam_view] = {
                        "keypoints_xys": np.empty((0, num_keypoints, 3), dtype=np.float32),
                        "bbox_xywhs": np.empty((0, 5), dtype=np.float32),
                    }

            processed_data[sequence_path.name][frame_num] = {"3D": joints_3d_data, "2D": joints_2d_data}

    # Save the processed data using pickle.
    try:
        with output_path.open("wb") as f:
            pickle.dump(processed_data, f)
        print(f"Successfully processed data and saved to {output_path}")
    except IOError as e:
        print(f"Error saving data to {output_path}: {e}")


if __name__ == "__main__":
    # Call the main processing function.
    process_panoptic_train_data(PATH_TO_DATA, OUTPUT_2D_POSE_FILE, PANOPTIC_SEQUENCES_TRAIN, interval=INTERVAL)

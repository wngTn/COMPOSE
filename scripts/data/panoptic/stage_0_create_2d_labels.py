import json
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import AutoImageProcessor, RTDetrForObjectDetection, RTDetrImageProcessor, VitPoseForPoseEstimation

from compose.skeleton import JOINT_CONVENTIONS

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

# --- Configuration for 2D Pose Estimation ---
OUTPUT_VISUALIZATION = Path("preparation", "data", "stage_0_visualization")
OUTPUT_VISUALIZATION.mkdir(exist_ok=True, parents=True)

# Output Path
OUTPUT_2D_POSE_FILE = Path("data", "panoptic", "pseudo_labels", "stage_0_labels_test.pkl")
OUTPUT_2D_POSE_FILE.parent.mkdir(exist_ok=True, parents=True)

VITPOSE_MODEL_NAME = "usyd-community/vitpose-plus-huge"
RTDETR_MODEL_NAME = "PekingU/rtdetr_v2_r101vd"
PATH_TO_DATA = Path("data", "panoptic")


# --- PoseEstimator Class (Integrated) ---
class PoseEstimator:
    """
    A class to perform human detection using RT-DETR and pose estimation using VitPose++.
    """

    def __init__(self, output_dir: Path, rtdetr_model_name: str, vitpose_model_name: str):
        """
        Initializes the PoseEstimator with model names and output directory.

        Args:
            output_dir (Path): Directory to save the processed images.
            rtdetr_model_name (str): Name of the RT-DETR model.
            vitpose_model_name (str): Name of the VitPose++ model.
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        # Load RT-DETR for object detection
        self.person_image_processor = RTDetrImageProcessor.from_pretrained(rtdetr_model_name, use_fast=True)
        self.person_model = RTDetrForObjectDetection.from_pretrained(rtdetr_model_name).to(self.device)  # type: ignore

        # Load VitPose++ for pose estimation
        self.pose_image_processor = AutoImageProcessor.from_pretrained(vitpose_model_name, use_fast=True)
        self.pose_model = VitPoseForPoseEstimation.from_pretrained(vitpose_model_name).to(self.device)  # type: ignore

    def _visualize_pose_predictions(self, image: Image.Image, predictions: list, output_path: Path):
        """
        Visualizes pose predictions, including bounding boxes and their areas, on an image.

        Args:
            image (Image.Image): The input PIL Image.
            predictions (list): A list of dictionaries for each detected person, containing
                                keypoints, scores, bbox, and bbox_score.
            output_path (Path): The path to save the output image.
        """
        draw = ImageDraw.Draw(image)
        try:
            # Use a truetype font if available for better rendering and size control
            font = ImageFont.truetype("arial.ttf", 15)
        except IOError:
            # Fallback to the default bitmap font if arial.ttf is not found
            font = ImageFont.load_default()

        for person_predictions in predictions:
            keypoints = person_predictions["keypoints"]
            scores = person_predictions["scores"]
            bbox = person_predictions["bbox"]  # Correctly expecting [x, y, w, h] format
            bbox_score = person_predictions.get("bbox_score", 0.0)

            # --- 1. Draw Bounding Box and Info Text ---
            x, y, w, h = bbox
            x1, y1, x2, y2 = x, y, x + w, y + h
            area = w * h

            # Draw the bounding box rectangle
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)

            # Prepare and draw the info text (score and area)
            text = f"Score: {bbox_score:.2f}, Area: {area:.0f}"

            # Get text bounding box to draw a background rectangle
            try:
                # Use textbbox for more accurate size calculation with truetype fonts
                text_bbox = draw.textbbox((x1, y1 - 15), text, font=font)
            except AttributeError:
                # Fallback for older Pillow versions
                text_width, text_height = draw.textsize(text, font=font)
                text_bbox = (x1, y1 - 15, x1 + text_width, y1 - 15 + text_height)

            # Adjust position to keep it within image bounds
            text_x, text_y = text_bbox[0], text_bbox[1]
            if text_y < 0:
                # Calculate the vertical shift needed to move text inside the bbox
                new_y = y1 + 5
                shift = new_y - text_y
                # Apply the shift to all y-coordinates of the bbox
                text_bbox = (text_bbox[0], text_bbox[1] + shift, text_bbox[2], text_bbox[3] + shift)
                # Update text_x and text_y from the newly calculated bbox
                text_x, text_y = text_bbox[0], text_bbox[1]

            draw.rectangle([(text_x - 2, text_y - 2), (text_bbox[2] + 2, text_bbox[3] + 2)], fill="lime")
            draw.text((text_x, text_y), text, fill="black", font=font)

            # --- 2. Draw Keypoints ---
            for i, (kp_x, kp_y) in enumerate(keypoints):
                if scores[i] > 0.3:  # Only draw keypoints with a high enough score
                    draw.ellipse((kp_x - 3, kp_y - 3, kp_x + 3, kp_y + 3), fill="red", outline="red")

            # --- 3. Draw Skeleton Connections ---
            for start_idx, end_idx in JOINT_CONVENTIONS["coco"]:
                if (
                    0 <= start_idx < len(keypoints)
                    and 0 <= end_idx < len(keypoints)
                    and scores[start_idx] > 0.3
                    and scores[end_idx] > 0.3
                ):
                    start_point = keypoints[start_idx]
                    end_point = keypoints[end_idx]
                    draw.line([tuple(start_point), tuple(end_point)], fill="cyan", width=2)

        image.save(output_path)

    def get_2d_pose_predictions(self, image: Image.Image):
        """
        Detects humans and estimates their 2D poses in an image.

        Args:
            image (Image.Image): The input PIL Image.

        Returns:
            list: A list of dictionaries for each detected person, including keypoints,
                  scores, bbox, and bbox_score. Returns an empty list if no persons are found.
        """
        # --- Stage 1: Detect humans on the image using RT-DETR ---
        inputs = self.person_image_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.person_model(**inputs)

        results = self.person_image_processor.post_process_object_detection(
            outputs, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.5
        )
        result = results[0]

        # Filter for persons (label 0) and get their boxes and scores
        person_mask = result["labels"] == 0
        person_boxes = result["boxes"][person_mask]
        person_scores = result["scores"][person_mask]

        if person_boxes.shape[0] == 0:
            return []  # No persons detected

        # Convert boxes from (x1, y1, x2, y2) to (x, y, w, h) format for pose model
        person_boxes_coco = person_boxes.cpu().numpy().copy()
        person_boxes_coco[:, 2] = person_boxes_coco[:, 2] - person_boxes_coco[:, 0]
        person_boxes_coco[:, 3] = person_boxes_coco[:, 3] - person_boxes_coco[:, 1]

        # --- Stage 2: Detect keypoints for each person using VitPose++ ---
        inputs = self.pose_image_processor(images=image, boxes=[person_boxes_coco.tolist()], return_tensors="pt").to(
            self.device
        )

        with torch.no_grad():
            outputs = self.pose_model(**inputs, dataset_index=torch.tensor([0], device=self.device))

        pose_results = self.pose_image_processor.post_process_pose_estimation(
            outputs, boxes=[person_boxes_coco.tolist()]
        )
        pose_predictions = pose_results[0]

        # Add the corresponding bbox score AND the original COCO bbox to each person's prediction
        person_scores_list = person_scores.cpu().numpy().tolist()
        for i, person_pred in enumerate(pose_predictions):
            if i < len(person_scores_list):
                person_pred["bbox_score"] = person_scores_list[i]
                # **THE FIX**: Replace the incorrect bbox from the model with our original COCO box.
                person_pred["bbox"] = person_boxes_coco[i]
            else:
                person_pred["bbox_score"] = 0.0
                person_pred["bbox"] = [0, 0, 0, 0]  # Fallback

        return pose_predictions


def process_panoptic_train_data(
    data_root: Path, output_path: Path, sequences_to_process: list, interval: int = 12
) -> None:
    """
    Processes Panoptic Studio test data, extracting 3D and 2D joint information
    and saving it to a pickle file with a specific numpy-based structure.

    Args:
        data_root (Path): The root directory containing the panoptic sequences.
        output_path (Path): The file path where the processed data will be saved.
        sequences_to_process (list): A list of sequence names to include in the processing.
        interval (int): Only process every Nth frame (default: 12).
    """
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

            # --- 1. Process and store 3D data ---
            body_dicts_3d = annotation_3d.get("bodies", [])
            joints_3d_data = {}
            if body_dicts_3d:
                for body_dict in body_dicts_3d:
                    person_id = body_dict.get("id")
                    joints_3d = body_dict.get("joints19")
                    if person_id is not None and joints_3d is not None:
                        joints_3d_data[person_id] = {"joints19": joints_3d}

            # --- 2. Process and store 2D data for each camera view ---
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

            # --- 3. Combine and store in final dictionary ---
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

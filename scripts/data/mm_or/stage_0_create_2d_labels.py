import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForObjectDetection, VitPoseForPoseEstimation

from compose.skeleton import JOINT_CONVENTIONS

# --- Configuration for 2D Pose Estimation ---
OUTPUT_VISUALIZATION = Path("data", "local_mm_or", "pseudo_labels", "visualization", "stage_0")
OUTPUT_VISUALIZATION.mkdir(exist_ok=True, parents=True)
OUTPUT_2D_POSE_FILE = Path("data", "local_mm_or", "pseudo_labels", "stage_0_labels.pkl")
OUTPUT_2D_POSE_FILE.parent.mkdir(exist_ok=True)

VITPOSE_MODEL_NAME = "usyd-community/vitpose-plus-huge"
RTDETR_MODEL_NAME = "PekingU/rtdetr_v2_r101vd"
PATH_TO_DATA = Path("data", "mm_or")

RECORDINGS = [
    "001_PKA",
    "002_PKA",
    "003_TKA",
    "004_PKA",
    # "005_TKA",
    "006_PKA",
    "007_TKA",
    "008_PKA",
    # "009_TKA",
    "010_PKA",
    "011_TKA",
    "012_PKA",
    "013_PKA",
    "014_PKA",
    "015-018_PKA",
    "019-022_PKA",
    "023-032_PKA",
    "033_PKA",
    "035_PKA",
    "036_PKA",
    "037_TKA",
    "038_TKA",
]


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
        self.person_image_processor = AutoImageProcessor.from_pretrained(rtdetr_model_name)
        self.person_model = AutoModelForObjectDetection.from_pretrained(rtdetr_model_name).to(self.device)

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


def process_data(data_root: Path, output_path: Path) -> None:
    """
    Processes data, extracting 3D and 2D joint information
    and saving it to a pickle file with a specific numpy-based structure.

    Args:
        data_root (Path): The root directory containing the panoptic sequences.
        output_path (Path): The file path where the processed data will be saved.
    """
    processed_data = {}
    pose_estimator = PoseEstimator(
        output_dir=OUTPUT_VISUALIZATION, rtdetr_model_name=RTDETR_MODEL_NAME, vitpose_model_name=VITPOSE_MODEL_NAME
    )
    num_keypoints = len(pose_estimator.pose_model.config.label2id)

    for sequence in RECORDINGS:
        # Check if sequence exists, if not, skip it.
        if not (data_root / sequence).is_dir():
            print(f"Sequence {sequence} not found in {data_root}. Skipping.")
            continue
        processed_data[sequence] = {}

        # Find out all frame numbers that all 5 cameras have images for.
        frame_nums_per_camera = []
        for cam_id in [1, 2, 3, 4, 5]:
            rgb_img_paths = sorted((data_root / sequence / "colorimage").glob(f"camera{cam_id:02d}_colorimage*.jpg"))
            frame_nums = {int(img_path.stem.split("-")[-1]) for img_path in rgb_img_paths}
            frame_nums_per_camera.append(frame_nums)

        global_frame_nums = set.intersection(*frame_nums_per_camera)
        if not global_frame_nums:
            print(f"No common frames found across all cameras for sequence {sequence}. Skipping.")
            continue
        global_frame_nums = sorted(global_frame_nums)

        # All camera IDs in the dataset
        for frame_num in tqdm(global_frame_nums, desc=f"Processing {sequence}"):
            # --- Process and store 2D data for each camera view ---
            joints_2d_data = {}
            for cam_id in [1, 2, 3, 4, 5]:
                img_path = data_root / sequence / "colorimage" / f"camera{cam_id:02d}_colorimage-{frame_num:06d}.jpg"
                if not img_path.is_file():
                    raise RuntimeError(f"{img_path} does not exist")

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
                        joints_2d_data[cam_id] = {
                            "keypoints_xys": np.stack(all_keypoints_xys, axis=0),
                            "bbox_xywhs": np.stack(all_bbox_xywhs, axis=0),
                        }

                        # Optional visualization
                        if frame_num % 256 == 0:
                            output_image_name = f"pose_vis_{cam_id}_{frame_num:08d}.jpg"
                            output_image_path = pose_estimator.output_dir / output_image_name
                            pose_estimator._visualize_pose_predictions(
                                image.copy(), pose_predictions_2d, output_image_path
                            )

                    else:  # No persons detected
                        joints_2d_data[cam_id] = {
                            "keypoints_xys": np.empty((0, num_keypoints, 3), dtype=np.float32),
                            "bbox_xywhs": np.empty((0, 5), dtype=np.float32),
                        }
                except Exception as e:
                    print(f"Error processing image {img_path}: {e}. Storing empty 2D data.")
                    joints_2d_data[cam_id] = {
                        "keypoints_xys": np.empty((0, num_keypoints, 3), dtype=np.float32),
                        "bbox_xywhs": np.empty((0, 5), dtype=np.float32),
                    }

            # --- 3. Combine and store in final dictionary ---
            processed_data[sequence][frame_num] = {"2D": joints_2d_data}

    # Save the processed data using pickle.
    try:
        with output_path.open("wb") as f:
            pickle.dump(processed_data, f)
        print(f"Successfully processed data and saved to {output_path}")
    except IOError as e:
        print(f"Error saving data to {output_path}: {e}")


if __name__ == "__main__":
    # Call the main processing function.
    process_data(
        PATH_TO_DATA,
        OUTPUT_2D_POSE_FILE,
    )

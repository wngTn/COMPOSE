import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from compose.data.pose_estimator import PoseEstimator

OUTPUT_VISUALIZATION = Path("data", "shelf", "pseudo_labels", "visualization", "stage_0")
OUTPUT_VISUALIZATION.mkdir(exist_ok=True, parents=True)
OUTPUT_2D_POSE_FILE = Path("data", "shelf", "pseudo_labels", "stage_0_labels.pkl")
OUTPUT_2D_POSE_FILE.parent.mkdir(exist_ok=True)

VITPOSE_MODEL_NAME = "usyd-community/vitpose-plus-huge"
RTDETR_MODEL_NAME = "PekingU/rtdetr_v2_r101vd"
PATH_TO_DATA = Path("data", "shelf")


def process_data(data_root: Path, output_path: Path) -> None:
    """Write per-frame COCO-17 detections for the Shelf cameras."""
    processed_data = {}
    pose_estimator = PoseEstimator(
        output_dir=OUTPUT_VISUALIZATION, rtdetr_model_name=RTDETR_MODEL_NAME, vitpose_model_name=VITPOSE_MODEL_NAME
    )
    num_keypoints = len(pose_estimator.pose_model.config.label2id)

    for sequence in ["defalta"]:
        processed_data[sequence] = {}

        for frame_num in tqdm(range(0, 3200), desc="Processing Shelf"):

            joints_2d_data = {}

            for cam_id in [0, 1, 2 ,3, 4]:
                img_path = data_root / f"Camera{cam_id}" / f"img_{frame_num:06d}.png"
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
                        if frame_num % 32 == 0:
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

            processed_data["defalta"][frame_num] = {"2D": joints_2d_data}
            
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

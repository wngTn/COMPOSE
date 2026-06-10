import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

from compose.data.base import BaseDataset, load_detections_pickle
from compose.skeleton import JOINT_CONVENTIONS

logger = logging.getLogger(__name__)


class MMORDataset(BaseDataset):
    def __init__(
        self,
        root_dir: Path,
        detections_path: Path,
        sequences: list,
        interval: int,
        cameras: list | None = None,
        photometric_features: list[str] | None = None,
    ):
        super().__init__(photometric_features=photometric_features)
        self.root_dir = root_dir
        self.sequences = sequences
        self.interval = interval

        self.cameras = cameras if cameras is not None else [1, 2, 3, 4, 5]
        self.cam_params = self.get_cam_params()

        # COCO convention
        if "stage_0" in detections_path.stem:
            self.root_id = [11, 12]
            self.J = 17
            self.convention_2d = "coco"
        # Panoptic convention
        else:
            self.root_id = 2
            self.J = 15
            self.convention_2d = "panoptic"

        self.V = len(self.cameras)
        self.N = 10

        # (num_links, 2)
        self.limbs = JOINT_CONVENTIONS["panoptic"]

        self.db = load_detections_pickle(detections_path)
        logger.info("Loaded 2D detections from %s", detections_path)

        self._init_features(self.db, detections_path)

        # Initialize data from 2D detections
        data = []
        for sequence_name in self.sequences:
            sequence_data = self.db[sequence_name]

            for frame_num_str, frame_detections in tqdm(sequence_data.items(), desc=f"Loading {sequence_name}", total=len(sequence_data)):

                frame_data = {
                    "sequence": sequence_name,
                    "frame": int(frame_num_str),
                }

                data.append(frame_data)

        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        frame_data = self.data[item]
        sequence = frame_data["sequence"]
        frame = frame_data["frame"]

        detection_data_instance = self.db[sequence][frame]["2D"]

        cam_params_vec = self.cam_params[sequence]

        keypoints_xys = np.zeros((self.V, self.N, self.J, 3), dtype=np.float32)
        bbox_xywhs = np.zeros((self.V, self.N, 5), dtype=np.float32)

        for i, cam in enumerate(self.cameras):
            data_instance_cam = detection_data_instance[cam]

            keypoints_xys_cam = data_instance_cam["keypoints_xys"]
            bbox_xywhs_cam = data_instance_cam["bbox_xywhs"]

            M = min(keypoints_xys_cam.shape[0], self.N)

            keypoints_xys[i, :M] = keypoints_xys_cam[:M]
            bbox_xywhs[i, :M] = bbox_xywhs_cam[:M]

        data_dict = {}
        data_dict["keypoints_xys"] = keypoints_xys
        data_dict["bbox_xywhs"] = bbox_xywhs
        data_dict["cam_params_vec"] = cam_params_vec
        data_dict["sequence"] = sequence
        data_dict["frame"] = frame

        return data_dict

    def get_cam_params(self):
        cam_params = {}

        # 1. Coordinate Transforms (Flip/Swap)
        T_flip = np.eye(4, dtype=np.float32)
        T_flip[:3, :3] = R.from_euler("x", 180, degrees=True).as_matrix()

        T_swap = np.eye(4, dtype=np.float32)
        T_swap[:3, :3] = R.from_euler("x", 90, degrees=True).as_matrix()

        # Unit scaling (meters -> millimeters), applied consistently to every translation.
        SCALE_M_TO_MM = 1000.0

        for sequence in self.sequences:
            sequence_path = self.root_dir / sequence
            cam_params_seq = []

            for cam_idx in self.cameras:
                cal_path = sequence_path / f"camera{cam_idx:02d}.json"
                with open(cal_path, "r") as f:
                    data = json.load(f)["value0"]

                # --- A. Load Base Pose (Depth Sensor to World) ---
                t_dict = data["camera_pose"]["translation"]
                # Apply scaling immediately
                t_raw = np.array([t_dict["m00"], t_dict["m10"], t_dict["m20"]], dtype=np.float32) * SCALE_M_TO_MM

                q_raw = [data["camera_pose"]["rotation"][k] for k in ["x", "y", "z", "w"]]
                r_raw = R.from_quat(q_raw).as_matrix().astype(np.float32)

                T_depth_to_world = np.eye(4, dtype=np.float32)
                T_depth_to_world[:3, :3] = r_raw
                T_depth_to_world[:3, 3] = t_raw

                # --- B. Color-to-depth transform (maps the color frame into the depth frame) ---
                c2d_data = data.get("color2depth_transform", None)

                if c2d_data:
                    t_c2d_dict = c2d_data["translation"]
                    # Ensure this is ALSO scaled to MM
                    t_c2d = (
                        np.array([t_c2d_dict["m00"], t_c2d_dict["m10"], t_c2d_dict["m20"]], dtype=np.float32)
                        * SCALE_M_TO_MM
                    )

                    q_c2d = [
                        c2d_data["rotation"]["x"],
                        c2d_data["rotation"]["y"],
                        c2d_data["rotation"]["z"],
                        c2d_data["rotation"]["w"],
                    ]
                    r_c2d = R.from_quat(q_c2d).as_matrix().astype(np.float32)

                    T_color_to_depth = np.eye(4, dtype=np.float32)
                    T_color_to_depth[:3, :3] = r_c2d
                    T_color_to_depth[:3, 3] = t_c2d

                    # Compose World <- Depth <- Color:
                    # P_world = T_depth_to_world @ T_color_to_depth @ P_color
                    T_raw_color = T_depth_to_world @ T_color_to_depth
                else:
                    # If missing, we assume Color and Depth are coincident (rare but possible)
                    T_raw_color = T_depth_to_world

                # --- C. Apply Coordinate System Fixes (Swap/Flip) ---
                # T_c2w: The final Color Camera Pose in World Space
                T_c2w = T_swap @ T_raw_color @ T_flip

                # --- D. Invert for View Matrix (World to Camera) ---
                T_w2c = np.linalg.inv(T_c2w)
                R_w2c = T_w2c[:3, :3]
                t_w2c = T_w2c[:3, 3]

                # Extract C2W components
                R_c2w = T_c2w[:3, :3]
                t_c2w = T_c2w[:3, 3]

                # --- E. Intrinsics & Distortion (Same as before) ---
                i_dict = data["color_parameters"]["intrinsics_matrix"]
                K = np.array(
                    [
                        [i_dict["m00"], i_dict["m10"], i_dict["m20"]],
                        [i_dict["m01"], i_dict["m11"], i_dict["m21"]],
                        [i_dict["m02"], i_dict["m12"], i_dict["m22"]],
                    ],
                    dtype=np.float32,
                )
                K[2, 1], K[2, 2] = 0.0, 1.0
                K_inv = np.linalg.inv(K)

                rad_dict = data["color_parameters"]["radial_distortion"]
                tan_dict = data["color_parameters"]["tangential_distortion"]
                k = np.array(
                    [
                        rad_dict.get("k1", 0),
                        rad_dict.get("k2", 0),
                        rad_dict.get("k3", 0),
                        rad_dict.get("k4", 0),
                        rad_dict.get("k5", 0),
                        rad_dict.get("k6", 0),
                    ],
                    dtype=np.float32,
                )
                p = np.array([tan_dict.get("p1", 0), tan_dict.get("p2", 0)], dtype=np.float32)

                # --- F. Pack ---
                cam_params_v = np.hstack(
                    [
                        R_w2c.flatten(),
                        R_c2w.flatten(),
                        t_w2c.flatten(),
                        t_c2w.flatten(),
                        K.flatten(),
                        K_inv.flatten(),
                        k.flatten(),
                        p.flatten(),
                        np.array([cam_idx], dtype=np.float32),
                    ]
                )
                cam_params_seq.append(cam_params_v)

            cam_params[sequence] = np.stack(cam_params_seq)

        return cam_params

    def evaluate(self, preds):
        """MM-OR ships 2D pseudo-labels only and carries no 3D ground truth,
        so there is no quantitative 3D metric to report.

        Args:
            preds: Predicted 3D poses (ignored; accepted so the dataset matches
                the common ``evaluate(preds) -> str`` interface).
        """
        return "MM-OR has no 3D ground truth; skipping quantitative evaluation."

    def convert(self, x):
        return x

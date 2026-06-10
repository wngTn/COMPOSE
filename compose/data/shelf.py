import json
import logging
from pathlib import Path

import numpy as np
import scipy
import torch

from compose.data.base import BaseDataset, load_detections_pickle, probe_detection_n_joints

logger = logging.getLogger(__name__)


class ShelfDataset(BaseDataset):
    def __init__(
        self,
        root_dir: Path,
        detections_path: Path,
        sequences: list | None = None,
        interval: int = -1,
        cameras: list | None = None,
        photometric_features: list[str] | None = None,
    ):
        super().__init__(photometric_features=photometric_features)
        self.root_dir = root_dir
        self.sequences = list(sequences) if sequences is not None else ["defalta"]
        if "test" in self.sequences:
            self.frame_interval = list(range(300, 601))
        else:
            # Train is the complement of the Shelf test split (frames 300-600).
            self.frame_interval = list(range(0, 300)) + list(range(601, 3200))

        self.interval = interval
        # Honor a frame-subsampling interval (no-op for the default interval=1).
        if self.interval and self.interval > 1:
            self.frame_interval = self.frame_interval[:: self.interval]

        # Shelf Limb Definition
        self.limbs = [
            [1, 0],  # right fibula
            [2, 1],  # right femur
            [3, 4],  # left femur
            [4, 5],  # left fibula
            [3, 2],  # mid-hip joint
            [7, 6],  # right ulna
            [8, 7],  # right humerus
            [9, 10],  # left humerus
            [10, 11],  # left ulna
            [8, 2],  # right torso
            [9, 3],  # left torso
            [12, 8],  # right shoulder
            [12, 9],  # left shoulder
            [13, 12],  # head
        ]

        self.cameras = cameras if cameras is not None else [0, 1, 2, 3, 4]
        self.cam_params = self.get_cam_params()

        self.V = len(self.cameras)
        self.N = 10
        self.J = 14  # Shelf convention

        self.db = load_detections_pickle(detections_path)
        logger.info(f"Loaded 2D detections from {detections_path}")

        # Infer the 2D-detection convention from the actual joint count (robust to
        # filename): 17 -> COCO (e.g. ViTPose), 15 -> Panoptic; default COCO.
        if probe_detection_n_joints(self.db) == 15:
            self.root_id, self.convention_2d, self.J_2D = 2, "panoptic", 15
        else:
            self.root_id, self.convention_2d, self.J_2D = [11, 12], "coco", 17

        self._init_features(self.db, detections_path)

        datafile = self.root_dir / "actorsGT.mat"
        actor_3d = scipy.io.loadmat(datafile)["actor3D"]
        actor_3d = np.array(np.array(actor_3d.tolist()).tolist(), dtype=object).squeeze()
        num_person = len(actor_3d)

        # Initialize ground truth data
        data = []

        for i in self.frame_interval:
            gt_keypoints_xyzs = []
            person_ids = []

            for person in range(num_person):
                pose3d = actor_3d[person][i] * 1000.0
                if len(pose3d[0]) > 0:
                    gt_keypoints_xyzs.append(pose3d)
                    person_ids.append(person)

            gt_keypoints_xyzs = np.array(gt_keypoints_xyzs)
            person_ids = np.array(person_ids)

            frame_data = {
                "sequence": "defalta",
                "frame": i,
                "gt_keypoints_xyzs": gt_keypoints_xyzs,
                "person_ids": person_ids,
            }

            data.append(frame_data)

        self.data = data

    def convert(self, x):
        if self.J_2D == 15:
            return ShelfDataset.convert_panoptic(x)
        return ShelfDataset.convert_coco(x)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        frame_data = self.data[item]
        sequence = frame_data["sequence"]
        frame = frame_data["frame"]

        detection_data_instance = self.db[sequence][frame]["2D"]

        cam_params_vec = self.cam_params[sequence]

        keypoints_xys = np.zeros((self.V, self.N, self.J_2D, 3), dtype=np.float32)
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
        cal_path = self.root_dir / "calibration_shelf.json"
        if not cal_path.exists():
            # Fall back to the calibration shipped with the repo (scripts/data/shelf/).
            cal_path = Path(__file__).resolve().parents[2] / "scripts" / "data" / "shelf" / "calibration_shelf.json"
        with cal_path.open("r") as f:
            sequence_calibration = json.load(f)

        cam_params_seq = []
        for cam_idx in self.cameras:
            cam_calib = sequence_calibration.get(str(cam_idx))

            if cam_calib is None:
                continue

            R_w2c = np.asarray(cam_calib["R"], dtype=np.float32)

            # Interpret T as Camera Center (C), not translation vector (t)
            C_center = np.asarray(cam_calib["T"], dtype=np.float32)

            # Calculate the translation vector t = -R @ C
            # We explicitly reshape C to (3, 1) to ensure correct matrix multiplication
            t_w2c = -1.0 * (R_w2c @ C_center.reshape(3, 1)).flatten()

            # R_c2w is just the transpose (inverse of rotation matrix)
            R_c2w = R_w2c.T

            # t_c2w is the Camera Center (C)
            t_c2w = C_center

            fx = cam_calib["fx"]
            fy = cam_calib["fy"]
            cx = cam_calib["cx"]
            cy = cam_calib["cy"]

            K = np.array(
                [
                    [fx, 0, cx],
                    [0, fy, cy],
                    [0, 0, 1],
                ],
                dtype=np.float32,
            )

            K_inv = np.linalg.inv(K)

            k = np.array(cam_calib["k"])
            p = np.array(cam_calib["p"])

            # Pad k to 6 elements
            k = np.pad(k.flatten(), (0, 6 - len(k)), mode="constant", constant_values=0)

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
                    cam_idx,
                ]
            )
            cam_params_seq.append(cam_params_v.astype(np.float32))

        cam_params["defalta"] = np.stack(cam_params_seq)

        return cam_params

    def evaluate(self, preds, recall_threshold=500):
        datafile = self.root_dir / "actorsGT.mat"
        actor_3d = scipy.io.loadmat(datafile)["actor3D"]
        actor_3d = np.array(np.array(actor_3d.tolist()).tolist(), dtype=object).squeeze()
        num_person = len(actor_3d)
        total_gt = 0
        match_gt = 0

        limbs = [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8], [9, 10], [10, 11], [12, 13]]
        correct_parts = np.zeros(num_person)
        total_parts = np.zeros(num_person)
        alpha = 0.5
        bone_correct_parts = np.zeros((num_person, 10))

        for i, fi in enumerate(self.frame_interval):
            pred_coco = preds[i]
            pred_coco = pred_coco[pred_coco[:, 0, 3] >= 0, :, :3]
            if len(pred_coco) == 0:
                continue

            pred = self.convert(torch.from_numpy(pred_coco[:, :, :3])).numpy()

            for person in range(num_person):
                gt = actor_3d[person][fi] * 1000.0
                if len(gt[0]) == 0:
                    continue

                mpjpes = np.mean(np.sqrt(np.sum((gt[np.newaxis] - pred) ** 2, axis=-1)), axis=-1)
                min_n = np.argmin(mpjpes)
                min_mpjpe = np.min(mpjpes)
                if min_mpjpe < recall_threshold:
                    match_gt += 1
                total_gt += 1

                for j, k in enumerate(limbs):
                    total_parts[person] += 1
                    error_s = np.linalg.norm(pred[min_n, k[0], 0:3] - gt[k[0]])
                    error_e = np.linalg.norm(pred[min_n, k[1], 0:3] - gt[k[1]])
                    limb_length = np.linalg.norm(gt[k[0]] - gt[k[1]])
                    if (error_s + error_e) / 2.0 <= alpha * limb_length:
                        correct_parts[person] += 1
                        bone_correct_parts[person, j] += 1
                pred_hip = (pred[min_n, 2, 0:3] + pred[min_n, 3, 0:3]) / 2.0
                gt_hip = (gt[2] + gt[3]) / 2.0
                total_parts[person] += 1
                error_s = np.linalg.norm(pred_hip - gt_hip)
                error_e = np.linalg.norm(pred[min_n, 12, 0:3] - gt[12])
                limb_length = np.linalg.norm(gt_hip - gt[12])
                if (error_s + error_e) / 2.0 <= alpha * limb_length:
                    correct_parts[person] += 1
                    bone_correct_parts[person, 9] += 1

        actor_pcp = correct_parts / (total_parts + 1e-8)
        avg_pcp = np.mean(actor_pcp[:3])

        recall = match_gt / (total_gt + 1e-8)
        msg = (
            "     | Actor 1 | Actor 2 | Actor 3 | Average | \n"
            " PCP |  {pcp_1:.2f}  |  {pcp_2:.2f}  |  {pcp_3:.2f}  |  {pcp_avg:.2f}  |\t Recall@500mm: {recall:.4f}".format(
                pcp_1=actor_pcp[0] * 100,
                pcp_2=actor_pcp[1] * 100,
                pcp_3=actor_pcp[2] * 100,
                pcp_avg=avg_pcp * 100,
                recall=recall,
            )
        )

        return msg

    @staticmethod
    def convert_panoptic(panoptic_pose: torch.Tensor):
        """
        Transform panoptic order (15 joints) 3D pose to campus/shelf dataset order with interpolation.

        :param panoptic_pose: torch.Tensor with shape (*, 15, 3) or (*, 15, 4)
        :return: 3D pose in campus order with shape (*, 14, 3) or (*, 14, 4)
        """
        D = panoptic_pose.shape[-1]
        # Output shape: (*, 14, D)
        output_shape = panoptic_pose.shape[:-2] + (14, D)
        campus_pose = torch.zeros(output_shape, dtype=panoptic_pose.dtype, device=panoptic_pose.device)

        # Mapping for the first 12 joints (Limbs)
        panoptic2campus = torch.tensor([14, 13, 12, 6, 7, 8, 11, 10, 9, 3, 4, 5], device=panoptic_pose.device)
        campus_pose[..., 0:12, :] = panoptic_pose[..., panoptic2campus, :]

        # Head keypoint computation
        neck = panoptic_pose[..., 0, :]  # Panoptic Neck (index 0)
        nose = panoptic_pose[..., 1, :]  # Panoptic Nose (index 1)
        neck_nose_vec = nose[..., :3] - neck[..., :3]  # Neck to nose (forward-ish)

        # Estimate head length from skeleton statistics:
        # From SKELETON_INFO["campus"], bottom_head->top_head mean is ~265mm
        # From SKELETON_INFO["panoptic"], nose->neck mean is ~239mm
        head_length_ratio = 265.5409 / 239.0994  # campus head / panoptic neck-nose

        # bottom_head should be slightly above neck (at the base of skull)
        # The neck in Panoptic is at the throat level; bottom_head in Campus is higher
        # Move ~20-30% up from neck toward nose to approximate skull base
        head_bottom = neck + (nose - neck) * 0.3

        # Normalize and scale to expected head length
        vertical_dir = torch.zeros_like(neck_nose_vec)
        vertical_dir[..., 2] = 1.0  # Pure vertical (Z-up)

        # Head top is bottom_head + vertical offset
        # Using the panoptic neck-nose distance scaled by the ratio
        neck_nose_dist = torch.linalg.norm(neck_nose_vec, dim=-1, keepdim=True)
        head_top = head_bottom.clone()
        head_top[..., :3] = head_bottom[..., :3] + vertical_dir * neck_nose_dist * head_length_ratio * 0.8

        # Handle the 4th dimension (confidence/visibility) if present
        if D == 4:
            campus_pose[..., 12, :3] = head_bottom[..., :3]
            campus_pose[..., 13, :3] = head_top[..., :3]
            # Average confidence from neck and nose
            campus_pose[..., 12, 3] = (neck[..., 3] + nose[..., 3]) / 2
            campus_pose[..., 13, 3] = (neck[..., 3] + nose[..., 3]) / 2
        else:
            campus_pose[..., 12, :] = head_bottom
            campus_pose[..., 13, :] = head_top

        return campus_pose

    @staticmethod
    def convert_coco(coco_pose: torch.Tensor):
        """
        transform coco order (our method output) 3d pose to campus dataset order with interpolation
        :param coco_pose: torch.Tensor with shape (*, 17, 3) or (*, 17, 4)
        :return: 3D pose in campus order with shape (*, 14, 3) or (*, 14, 4)
        """
        D = coco_pose.shape[-1]
        # This will be the shape of the output, e.g., (*, 14, D)
        output_shape = coco_pose.shape[:-2] + (14, D)
        campus_pose = torch.zeros(output_shape, dtype=coco_pose.dtype, device=coco_pose.device)

        coco2campus = torch.tensor([16, 14, 12, 11, 13, 15, 10, 8, 6, 5, 7, 9], device=coco_pose.device)

        campus_pose[..., 0:12, :] = coco_pose[..., coco2campus, :]

        mid_sho = (coco_pose[..., 5, :] + coco_pose[..., 6, :]) / 2.0  # L and R shoulder
        head_center = (coco_pose[..., 3, :] + coco_pose[..., 4, :]) / 2.0  # middle of two ears

        head_bottom = (mid_sho + head_center) / 2.0
        head_top = head_bottom + (head_center - head_bottom) * 2.0

        campus_pose[..., 12, :] = head_bottom
        campus_pose[..., 13, :] = head_top

        return campus_pose

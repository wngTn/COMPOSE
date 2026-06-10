import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from compose.data.base import BaseDataset, load_detections_pickle
from compose.skeleton import JOINT_CONVENTIONS

logger = logging.getLogger(__name__)


class PanopticDataset(BaseDataset):
    """CMU Panoptic Studio dataset.

    Loads 2D detections (keypoints + bboxes, optionally photometric feature
    embeddings) from a per-stage pickle and the matching 3D ground-truth pose
    annotations from the panoptic ``hdPose3d_stage1_coco19`` JSONs. Returns
    batch dicts with ``keypoints_xys: (V, N, J, 3)``, ``bbox_xywhs: (V, N, 5)``,
    ``cam_params_vec``, plus one ``(V, N, D)`` tensor per requested
    ``photometric_features`` key (e.g. ``reid_features``, ``dinov2_features``).
    """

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

        self.cameras = cameras if cameras is not None else [(0, 3), (0, 6), (0, 12), (0, 13), (0, 23)]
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
        logger.info(f"Loaded 2D detections from {detections_path}")

        self._init_features(self.db, detections_path)

        # Initialize ground truth data
        data = []
        for sequence_name in self.sequences:
            annotation_path = self.root_dir / sequence_name / "hdPose3d_stage1_coco19"
            if not annotation_path.exists():
                logger.warning(f"Warning: Path not found {annotation_path}")
                continue

            annotation_list = sorted(annotation_path.iterdir())
            annotation_list = annotation_list[:: self.interval]
            if not annotation_list:
                continue

            for annotation_file in tqdm(annotation_list, desc=f"Loading {sequence_name}", total=len(annotation_list)):
                frame_num_str = annotation_file.stem.split("_")[-1]

                with annotation_file.open("r", encoding="utf-8") as f:
                    annotation_3d = json.load(f)

                gt_keypoints_xyzs, person_ids = [], []
                body_dicts = annotation_3d["bodies"]
                for body_dict in body_dicts:
                    person_id = body_dict["id"]
                    joints_3d = np.array(body_dict["joints19"], dtype=np.float32).reshape(19, 4)[:15]
                    # GT is always loaded in panoptic-15 order, so gate on the
                    # panoptic mid-hip (index 2) regardless of the 2D-detection
                    # convention (self.root_id may be COCO indices for the 2D side).
                    if joints_3d[2, -1] <= 0.1:
                        continue

                    M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
                    joints_3d[:, :3] = joints_3d[:, :3].dot(M) * 10.0
                    gt_keypoints_xyzs.append(joints_3d)
                    person_ids.append(person_id)

                if not gt_keypoints_xyzs:
                    continue

                gt_keypoints_xyzs = np.array(gt_keypoints_xyzs)
                person_ids = np.array(person_ids)

                frame_data = {
                    "sequence": sequence_name,
                    "frame": int(frame_num_str),
                    "gt_keypoints_xyzs": gt_keypoints_xyzs,
                    "person_ids": person_ids,
                }

                data.append(frame_data)

        self.data = data

    def _supports_features(self) -> bool:
        return True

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
        feature_blocks: dict[str, np.ndarray] = {
            key: np.zeros((self.V, self.N, self.feature_dims[key]), dtype=np.float32)
            for key in self.photometric_features
        }

        for i, cam in enumerate(self.cameras):
            cam_key = f"{cam[0]:02d}_{cam[1]:02d}"
            data_instance_cam = detection_data_instance[cam_key]

            keypoints_xys_cam = data_instance_cam["keypoints_xys"]
            bbox_xywhs_cam = data_instance_cam["bbox_xywhs"]

            M = min(keypoints_xys_cam.shape[0], self.N)
            keypoints_xys[i, :M] = keypoints_xys_cam[:M]
            bbox_xywhs[i, :M] = bbox_xywhs_cam[:M]

            for key, block in feature_blocks.items():
                block[i] = self._get_feature_block(data_instance_cam, key, self.N)

        data_dict = {
            "keypoints_xys": keypoints_xys,
            "bbox_xywhs": bbox_xywhs,
            "cam_params_vec": cam_params_vec,
            "sequence": sequence,
            "frame": frame,
        }
        data_dict.update(feature_blocks)
        return data_dict

    def get_cam_params(self):
        cam_params = {}
        for sequence in self.sequences:
            sequence_path = self.root_dir / sequence
            cal_path = sequence_path / f"calibration_{sequence}.json"
            with cal_path.open("r") as f:
                sequence_calibration = json.load(f)

            cam_params_seq = []
            for cam_idx, cam_view in enumerate(self.cameras):
                cam_calib = next(
                    (
                        x
                        for x in sequence_calibration.get("cameras", [])
                        if x.get("name") == f"{cam_view[0]:02d}_{cam_view[1]:02d}"
                    ),
                    None,
                )
                if cam_calib is None:
                    continue

                M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                R_w2c_raw = np.asarray(cam_calib["R"], dtype=np.float32)
                t_w2c_raw = np.asarray(cam_calib["t"], dtype=np.float32)

                R_w2c = R_w2c_raw @ M
                R_c2w = R_w2c.T

                t_w2c = t_w2c_raw.copy()
                t_w2c *= 10.0

                t_c2w = -(R_w2c.T @ t_w2c)

                K = np.array(cam_calib["K"])
                K_inv = np.linalg.inv(K)

                k = np.array(cam_calib["distCoef"])[[0, 1, 4]]
                p = np.array(cam_calib["distCoef"])[[2, 3]]

                # Pad k to 6 elements
                k = np.pad(k, (0, 6 - len(k)), mode="constant")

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

            cam_params[sequence] = np.stack(cam_params_seq)

        return cam_params

    def evaluate(self, preds):
        eval_list = []
        gt_num = len(self.data)
        assert len(preds) == gt_num, "number mismatch"

        total_gt = 0

        for i in tqdm(range(gt_num), desc="Evaluating poses"):
            db_rec = self.data[i]

            joints_3d = db_rec["gt_keypoints_xyzs"][..., :3]
            joints_3d_vis_mask = db_rec["gt_keypoints_xyzs"][..., -1] > 0.1

            if len(joints_3d) == 0:
                continue

            pred = preds[i]

            if pred.shape[0] == 0:
                total_gt += len(joints_3d)
                continue

            valid_pred_mask = pred[:, 2, 3] >= 0
            pred = pred[valid_pred_mask]

            for pose in pred:
                mpjpes = []

                for gt_idx, gt in enumerate(joints_3d):
                    vis = joints_3d_vis_mask[gt_idx]
                    if vis.sum() == 0:
                        mpjpes.append(np.inf)
                        continue

                    diff = pose[:, :3] - gt
                    dist = np.sqrt((diff**2).sum(axis=-1))
                    mpjpe = dist[vis].mean()
                    mpjpes.append(mpjpe)

                min_gt = int(np.argmin(mpjpes))
                min_mpjpe = mpjpes[min_gt]
                score = pose[0, -1]

                eval_list.append(
                    {
                        "mpjpe": float(min_mpjpe),
                        "score": float(score),
                        "gt_id": int(total_gt + min_gt),
                    }
                )

            total_gt += len(joints_3d)

        mpjpe_threshold = np.arange(25, 155, 25)
        aps = []
        recs = []

        eval_list.sort(key=lambda k: k["score"], reverse=True)

        for t in mpjpe_threshold:
            ap, rec = self._eval_list_to_ap(eval_list, total_gt, t)
            aps.append(ap)
            recs.append(rec)

        aps, recs, mean_mpjpe, recall = (
            aps,
            recs,
            self._eval_list_to_mpjpe(eval_list),
            self._eval_list_to_recall(eval_list, total_gt),
        )
        msg = "\n"
        msg += f"Mean MPJPE: {mean_mpjpe:.2f} mm, Recall: {recall:.4f}\n"
        msg += "Average Precision (AP) at different MPJPE thresholds:\n"

        mpjpe_thresholds = np.arange(25, 155, 25)
        for threshold, ap, rec in zip(mpjpe_thresholds, aps, recs):
            msg += f"  AP @ {threshold:3d}mm: {ap:.4f}  |  Recall: {rec:.4f}\n"

        return msg

    @staticmethod
    def _eval_list_to_ap(eval_list, total_gt, threshold):
        total_num = len(eval_list)

        tp = np.zeros(total_num)
        fp = np.zeros(total_num)

        gt_det = set()

        for i, item in enumerate(eval_list):
            if item["mpjpe"] < threshold and item["gt_id"] not in gt_det:
                tp[i] = 1
                gt_det.add(item["gt_id"])
            else:
                fp[i] = 1

        tp = np.cumsum(tp)
        fp = np.cumsum(fp)
        recall = tp / (total_gt + 1e-5)
        precise = tp / (tp + fp + 1e-5)

        precise = np.maximum.accumulate(precise[::-1])[::-1]

        precise = np.concatenate(([0], precise, [0]))
        recall = np.concatenate(([0], recall, [1]))
        index = np.where(recall[1:] != recall[:-1])[0]
        ap = np.sum((recall[index + 1] - recall[index]) * precise[index + 1])

        return ap, recall[-2]

    @staticmethod
    def _eval_list_to_mpjpe(eval_list, threshold=500):
        gt_det = set()
        mpjpes = []

        for item in eval_list:
            if item["mpjpe"] < threshold and item["gt_id"] not in gt_det:
                mpjpes.append(item["mpjpe"])
                gt_det.add(item["gt_id"])

        return np.mean(mpjpes) if len(mpjpes) > 0 else np.inf

    @staticmethod
    def _eval_list_to_recall(eval_list, total_gt, threshold=500):
        gt_ids = [e["gt_id"] for e in eval_list if e["mpjpe"] < threshold]
        return len(set(gt_ids)) / total_gt if total_gt > 0 else 0.0

    def convert(self, x):
        return x

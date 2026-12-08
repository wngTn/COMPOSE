"""EgoHumans dataset adapter.

EgoHumans stores fitted poses in the anchor Aria coordinate system while its
exo-camera calibration is a COLMAP reconstruction.  The official loader maps
between them with ``colmap_from_aria_transforms.pkl``.  This adapter applies
the same similarity transform and rectifies the OPENCV_FISHEYE observations
to a pinhole camera before handing them to COMPOSE.
"""

from __future__ import annotations

import logging
import pickle
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from compose.data.base import BaseDataset, load_detections_pickle
from compose.skeleton import EGO_HUMANS_CAM_CONFIGURATIONS, JOINT_CONVENTIONS

logger = logging.getLogger(__name__)

ACTIVITY_GROUPS = ("01_tagging", "02_legoassemble", "03_fencing")
STAGE_0_LABELS = Path("detections/stage_0_test.pkl")
TEST_DETECTIONS = Path("data/detections/ego_humans_test.pkl")


def _quaternion_to_rotation(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """COLMAP Hamilton quaternion to a world-to-camera rotation matrix."""
    return np.asarray(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


class EgoHumansDataset(BaseDataset):
    """COCO-17 test annotations and exo-camera calibration for EgoHumans."""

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
        self.root_dir = Path(root_dir)
        self.interval = int(interval)
        if self.interval < 1:
            raise ValueError("EgoHumans frame interval must be positive")
        default_cameras = EGO_HUMANS_CAM_CONFIGURATIONS["EgoHumans8"]
        self.cameras = list(cameras or default_cameras)

        self.root_id = [11, 12]
        self.J = 17
        self.V = len(self.cameras)
        self.N = 10
        self.convention_2d = "coco"
        self.limbs = JOINT_CONVENTIONS["coco"]

        # Some saved runs used the dataset-local location for the bundled detections.
        detections_path = Path(detections_path)
        if (
            detections_path.parts[-4:] == ("data", "ego_humans", "detections", "test.pkl")
            and not detections_path.exists()
        ):
            detections_path = detections_path.parents[3] / TEST_DETECTIONS
        self.db = load_detections_pickle(detections_path)
        logger.info("Loaded EgoHumans 2D detections from %s", detections_path)
        self._init_features(self.db, detections_path)

        # Configs name the three activity groups. Expand each group to its
        # recording sequences while retaining a single combined dataset/run.
        self.sequences = []
        for requested in sequences:
            if requested in self.db:
                self.sequences.append(requested)
                continue
            matches = sorted(sequence for sequence in self.db if sequence.startswith(f"{requested}/"))
            if not matches:
                raise KeyError(f"Sequence or activity group '{requested}' is missing from {detections_path}")
            self.sequences.extend(matches)
        self.sequences = list(dict.fromkeys(self.sequences))

        self.sequence_cameras: dict[str, list[str]] = {}
        for sequence in self.sequences:
            frames = self.db[sequence]
            if not frames:
                raise ValueError(f"EgoHumans sequence '{sequence}' contains no frames")
            first_frame = frames[min(frames)]
            # EgoHumans8 selects all eight views recorded for this activity.
            sequence_cameras = list(first_frame["2D"]) if self.cameras == default_cameras else self.cameras
            if len(sequence_cameras) != self.V:
                raise ValueError(f"{sequence} has {len(sequence_cameras)} cameras, expected {self.V}")
            required_cameras = set(sequence_cameras)
            for frame, frame_data in frames.items():
                if not required_cameras.issubset(frame_data["2D"]):
                    raise ValueError(f"{sequence} frame {frame} is missing one of the requested views {sequence_cameras}")
            self.sequence_cameras[sequence] = sequence_cameras

        self._calibrations: dict[str, dict[str, dict]] = {}
        for sequence in tqdm(self.sequences, desc="Loading EgoHumans calibration"):
            self._calibrations[sequence] = self._load_sequence_calibration(sequence, self.sequence_cameras[sequence])

        self.data = []
        for sequence in self.sequences:
            # Measure the interval in original frame numbers. Stage 0 already
            # spaces the bundled frames eight apart; a larger override thins them.
            next_frame = min(self.db[sequence])
            for frame in sorted(self.db[sequence]):
                if frame < next_frame:
                    continue
                next_frame = frame + self.interval
                gt_keypoints_xyzs, person_ids = self._load_ground_truth(sequence, int(frame))
                self.data.append(
                    {
                        "sequence": sequence,
                        "frame": int(frame),
                        "gt_keypoints_xyzs": gt_keypoints_xyzs,
                        "person_ids": person_ids,
                    }
                )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, item: int) -> dict:
        frame_data = self.data[item]
        sequence = frame_data["sequence"]
        frame = frame_data["frame"]
        views = self.db[sequence][frame]["2D"]
        cameras = self.sequence_cameras[sequence]

        keypoints_xys = np.zeros((self.V, self.N, self.J, 3), dtype=np.float32)
        bbox_xywhs = np.zeros((self.V, self.N, 5), dtype=np.float32)
        cam_params_vec = np.zeros((self.V, 51), dtype=np.float32)

        for view_index, camera in enumerate(cameras):
            if camera not in views:
                raise KeyError(f"{sequence} frame {frame} has no detections for {camera}")
            calibration = self._calibrations[sequence][camera]
            view_data = views[camera]
            keypoints = np.asarray(view_data["keypoints_xys"], dtype=np.float32)
            bboxes = np.asarray(view_data["bbox_xywhs"], dtype=np.float32)
            count = min(len(keypoints), self.N)

            if count:
                keypoints_xys[view_index, :count] = self._undistort_keypoints(
                    keypoints[:count], calibration["K"], calibration["D"]
                )
                bbox_xywhs[view_index, :count] = self._undistort_bboxes(
                    bboxes[:count], calibration["K"], calibration["D"]
                )
            cam_params_vec[view_index] = self._camera_vector(calibration, frame, view_index)

        return {
            "keypoints_xys": keypoints_xys,
            "bbox_xywhs": bbox_xywhs,
            "cam_params_vec": cam_params_vec,
            "camera_names": cameras,
            "sequence": sequence,
            "frame": frame,
        }

    def _load_sequence_calibration(self, sequence: str, cameras: list[str]) -> dict[str, dict]:
        sequence_dir = self.root_dir / sequence
        colmap_dir = sequence_dir / "colmap" / "workplace"
        cameras_path = colmap_dir / "cameras.txt"
        images_path = colmap_dir / "images.txt"
        transform_path = colmap_dir / "colmap_from_aria_transforms.pkl"

        intrinsics_by_id: dict[int, dict] = {}
        for line in cameras_path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 12:
                continue
            camera_id = int(fields[0])
            model = fields[1]
            if model != "OPENCV_FISHEYE":
                raise ValueError(f"Unsupported EgoHumans camera model '{model}' in {cameras_path}")
            width, height = int(fields[2]), int(fields[3])
            params = np.asarray(fields[4:], dtype=np.float64)
            fx, fy, cx, cy = params[:4]
            intrinsics_by_id[camera_id] = {
                "K": np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64),
                "D": params[4:8].copy(),
                "size": (width, height),
            }

        poses_by_camera: dict[str, list[tuple[int, np.ndarray, int]]] = defaultdict(list)
        for line in images_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 10 or not fields[-1].endswith(".jpg"):
                continue
            image_name = fields[-1]
            camera_name, frame_name = image_name.split("/", maxsplit=1)
            if not camera_name.startswith("cam"):
                continue
            qw, qx, qy, qz = map(float, fields[1:5])
            translation = np.asarray(fields[5:8], dtype=np.float64)
            camera_id = int(fields[8])
            raw_extrinsic = np.eye(4, dtype=np.float64)
            raw_extrinsic[:3, :3] = _quaternion_to_rotation(qw, qx, qy, qz)
            raw_extrinsic[:3, 3] = translation
            poses_by_camera[camera_name].append((int(Path(frame_name).stem), raw_extrinsic, camera_id))

        with transform_path.open("rb") as handle:
            transforms = pickle.load(handle)
        anchor_name = "aria01" if "aria01" in transforms else sorted(transforms)[0]
        colmap_from_world = np.asarray(transforms[anchor_name], dtype=np.float64)

        result: dict[str, dict] = {}
        for camera in cameras:
            records = poses_by_camera.get(camera, [])
            if not records:
                raise ValueError(f"No COLMAP calibration records for {sequence}/{camera}")
            records.sort(key=lambda record: record[0])
            camera_id = records[0][2]
            intrinsic = intrinsics_by_id[camera_id]

            # The official EgoHumans loader uses a manual exo extrinsic when
            # present, otherwise the nearest COLMAP calibration timestamp.
            manual_path = colmap_dir / f"{camera}.npy"
            if manual_path.is_file():
                manual = np.asarray(np.load(manual_path), dtype=np.float64)
                records = [(1, manual, camera_id)]

            result[camera] = {
                **intrinsic,
                "records": [
                    (timestamp, self._world_camera_pose(raw, colmap_from_world)) for timestamp, raw, _ in records
                ],
            }
        return result

    @staticmethod
    def _world_camera_pose(raw_extrinsic: np.ndarray, colmap_from_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert EgoHumans' similarity transform to an equivalent rigid pose."""
        world_to_camera_similarity = raw_extrinsic @ colmap_from_world
        linear = world_to_camera_similarity[:3, :3]
        scale = float(np.cbrt(abs(np.linalg.det(linear))))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid scale in EgoHumans colmap_from_aria transform")
        rotation = linear / scale
        translation = world_to_camera_similarity[:3, 3] / scale
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-3):
            raise ValueError("EgoHumans world-to-camera rotation is not orthonormal")
        return rotation, translation

    @staticmethod
    def _nearest_pose(calibration: dict, frame: int) -> tuple[np.ndarray, np.ndarray]:
        _, pose = min(calibration["records"], key=lambda item: abs(item[0] - frame))
        return pose

    def _camera_vector(self, calibration: dict, frame: int, camera_index: int) -> np.ndarray:
        rotation, translation = self._nearest_pose(calibration, frame)
        rotation_inv = rotation.T
        translation_inv = -(rotation_inv @ translation)
        K = calibration["K"]
        return np.hstack(
            [
                rotation.ravel(),
                rotation_inv.ravel(),
                translation.ravel(),
                translation_inv.ravel(),
                K.ravel(),
                np.linalg.inv(K).ravel(),
                np.zeros(6, dtype=np.float64),
                np.zeros(2, dtype=np.float64),
                camera_index,
            ]
        ).astype(np.float32)

    @staticmethod
    def _undistort_keypoints(keypoints: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
        result = keypoints.copy()
        points = result[..., :2].reshape(-1, 1, 2).astype(np.float64)
        result[..., :2] = cv2.fisheye.undistortPoints(points, K, D, P=K).reshape(result.shape[0], result.shape[1], 2)
        return result

    @staticmethod
    def _undistort_bboxes(bboxes: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
        result = bboxes.copy()
        for index, (x, y, width, height, _score) in enumerate(bboxes):
            xs = (x, x + width / 2, x + width)
            ys = (y, y + height / 2, y + height)
            samples = np.asarray([(px, py) for px in xs for py in ys], dtype=np.float64)
            samples = cv2.fisheye.undistortPoints(samples.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
            lower = samples.min(axis=0)
            upper = samples.max(axis=0)
            result[index, :4] = [lower[0], lower[1], upper[0] - lower[0], upper[1] - lower[1]]
        return result

    def prepare_visualization_images(
        self, images: list[np.ndarray], sequence: str, cameras: list[str]
    ) -> list[np.ndarray]:
        """Rectify raw exo images into the same pinhole space as detections."""
        rectified = []
        for image, camera in zip(images, cameras):
            calibration = self._calibrations[sequence][camera]
            rectified.append(
                cv2.fisheye.undistortImage(
                    image,
                    calibration["K"],
                    calibration["D"],
                    Knew=calibration["K"],
                    new_size=calibration["size"],
                )
            )
        return rectified

    def _load_ground_truth(self, sequence: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
        annotation_path = self.root_dir / sequence / "processed_data" / "fit_poses3d" / f"{frame:05d}.npy"
        if not annotation_path.is_file():
            logger.warning("Missing EgoHumans 3D annotation: %s", annotation_path)
            return np.empty((0, 17, 4), dtype=np.float32), np.empty((0,), dtype=object)

        annotations = np.load(annotation_path, allow_pickle=True).item()
        poses, person_ids = [], []
        for person_id, pose in sorted(annotations.items()):
            pose = np.asarray(pose, dtype=np.float32)
            if pose.shape != (17, 4):
                logger.warning("Ignoring malformed pose %s in %s", pose.shape, annotation_path)
                continue
            poses.append(pose)
            person_ids.append(person_id)
        if not poses:
            return np.empty((0, 17, 4), dtype=np.float32), np.empty((0,), dtype=object)
        return np.stack(poses), np.asarray(person_ids, dtype=object)

    def evaluate(self, predictions: list[np.ndarray]) -> str:
        """Report detection AP and MPJPE in millimetres."""
        if len(predictions) != len(self.data):
            raise ValueError(f"Prediction count {len(predictions)} != frame count {len(self.data)}")

        evaluations = []
        total_gt = 0
        for frame_data, prediction in zip(self.data, predictions):
            ground_truth = frame_data["gt_keypoints_xyzs"]
            visible = ground_truth[..., 3] > 0.1
            for pose in prediction:
                distances = []
                for gt_pose, gt_visible in zip(ground_truth, visible):
                    if not gt_visible.any():
                        distances.append(float("inf"))
                    else:
                        error = np.linalg.norm(pose[:, :3] - gt_pose[:, :3], axis=-1)
                        distances.append(float(error[gt_visible].mean() * 1000.0))
                if distances:
                    nearest = int(np.argmin(distances))
                    evaluations.append(
                        {
                            "mpjpe": distances[nearest],
                            "score": float(pose[:, 3].mean()),
                            "gt_id": total_gt + nearest,
                        }
                    )
            total_gt += len(ground_truth)

        evaluations.sort(key=lambda item: item["score"], reverse=True)
        thresholds = tuple(range(25, 151, 25))
        lines = []
        matched_at_500 = self._unique_matches(evaluations, 500)
        mean_mpjpe = float(np.mean([item["mpjpe"] for item in matched_at_500])) if matched_at_500 else float("inf")
        recall = len(matched_at_500) / total_gt if total_gt else 0.0
        lines.append(f"Mean MPJPE: {mean_mpjpe:.2f} mm, Recall: {recall:.4f}")
        lines.append("Average Precision (AP) at different MPJPE thresholds:")
        for threshold in thresholds:
            ap, threshold_recall = self._average_precision(evaluations, total_gt, threshold)
            lines.append(f"  AP @ {threshold:3d}mm: {ap:.4f}  |  Recall: {threshold_recall:.4f}")
        return "\n".join(lines)

    @staticmethod
    def _unique_matches(evaluations: list[dict], threshold: float) -> list[dict]:
        matched_ids = set()
        matches = []
        for item in evaluations:
            if item["mpjpe"] < threshold and item["gt_id"] not in matched_ids:
                matched_ids.add(item["gt_id"])
                matches.append(item)
        return matches

    @staticmethod
    def _average_precision(evaluations: list[dict], total_gt: int, threshold: float) -> tuple[float, float]:
        if not evaluations or total_gt == 0:
            return 0.0, 0.0
        true_positive = np.zeros(len(evaluations), dtype=np.float64)
        false_positive = np.zeros(len(evaluations), dtype=np.float64)
        matched_ids = set()
        for index, item in enumerate(evaluations):
            if item["mpjpe"] < threshold and item["gt_id"] not in matched_ids:
                true_positive[index] = 1
                matched_ids.add(item["gt_id"])
            else:
                false_positive[index] = 1
        true_positive = np.cumsum(true_positive)
        false_positive = np.cumsum(false_positive)
        recall = true_positive / total_gt
        precision = true_positive / np.maximum(true_positive + false_positive, 1e-12)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        padded_precision = np.concatenate(([0.0], precision, [0.0]))
        padded_recall = np.concatenate(([0.0], recall, [1.0]))
        changes = np.where(padded_recall[1:] != padded_recall[:-1])[0]
        ap = np.sum((padded_recall[changes + 1] - padded_recall[changes]) * padded_precision[changes + 1])
        return float(ap), float(recall[-1])

    def convert(self, x):
        return x

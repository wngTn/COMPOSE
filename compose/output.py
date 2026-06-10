"""Build pose estimation output data structures for saving."""

import numpy as np


def build_frame_output(
    cameras: list[tuple[int, int]],
    all_keypoints: np.ndarray,
    all_bbox: np.ndarray,
    all_matches: dict[tuple[int, int], int],
    triangulated_xyzs: np.ndarray,
    N_det: int,
    J: int,
    confidence_threshold: float = 0.3,
) -> dict:
    """
    Build output data structure for a single frame.

    Args:
        cameras: List of camera (node, panel) tuples
        all_keypoints: (V, N_det, J, 3) - all 2D keypoints [x, y, conf]
        all_bbox: (V, N_det, 5) - bounding boxes [x, y, w, h, score]
        all_matches: Dict mapping (view_idx, n_idx) -> person_id
        triangulated_xyzs: (N_tri, J, 4) - 3D triangulated poses [x, y, z, score]
        N_det: Number of detections per view
        J: Number of joints
        confidence_threshold: Minimum confidence for valid detection

    Returns:
        Dictionary with structure:
        {
            '2D': {
                'cam_id': {
                    'keypoints_xys': (N_matched, J, 3),
                    'bbox_xywhs': (N_matched, 5),
                    'person_ids': (N_matched,)
                }
            },
            '3D': {
                'triangulated_keypoints_xyzs': (N_tri, J, 4),  # [x, y, z, score]
                'person_ids': (N_tri,)
            }
        }
    """
    N_tri = triangulated_xyzs.shape[0]

    frame_data = {"2D": {}, "3D": {}}

    # For unmatched detections, assign globally unique IDs starting from N_tri
    next_unmatched_id = N_tri
    unmatched_person_ids = {}

    # Build 2D data for each camera
    for v_idx, cam in enumerate(cameras):
        if isinstance(cam, tuple):
            cam_id = f"{cam[0]:02d}_{cam[1]:02d}"
        else:
            cam_id = str(cam)

        cam_keypoints = []
        cam_bbox = []
        cam_person_ids = []

        for n_idx in range(N_det):
            key = (v_idx, n_idx)
            person_kps = all_keypoints[v_idx, n_idx]  # (J, 3)
            valid_2d_mask = person_kps[:, 2] > confidence_threshold

            if not np.any(valid_2d_mask):
                continue  # No visible joints, skip

            # Determine person_id
            if key in all_matches:
                # Matched detection
                person_id = all_matches[key]
            else:
                # Unmatched detection - assign new globally unique ID
                if key not in unmatched_person_ids:
                    unmatched_person_ids[key] = next_unmatched_id
                    next_unmatched_id += 1
                person_id = unmatched_person_ids[key]

            cam_keypoints.append(all_keypoints[v_idx, n_idx])
            cam_bbox.append(all_bbox[v_idx, n_idx])
            cam_person_ids.append(person_id)

        # Convert to numpy arrays
        cam_keypoints = (
            np.array(cam_keypoints, dtype=np.float32) if cam_keypoints else np.zeros((0, J, 3), dtype=np.float32)
        )
        cam_bbox = np.array(cam_bbox, dtype=np.float32) if cam_bbox else np.zeros((0, 5), dtype=np.float32)
        cam_person_ids = np.array(cam_person_ids, dtype=np.int64) if cam_person_ids else np.array([], dtype=np.int64)

        frame_data["2D"][cam_id] = {
            "keypoints_xys": cam_keypoints,
            "bbox_xywhs": cam_bbox,
            "person_ids": cam_person_ids,
        }

    # Build 3D data
    person_ids_3d = np.arange(N_tri, dtype=np.int64)
    frame_data["3D"] = {
        "triangulated_keypoints_xyzs": triangulated_xyzs,
        "person_ids": person_ids_3d,
    }

    return frame_data


def build_empty_frame_output(
    cameras: list[tuple[int, int]],
    J: int,
) -> dict:
    """
    Build empty output data structure (for frames with no detections).

    Args:
        cameras: List of camera (node, panel) tuples
        J: Number of joints

    Returns:
        Empty output dictionary
    """
    frame_data = {"2D": {}, "3D": {}}

    # Empty 2D data for all cameras
    for cam in cameras:
        if isinstance(cam, int):
            cam_id = str(cam)
        else:
            cam_id = f"{cam[0]:02d}_{cam[1]:02d}"
        frame_data["2D"][cam_id] = {
            "keypoints_xys": np.zeros((0, J, 3), dtype=np.float32),
            "bbox_xywhs": np.zeros((0, 5), dtype=np.float32),
            "person_ids": np.array([], dtype=np.int64),
        }

    # Empty 3D data (4 channels: [x, y, z, score], matching the populated path)
    frame_data["3D"] = {
        "triangulated_keypoints_xyzs": np.zeros((0, J, 4), dtype=np.float32),
        "person_ids": np.array([], dtype=np.int64),
    }

    return frame_data

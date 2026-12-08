import numpy as np


_COCO_SIGMAS_SQUARED = np.square(
    np.array(
        [0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89],
        dtype=np.float32,
    ) / 10.0
)


def oks_between_coco17(a_kps: np.ndarray, b_kps: np.ndarray, ref_area: float, vis_thresh: float) -> float:
    """Object keypoint similarity over joints visible in both detections."""
    if ref_area <= 0:
        return 0.0
    visible = (a_kps[:, 2] >= vis_thresh) & (b_kps[:, 2] >= vis_thresh)
    if not visible.any():
        return 0.0
    squared_distances = np.sum((a_kps[:, :2] - b_kps[:, :2]) ** 2, axis=1).astype(np.float32)
    denominator = np.maximum(2.0 * ref_area * _COCO_SIGMAS_SQUARED, 1e-12)
    return float(np.exp(-squared_distances / denominator)[visible].mean())


def _intersection_area(a: np.ndarray, b: np.ndarray) -> float:
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, width) * max(0, height)


def filter_contained_bboxes_with_pose(
    bboxes: np.ndarray,
    kps_coco17: np.ndarray,
    contain_thresh: float,
    oks_thresh: float,
    kp_vis_thresh: float,
) -> np.ndarray:
    """Return a keep mask, dropping the smaller box when coverage and OKS pass their thresholds."""
    keep = np.ones(len(bboxes), dtype=bool)
    if len(bboxes) < 2:
        return keep
    areas = bboxes[:, 2] * bboxes[:, 3]
    areas = np.where(areas > 0, areas, 1e-6).astype(np.float32)
    for i in range(len(bboxes)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(bboxes)):
            if not keep[j]:
                continue
            smaller = i if areas[i] < areas[j] else j
            coverage = _intersection_area(bboxes[i], bboxes[j]) / areas[smaller]
            if coverage <= contain_thresh:
                continue
            oks = oks_between_coco17(kps_coco17[i], kps_coco17[j], max(areas[i], areas[j]), kp_vis_thresh)
            if oks >= oks_thresh:
                keep[smaller] = False
    return keep

"""Dataset loading utilities for COMPOSE."""

from pathlib import Path

from compose.data.base import BaseDataset
from compose.data.campus import CampusDataset
from compose.data.ego_humans import EgoHumansDataset
from compose.data.panoptic import PanopticDataset
from compose.data.shelf import ShelfDataset

__all__ = [
    "load_dataset",
    "get_image_path",
    "BaseDataset",
    "PanopticDataset",
    "ShelfDataset",
    "CampusDataset",
    "EgoHumansDataset",
]

_DATASET_REGISTRY: dict[str, type[BaseDataset]] = {
    "panoptic": PanopticDataset,
    "campus": CampusDataset,
    "ego_humans": EgoHumansDataset,
    "shelf": ShelfDataset,
}


def load_dataset(config):
    """Instantiate the correct dataset class based on ``config.dataset``.

    Args:
        config: PipelineConfig with dataset, dataset_path, detections_path,
            sequences, interval, and cameras fields.

    Returns:
        A torch ``Dataset`` instance for the specified dataset.

    Raises:
        ValueError: If ``config.dataset`` is not a recognized dataset name.
    """
    if config.dataset not in _DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset: '{config.dataset}'. Available: {list(_DATASET_REGISTRY)}"
        )

    # Photometric feature keys come from the cue list: any cue of kind
    # "photometric" carries a feature_key naming the per-detection tensor it
    # consumes. We deduplicate while preserving insertion order.
    photometric_features = list(dict.fromkeys(
        spec.params["feature_key"]
        for spec in config.cues
        if spec.kind == "photometric"
    ))

    return _DATASET_REGISTRY[config.dataset](
        config.dataset_path,
        Path(config.detections_path),
        config.sequences,
        interval=config.interval,
        cameras=config.cameras,
        photometric_features=photometric_features,
    )


def get_frame_cameras(frame_data: dict, default: list) -> list:
    """Return recording-specific view names from a sample or a batch of one."""
    names = frame_data.get("camera_names")
    if names is None:
        return default
    # DataLoader collates a list of strings into one tuple per view.
    return [name if isinstance(name, str) else name[0] for name in names]


def get_image_path(dataset_name: str, dataset_path: Path, seq_name: str, cam, frame: int) -> Path:
    """Return the image path for a given dataset, sequence, camera, and frame.

    Args:
        dataset_name: One of "panoptic", "shelf", "campus", "ego_humans".
        dataset_path: Root path to the dataset.
        seq_name: Sequence name.
        cam: Camera identifier (a tuple, integer, or recording-specific name).
        frame: Frame number.

    Returns:
        Path to the image file.
    """
    if dataset_name == "panoptic":
        return (
            dataset_path / seq_name / "hdImgs"
            / f"{cam[0]:02d}_{cam[1]:02d}"
            / f"{cam[0]:02d}_{cam[1]:02d}_{frame:08d}.jpg"
        )
    elif dataset_name == "campus":
        return dataset_path / f"Camera{cam}" / f"campus4-c{cam}-{frame:05d}.png"
    elif dataset_name == "shelf":
        return dataset_path / f"Camera{cam}" / f"img_{frame:06d}.png"
    elif dataset_name == "ego_humans":
        return dataset_path / seq_name / "exo" / cam / "images" / f"{frame:05d}.jpg"
    else:
        raise ValueError(f"Unknown dataset: '{dataset_name}'")

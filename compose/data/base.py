"""Detection pickle I/O and shared dataset features.

Each photometric cue names an embedding array in the per-camera detections,
such as ``reid_features``. Datasets load the requested ``(N, D)`` arrays and
pad them to ``(V, N, D)`` for each frame.
"""

import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from torch.utils.data import Dataset

_LFS_POINTER_PREFIX = b"version https://git-lfs"


def atomic_pickle_dump(data: dict, output_path: Path) -> None:
    """Replace a detection pickle only after the new data has been serialized."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        temporary_path = Path(temp_dir) / output_path.name
        with temporary_path.open("wb") as stream:
            pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(output_path)


def load_detections_pickle(detections_path: Path) -> dict:
    """Load detections from a local pickle and report unresolved Git LFS pointers."""
    detections_path = Path(detections_path)
    if not detections_path.exists():
        raise FileNotFoundError(
            f"Detections file not found: {detections_path}. Check the split's "
            f"`detections_path` in your config and that the data has been downloaded."
        )
    with detections_path.open("rb") as f:
        if f.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX:
            raise RuntimeError(
                f"'{detections_path}' is an unresolved Git LFS pointer, not the detections "
                f"file itself. Run `git lfs install && git lfs pull` to fetch the real data."
            )
        f.seek(0)
        return pickle.load(f)


def probe_detection_n_joints(db: dict) -> int | None:
    """Joint count ``J`` of the first non-empty per-view detection in ``db`` (or None).

    Lets datasets infer the 2D-detection convention from the data itself
    (17 = COCO, 15 = Panoptic) instead of from the filename.
    """
    for seq in db.values():
        if not isinstance(seq, dict):
            continue
        for frame in seq.values():
            views = frame.get("2D", {}) if isinstance(frame, dict) else {}
            for view in views.values():
                kp = view.get("keypoints_xys") if isinstance(view, dict) else None
                if isinstance(kp, np.ndarray) and kp.ndim == 3 and kp.shape[0] > 0:
                    return int(kp.shape[1])
    return None


class BaseDataset(Dataset):
    """Common base for all COMPOSE datasets.

    Subclasses call ``_init_features(db, detections_path)`` after loading
    their detections pickle and ``_get_feature_block(view_data, key, N)``
    inside ``__getitem__`` to materialise the ``(N, D)`` per-view feature
    blocks. Subclasses without any extracted photometric features should
    leave ``_supports_features()`` returning ``False``; asking for a
    feature on an unsupported subclass raises ``NotImplementedError``.
    """

    def __init__(self, photometric_features: list[str] | None = None):
        """Args:
            photometric_features: list of pkl keys to load (e.g.
                ``["reid_features", "dinov2_features"]``). Empty / None means
                load no photometric data.
        """
        super().__init__()
        self.photometric_features: list[str] = list(photometric_features or [])
        self.feature_dims: dict[str, int] = {}  # key -> D, populated by _init_features

    def prepare_visualization_images(self, images: list[np.ndarray], sequence: str, cameras: list) -> list[np.ndarray]:
        """Return images in the same coordinate system as the 2D detections."""
        return images

    def _supports_features(self) -> bool:
        """Override in subclasses that have photometric features extracted."""
        return False

    def _init_features(self, db: dict, detections_path: Path) -> None:
        """Validate that every requested feature key exists in the detections pkl.

        Must be called by the subclass after ``self.db`` is populated.
        """
        if not self.photometric_features:
            return
        if not self._supports_features():
            raise NotImplementedError(
                f"{type(self).__name__} does not support photometric features. "
                f"Either run a feature-extraction script for this dataset "
                f"(see scripts/data/) or remove photometric cues from your config."
            )
        missing: list[str] = []
        for key in self.photometric_features:
            dim = self._probe_feature_dim(db, key)
            if dim is None:
                missing.append(key)
            else:
                self.feature_dims[key] = dim
        if missing:
            raise ValueError(
                f"The detections pickle at '{detections_path}' does not contain "
                f"the requested photometric feature(s): {missing}. "
                f"Either extract them (see scripts/data/) or remove the "
                f"corresponding cue(s) from your config."
            )

    @staticmethod
    def _probe_feature_dim(db: dict, feature_key: str) -> int | None:
        """Return the first feature dim found for ``feature_key`` anywhere in ``db``."""
        for seq in db.values():
            if not isinstance(seq, dict):
                continue
            for frame in seq.values():
                view_dict = frame.get("2D", {}) if isinstance(frame, dict) else {}
                for view in view_dict.values():
                    if isinstance(view, dict) and feature_key in view:
                        feat = view[feature_key]
                        if isinstance(feat, np.ndarray) and feat.ndim == 2:
                            return int(feat.shape[1])
        return None

    def _get_feature_block(
        self, view_data: dict, feature_key: str, max_persons: int,
    ) -> np.ndarray:
        """Return a ``(max_persons, D)`` zero-padded feature block for one view.

        ``D`` comes from ``self.feature_dims[feature_key]`` (populated by
        ``_init_features``). Unknown / missing keys yield ``(max_persons, 0)``.
        """
        dim = self.feature_dims.get(feature_key)
        if dim is None:
            return np.zeros((max_persons, 0), dtype=np.float32)
        block = np.zeros((max_persons, dim), dtype=np.float32)
        feats = view_data.get(feature_key)
        if feats is None or feats.size == 0:
            return block
        m = min(feats.shape[0], max_persons)
        block[:m] = feats[:m].astype(np.float32, copy=False)
        return block

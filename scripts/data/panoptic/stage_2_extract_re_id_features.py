"""Stage 2: extract person re-ID features for filtered 2D detections.

Loads ``stage_1_labels*.pkl`` (output of ``stage_1_filter_2d_labels.py``), crops
each detection's bounding box from its source frame, runs them through a
torchreid OSNet-AIN x1.0 model pretrained on three person re-ID datasets
(MSMT17 + DukeMTMC + Market1501 — the strongest cross-domain checkpoint in
the torchreid model zoo), and writes a new pkl that mirrors the input
structure with an additional ``reid_features`` field per camera view.

Output structure::

    {sequence: {frame: {"2D": {cam_view: {
        "keypoints_xys": (N, J, 3),
        "bbox_xywhs":    (N, 5),
        "reid_features": (N, D),   # NEW, D = 512 for OSNet-AIN x1.0
    }}}}}

The pretrained weights file ``osnet_ain_ms_d_c.pth.tar`` is fetched from the
torchreid Google-Drive model zoo on first run (requires ``gdown``).
"""

import pickle
from pathlib import Path

import gdown
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# torchreid's load_checkpoint calls torch.load without weights_only=False, which
# breaks on PyTorch >= 2.6 for the official .pth.tar checkpoints (they contain
# numpy scalars). Patch the default before importing torchreid. Safe because the
# checkpoint comes from the trusted torchreid model zoo.
_orig_torch_load = torch.load


def _torch_load_weights_only_false(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_weights_only_false  # type: ignore[assignment]

from torchreid.utils import FeatureExtractor  # noqa: E402

# --- Configuration ---
INPUT_LABELS_FILE = Path("data", "panoptic", "pseudo_labels", "stage_1_labels_test.pkl")
OUTPUT_LABELS_FILE = Path("data", "panoptic", "pseudo_labels", "stage_2_labels_test.pkl")
PATH_TO_DATA = Path("data", "panoptic")

# Best torchreid checkpoint for cross-domain use:
# OSNet-AIN x1.0 trained on MSMT17 + DukeMTMC + CUHK03 (MS+D+C), the strongest
# multi-source cross-domain entry in the torchreid model zoo.
# See https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html ("Cross-domain ReID").
MODEL_NAME = "osnet_ain_x1_0"
MODEL_WEIGHTS_PATH = Path("data", "weights", "osnet_ain_ms_d_c.pth.tar")
MODEL_WEIGHTS_GDRIVE_ID = "1nIrszJVYSHf3Ej8-j6DTFdWz8EnO42PB"

BATCH_SIZE = 64


def download_model_weights(target_path: Path, gdrive_id: str) -> None:
    """Downloads the torchreid pretrained weights file if not already present."""
    if target_path.exists():
        return
    target_path.parent.mkdir(exist_ok=True, parents=True)
    print(f"Downloading torchreid weights to {target_path} ...")
    url = f"https://drive.google.com/uc?id={gdrive_id}"
    gdown.download(url, str(target_path), quiet=False)
    if not target_path.exists():
        raise RuntimeError(
            f"Failed to download {target_path}. Download manually from "
            f"https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html "
            f"and place the file at {target_path}."
        )


def crop_bbox(image: Image.Image, bbox_xywh: np.ndarray) -> Image.Image | None:
    """Crops ``bbox_xywh`` (x, y, w, h) from ``image`` and returns the PIL crop.

    Returns ``None`` if the bbox is degenerate after clamping to image bounds.
    """
    img_w, img_h = image.size
    x, y, w, h = (float(v) for v in bbox_xywh[:4])
    x1 = int(np.clip(x, 0, img_w - 1))
    y1 = int(np.clip(y, 0, img_h - 1))
    x2 = int(np.clip(x + w, x1 + 1, img_w))
    y2 = int(np.clip(y + h, y1 + 1, img_h))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return image.crop((x1, y1, x2, y2))


def extract_features_for_view(
    extractor: FeatureExtractor,
    image: Image.Image,
    bboxes: np.ndarray,
    feature_dim: int,
    batch_size: int,
) -> np.ndarray:
    """Returns an ``(N, feature_dim)`` array of features for the given bboxes."""
    n = bboxes.shape[0]
    features = np.zeros((n, feature_dim), dtype=np.float32)
    if n == 0:
        return features

    crops, valid_idx = [], []
    for i, bbox in enumerate(bboxes):
        crop = crop_bbox(image, bbox)
        if crop is None:
            continue
        crops.append(np.asarray(crop))  # HWC uint8, converted to PIL inside extractor
        valid_idx.append(i)

    if not crops:
        return features

    feats_list = []
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        with torch.no_grad():
            out = extractor(batch)
        feats_list.append(out.detach().cpu().numpy().astype(np.float32))
    feats = np.concatenate(feats_list, axis=0)

    for i, feat in zip(valid_idx, feats):
        features[i] = feat
    return features


def probe_feature_dim(extractor: FeatureExtractor) -> int:
    dummy = np.zeros((128, 64, 3), dtype=np.uint8)
    with torch.no_grad():
        out = extractor([dummy])
    return int(out.shape[1])


def extract_re_id_features() -> None:
    if not INPUT_LABELS_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_LABELS_FILE}")

    download_model_weights(MODEL_WEIGHTS_PATH, MODEL_WEIGHTS_GDRIVE_ID)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    extractor = FeatureExtractor(
        model_name=MODEL_NAME,
        model_path=str(MODEL_WEIGHTS_PATH),
        device=device,
    )
    feature_dim = probe_feature_dim(extractor)
    print(f"Feature dim: {feature_dim}")

    with INPUT_LABELS_FILE.open("rb") as f:
        data = pickle.load(f)

    out_data: dict = {}
    for sequence_name, frames in data.items():
        out_data[sequence_name] = {}
        seq_imgs_dir = PATH_TO_DATA / sequence_name / "hdImgs"

        for frame_num, frame_data in tqdm(frames.items(), desc=f"Re-ID {sequence_name}"):
            out_data[sequence_name][frame_num] = {"2D": {}}
            for cam_view, view_data in frame_data["2D"].items():
                bboxes = view_data["bbox_xywhs"]
                img_path = seq_imgs_dir / cam_view / f"{cam_view}_{frame_num:08d}.jpg"

                if bboxes.shape[0] == 0 or not img_path.exists():
                    features = np.zeros((bboxes.shape[0], feature_dim), dtype=np.float32)
                else:
                    image = Image.open(img_path).convert("RGB")
                    features = extract_features_for_view(extractor, image, bboxes, feature_dim, BATCH_SIZE)

                out_data[sequence_name][frame_num]["2D"][cam_view] = {
                    "keypoints_xys": view_data["keypoints_xys"],
                    "bbox_xywhs": bboxes,
                    "reid_features": features,
                }

    OUTPUT_LABELS_FILE.parent.mkdir(exist_ok=True, parents=True)
    with OUTPUT_LABELS_FILE.open("wb") as f:
        pickle.dump(out_data, f)
    print(f"Saved Re-ID features to {OUTPUT_LABELS_FILE}")


if __name__ == "__main__":
    extract_re_id_features()

"""Stage 3: extract DinoV2 features for filtered 2D detections.

Reads ``stage_2_labels*.pkl`` (or ``stage_1_*.pkl`` if re-ID isn't desired),
crops each detection's bounding box from its source frame, runs the crops
through DinoV2 (ViT-B/14, ``facebook/dinov2-base``) and writes a new pkl
that mirrors the input plus an additional ``dinov2_features`` field per
camera view.

Output structure::

    {sequence: {frame: {"2D": {cam_view: {
        "keypoints_xys":  (N, J, 3),
        "bbox_xywhs":     (N, 5),
        "reid_features":  (N, 512),   # passthrough from stage_2 if present
        "dinov2_features":(N, 768),   # NEW
    }}}}}
"""

import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

# --- Configuration ---
INPUT_LABELS_FILE = Path("data", "panoptic", "pseudo_labels", "stage_2_labels_test.pkl")
OUTPUT_LABELS_FILE = Path("data", "panoptic", "pseudo_labels", "stage_3_labels_test.pkl")
PATH_TO_DATA = Path("data", "panoptic")

MODEL_NAME = "facebook/dinov2-base"  # ViT-B/14, 768-d CLS embedding
BATCH_SIZE = 64


def crop_bbox(image: Image.Image, bbox_xywh: np.ndarray) -> Image.Image | None:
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
    model,
    processor,
    device: torch.device,
    image: Image.Image,
    bboxes: np.ndarray,
    feature_dim: int,
    batch_size: int,
) -> np.ndarray:
    n = bboxes.shape[0]
    features = np.zeros((n, feature_dim), dtype=np.float32)
    if n == 0:
        return features

    crops, valid_idx = [], []
    for i, bbox in enumerate(bboxes):
        crop = crop_bbox(image, bbox)
        if crop is None:
            continue
        crops.append(crop)
        valid_idx.append(i)

    if not crops:
        return features

    feats_list = []
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        cls = outputs.last_hidden_state[:, 0]  # (B, D) — CLS token
        feats_list.append(cls.detach().cpu().numpy().astype(np.float32))
    feats = np.concatenate(feats_list, axis=0)

    for i, feat in zip(valid_idx, feats):
        features[i] = feat
    return features


def probe_feature_dim(model, processor, device: torch.device) -> int:
    dummy = Image.fromarray(np.zeros((128, 64, 3), dtype=np.uint8))
    inputs = processor(images=[dummy], return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs)
    return int(out.last_hidden_state.shape[-1])


def extract_dinov2_features() -> None:
    if not INPUT_LABELS_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_LABELS_FILE}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loading {MODEL_NAME} ...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()  # type: ignore[attr-defined]

    feature_dim = probe_feature_dim(model, processor, device)
    print(f"Feature dim: {feature_dim}")

    with INPUT_LABELS_FILE.open("rb") as f:
        data = pickle.load(f)

    out_data: dict = {}
    for sequence_name, frames in data.items():
        out_data[sequence_name] = {}
        seq_imgs_dir = PATH_TO_DATA / sequence_name / "hdImgs"

        for frame_num, frame_data in tqdm(frames.items(), desc=f"DinoV2 {sequence_name}"):
            out_data[sequence_name][frame_num] = {"2D": {}}
            for cam_view, view_data in frame_data["2D"].items():
                bboxes = view_data["bbox_xywhs"]
                img_path = seq_imgs_dir / cam_view / f"{cam_view}_{frame_num:08d}.jpg"

                if bboxes.shape[0] == 0 or not img_path.exists():
                    features = np.zeros((bboxes.shape[0], feature_dim), dtype=np.float32)
                else:
                    image = Image.open(img_path).convert("RGB")
                    features = extract_features_for_view(
                        model, processor, device, image, bboxes, feature_dim, BATCH_SIZE,
                    )

                # Pass through everything from the input pkl, add dinov2_features.
                new_view = dict(view_data)
                new_view["dinov2_features"] = features
                out_data[sequence_name][frame_num]["2D"][cam_view] = new_view

    OUTPUT_LABELS_FILE.parent.mkdir(exist_ok=True, parents=True)
    with OUTPUT_LABELS_FILE.open("wb") as f:
        pickle.dump(out_data, f)
    print(f"Saved DinoV2 features to {OUTPUT_LABELS_FILE}")


if __name__ == "__main__":
    extract_dinov2_features()

"""RT-DETR person detection and COCO-17 pose estimation for dataset preprocessing."""

from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModelForObjectDetection, VitPoseForPoseEstimation

from compose.skeleton import JOINT_CONVENTIONS


class PoseEstimator:
    def __init__(self, output_dir: Path, rtdetr_model_name: str, vitpose_model_name: str):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        self.person_image_processor, detector = self._load_detector(rtdetr_model_name)
        self.person_model = detector.to(self.device)
        self.pose_image_processor = AutoImageProcessor.from_pretrained(vitpose_model_name, use_fast=True)
        self.pose_model = VitPoseForPoseEstimation.from_pretrained(vitpose_model_name).to(self.device)

    @staticmethod
    def _load_detector(model_name):
        return AutoImageProcessor.from_pretrained(model_name), AutoModelForObjectDetection.from_pretrained(model_name)

    @torch.no_grad()
    def get_2d_pose_predictions(self, image: Image.Image) -> list:
        """Return each person's keypoints, joint scores, detector score and xywh box."""
        inputs = self.person_image_processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.person_model(**inputs)
        detections = self.person_image_processor.post_process_object_detection(
            outputs, target_sizes=torch.tensor([image.size[::-1]]), threshold=0.5
        )[0]
        persons = detections["labels"] == 0
        boxes = detections["boxes"][persons].cpu().numpy()
        if len(boxes) == 0:
            return []

        # ViTPose++ takes COCO xywh crops. RT-DETR returns opposite corners.
        boxes[:, 2:4] -= boxes[:, :2]
        crops = [boxes.tolist()]
        inputs = self.pose_image_processor(images=image, boxes=crops, return_tensors="pt").to(self.device)
        outputs = self.pose_model(**inputs, dataset_index=torch.tensor([0], device=self.device))
        poses = self.pose_image_processor.post_process_pose_estimation(outputs, boxes=crops)[0]

        scores = detections["scores"][persons].cpu().tolist()
        for i, pose in enumerate(poses):
            if i < len(scores):
                pose["bbox_score"] = scores[i]
                pose["bbox"] = boxes[i]
            else:
                pose["bbox_score"] = 0.0
                pose["bbox"] = [0, 0, 0, 0]
        return poses

    def _visualize_pose_predictions(self, image: Image.Image, predictions: list, output_path: Path):
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype("arial.ttf", 15)
        except IOError:
            font = ImageFont.load_default()

        for person in predictions:
            keypoints, scores = person["keypoints"], person["scores"]
            x, y, w, h = person["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline="lime", width=2)
            label = f"Score: {person.get('bbox_score', 0.0):.2f}, Area: {w * h:.0f}"
            if hasattr(draw, "textbbox"):
                left, top, right, bottom = draw.textbbox((x, y - 15), label, font=font)
            else:
                width, height = draw.textsize(label, font=font)
                left, top, right, bottom = x, y - 15, x + width, y - 15 + height
            if top < 0:
                shift = y + 5 - top
                top, bottom = top + shift, bottom + shift
            draw.rectangle([(left - 2, top - 2), (right + 2, bottom + 2)], fill="lime")
            draw.text((left, top), label, fill="black", font=font)

            for (px, py), score in zip(keypoints, scores):
                if score > 0.3:
                    draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill="red", outline="red")
            for a, b in JOINT_CONVENTIONS["coco"]:
                if a < len(keypoints) and b < len(keypoints) and scores[a] > 0.3 and scores[b] > 0.3:
                    draw.line([tuple(keypoints[a]), tuple(keypoints[b])], fill="cyan", width=2)
        image.save(output_path)

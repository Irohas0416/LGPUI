# Swappable eye classifier: geometric only, MobileNetV2 (96x96), or YOLO open/closed (224x224)

from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np


class EyeClassifier(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def predict_score(self, crops_bgr: list[np.ndarray]) -> float:
        # crops_bgr: [left_crop, right_crop] BGR; returns score in [0,1], 1 = attentive (open)
        pass


class GeometricOnlyClassifier(EyeClassifier):
    @property
    def name(self) -> str:
        return "geometric"

    def predict_score(self, crops_bgr: list[np.ndarray]) -> float:
        return 1.0


class MobileNetV2Classifier(EyeClassifier):
    # 96x96 crops, ImageNet norm
    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        import torch

        from models.eye_behaviour.eye_attention_model import EyeAttentionModel
        from models.eye_behaviour.eye_crop import crop_to_tensor, CROP_SIZE

        self._crop_to_tensor = crop_to_tensor
        self._crop_size = CROP_SIZE
        self._device = torch.device(device)

        self._model = EyeAttentionModel(pretrained=False).to(self._device)
        self._model.load_state_dict(
            torch.load(checkpoint_path, map_location=self._device, weights_only=True)
        )
        self._model.eval()

    @property
    def name(self) -> str:
        return "mobilenet"

    def predict_score(self, crops_bgr: list[np.ndarray]) -> float:
        import torch

        if not crops_bgr:
            return 1.0
        tensors = []
        for crop in crops_bgr:
            resized = cv2.resize(crop, (self._crop_size, self._crop_size), interpolation=cv2.INTER_AREA)
            tensors.append(self._crop_to_tensor(resized))
        batch = torch.stack(tensors).to(self._device)
        with torch.no_grad():
            scores = self._model.predict_score(batch)
        return scores.mean().item()


class YOLOv11Classifier(EyeClassifier):
    # YOLO open/closed; resizes to 224x224 internally
    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        from ultralytics import YOLO

        self._model = YOLO(checkpoint_path)
        self._device = device

        names = self._model.names
        self._attentive_idx = None
        for idx, cls_name in names.items():
            if cls_name in ("open", "attentive"):
                self._attentive_idx = idx
                break
        if self._attentive_idx is None:
            self._attentive_idx = max(names.keys())
        print(f"[YOLO] Classes: {names}, attentive_idx={self._attentive_idx}")

    @property
    def name(self) -> str:
        return "yolo"

    def predict_score(self, crops_bgr: list[np.ndarray]) -> float:
        if not crops_bgr:
            return 1.0
        results = self._model.predict(crops_bgr, device=self._device, verbose=False)
        scores = [float(r.probs.data[self._attentive_idx]) for r in results]
        return sum(scores) / len(scores) if scores else 1.0


def _is_yolo_checkpoint(path: str) -> bool:
    try:
        import torch

        data = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(data, dict):
            model_obj = data.get("model")
            if model_obj is not None and "Model" in type(model_obj).__name__:
                return True
            if "train_args" in data and "model" in data:
                return True
    except Exception:
        pass
    return False


def load_eye_classifier(
    path: str | None = None,
    backend: str = "auto",
    device: str = "cpu",
) -> EyeClassifier:
    if path is None or backend == "geometric":
        return GeometricOnlyClassifier()

    if backend == "yolo":
        try:
            return YOLOv11Classifier(path, device=device)
        except ImportError:
            print("[CLASSIFIER] ultralytics required. pip install ultralytics")
            raise

    if backend == "mobilenet":
        return MobileNetV2Classifier(path, device=device)

    if _is_yolo_checkpoint(path):
        try:
            return YOLOv11Classifier(path, device=device)
        except ImportError:
            print("[CLASSIFIER] YOLO checkpoint needs ultralytics. pip install ultralytics")
            raise
    try:
        return MobileNetV2Classifier(path, device=device)
    except Exception as exc:
        err = str(exc)
        if "Weights only load failed" in err and "ultralytics" in err:
            try:
                return YOLOv11Classifier(path, device=device)
            except ImportError:
                print("[CLASSIFIER] pip install ultralytics for this checkpoint")
                raise
        raise

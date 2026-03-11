import glob
import os
import sys

import numpy as np
import joblib

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.pretrained.face_mesh.face_mesh import FaceMeshDetector
from models.geometric.face_orientation.head_pose import HeadPoseEstimator
from models.geometric.eye_behaviour.eye_scorer import EyeBehaviourScorer, compute_mar, MAR_YAWN_THRESHOLD
from models.cnn.eye_attention.crop import extract_eye_crops
from models.cnn.eye_attention.classifier import load_eye_classifier, GeometricOnlyClassifier
from models.attention.collect_features import FEATURE_NAMES, TemporalTracker, extract_features


class FaceMeshPipeline:
    def __init__(
        self,
        max_angle: float = 22.0,
        alpha: float = 0.4,
        beta: float = 0.6,
        threshold: float = 0.55,
        eye_model_path: str | None = None,
        eye_backend: str = "yolo",
        eye_blend: float = 0.5,
    ):
        self.detector = FaceMeshDetector()
        self.head_pose = HeadPoseEstimator(max_angle=max_angle)
        self.eye_scorer = EyeBehaviourScorer()
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold
        self.eye_blend = eye_blend

        if eye_model_path and not os.path.exists(eye_model_path):
            print(f"[PIPELINE] WARNING: eye model file not found: {eye_model_path}")

        self.eye_classifier = load_eye_classifier(
            path=eye_model_path if eye_model_path and os.path.exists(eye_model_path) else None,
            backend=eye_backend,
            device="cpu",
        )
        self._has_eye_model = not isinstance(self.eye_classifier, GeometricOnlyClassifier)
        if self._has_eye_model:
            print(f"[PIPELINE] Eye model: {self.eye_classifier.name}")

    def process_frame(self, bgr_frame: np.ndarray) -> dict:
        landmarks = self.detector.process(bgr_frame)
        h, w = bgr_frame.shape[:2]

        out = {
            "landmarks": landmarks,
            "s_face": 0.0,
            "s_eye": 0.0,
            "raw_score": 0.0,
            "is_focused": False,
            "yaw": None,
            "pitch": None,
            "roll": None,
            "mar": None,
            "is_yawning": False,
            "left_bbox": None,
            "right_bbox": None,
        }

        if landmarks is None:
            return out

        angles = self.head_pose.estimate(landmarks, w, h)
        if angles is not None:
            out["yaw"], out["pitch"], out["roll"] = angles
        out["s_face"] = self.head_pose.score(landmarks, w, h)

        s_eye_geo = self.eye_scorer.score(landmarks)
        if self._has_eye_model:
            left_crop, right_crop, left_bbox, right_bbox = extract_eye_crops(bgr_frame, landmarks)
            out["left_bbox"] = left_bbox
            out["right_bbox"] = right_bbox
            s_eye_model = self.eye_classifier.predict_score([left_crop, right_crop])
            out["s_eye"] = (1.0 - self.eye_blend) * s_eye_geo + self.eye_blend * s_eye_model
        else:
            out["s_eye"] = s_eye_geo

        out["mar"] = compute_mar(landmarks)
        out["is_yawning"] = out["mar"] > MAR_YAWN_THRESHOLD

        out["raw_score"] = self.alpha * out["s_face"] + self.beta * out["s_eye"]
        out["is_focused"] = out["raw_score"] >= self.threshold and not out["is_yawning"]

        return out

    @property
    def has_eye_model(self) -> bool:
        return self._has_eye_model

    def close(self):
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _latest_mlp_artifacts(model_dir):
    mlp_files = sorted(glob.glob(os.path.join(model_dir, "mlp_*.joblib")))
    if not mlp_files:
        return None, None, None
    base = os.path.basename(mlp_files[-1]).replace("mlp_", "").replace(".joblib", "")
    scaler_path = os.path.join(model_dir, f"scaler_{base}.joblib")
    meta_path = os.path.join(model_dir, f"meta_{base}.npz")
    if not os.path.isfile(scaler_path) or not os.path.isfile(meta_path):
        return None, None, None
    return mlp_files[-1], scaler_path, meta_path


class MLPPipeline:
    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = os.path.join(_PROJECT_ROOT, "MLP", "models")
        mlp_path, scaler_path, meta_path = _latest_mlp_artifacts(model_dir)
        if mlp_path is None:
            raise FileNotFoundError(f"No MLP artifacts in {model_dir}")
        self._mlp = joblib.load(mlp_path)
        self._scaler = joblib.load(scaler_path)
        meta = np.load(meta_path, allow_pickle=True)
        self._feature_names = list(meta["feature_names"])
        self._detector = FaceMeshDetector()
        self._head_pose = HeadPoseEstimator()
        self._eye_scorer = EyeBehaviourScorer()
        self._temporal = TemporalTracker()
        self._indices = [FEATURE_NAMES.index(n) for n in self._feature_names]
        print(f"[MLP] Loaded {mlp_path} | {len(self._feature_names)} features")

    def process_frame(self, bgr_frame):
        landmarks = self._detector.process(bgr_frame)
        h, w = bgr_frame.shape[:2]
        out = {
            "landmarks": landmarks,
            "is_focused": False,
            "s_face": 0.0,
            "s_eye": 0.0,
            "raw_score": 0.0,
            "mar": None,
            "yaw": None,
            "pitch": None,
            "roll": None,
        }
        if landmarks is None:
            return out
        vec = extract_features(landmarks, w, h, self._head_pose, self._eye_scorer, self._temporal)
        X = vec[self._indices].reshape(1, -1).astype(np.float64)
        X_sc = self._scaler.transform(X)
        pred = self._mlp.predict(X_sc)
        out["is_focused"] = bool(pred[0] == 1)
        return out

    def close(self):
        self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

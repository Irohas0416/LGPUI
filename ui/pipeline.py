# Stage 2: face mesh + head pose (S_face) + eye behaviour (S_eye) -> focus

import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.face_mesh.face_mesh import FaceMeshDetector
from models.face_orientation.head_pose import HeadPoseEstimator
from models.eye_behaviour.eye_scorer import EyeBehaviourScorer, compute_mar, MAR_YAWN_THRESHOLD


class FaceMeshPipeline:
    # frame -> face mesh -> S_face + S_eye -> focused / not focused

    def __init__(self, max_angle: float = 22.0, alpha: float = 0.4, beta: float = 0.6, threshold: float = 0.55):
        self.detector = FaceMeshDetector()
        self.head_pose = HeadPoseEstimator(max_angle=max_angle)
        self.eye_scorer = EyeBehaviourScorer()
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold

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
        }

        if landmarks is None:
            return out

        # Head pose -> S_face, yaw/pitch/roll
        angles = self.head_pose.estimate(landmarks, w, h)
        if angles is not None:
            out["yaw"], out["pitch"], out["roll"] = angles
        out["s_face"] = self.head_pose.score(landmarks, w, h)

        # Eye behaviour (EAR + gaze) -> S_eye
        out["s_eye"] = self.eye_scorer.score(landmarks)

        # Mouth open (MAR) -> yawn / sleepy: force NOT FOCUSED when mouth open
        out["mar"] = compute_mar(landmarks)
        out["is_yawning"] = out["mar"] > MAR_YAWN_THRESHOLD

        # Fusion: alpha*S_face + beta*S_eye; if yawning (mouth open) -> not focused
        out["raw_score"] = self.alpha * out["s_face"] + self.beta * out["s_eye"]
        out["is_focused"] = out["raw_score"] >= self.threshold and not out["is_yawning"]

        return out

    def close(self):
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

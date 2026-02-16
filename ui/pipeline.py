# Stage 1: face mesh only (no head pose / eye model / fusion)

import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.face_mesh.face_mesh import FaceMeshDetector


class FaceMeshPipeline:
    # frame -> face mesh -> 478 landmarks

    def __init__(self):
        self.detector = FaceMeshDetector()

    def process_frame(self, bgr_frame: np.ndarray) -> dict:
        landmarks = self.detector.process(bgr_frame)
        return {"landmarks": landmarks}

    def close(self):
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

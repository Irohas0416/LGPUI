# models

- `face_orientation_model/` — S_face
- `eye_behaviour_model/` — S_eye
- `attention_score_fusion/` — fusion + smoothing
- `face_landmarks_pretrained/` — MediaPipe FaceMesh (no training)

`train.py` trains the MLP on feature vectors; `prepare_dataset.py` loads from `data_preparation/processed/` or synthetic.

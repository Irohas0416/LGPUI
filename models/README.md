# models

- **cnn/eye_attention/** — YOLO open/closed eye classifier, crop helper, train stub
- **mlp/** — PyTorch MLP on feature vectors (face_orientation / eye_behaviour); checkpoints under `mlp/face_orientation_model/`, `mlp/eye_behaviour_model/`
- **geometric/face_orientation/** — head pose (solvePnP). **geometric/eye_behaviour/** — EAR, gaze, MAR
- **pretrained/face_mesh/** — MediaPipe face landmarks (no training)
- **attention/** — webcam feature collection (17-d), stubs for train/classifier/fusion
- **prepare_dataset.py** — loads from `data_preparation/processed/` or synthetic; used by `mlp/train.py`

Run legacy MLP training: `python -m models.mlp.train`. The sklearn MLP used in the live demo is trained in `data_preparation/MLP/train_mlp.ipynb` and saved under `../MLP/models/`.

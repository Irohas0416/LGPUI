# ui

Live demo and session view.

## Stage 2 (face mesh + head pose + eye)

- **pipeline.py** — face mesh → S_face (head pose) + S_eye (geometry + optional YOLO/MobileNet) + MAR/yawn → focus.
- **live_demo.py** — webcam + mesh, FOCUSED/NOT FOCUSED, MAR, YAWN, optional eye model.

From repo root:
```bash
pip install -r requirements.txt
python ui/live_demo.py
```
With YOLO open/closed model (face mesh crops eyes → 224×224 → YOLO):
```bash
pip install ultralytics
python ui/live_demo.py --eye-model path/to/yolo.pt --eye-backend yolo
```
With MobileNetV2 (96×96 crops): `--eye-model path/to/best_model.pt --eye-backend mobilenet`.

`q` = quit, `m` = cycle mesh mode (full / contours / off).

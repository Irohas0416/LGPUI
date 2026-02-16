# ui

Live demo and session view.

## Stage 1 (face mesh only)

- **pipeline.py** — frame → 478 landmarks (no head pose / CNN).
- **live_demo.py** — webcam + mesh overlay (tessellation, contours, eyes, irises).

From repo root:
```bash
pip install -r requirements.txt
python ui/live_demo.py
```
`q` = quit, `m` = cycle mesh mode (full / contours / off).

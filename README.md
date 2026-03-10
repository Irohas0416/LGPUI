# FocusGuard

Webcam-based focus detection: face mesh, head pose, eye (geometry or YOLO), plus an MLP trained on collected features.

- **data_preparation/** — collect data, notebooks, processed/collected files
- **models/** — face mesh, head pose, eye scorer, YOLO classifier, MLP training, attention feature collection
- **evaluation/** — metrics and run logs
- **ui/** — live demo (geometry+YOLO or MLP-only)

Run from here: `pip install -r requirements.txt` then `python ui/live_demo.py` or `python ui/live_demo.py --mlp`.

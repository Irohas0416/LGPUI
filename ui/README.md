# ui

- **pipeline.py** — `FaceMeshPipeline` (head + eye geo ± YOLO → focus) and `MLPPipeline` (loads latest MLP from `MLP/models/`, 10 features → focus)
- **live_demo.py** — webcam window, mesh overlay, FOCUSED / NOT FOCUSED

From repo root:

```bash
python ui/live_demo.py
```

MLP only (no head/eye fusion, just your trained MLP):

```bash
python ui/live_demo.py --mlp
```

With YOLO eye model: `python ui/live_demo.py --eye-model path/to/yolo.pt`

`q` quit, `m` cycle mesh (full / contours / off).

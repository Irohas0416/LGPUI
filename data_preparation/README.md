# Data Preparation

## Folder Structure

### collected/
Contains raw session files in `.npz` format.  
Generated using:

python -m models.attention.collect_features

Each session includes:
- 17-dimensional feature vectors
- Corresponding labels

---


### MLP/
Contains notebooks for:
- Exploring collected data
- Training the sklearn MLP model (10 features)

Trained models are saved to:
../MLP/models/

---

### CNN/
Eye crop directory structure for CNN training (YOLO).

---

## Collecting Data

**Step-by-step**

1. From repo root Install deps: `pip install -r requirements.txt`.
3. Run: `python -m models.attention.collect_features --name yourname`.
4. Webcam opens. Look at the camera; press **1** when focused, **0** when unfocused. Switch every 10–30 sec so you get both labels.
5. Press **p** to pause/resume.
6. Press **q** when done. One `.npz` is saved to `data_preparation/collected/` (17 features + labels).

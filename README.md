# PostureCheck: Introduction to ML Final Project

Recognizes sitting posture in real time from a laptop webcam: **upright**, **slouched**, **forward head** and **leaning sideways**.

Pipeline: webcam frame → [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) landmarks → head-and-shoulder features → classifier.

## Repository layout

| Path | What it is |
|---|---|
| `data/<class>/<person>_<number>.jpg` | Labeled images. The part before the first `_` is the person ID. |
| `landmarks_raw.csv` | MediaPipe landmarks for every image (cache, rebuilt by the notebook). |
| `training/training.ipynb` | Extracts landmarks, computes features, compares models, saves the best one. |
| `training/posture.py` | Feature code, shared by training and the live app. |
| `models/posture_clf.joblib` | Trained classifier with its feature list and the pose model it expects. |

## Running the notebook

**Colab:** open `training/training.ipynb` with the badge at its top. It installs MediaPipe and clones this repo.

**Locally:** use Python 3.10–3.12 (MediaPipe does not support newer versions yet).

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt ipykernel
```

Then open the notebook and choose `.venv` as the kernel. MediaPipe pose models download to `models/` on first run.

## Adding data

Save images as `data/<class>/<person>_<number>.jpg`, for example `data/slouched/p2_014.jpg`, and rerun the notebook.
Use a new person ID for each person. With two or more people, the notebook evaluates by leaving one person out,
which measures how well the model works on someone it has never seen.

## Status

- [x] Landmark extraction, features, baselines, model comparison
- [ ] More data: currently 24 images of one person, so scores are not yet meaningful
- [ ] Live webcam app with smoothing and alerts

# PostureCheck: Introduction to ML Final Project

Recognizes sitting posture in real time from a laptop webcam: **upright**, **slouched**, **forward head** and **leaning sideways**.

Pipeline: webcam frame → [MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) landmarks → head-and-shoulder features → classifier.

## Repository layout

| Path | What it is |
|---|---|
| `data/<class>/<person>_<number>.jpg` | Labeled images. **Not in git** (volunteer privacy): they live in the team's shared Google Drive. The part before the first `_` is the person ID. |
| `tools/capture.py` | Webcam tool that records labeled samples (see *Adding data*). |
| `training/preprocessing.ipynb` | Images → MediaPipe landmarks → `landmarks_raw.csv`. The only step that needs the images. |
| `landmarks_raw.csv` | MediaPipe landmarks for every image. |
| `landmarks_extra.csv` | Landmark-only samples recorded with `capture.py --no-images` (no photo exists). Created on first use. |
| `training/training.ipynb` | Reads both CSVs, computes features, compares models, saves the best one. |
| `training/posture.py` | Feature code, shared by training and the live app. |
| `models/posture_clf.joblib` | Trained classifier with its feature list and the pose model it expects. |
| `app/live.py` | Live webcam app: classifies posture in real time and alerts on bad posture. |
| `tools/benchmark.py` | Speed benchmark: processing time per step and webcam frame rate (see *Speed*). |

## Running the notebooks

**Colab:** open a notebook with the badge at its top; it clones this repo. For `preprocessing.ipynb`, first upload the images
as `data.zip` (with a `data/` folder inside) to the Colab file panel. `training.ipynb` needs no images.

**Locally:** use Python 3.10–3.12 (MediaPipe does not support newer versions yet). `requirements.txt` pins
`scikit-learn==1.6.1`, the version the model was saved with: other versions may fail to load `posture_clf.joblib`.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt ipykernel
```

Then open a notebook and choose `.venv` as the kernel. To run `preprocessing.ipynb` locally, download the images from the Drive into `data/`. MediaPipe pose models download to `models/` on first run.

## Running the live app

From the repo root, with the environment from *Running the notebooks* active (it needs `models/posture_clf.joblib`;
retrain it with `training/training.ipynb` after adding data):

```bash
python app/live.py                    # webcam
python app/live.py --alert-after 10   # alarm after 10 s of bad posture (default 20)
python app/live.py --video clip.mp4   # a recorded video instead of the webcam
```

The window shows the posture, the model's probability for each class and how long the posture has been bad.
After `--alert-after` seconds of bad posture an alarm switches on: a red frame, advice for that posture and a beep every second (`--beep-every`). It stays on until you sit upright.
Predictions are smoothed over about 1 s (`--smooth`), and frames without the face and both shoulders visible are skipped.
Keys: **m** mute, **r** reset the session statistics, **q** quit. Nothing is saved to disk. `--help` lists all options.
The camera runs at 640×480 by default (`--width`, `--height`): many laptop webcams deliver 30 FPS there but only about 8 FPS at 1280×720.

## Speed

The live app runs at the lower of two rates: how fast the pipeline processes a frame, and how fast the webcam delivers frames.
Measure both on your machine, seated in front of the camera in normal light (webcams slow down in the dark):

```bash
python tools/benchmark.py
```

It prints a Markdown table with the machine and library versions, and repeats the timing in several rounds
(median and min-max). On a laptop with an Intel CPU that has performance and efficiency cores (20 logical cores):

| Measurement | Result |
| --- | --- |
| Processing per frame (MediaPipe pose 13-44 ms + features <0.1 ms + random forest 7-24 ms) | 20-67 ms, i.e. 15-49 FPS |
| Webcam frame rate at 640×480 / 1280×720 | 30 FPS / 8 FPS |
| Live app with the webcam at 640×480, person seated | 17-30 FPS |
| Live app on a recorded video, window shown (including startup) | 20-21 FPS |

Processing time depends on which cores Windows uses: about 20 ms per frame on the fast cores, up to about 65 ms on
the efficient ones. In every measurement processing stayed at or above the 15 FPS target.

## Adding data

Record new samples with the capture tool, from the repo root with the environment active:

```bash
python tools/capture.py --person p4                # saves photos to data/<class>/p4_<number>.jpg
python tools/capture.py --person p5 --no-images    # saves landmarks only, never a photo
```

In the camera window, press **1** upright, **2** slouched, **3** forward head or **4** leaning sideways. After a 3-second
countdown it saves a burst of 10 frames, half a second apart. **x** stops a burst, **u** undoes the last one, **q** quits.
Frames are only saved while the face and shoulders are fully visible. `--help` lists the options (burst size, camera, ...).

- **Use a new person ID for each person.** Evaluation leaves one person out, so more people helps more than more photos of the same people.
- **Vary each posture**: lean left and right, slouch a little and a lot, move slightly during a burst, and try different chairs and lighting.
- **Aim for a similar number of samples per class**; the window shows the running counts.

Then:
- **Photos:** upload them to the shared Drive, rerun `preprocessing.ipynb`, and commit the new `landmarks_raw.csv`.
- **`--no-images`:** commit `landmarks_extra.csv`. Nothing to upload or preprocess; `training.ipynb` reads it directly.

Both must use the same pose model (`full` by default, `--pose-model` to change).

## Status

- [x] Landmark extraction, features, baselines, model comparison
- [x] Webcam capture tool
- [ ] More data: currently 194 images of 6 people; leave-one-person-out macro-F1 is about 0.69 (target 0.85)
- [x] Live webcam app with smoothing and alerts (15 FPS or more on a laptop CPU)

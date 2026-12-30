"""PostureCheck live: real-time sitting-posture feedback from the laptop webcam.

Pipeline, for every webcam frame:
    MediaPipe Pose landmarks -> head-and-shoulder features (training/posture.py)
    -> trained classifier (models/posture_clf.joblib) -> smoothing -> alert

Usage, from the repo root with the project's Python environment:
    python app/live.py
    python app/live.py --alert-after 10          # alarm after 10 s of bad posture

The alarm (red frame, advice, a beep every second) switches on after --alert-after
seconds of bad posture and stays on until the user sits upright again.
    python app/live.py --video clip.mp4          # run on a recorded video instead of the webcam

Controls, in the camera window:
    m   mute / unmute the alert sound
    r   reset the session statistics
    q   quit (or close the window)

Nothing is saved to disk: frames are processed in memory and dropped.
"""
import argparse
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "training"))
import posture  # noqa: E402  (shared feature code, same as in training)

MODELS_DIR = REPO / "models"
DEFAULT_MODEL = MODELS_DIR / "posture_clf.joblib"
WINDOW = "PostureCheck live"

GOOD = "upright"
# Display order and colors: the same as the notebooks and the capture tool (OpenCV uses BGR).
CLASSES = ["upright", "slouched", "forward_head", "leaning_sideways"]
CLASS_BGR = {"upright": (224, 125, 37), "slouched": (48, 114, 244),
             "forward_head": (148, 184, 0), "leaning_sideways": (0, 166, 242)}
CLASS_TEXT = {"upright": "Upright", "slouched": "Slouched",
              "forward_head": "Forward head", "leaning_sideways": "Leaning sideways"}
# Short advice shown with the alert.
ADVICE = {"slouched": "Sit up: lift your chest and roll your shoulders back",
          "forward_head": "Pull your head back over your shoulders",
          "leaning_sideways": "Center your weight: sit straight on both hips"}
ALERT_BGR = (60, 60, 230)
GRAY = (170, 170, 170)


# ---------------------------------------------------------------- model and pose detector

def load_bundle(path):
    """Load the classifier saved by training.ipynb, with its feature list and pose model."""
    if not path.exists():
        sys.exit(f"Missing {path}. Run training/training.ipynb first to train and save the model.")

    # A model file can only be loaded reliably by the scikit-learn version that saved it.
    # Catch the version warning, to give one clear message instead of a cryptic error.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InconsistentVersionWarning)
        try:
            bundle = joblib.load(path)
            load_error = None
        except Exception as e:  # e.g. TypeError from a much newer scikit-learn
            bundle, load_error = None, e
    saved = next((str(w.message.original_sklearn_version) for w in caught
                  if issubclass(w.category, InconsistentVersionWarning)), None)
    fix = (f"Install the version the model was saved with: pip install scikit-learn=={saved}"
           if saved else "Install the scikit-learn version in requirements.txt, or retrain the model.")
    if load_error is not None:
        sys.exit(f"Could not load {path.name} with scikit-learn {sklearn.__version__} "
                 f"({type(load_error).__name__}: {load_error}).\n{fix}")
    if saved:
        print(f"Warning: {path.name} was saved with scikit-learn {saved}, but {sklearn.__version__} "
              f"is installed; predictions may be wrong.\n{fix}")

    missing = [f for f in bundle["features"] if f not in posture.ALL_FEATURES]
    if missing:
        sys.exit(f"The model expects features that training/posture.py does not compute: {missing}. "
                 "Retrain it with training/training.ipynb.")
    return bundle


def pose_model_path(variant):
    """Download the MediaPipe pose model once (the same file the notebooks use)."""
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        print(f"Downloading the '{variant}' pose model...")
        url = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
               f"pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task")
        urllib.request.urlretrieve(url, path)
    return path


def make_detector(variant):
    """Pose detector in VIDEO mode: MediaPipe tracks the person between frames,
    which is faster and steadier than detecting from scratch on every frame."""
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path(variant))),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5))


# ---------------------------------------------------------------- posture logic (no UI)

class PostureMonitor:
    """Turns per-frame landmarks into a steady posture label and alert decisions.

    - Smoothing: the class probabilities are averaged over time with an exponential
      moving average (time constant `smooth_s` seconds), so a single noisy frame does
      not flip the label.
    - Uncertain: if the smoothed top probability is below `min_confidence`, the label
      is "uncertain" and does not count as good or bad posture.
    - Alarm: switches on once bad posture (any class but upright) has lasted
      `alert_after_s` seconds, and stays on until the user sits upright again,
      which also resets the timer.
    Frames without a usable pose (face or shoulders hidden) and "uncertain" frames
    pause the timer: they neither add to it nor reset it, so an alarm that is on stays on.
    """

    def __init__(self, bundle, smooth_s=1.0, min_confidence=0.5, alert_after_s=20.0):
        self.model = bundle["model"]
        self.features = list(bundle["features"])
        self.classes = list(self.model.classes_)
        self.smooth_s = smooth_s
        self.min_confidence = min_confidence
        self.alert_after_s = alert_after_s
        self.reset()

    def reset(self):
        self.probs = None              # smoothed probabilities, in self.classes order
        self.last_t = None
        self.bad_s = 0.0               # how long the current bad-posture stretch has lasted
        self.time_in = {c: 0.0 for c in self.classes + ["uncertain"]}  # session statistics

    @property
    def alarm(self):
        """True while the alarm is on: bad posture for at least alert_after_s seconds."""
        return self.bad_s >= self.alert_after_s

    def _frame_probs(self, landmarks, img_w, img_h):
        """Class probabilities for one frame, from the same features as in training."""
        feats = posture.features_from_mediapipe(landmarks, img_w, img_h)
        X = pd.DataFrame([feats])[self.features]  # same columns, same order as in training
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[0]
        # Models without probabilities (e.g. the rule baseline): one-hot on the prediction.
        return (np.array(self.classes) == self.model.predict(X)[0]).astype(float)

    def update(self, landmarks, img_w, img_h, t):
        """Process one frame taken at time t (seconds). landmarks is None when no person was found.

        Returns a dict: status ('ok' or 'no_pose'), label, confidence, probs {class: p},
        bad_s (seconds of bad posture so far), alarm (True while the alarm is on) and
        alarm_started (True only on the frame where it switches on).
        """
        dt = 0.0 if self.last_t is None else min(t - self.last_t, 1.0)  # cap gaps, e.g. after a freeze
        self.last_t = t
        was_on = self.alarm

        if landmarks is None or not posture.shoulders_visible([lm.visibility for lm in landmarks]):
            # No reliable pose: keep the last estimate on hold and pause the timer.
            return {"status": "no_pose", "label": None, "confidence": 0.0, "probs": self._probs_dict(),
                    "bad_s": self.bad_s, "alarm": self.alarm, "alarm_started": False}

        p = self._frame_probs(landmarks, img_w, img_h)
        if self.probs is None:
            self.probs = p
        else:
            # Exponential moving average with a time constant: the same smoothing at any frame rate.
            a = 1.0 - np.exp(-dt / self.smooth_s) if self.smooth_s > 0 else 1.0
            self.probs = (1 - a) * self.probs + a * p

        k = int(np.argmax(self.probs))
        confidence = float(self.probs[k])
        label = self.classes[k] if confidence >= self.min_confidence else "uncertain"
        self.time_in[label] += dt

        if label == GOOD:
            self.bad_s = 0.0           # sitting upright switches the alarm off and resets the timer
        elif label != "uncertain":     # uncertain frames neither add to nor reset the timer
            self.bad_s += dt
        return {"status": "ok", "label": label, "confidence": confidence, "probs": self._probs_dict(),
                "bad_s": self.bad_s, "alarm": self.alarm, "alarm_started": self.alarm and not was_on}

    def _probs_dict(self):
        if self.probs is None:
            return {c: 0.0 for c in self.classes}
        return dict(zip(self.classes, self.probs.tolist()))

    def summary(self):
        """Share of the session spent in each posture (only time with a visible pose counts)."""
        total = sum(self.time_in.values())
        return {c: s / total for c, s in self.time_in.items()} if total > 0 else {}


# ---------------------------------------------------------------- alert sound

def beep():
    """Short, non-blocking alert sound."""
    try:
        import winsound  # Windows only
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
    except ImportError:
        print("\a", end="", flush=True)  # terminal bell on macOS / Linux


# ---------------------------------------------------------------- drawing

def text(img, s, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def shade(img, y0, y1, x0=0, x1=None, alpha=0.6):
    """Darken a rectangle so the text on it reads on any background."""
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - alpha)).astype(img.dtype)


def draw_pose(view, landmarks, color):
    """Draw landmarks 0-12 (face and shoulders) on the mirrored view."""
    h, w = view.shape[:2]
    pt = lambda i: (int((1 - landmarks[i].x) * w), int(landmarks[i].y * h))  # 1 - x: mirrored
    mid = lambda a, b: ((pt(a)[0] + pt(b)[0]) // 2, (pt(a)[1] + pt(b)[1]) // 2)
    cv2.line(view, pt(11), pt(12), (255, 255, 255), 2, cv2.LINE_AA)  # shoulders
    cv2.line(view, pt(7), pt(8), (255, 255, 255), 2, cv2.LINE_AA)    # ears
    cv2.line(view, mid(7, 8), mid(11, 12), color, 3, cv2.LINE_AA)    # neck, in the posture's color
    for i in range(posture.N_UPPER):
        cv2.circle(view, pt(i), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(view, pt(i), 4, (25, 25, 25), 1, cv2.LINE_AA)


def draw_hud(view, res, monitor, muted, fps):
    h, w = view.shape[:2]

    # Top band: current posture and how sure the model is.
    shade(view, 0, 64)
    if res["status"] == "no_pose":
        text(view, "Face and shoulders not fully visible", (14, 40), 0.8, GRAY, 2)
    elif res["label"] == "uncertain":
        text(view, "Not sure", (14, 42), 1.0, GRAY, 2)
    else:
        cv2.rectangle(view, (14, 18), (36, 40), CLASS_BGR[res["label"]], -1)
        text(view, f"{CLASS_TEXT[res['label']]}  {res['confidence']:.0%}", (46, 40), 1.0, thick=2)
    text(view, f"{fps:4.1f} fps", (w - 90, 24), 0.5, GRAY)

    # Right panel: smoothed probability of each class.
    x0, y0, label_w, bar_w = w - 270, 76, 135, 115
    shade(view, y0 - 6, y0 + 26 * len(CLASSES) + 4, x0 - 10, w - 8)
    for i, c in enumerate(CLASSES):
        y = y0 + i * 26
        p = res["probs"].get(c, 0.0)
        text(view, CLASS_TEXT[c], (x0, y + 14), 0.45)
        bx = x0 + label_w
        cv2.rectangle(view, (bx, y + 3), (bx + bar_w, y + 17), (70, 70, 70), -1)
        cv2.rectangle(view, (bx, y + 3), (bx + int(bar_w * p), y + 17), CLASS_BGR[c], -1)

    # Bottom band: bad-posture timer, session share upright, controls.
    shade(view, h - 64, h)
    if res["alarm"]:
        text(view, f"Bad posture for {res['bad_s']:.0f} s: sit upright to stop the alarm",
             (14, h - 38), 0.6, (110, 110, 255), 2)
    elif res["bad_s"] > 0:
        text(view, f"Bad posture for {res['bad_s']:.0f} s (alarm at {monitor.alert_after_s:.0f} s)",
             (14, h - 38), 0.6, (120, 200, 255))
    share = monitor.summary().get(GOOD)
    if share is not None:
        text(view, f"Upright this session: {share:.0%}", (14, h - 14), 0.55)
    text(view, f"m: {'unmute' if muted else 'mute'}   r: reset   q: quit", (w - 260, h - 14), 0.5, GRAY)

    # Alarm: red frame and advice in the middle of the screen, for as long as the alarm is on.
    if res["alarm"]:
        cv2.rectangle(view, (0, 0), (w - 1, h - 1), ALERT_BGR, 10)
        # Advice for the current posture; a generic one while it is unknown (pose hidden, not sure).
        msg = ADVICE.get(res["label"], "Sit up straight")
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x, y = (w - tw) // 2, h // 2
        cv2.rectangle(view, (x - 16, y - th - 16), (x + tw + 16, y + 16), ALERT_BGR, -1)
        text(view, msg, (x, y), 0.8, thick=2)


# ---------------------------------------------------------------- main

def open_source(args):
    """Open the webcam, or a video file with --video."""
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"Could not open the video {args.video}.")
        return cap
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY  # DirectShow opens faster on Windows
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Try --camera 1, or close other apps using the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap


def parse_args():
    p = argparse.ArgumentParser(description="Real-time sitting-posture feedback from the webcam.")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="trained model (default models/posture_clf.joblib)")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--video", help="video file to use instead of the webcam (for testing)")
    # 640x480 by default: many laptop webcams deliver 30 FPS there but only ~8 FPS at 1280x720.
    # It costs no accuracy: MediaPipe downsizes every frame (to 256x256) before finding the pose,
    # and the features are scaled by shoulder width, so they do not depend on the resolution.
    p.add_argument("--width", type=int, default=640, help="camera width in pixels (default 640)")
    p.add_argument("--height", type=int, default=480, help="camera height in pixels (default 480)")
    p.add_argument("--alert-after", type=float, default=20,
                   help="seconds of bad posture before the alarm switches on (default 20)")
    p.add_argument("--beep-every", type=float, default=1.0,
                   help="seconds between beeps while the alarm is on (default 1.0)")
    p.add_argument("--smooth", type=float, default=1.0, help="smoothing time constant in seconds (default 1.0)")
    p.add_argument("--min-confidence", type=float, default=0.5,
                   help="below this smoothed probability the label is 'not sure' (default 0.5)")
    p.add_argument("--no-sound", action="store_true", help="start with the alert sound muted")
    return p.parse_args()


def main():
    args = parse_args()
    bundle = load_bundle(args.model)
    print(f"Model: {type(bundle['model']).__name__}, trained on {bundle.get('n_images', '?')} images of "
          f"{len(bundle.get('people', []))} people (cross-validated macro-F1 {bundle.get('cv_macro_f1', float('nan')):.2f})")

    monitor = PostureMonitor(bundle, smooth_s=args.smooth, min_confidence=args.min_confidence,
                             alert_after_s=args.alert_after)
    # The model was trained on landmarks from one pose model: use the same one here.
    detector = make_detector(bundle["pose_model"])
    cap = open_source(args)
    video_fps = cap.get(cv2.CAP_PROP_FPS) if args.video else 0
    video_fps = video_fps if video_fps and video_fps > 0 else 30.0

    muted, last_beep, fps, frame_i = args.no_sound, None, 0.0, 0
    t_start, t_prev = time.monotonic(), None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if not args.video:
                    print("Lost the camera feed.")
                break
            # Webcam: real time. Video file: time from the frame number, so smoothing and
            # alerts behave as they would live, however fast the file is processed.
            t = frame_i / video_fps if args.video else time.monotonic() - t_start
            frame_i += 1

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # VIDEO mode needs increasing timestamps in milliseconds.
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
            landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
            res = monitor.update(landmarks, w, h, t)

            if res["alarm_started"]:
                print(f"[{t:6.0f} s] Alarm on: {CLASS_TEXT[res['label']]} for {res['bad_s']:.0f} s")
            elif last_beep is not None and not res["alarm"]:
                print(f"[{t:6.0f} s] Alarm off: back to upright")
            # While the alarm is on, beep every --beep-every seconds until the user sits upright.
            if res["alarm"]:
                if not muted and (last_beep is None or t - last_beep >= args.beep_every):
                    beep()
                    last_beep = t
                elif last_beep is None:
                    last_beep = t  # muted: still remember the alarm is on, for the "off" message
            else:
                last_beep = None

            # Processing speed, smoothed so the number on screen is readable.
            now = time.monotonic()
            if t_prev is not None:
                inst = 1.0 / max(now - t_prev, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            t_prev = now

            # Mirrored preview: feels natural, like a mirror.
            view = cv2.flip(frame, 1)
            scale = 960 / view.shape[1]
            view = cv2.resize(view, None, fx=scale, fy=scale)
            if landmarks is not None:
                color = CLASS_BGR.get(res["label"], (255, 255, 255))
                draw_pose(view, landmarks, color)
            draw_hud(view, res, monitor, muted, fps)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("m"):
                muted = not muted
            elif key == ord("r"):
                monitor.reset()   # also switches the alarm off
                last_beep = None
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    share = monitor.summary()
    if share:
        print("Session:", ", ".join(f"{CLASS_TEXT.get(c, 'Not sure')} {s:.0%}" for c, s in share.items() if s > 0))


if __name__ == "__main__":
    main()

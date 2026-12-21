"""Webcam capture tool for posture training data.

Records labeled bursts of webcam frames for one person and files them where
preprocessing.ipynb expects them: data/<class>/<person>_<number>.jpg

Usage, from the repo root with the project's Python environment:
    python tools/capture.py --person p4
    python tools/capture.py --person p5 --no-images    # save landmarks only, no photos

With --no-images, no photo is ever written to disk. Landmark rows go to
landmarks_extra.csv instead (same columns as landmarks_raw.csv), which
training.ipynb reads alongside landmarks_raw.csv. Use it for volunteers who
don't want their photo stored.

Controls, in the camera window:
    1 upright | 2 slouched | 3 forward_head | 4 leaning_sideways
        -> short countdown, then a burst of frames for that class
    x   stop the current burst
    u   undo the last burst (deletes its photos or landmark rows)
    q   quit

Tips: within one burst, move a little (lean more or less, turn slightly) so the
frames are not all the same. Record each class a few times, in different chairs
or lighting if you can.
"""
import argparse
import csv
import re
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "training"))
import posture  # noqa: E402

DATA_DIR = REPO / "data"
MODELS_DIR = REPO / "models"
EXTRA_CSV = REPO / "landmarks_extra.csv"

CLASSES = ["upright", "slouched", "forward_head", "leaning_sideways"]
KEYS = {ord(str(i + 1)): c for i, c in enumerate(CLASSES)}
# Same class colors as the notebooks, as OpenCV BGR
CLASS_BGR = {"upright": (224, 125, 37), "slouched": (48, 114, 244),
             "forward_head": (148, 184, 0), "leaning_sideways": (0, 166, 242)}
CSV_COLUMNS = (["path", "label", "person", "img_w", "img_h", "pose_model"]
               + [f"{a}{i}" for i in range(33) for a in "xyzv"])
WINDOW = "PostureCheck capture"


# ---------------------------------------------------------------- pose model

def pose_model_path(variant):
    """Download the MediaPipe pose model once (same file the notebooks use)."""
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        print(f"Downloading the '{variant}' pose model...")
        url = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
               f"pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task")
        urllib.request.urlretrieve(url, path)
    return path


def make_detector(variant):
    """Same settings as preprocessing.ipynb, so landmarks match what it would extract."""
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path(variant))),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5))


# ---------------------------------------------------------------- storage

def read_extra_rows():
    if not EXTRA_CSV.exists():
        return []
    with open(EXTRA_CSV, newline="") as f:
        return list(csv.DictReader(f))


def existing_numbers(label, person):
    """Sample numbers already used by this person in this class (photos and landmark-only rows)."""
    pat = re.compile(rf"^{re.escape(person)}_(\d+)$")
    nums = [int(m.group(1)) for p in (DATA_DIR / label).glob(f"{person}_*")
            if (m := pat.match(p.stem))]
    for r in read_extra_rows():
        if r["label"] == label and (m := pat.match(Path(r["path"]).name)):
            nums.append(int(m.group(1)))
    return nums


def count_samples(person):
    return {c: len(existing_numbers(c, person)) for c in CLASSES}


def landmark_row(path, label, person, w, h, variant, landmarks):
    row = {"path": path, "label": label, "person": person,
           "img_w": w, "img_h": h, "pose_model": variant}
    for i, lm in enumerate(landmarks):
        row.update({f"x{i}": lm.x, f"y{i}": lm.y, f"z{i}": lm.z, f"v{i}": lm.visibility})
    return row


def save_sample(frame, landmarks, label, person, variant, no_images):
    """Save one sample. Returns an id that undo_samples() understands."""
    n = max(existing_numbers(label, person), default=0) + 1
    name = f"{person}_{n:03d}"
    if no_images:
        h, w = frame.shape[:2]
        # No photo exists, so the path only records where it would have been
        row = landmark_row(f"landmarks-only/{label}/{name}", label, person, w, h, variant, landmarks)
        new_file = not EXTRA_CSV.exists()
        with open(EXTRA_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        return ("row", row["path"])
    path = DATA_DIR / label / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"Could not write {path}")
    return ("file", path)


def undo_samples(samples):
    files = [p for kind, p in samples if kind == "file"]
    rows = {p for kind, p in samples if kind == "row"}
    for p in files:
        p.unlink(missing_ok=True)
    if rows:
        keep = [r for r in read_extra_rows() if r["path"] not in rows]
        with open(EXTRA_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(keep)


# ---------------------------------------------------------------- drawing

def text(img, s, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def shade(img, y0, y1, alpha=0.6):
    """Darken a horizontal band so the text on it reads on any background."""
    img[y0:y1] = (img[y0:y1] * (1 - alpha)).astype(img.dtype)


def draw_pose(view, landmarks, line_color):
    """Draw landmarks 0-12 on the mirrored view."""
    h, w = view.shape[:2]
    pt = lambda i: (int((1 - landmarks[i].x) * w), int(landmarks[i].y * h))
    mid = lambda a, b: ((pt(a)[0] + pt(b)[0]) // 2, (pt(a)[1] + pt(b)[1]) // 2)
    cv2.line(view, pt(11), pt(12), (255, 255, 255), 2, cv2.LINE_AA)  # shoulders
    cv2.line(view, pt(7), pt(8), (255, 255, 255), 2, cv2.LINE_AA)    # ears
    cv2.line(view, mid(7, 8), mid(11, 12), line_color, 3, cv2.LINE_AA)  # neck
    for i in range(posture.N_UPPER):
        cv2.circle(view, pt(i), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(view, pt(i), 4, (25, 25, 25), 1, cv2.LINE_AA)


def draw_hud(view, args, counts, state, visible, message):
    h, w = view.shape[:2]
    shade(view, 0, 68)
    shade(view, h - 72, h)
    mode = "landmarks only, no photos" if args.no_images else "saving photos"
    text(view, f"Person {args.person}  |  {mode}  |  pose model: {args.pose_model}", (12, 28))
    for i, c in enumerate(CLASSES):
        x = 12 + i * (w - 24) // 4
        cv2.rectangle(view, (x, 44), (x + 12, 56), CLASS_BGR[c], -1)
        text(view, f"{i + 1} {c}: {counts[c]}", (x + 18, 56), 0.5)

    if state["mode"] == "countdown":
        left = max(0, args.countdown - (time.time() - state["t0"]))
        text(view, f"Get into position: {state['label']}", (12, h - 20), 0.8, thick=2)
        cv2.putText(view, str(int(left) + 1), (w // 2 - 30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 3,
                    (25, 25, 25), 14, cv2.LINE_AA)
        text(view, str(int(left) + 1), (w // 2 - 30, h // 2), 3, thick=6)
    elif state["mode"] == "burst":
        cv2.rectangle(view, (12, h - 38), (30, h - 20), CLASS_BGR[state["label"]], -1)
        text(view, f"Recording {state['label']}  {len(state['samples'])}/{args.burst}   (x: stop)",
             (40, h - 20), 0.8, thick=2)
    else:
        text(view, "1-4: record a burst   u: undo last burst   q: quit", (12, h - 20), 0.7)

    if not visible:
        text(view, "Face and shoulders not fully visible: frames are not saved", (12, h - 52), 0.6, (80, 80, 255), 2)
    elif message and time.time() - message[1] < 3:
        text(view, message[0], (12, h - 52), 0.6)


# ---------------------------------------------------------------- main

def open_camera(index, width, height):
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}. Try --camera 1, or close other apps using the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def parse_args():
    p = argparse.ArgumentParser(description="Record labeled posture samples from the webcam.")
    p.add_argument("--person", required=True, help="person ID, letters and digits only, e.g. p4")
    p.add_argument("--no-images", action="store_true",
                   help="save landmarks to landmarks_extra.csv instead of photos")
    p.add_argument("--burst", type=int, default=10, help="frames per burst (default 10)")
    p.add_argument("--interval", type=float, default=0.5, help="seconds between frames in a burst (default 0.5)")
    p.add_argument("--countdown", type=float, default=3, help="seconds to get into position (default 3)")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--pose-model", default="full", choices=["lite", "full", "heavy"],
                   help="must match the pose model used in preprocessing.ipynb (default full)")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9]+", args.person):
        p.error("--person may only contain letters and digits (the '_' separates it from the number)")
    return args


def main():
    args = parse_args()
    counts = count_samples(args.person)
    if any(counts.values()):
        print(f"{args.person} already has {sum(counts.values())} samples; new ones are added after them.")

    detector = make_detector(args.pose_model)
    cap = open_camera(args.camera, args.width, args.height)
    ok, frame = cap.read()
    if not ok:
        sys.exit("The camera opened but returned no image.")
    print(f"Camera resolution: {frame.shape[1]}x{frame.shape[0]}")

    state = {"mode": "idle", "label": None, "t0": 0.0, "next": 0.0, "samples": []}
    last_burst, message = [], None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera feed."); break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            lms = res.pose_landmarks[0] if res.pose_landmarks else None
            visible = lms is not None and posture.shoulders_visible([lm.visibility for lm in lms])
            now = time.time()

            if state["mode"] == "countdown" and now - state["t0"] >= args.countdown:
                state.update(mode="burst", next=now)
            if state["mode"] == "burst" and now >= state["next"] and visible:
                state["samples"].append(save_sample(frame, lms, state["label"], args.person,
                                                    args.pose_model, args.no_images))
                counts[state["label"]] += 1
                state["next"] = now + args.interval
            if state["mode"] == "burst" and len(state["samples"]) >= args.burst:
                last_burst = state["samples"]
                message = (f"Saved {len(last_burst)} {state['label']} samples", now)
                print(message[0])
                state.update(mode="idle", samples=[])

            # Mirrored preview: feels natural, like a mirror. Saved photos are not mirrored.
            view = cv2.flip(frame, 1)
            scale = 960 / view.shape[1]
            view = cv2.resize(view, None, fx=scale, fy=scale)
            if lms is not None:
                color = CLASS_BGR.get(state["label"], (255, 255, 255)) if state["mode"] != "idle" else (255, 255, 255)
                draw_pose(view, lms, color)
            draw_hud(view, args, counts, state, visible, message)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if state["mode"] == "idle" and key in KEYS:
                state.update(mode="countdown", label=KEYS[key], t0=now, samples=[])
            elif state["mode"] == "burst" and key == ord("x"):
                last_burst = state["samples"]
                message = (f"Stopped: saved {len(last_burst)} {state['label']} samples", now)
                print(message[0])
                state.update(mode="idle", samples=[])
            elif state["mode"] == "countdown" and key == ord("x"):
                state.update(mode="idle", samples=[])
            elif state["mode"] == "idle" and key == ord("u") and last_burst:
                undo_samples(last_burst)
                counts = count_samples(args.person)
                message = (f"Undid the last burst ({len(last_burst)} samples)", now)
                print(message[0])
                last_burst = []
    finally:
        # A burst cut short by quitting keeps what it saved, like pressing x
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    print("Samples for", args.person + ":", ", ".join(f"{c} {n}" for c, n in count_samples(args.person).items()))
    if args.no_images:
        print(f"Landmarks saved to {EXTRA_CSV.name}. Commit it; training.ipynb reads it automatically.")
    else:
        print("Next: upload the new photos to the shared Drive, then run training/preprocessing.ipynb.")


if __name__ == "__main__":
    main()

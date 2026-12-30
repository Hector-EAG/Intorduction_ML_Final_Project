"""Speed benchmark for PostureCheck: how fast the model processes frames and how fast the webcam delivers them.

The live app's frame rate is the lower of two rates:
    - processing: how many frames per second the pipeline can handle
      (MediaPipe pose + features + classifier), measured per step;
    - camera: how many frames per second the webcam actually delivers,
      which depends on the resolution.

Usage, from the repo root with the project's Python environment:
    python tools/benchmark.py                        # webcam: camera rates, per-step times, live app loop
    python tools/benchmark.py --image data/upright/p2_001.jpg --no-camera   # processing only, no webcam

Sit in front of the camera while it runs, as you would use the app: the pose model and the
classifier only run when a person is found. Frames are processed in memory; nothing is saved.
Prints a Markdown table that can be pasted into a report.
"""
import argparse
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import sklearn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "app"))
import live  # noqa: E402  (the live app: same model loading, pose detector and smoothing)
import posture  # noqa: E402  (put on the path by live.py)


def mean_ms(fn, n, warmup=5):
    """Average wall-clock time of fn() over n calls, in milliseconds, after a few warm-up calls."""
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


def camera_rate(index, width, height, seconds):
    """Frames per second the webcam delivers at a requested resolution, and the resolution it gave."""
    args = argparse.Namespace(video=None, camera=index, width=width, height=height)
    cap = live.open_source(args)
    for _ in range(5):          # the first frames are often slow while the camera adjusts
        cap.read()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, frame = cap.read()
        n += ok
    elapsed = time.perf_counter() - t0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return n / elapsed, size


def grab_frame(index, width, height):
    """One webcam frame at the app's resolution, to time the processing steps on."""
    args = argparse.Namespace(video=None, camera=index, width=width, height=height)
    cap = live.open_source(args)
    for _ in range(10):
        ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("The camera returned no image.")
    return frame


def time_steps(bundle, frame, n, rounds):
    """Time each processing step on one frame, in `rounds` separate rounds of n calls.

    Repeating matters: on laptops with fast and efficient CPU cores, Windows may move the
    process between them, so one round can be 2-3 times slower than another. Returns
    {step: [ms per round]} (the 'total' entry sums the steps of each round), or None if
    no person is found in the frame."""
    detector = live.make_detector(bundle["pose_model"])
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ts = [0]

    def pose():
        ts[0] += 33  # VIDEO mode needs increasing timestamps (ms), as in the app
        return detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts[0])

    result = pose()
    if not result.pose_landmarks:
        detector.close()
        return None
    lms = result.pose_landmarks[0]
    X = pd.DataFrame([posture.features_from_mediapipe(lms, w, h)])[bundle["features"]]
    times = {"pose": [], "features": [], "model": [], "total": []}
    for _ in range(rounds):
        r = {"pose": mean_ms(pose, n),
             "features": mean_ms(lambda: posture.features_from_mediapipe(lms, w, h), n * 5),
             "model": mean_ms(lambda: bundle["model"].predict_proba(X), n)}
        for step, ms in r.items():
            times[step].append(ms)
        times["total"].append(sum(r.values()))
    detector.close()
    return times


def summary(values, digits=1):
    """'median (min-max)' of a list of measurements, as text."""
    return f"{np.median(values):.{digits}f} ({min(values):.{digits}f}-{max(values):.{digits}f})"


def app_loop_rate(bundle, index, width, height, seconds):
    """Frames per second of the live app's own loop (camera read + pose + features + model + smoothing),
    without the window. Also returns the share of frames where a person was found."""
    args = argparse.Namespace(video=None, camera=index, width=width, height=height)
    cap = live.open_source(args)
    detector = live.make_detector(bundle["pose_model"])
    monitor = live.PostureMonitor(bundle)
    for _ in range(5):
        cap.read()
    n = found = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.monotonic() - t0
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        r = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000) + 1)
        lms = r.pose_landmarks[0] if r.pose_landmarks else None
        res = monitor.update(lms, w, h, t)
        n += 1
        found += res["status"] == "ok"
    elapsed = time.monotonic() - t0
    cap.release()
    detector.close()
    return n / elapsed, found / max(n, 1)


def main():
    p = argparse.ArgumentParser(description="Measure PostureCheck processing and webcam speed.")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--no-camera", action="store_true", help="skip the webcam tests (needs --image)")
    p.add_argument("--image", type=Path, help="time the processing steps on this photo instead of a webcam frame")
    p.add_argument("--seconds", type=float, default=4, help="duration of each webcam measurement (default 4)")
    p.add_argument("--repeats", type=int, default=60, help="calls per processing step in each round (default 60)")
    p.add_argument("--rounds", type=int, default=5,
                   help="rounds of timing; the table shows the median and the min-max range (default 5)")
    p.add_argument("--model", type=Path, default=live.DEFAULT_MODEL)
    args = p.parse_args()
    if args.no_camera and not args.image:
        p.error("--no-camera needs --image")

    bundle = live.load_bundle(args.model)
    app_w, app_h = 640, 480  # the live app's default resolution (app/live.py --width/--height)
    rows = []                # (measurement, value) for the Markdown table

    # 1. Processing speed, step by step.
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            sys.exit(f"Could not read {args.image}.")
        source = f"photo {args.image.name}"
    else:
        print("Sit in front of the camera...")
        frame = grab_frame(args.camera, app_w, app_h)
        source = "webcam frame"
    h, w = frame.shape[:2]
    times = time_steps(bundle, frame, args.repeats, args.rounds)
    if times is None:
        # Without a person the classifier never runs, so per-step times would be meaningless.
        print("No person found in the webcam frame: skipping the per-step times "
              "(sit in front of the camera, or use --image).")
        rows.append(("Processing per step", "not measured: no person in front of the camera"))
    else:
        fps = [1000 / t for t in times["total"]]
        rows += [(f"MediaPipe pose, '{bundle['pose_model']}' model ({source}, {w}x{h})", f"{summary(times['pose'])} ms"),
                 (f"Feature extraction ({len(bundle['features'])} features)", f"{summary(times['features'], 2)} ms"),
                 (f"Classifier: {type(bundle['model']).__name__}"
                  + (f" ({bundle['model'].n_estimators} trees)" if hasattr(bundle['model'], "n_estimators") else ""),
                  f"{summary(times['model'])} ms"),
                 ("**Processing total per frame**", f"**{summary(times['total'])} ms = {summary(fps)} FPS**")]

    # 2. Webcam delivery rate at two resolutions, and 3. the app's real loop at its default resolution.
    if not args.no_camera:
        for cw, ch in [(1280, 720), (app_w, app_h)]:
            fps, got = camera_rate(args.camera, cw, ch, args.seconds)
            rows.append((f"Webcam delivers, requested {cw}x{ch} (got {got[0]}x{got[1]})", f"{fps:.1f} FPS"))
        loop_fps, found = app_loop_rate(bundle, args.camera, app_w, app_h, args.seconds)
        rows.append((f"**Live app loop, webcam {app_w}x{app_h}** (person found in {found:.0%} of frames)",
                     f"**{loop_fps:.1f} FPS**"))

    # Report: the setup first, so the numbers can be reproduced and compared.
    print("\n## PostureCheck speed benchmark\n")
    print(f"- Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, {platform.system()} {platform.release()}")
    print(f"- Python {platform.python_version()}, mediapipe {mp.__version__}, scikit-learn {sklearn.__version__}, "
          f"opencv {cv2.__version__}, numpy {np.__version__}")
    print(f"- Model: {args.model.name}, trained on {bundle.get('n_images', '?')} images of "
          f"{len(bundle.get('people', []))} people")
    print(f"- Processing: {args.rounds} rounds of {args.repeats} calls per step; shown as median (min-max) over the rounds")
    print(f"- Each webcam test lasts {args.seconds:g} s\n")
    print("| Measurement | Result |\n| --- | --- |")
    for name, value in rows:
        print(f"| {name} | {value} |")
    print("\nThe live app runs at the lower of the processing rate and the webcam rate.")
    if times is not None and max(times["total"]) > 1.5 * min(times["total"]):
        print("Note: processing times varied a lot between rounds. On CPUs with performance and efficiency cores,\n"
              "Windows may run the process on either; report the median and the range, not a single round.")
    if not args.no_camera and found < 0.9:
        print("Note: no person was in front of the camera for much of the live-app test; "
              "without a person the classifier is skipped, so that FPS is optimistic. Rerun seated.")


if __name__ == "__main__":
    main()

"""Posture features from MediaPipe Pose landmarks.

Shared by the training notebook and the live webcam app, so both compute
features the same way.

The camera is a laptop webcam facing the user, so only landmarks 0-12
(face and shoulders) are reliably visible. Everything below the shoulders
is a guess by MediaPipe and is ignored here.

MediaPipe landmark indices used:
    0 nose | 2 left eye | 5 right eye | 7 left ear | 8 right ear
    9 mouth left | 10 mouth right | 11 left shoulder | 12 right shoulder
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

N_UPPER = 13  # landmarks 0..12

# Body-geometry features: scaled by shoulder width or head size, so they do not depend on
# how far the user sits from the camera.
BODY_FEATURES = [
    "neck_lean_deg",      # ear midpoint -> shoulder midpoint, angle from vertical
    "shoulder_tilt_deg",  # shoulder line, angle from horizontal
    "head_tilt_deg",      # ear line, angle from horizontal
    "head_offset",        # sideways shift of the head over the shoulders
    "ear_height",         # ear midpoint height above the shoulder line
    "nose_height",        # nose height above the shoulder line
    "mouth_height",       # mouth height above the shoulder line
    "ear_width",          # ear-to-ear distance (head looks bigger when pushed forward)
    "eye_width",          # eye-to-eye distance
    "nose_depth",         # MediaPipe z: how far the nose is in front of the shoulders
    "eye_sh_by_shoulders",  # distance from the eye midpoint to the shoulder line, / shoulder width
    "eye_sh_by_eyes",       # same distance, / eye-to-eye distance (head-size scale)
    
    "eye_ear_dy",           # eyes below the ear midpoint, / ear width (grows when the head tilts down)
    "nose_below_eyes",      # nose below the eye midpoint, / eye width (face looks shorter when looking down)
    "mouth_below_nose",     # mouth below the nose, / eye width
    "eye_ear_ratio",        # eye width / ear width (perspective: grows when the head nears the camera)
]

# Where the body sits in the frame. Useful for one fixed camera, but they
# change with every person and desk setup, so they may not generalize.
FRAME_FEATURES = [
    "shoulder_y",         # shoulder midpoint height in the image (0 top, 1 bottom)
    "shoulder_size",      # shoulder width relative to image height
]

ALL_FEATURES = BODY_FEATURES + FRAME_FEATURES

# Raw landmark columns, used only as a comparison in the notebook.
RAW_COLUMNS = [f"{a}{i}" for i in range(N_UPPER) for a in ("x", "y")]


def _angle_from_horizontal(a, b):
    """Unsigned angle of the line a-b from horizontal, in degrees (0..90)."""
    d = np.abs(b - a)
    return np.degrees(np.arctan2(d[1], d[0]))


def compute_features(xyz, aspect):
    """Compute posture features for one person.

    xyz    : array of shape (>=13, 3), MediaPipe normalized x, y, z per landmark.
    aspect : image width / height. MediaPipe divides x by the image width and
             y by the height, so x is rescaled to put both in the same units.

    Returns a dict {feature name: value} with every name in ALL_FEATURES.
    Left/right are folded together (unsigned angles and offsets) because
    leaning to either side is the same class.
    """
    p = np.asarray(xyz, dtype=float)[:N_UPPER].copy()
    p[:, 0] *= aspect  # x into image-height units
    p[:, 2] *= aspect  # MediaPipe z uses roughly the same scale as x

    nose = p[0]
    ear_l, ear_r = p[7], p[8]
    eye_l, eye_r = p[2], p[5]
    sh_l, sh_r = p[11], p[12]
    eye_mid = (eye_l + eye_r) / 2
    ear_mid = (ear_l + ear_r) / 2
    mouth_mid = (p[9] + p[10]) / 2
    sh_mid = (sh_l + sh_r) / 2

    sw = max(float(np.linalg.norm(sh_l[:2] - sh_r[:2])), 1e-6)     # shoulder width
    eye_w = max(float(np.linalg.norm(eye_l[:2] - eye_r[:2])), 1e-6)  # eye-to-eye distance
    ear_w = max(float(np.linalg.norm(ear_l[:2] - ear_r[:2])), 1e-6)  # ear-to-ear distance

    # Perpendicular distance from the eye midpoint to the shoulder line
    d = sh_l[:2] - sh_r[:2]
    normal = np.array([-d[1], d[0]]) / sw          # unit normal of the shoulder line
    eye_sh = abs(float(np.dot(eye_mid[:2] - sh_mid[:2], normal)))

    neck = ear_mid[:2] - sh_mid[:2]  # points up the neck (image y grows downward)
    return {
        "neck_lean_deg": float(np.degrees(np.arctan2(abs(neck[0]), -neck[1]))),
        "shoulder_tilt_deg": float(_angle_from_horizontal(sh_l[:2], sh_r[:2])),
        "head_tilt_deg": float(_angle_from_horizontal(ear_l[:2], ear_r[:2])),
        "head_offset": float(abs(ear_mid[0] - sh_mid[0]) / sw),
        "ear_height": float((sh_mid[1] - ear_mid[1]) / sw),
        "nose_height": float((sh_mid[1] - nose[1]) / sw),
        "mouth_height": float((sh_mid[1] - mouth_mid[1]) / sw),
        "ear_width": float(ear_w / sw),
        "eye_width": float(eye_w / sw),
        "eye_sh_by_shoulders": float(eye_sh / sw),
        "eye_sh_by_eyes": float(eye_sh / eye_w),
        "eye_ear_dy": float((eye_mid[1] - ear_mid[1]) / ear_w),
        "nose_below_eyes": float((nose[1] - eye_mid[1]) / eye_w),
        "mouth_below_nose": float((mouth_mid[1] - nose[1]) / eye_w),
        "eye_ear_ratio": float(eye_w / ear_w),
        "nose_depth": float((sh_mid[2] - nose[2]) / sw),
        "shoulder_y": float(sh_mid[1]),
        "shoulder_size": float(sw),
    }


def features_from_row(row):
    """Features for one row of landmarks_raw.csv (a pandas Series or dict)."""
    xyz = np.array([[row[f"x{i}"], row[f"y{i}"], row[f"z{i}"]] for i in range(N_UPPER)])
    return compute_features(xyz, row["img_w"] / row["img_h"])


def features_from_mediapipe(landmarks, img_w, img_h):
    """Features from a MediaPipe result's pose_landmarks[0] (for the live app)."""
    xyz = np.array([[lm.x, lm.y, lm.z] for lm in landmarks[:N_UPPER]])
    return compute_features(xyz, img_w / img_h)


def shoulders_visible(visibility, threshold=0.5):
    """True if both shoulders and both ears are visible enough to trust the features."""
    v = np.asarray(visibility, dtype=float)
    return bool(np.all(v[[7, 8, 11, 12]] >= threshold))


class RuleBaseline(BaseEstimator, ClassifierMixin):
    """Hand-written threshold rules, as the proposal's rule-based baseline.

    Fit learns only what "upright" looks like (mean and spread of a few
    features over the upright training samples). A sample is flagged when a
    feature is more than k standard deviations away from upright:
        neck lean or shoulder tilt too high  -> leaning_sideways
        ears too wide (head closer)          -> forward_head
        ears too low over the shoulders      -> slouched
    Expects a pandas DataFrame with BODY_FEATURES columns.
    """

    def __init__(self, k=2.0):
        self.k = k

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        upright = X[y == "upright"]
        if len(upright) == 0:
            raise ValueError("RuleBaseline needs upright samples to fit")
        self.mean_ = upright.mean()
        self.std_ = upright.std(ddof=0).clip(lower=1e-3)
        return self

    def predict(self, X):
        z = (X - self.mean_) / self.std_
        pred = np.full(len(X), "upright", dtype=object)
        pred[(z["ear_height"] < -self.k).to_numpy()] = "slouched"
        pred[(z["ear_width"] > self.k).to_numpy()] = "forward_head"
        lean = (z["neck_lean_deg"] > self.k) | (z["shoulder_tilt_deg"] > self.k)
        pred[lean.to_numpy()] = "leaning_sideways"
        return pred
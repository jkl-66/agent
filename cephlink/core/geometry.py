"""Patient frame and the geometric quantities measurements are built from."""
from __future__ import annotations

import numpy as np

FRAME_LANDMARKS = ("Po_R", "Po_L", "Or_R", "Or_L", "N")


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("zero-length vector")
    return v / n


def patient_frame(lm):
    """Rotation (rows: x right, y anterior, z superior) and origin (N) of the FH-aligned frame.

    FH is the plane through both porions and the midpoint of the orbitales. The input must be in a
    right-handed scanner frame (LPS or RAS); a mirrored volume would flip the vertical axis.
    """
    po_r, po_l = np.asarray(lm["Po_R"], float), np.asarray(lm["Po_L"], float)
    or_mid = (np.asarray(lm["Or_R"], float) + np.asarray(lm["Or_L"], float)) / 2
    x = unit(po_r - po_l)
    z = unit(np.cross(x, or_mid - po_l))
    y = np.cross(z, x)
    return np.stack([x, y, z]), np.asarray(lm["N"], float)


def to_patient_frame(lm):
    """Landmarks re-expressed in the patient frame; returned unchanged if the frame landmarks are missing."""
    if not all(k in lm for k in FRAME_LANDMARKS):
        return {k: np.asarray(v, float) for k, v in lm.items()}
    rot, origin = patient_frame(lm)
    return {k: rot @ (np.asarray(v, float) - origin) for k, v in lm.items()}


def sagittal_angle(a, vertex, b):
    """Angle a-vertex-b in degrees after projection onto the sagittal (y-z) plane."""
    u, w = (a - vertex)[1:], (b - vertex)[1:]
    c = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def convexity(upper, mid, lower):
    """Sagittal bend of the profile at `mid` in degrees; positive when `lower` falls behind the upper line."""
    d1, d2 = (mid - upper)[1:], (lower - mid)[1:]
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    return float(np.degrees(np.arctan2(-cross, np.dot(d1, d2))))


def depth_behind_line(p, a, b):
    """Sagittal distance of p behind the line a->b (a above b); negative if p is in front of it."""
    d, r = (b - a)[1:], (p - a)[1:]
    return float(-(d[0] * r[1] - d[1] * r[0]) / np.linalg.norm(d))

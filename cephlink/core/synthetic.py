"""Synthetic landmark sets in the patient frame, built to sit on the placeholder norms.

They exist to test the logic (grounding, prediction, elicitation); they are not anatomy-grade and
say nothing about accuracy on real scans.
"""
from __future__ import annotations

import numpy as np

CHIN = ("Pog", "Gn", "Me", "Pog_s", "Me_s")
MANDIBLE = ("B", "Id", "Pog", "Gn", "Me", "Li", "B_s", "Pog_s", "Me_s")


def _on_ray(s, n, angle_deg, z):
    """Midline point at height z on the ray from N that makes `angle_deg` with N->S."""
    t = np.arctan2(s[2] - n[2], s[1] - n[1]) + np.radians(angle_deg)
    k = (z - n[2]) / np.sin(t)
    return np.array([0.0, n[1] + k * np.cos(t), z])


def normal_case():
    lm = {
        "N": (0, 0, 0), "S": (0, -68.49, -8.41),
        "Po_R": (58, -88, -27), "Po_L": (-58, -88, -27), "Or_R": (33, -9, -27), "Or_L": (-33, -9, -27),
        "ANS": (0, 4, -51), "Id": (0, -1.5, -83), "Pog": (0, -2.5, -104.5), "Gn": (0, -4.5, -110),
        "Me": (0, -8, -113.5),
        "G_s": (0, 5.5, 12), "Prn": (0, 31, -40), "Sn": (0, 14, -54), "Ls": (0, 17, -68),
        "Stm": (0, 11.5, -76), "Li": (0, 15, -82), "B_s": (0, 8.8, -92), "Pog_s": (0, 10, -106),
        "Me_s": (0, 0, -120),
    }
    lm = {k: np.array(v, float) for k, v in lm.items()}
    lm["A"] = _on_ray(lm["S"], lm["N"], 82.8, -56.0)
    lm["B"] = _on_ray(lm["S"], lm["N"], 80.1, -92.0)
    return lm


def shifted(lm, names, vec):
    out = {k: v.copy() for k, v in lm.items()}
    for name in names:
        out[name] += np.asarray(vec, float)
    return out


def long_chin(mm, lm=None):
    return shifted(lm or normal_case(), CHIN, (0, 0, -mm))


def prognathic(mm, lm=None):
    return shifted(lm or normal_case(), MANDIBLE, (0, mm, 0))


def deviated(mm, lm=None):
    return shifted(lm or normal_case(), CHIN, (mm, 0, 0))


def rigid(lm, seed=0):
    """The same landmarks in an arbitrary scanner frame (random rotation + translation)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    t = rng.uniform(-200, 200, 3)
    return {k: q @ v + t for k, v in lm.items()}

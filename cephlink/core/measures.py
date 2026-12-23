"""Measurement registry: every number the report or the concern grounding may cite is defined here.

Norms are PLACEHOLDERS (confirmed=False) taken from classical analyses; they must be replaced by
norms the clinicians confirm for the target population before any result is reported.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import geometry as g


@dataclass(frozen=True)
class Measure:
    key: str
    name: str
    unit: str
    needs: tuple[str, ...]
    fn: Callable[[dict], float]
    mean: float
    sd: float
    source: str
    confirmed: bool = False  # norm checked by a clinician for the target population

    def z(self, value):
        return (value - self.mean) / self.sd


def _up(lm, a, b):
    """How far a lies above b (mm)."""
    return lm[a][2] - lm[b][2]


def _sna(lm):
    return g.sagittal_angle(lm["S"], lm["N"], lm["A"])


def _snb(lm):
    return g.sagittal_angle(lm["S"], lm["N"], lm["B"])


_PKU = "Peking Univ. Chinese adult norms (from memory, to confirm)"
_LB = "Legan & Burstone 1980 soft-tissue analysis (SD partly assumed, to confirm)"

MEASURES = {m.key: m for m in (
    Measure("SNA", "SNA 角", "deg", ("S", "N", "A"), _sna, 82.8, 4.0, _PKU),
    Measure("SNB", "SNB 角", "deg", ("S", "N", "B"), _snb, 80.1, 3.9, _PKU),
    Measure("ANB", "ANB 角", "deg", ("S", "N", "A", "B"), lambda lm: _sna(lm) - _snb(lm), 2.7, 2.0, _PKU),
    Measure("lower_face_ratio_bony", "骨性下面高比例 ANS–Me / N–Me", "%", ("N", "ANS", "Me"),
            lambda lm: 100 * _up(lm, "ANS", "Me") / _up(lm, "N", "Me"), 55.0, 2.0,
            "classical 45:55 proportion (SD assumed, to confirm)"),
    Measure("vertical_ratio_soft", "软组织中下面高比 G′–Sn / Sn–Me′", "", ("G_s", "Sn", "Me_s"),
            lambda lm: _up(lm, "G_s", "Sn") / _up(lm, "Sn", "Me_s"), 1.0, 0.1, _LB),
    Measure("chin_height_ratio", "唇颏高比 Stm–Me′ / Sn–Stm", "", ("Sn", "Stm", "Me_s"),
            lambda lm: _up(lm, "Stm", "Me_s") / _up(lm, "Sn", "Stm"), 2.0, 0.2, _LB),
    Measure("pog_s_to_sn_vertical", "软组织颏前点到 Sn 垂线的前后距离", "mm", ("Sn", "Pog_s"),
            lambda lm: float(lm["Pog_s"][1] - lm["Sn"][1]), -4.0, 2.0,
            "Scheideman 1980 subnasale vertical (from memory, to confirm)"),
    Measure("facial_convexity", "面突角 G′–Sn–Pog′", "deg", ("G_s", "Sn", "Pog_s"),
            lambda lm: g.convexity(lm["G_s"], lm["Sn"], lm["Pog_s"]), 12.0, 4.0, _LB),
    Measure("mentolabial_depth", "颏唇沟深度", "mm", ("Li", "B_s", "Pog_s"),
            lambda lm: g.depth_behind_line(lm["B_s"], lm["Li"], lm["Pog_s"]), 4.0, 2.0, _LB),
    Measure("menton_deviation", "颏下点偏离正中矢状面", "mm", ("Me",),
            lambda lm: float(abs(lm["Me"][0])), 0.0, 2.0,
            "4 mm is a commonly used asymmetry threshold (to confirm)"),
)}


def compute(lm):
    """Values of every measure whose landmarks are present. `lm` must already be in the patient frame."""
    return {k: m.fn(lm) for k, m in MEASURES.items() if all(n in lm for n in m.needs)}


def distribution(lm, sigma=0.0, n=300, seed=0):
    """Measure values under isotropic Gaussian landmark noise.

    `sigma` is in mm, one number for all landmarks or a dict per landmark. The patient frame is
    re-derived for every sample, so errors in the FH landmarks propagate to all measures.
    """
    lm = {k: np.asarray(v, float) for k, v in lm.items()}
    sig = {k: (sigma.get(k, 0.0) if isinstance(sigma, dict) else float(sigma)) for k in lm}
    if not any(sig.values()):
        return {k: np.array([v]) for k, v in compute(g.to_patient_frame(lm)).items()}
    rng = np.random.default_rng(seed)
    out = {}
    for _ in range(n):
        noisy = {k: v + rng.normal(0.0, sig[k], 3) if sig[k] else v for k, v in lm.items()}
        for k, v in compute(g.to_patient_frame(noisy)).items():
            out.setdefault(k, []).append(v)
    return {k: np.asarray(v) for k, v in out.items()}

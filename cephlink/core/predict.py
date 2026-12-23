"""Predict post-operative landmarks from a bony plan and express the outcome in the same measures.

Soft tissue follows bone by literature ratios given as (low, mid, high). This is a placeholder
predictor: it gives an interval per landmark, not a face. A learned model can replace `apply`
as long as it returns landmarks, so the same checks keep working.
"""
from __future__ import annotations

import numpy as np

from .geometry import to_patient_frame  # noqa: F401  (re-exported: plans are defined in the patient frame)
from .measures import MEASURES, compute

# Degrees of freedom the concern hypotheses refer to: (procedure, direction of a +1 mm move in the patient frame).
DOF = {
    "genio_vertical": ("genioplasty", (0, 0, 1)),  # + shortens the chin
    "genio_ap": ("genioplasty", (0, 1, 0)),        # + advances
    "genio_lateral": ("genioplasty", (1, 0, 0)),
    "bsso_ap": ("bsso", (0, 1, 0)),                # + advances, - sets back
    "lefort_ap": ("lefort1", (0, 1, 0)),
}

# Soft:hard ratios (low, mid, high) keyed by axis ("y+" forward, "y-" backward, "z" vertical, "*" other).
# Genioplasty AP: 0.9 advancement / 0.55 setback, San Miguel Moragas et al. 2015 (systematic review).
# Genioplasty vertical: reports range from ~0.25 to ~1.0, hence the wide interval.
# BSSO and Le Fort I values are from memory and NOT yet checked against a source.
_CHIN = {"y+": (0.8, 0.9, 1.0), "y-": (0.4, 0.55, 0.7), "z": (0.25, 0.7, 1.0), "*": (0.8, 0.9, 1.0)}
RESPONSE = {
    "genioplasty": {"hard": ("Pog", "Gn", "Me"), "soft": {"Pog_s": _CHIN, "Me_s": _CHIN}},
    "bsso": {
        "hard": ("B", "Id", "Pog", "Gn", "Me"),
        "soft": {"Li": {"*": (0.6, 0.75, 0.9)}, "B_s": {"*": (0.85, 0.95, 1.0)},
                 "Pog_s": {"*": (0.85, 0.95, 1.0)}, "Me_s": {"*": (0.85, 0.95, 1.0)}},
    },
    "lefort1": {
        "hard": ("A", "ANS"),
        "soft": {"Prn": {"*": (0.1, 0.25, 0.35)}, "Sn": {"*": (0.2, 0.35, 0.5)}, "Ls": {"*": (0.5, 0.65, 0.9)}},
    },
}


def plan_for(dof, mm):
    proc, axis = DOF[dof]
    return {proc: np.asarray(axis, float) * mm}


def _ratio(table, axis, move, level):
    name = "xyz"[axis]
    for key in (name + ("+" if move >= 0 else "-"), name, "*"):
        if key in table:
            return table[key][level]
    return 0.0


def apply(lm, plan, level=1):
    """Landmarks after the plan. `plan` maps procedure -> translation (mm, patient frame); level 0/1/2 = low/mid/high soft response."""
    out = {k: np.array(v, float) for k, v in lm.items()}
    for proc, move in plan.items():
        move = np.asarray(move, float)
        resp = RESPONSE[proc]
        for name in resp["hard"]:
            if name in out:
                out[name] += move
        for name, table in resp["soft"].items():
            if name in out:
                out[name] += [_ratio(table, a, move[a], level) * move[a] for a in range(3)]
    return out


def predicted(lm, plan):
    """Measure -> (low, mid, high) after the plan, spanning the soft-tissue response interval."""
    vals = [compute(apply(lm, plan, level)) for level in range(3)]
    return {k: (min(v[k] for v in vals), vals[1][k], max(v[k] for v in vals)) for k in vals[1]}


def check(lm, plan, targets, ok=1.0, alarm=2.0):
    """Does the predicted outcome fix the target measures without pushing others out of range?

    Target verdicts: resolved (whole interval within ±ok SD), uncertain (mid is, interval is not),
    not_resolved. Any other measure that moves from inside to outside ±alarm SD is a side_effect.
    """
    before = compute(lm)
    rows = []
    for key, (lo, mid, hi) in predicted(lm, plan).items():
        m = MEASURES[key]
        z_before, z_lo, z_mid, z_hi = (float(m.z(v)) for v in (before[key], lo, mid, hi))
        if key in targets:
            verdict = ("resolved" if max(abs(z_lo), abs(z_hi)) <= ok
                       else "uncertain" if abs(z_mid) <= ok else "not_resolved")
        elif abs(z_before) < alarm <= abs(z_mid):
            verdict = "side_effect"
        else:
            verdict = ""
        rows.append({"measure": key, "before": float(before[key]), "after": (float(lo), float(mid), float(hi)),
                     "z_before": z_before, "z_after": (z_lo, z_mid, z_hi), "verdict": verdict})
    return rows


def suggest(lm, dof, targets, max_mm=12.0, step=0.5, ok=1.0):
    """Best magnitude along one degree of freedom, and the range keeping every target within ±ok SD (mid response).

    The range is purely geometric: nerve, root and bone-contact limits are not applied here.
    """
    best, best_loss, good = 0.0, np.inf, []
    for mm in np.arange(-max_mm, max_mm + step / 2, step):
        vals = compute(apply(lm, plan_for(dof, mm)))
        zs = [MEASURES[k].z(vals[k]) for k in targets if k in vals]
        loss = float(np.sum(np.square(zs)))
        if loss < best_loss:
            best, best_loss = float(mm), loss
        if all(abs(z) <= ok for z in zs):
            good.append(float(mm))
    return best, ((min(good), max(good)) if good else None)

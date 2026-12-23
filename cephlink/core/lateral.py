"""The consultation chain on lateral cephalograms (2D), for testing it on another dataset (Aariz).

Only the domain changes; the chain, the bounds and the controller are the ones used for CT. A 2D point (x toward the
face, y down, mm) is embedded as (0, x, -y), so the sagittal measures of cephlink.core.measures apply as they are. The patient
frame is built from Po, Or (one each on a lateral film) and N: x out of the film, y along Po -> Or (anterior), z up.

What differs from the CT domain:
  - no left-right: the asymmetry concern and menton_deviation are left out;
  - no soft-tissue glabella, stomion or soft-tissue menton in Aariz: facial convexity uses soft-tissue nasion
    instead of glabella, and the chin-height evidence uses bony landmarks (lower anterior dental height LIT-Me over
    upper anterior dental height ANS-UIT, and the bony lower-face ratio ANS-Me / N-Me).
Norms are placeholders as in cephlink.core.measures (confirmed=False).

use() swaps these registries into cephlink.core.consult and cephlink.core.measures for the running process.
"""
from __future__ import annotations

import numpy as np

from . import concerns as _concerns
from . import consult as _consult
from . import geometry as g
from . import measures as _measures
from .concerns import Concern, Hypothesis
from .measures import Measure

FRAME_LANDMARKS = ("Po", "Or", "N")


def embed(p):
    """2D film point (x toward the face, y down, mm) -> 3D scanner point."""
    return np.array([0.0, float(p[0]), -float(p[1])])


def patient_frame(lm):
    x = np.array([1.0, 0.0, 0.0])
    d = np.asarray(lm["Or"], float) - np.asarray(lm["Po"], float)
    d[0] = 0.0
    y = g.unit(d)
    z = np.cross(x, y)
    return np.stack([x, y, z]), np.asarray(lm["N"], float)


def to_patient_frame(lm):
    if not all(k in lm for k in FRAME_LANDMARKS):
        return {k: np.asarray(v, float) for k, v in lm.items()}
    rot, origin = patient_frame(lm)
    return {k: rot @ (np.asarray(v, float) - origin) for k, v in lm.items()}


def _up(lm, a, b):
    return lm[a][2] - lm[b][2]


_BASE = _measures.MEASURES
_BURSTONE = "Burstone 1978 hard-tissue analysis, LADH / UADH (SD assumed, to confirm)"

MEASURES = {m.key: m for m in (
    _BASE["SNA"], _BASE["SNB"], _BASE["ANB"], _BASE["lower_face_ratio_bony"], _BASE["pog_s_to_sn_vertical"],
    Measure("chin_height_ratio", "骨性颏高比 LIT–Me / ANS–UIT", "", ("ANS", "UIT", "LIT", "Me"),
            lambda lm: _up(lm, "LIT", "Me") / _up(lm, "ANS", "UIT"), 1.48, 0.12, _BURSTONE),
    Measure("facial_convexity", "面突角 N′–Sn–Pog′", "deg", ("N_s", "Sn", "Pog_s"),
            lambda lm: g.convexity(lm["N_s"], lm["Sn"], lm["Pog_s"]), 12.0, 4.0,
            "Legan & Burstone 1980 with soft-tissue nasion for glabella (norm assumed, to confirm)"),
)}

HYPOTHESES = {h.key: h for h in (
    Hypothesis("chin_vertical_excess", "颏部垂直方向偏长",
               (("chin_height_ratio", +1), ("lower_face_ratio_bony", +1)), ("genio_vertical",)),
    Hypothesis("chin_vertical_deficiency", "颏部垂直方向偏短",
               (("chin_height_ratio", -1), ("lower_face_ratio_bony", -1)), ("genio_vertical",)),
    _concerns.HYPOTHESES["mandibular_prognathism"],
    _concerns.HYPOTHESES["mandibular_retrognathism"],
    _concerns.HYPOTHESES["maxillary_retrusion"],
)}

CONCERNS = {k: _concerns.CONCERNS[k] for k in ("chin_long", "chin_short", "underbite")}
CONCERN_ZH = {k: _consult.CONCERN_ZH[k] for k in CONCERNS}
TEXT = {"chin_long": "下巴太长", "chin_short": "下巴太短", "underbite": "地包天"}


def parse(text):
    t = text.lower()
    hits = []
    for c in CONCERNS.values():
        pos = [t.find(p) for p in c.phrases if p in t]
        if pos:
            hits.append((min(pos), c.key))
    return [k for _, k in sorted(hits)]


def use():
    """Point the chain at the lateral-cephalogram domain (this process only)."""
    _measures.MEASURES = MEASURES
    for name, val in (("CONCERNS", CONCERNS), ("HYPOTHESES", HYPOTHESES), ("parse", parse),
                      ("FRAME_LANDMARKS", FRAME_LANDMARKS), ("patient_frame", patient_frame),
                      ("to_patient_frame", to_patient_frame), ("CONCERN_ZH", CONCERN_ZH)):
        setattr(_consult, name, val)


def reads(ck, have):
    """Landmarks a concern's hypotheses read, plus the frame landmarks."""
    names = {n for hk in CONCERNS[ck].hypotheses for m, _ in HYPOTHESES[hk].evidence for n in MEASURES[m].needs}
    return sorted((names | set(FRAME_LANDMARKS)) & set(have))


__all__ = ["use", "embed", "reads", "TEXT", "CONCERNS", "HYPOTHESES", "MEASURES", "FRAME_LANDMARKS",
           "patient_frame", "to_patient_frame", "Concern"]

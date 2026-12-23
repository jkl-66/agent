"""Ground what a patient says in what the case measures.

A concern ("下巴太长") maps to several hypotheses, each a set of measures expected to deviate in a
given direction. The case's own measurements decide between them; landmark uncertainty decides
whether the answer can be trusted yet or which landmarks need refining first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import FRAME_LANDMARKS, to_patient_frame
from .measures import MEASURES, compute, distribution


@dataclass(frozen=True)
class Hypothesis:
    key: str
    meaning: str
    evidence: tuple[tuple[str, int], ...]  # (measure key, direction it deviates in if the hypothesis holds)
    dof: tuple[str, ...]  # surgical degrees of freedom that address it, see predict.DOF


@dataclass(frozen=True)
class Concern:
    key: str
    phrases: tuple[str, ...]
    hypotheses: tuple[str, ...]


HYPOTHESES = {h.key: h for h in (
    Hypothesis("chin_vertical_excess", "颏部（下唇到下巴底）垂直方向偏长",
               (("chin_height_ratio", +1), ("vertical_ratio_soft", -1)), ("genio_vertical",)),
    Hypothesis("chin_vertical_deficiency", "颏部垂直方向偏短",
               (("chin_height_ratio", -1), ("vertical_ratio_soft", +1)), ("genio_vertical",)),
    Hypothesis("mandibular_prognathism", "下颌整体靠前（前突）",
               (("SNB", +1), ("ANB", -1), ("pog_s_to_sn_vertical", +1), ("facial_convexity", -1)),
               ("bsso_ap",)),
    Hypothesis("mandibular_retrognathism", "下颌整体靠后（后缩）",
               (("SNB", -1), ("ANB", +1), ("pog_s_to_sn_vertical", -1), ("facial_convexity", +1)),
               ("bsso_ap", "genio_ap")),
    # ANB is left out on purpose: a forward mandible lowers it just as much, so it cannot tell the two apart
    Hypothesis("maxillary_retrusion", "上颌靠后", (("SNA", -1),), ("lefort_ap",)),
    Hypothesis("chin_deviation", "下巴偏离面部中线", (("menton_deviation", +1),), ("genio_lateral",)),
)}

CONCERNS = {c.key: c for c in (
    Concern("chin_long",
            ("下巴太长", "下巴偏长", "下巴有点长", "下巴长", "chin is too long", "chin too long", "long chin"),
            ("chin_vertical_excess", "mandibular_prognathism")),
    Concern("chin_short",
            ("下巴太短", "下巴短", "下巴后缩", "没下巴", "没有下巴", "chin too short", "weak chin", "receding chin"),
            ("chin_vertical_deficiency", "mandibular_retrognathism")),
    Concern("underbite",
            ("地包天", "兜齿", "下巴前突", "下巴突出", "下巴往前", "underbite", "chin sticks out"),
            ("mandibular_prognathism", "maxillary_retrusion")),
    Concern("asymmetry",
            ("脸歪", "下巴歪", "偏颌", "不对称", "crooked", "asymmetr"),
            ("chin_deviation",)),
)}


def parse(text):
    """Concern keys mentioned in free text, in order of appearance.

    Lexicon lookup for v0; an LLM constrained to the keys of CONCERNS replaces it later.
    """
    t = text.lower()
    hits = []
    for c in CONCERNS.values():
        pos = [t.find(p) for p in c.phrases if p in t]
        if pos:
            hits.append((min(pos), c.key))
    return [k for _, k in sorted(hits)]


def _scores(h, values):
    """Mean signed z of the hypothesis's available evidence; works on scalars or sample arrays."""
    ev = [(m, d) for m, d in h.evidence if m in values]
    if not ev:
        return None
    return np.mean([d * MEASURES[m].z(values[m]) for m, d in ev], axis=0)


def ground(concern_key, lm, sigma=0.0, support=1.5, n=300, seed=0):
    """Decide which hypothesis behind a concern the measurements support.

    `sigma` is the landmark uncertainty in mm (number, or dict per landmark), e.g. the spread of the
    landmark-program ensemble. Returns a dict whose `status` is one of
      grounded    exactly one hypothesis is supported
      ambiguous   several are supported: ask the patient which one they mean
      mild        the measures lean the way the patient says (>= support / 2) but stay within the normal range
      mismatch    none is supported: the complaint is not explained by these measures
      needs_zoom  the answer depends on landmark error: refine the landmarks listed in `zoom` first
    """
    concern = CONCERNS[concern_key]
    point = compute(to_patient_frame(lm))
    dist = distribution(lm, sigma, n=n, seed=seed)

    hyps = []
    for hk in concern.hypotheses:
        h = HYPOTHESES[hk]
        score = _scores(h, point)
        if score is None:
            hyps.append({"key": hk, "meaning": h.meaning, "state": "unmeasured"})
            continue
        lo, hi = np.quantile(_scores(h, dist), [0.05, 0.95])
        state = "yes" if lo >= support else "no" if hi < support else "unsure"
        hyps.append({
            "key": hk, "meaning": h.meaning, "state": state, "dof": h.dof,
            "score": float(score), "lo": float(lo), "hi": float(hi),
            "evidence": [(m, float(point[m]), float(MEASURES[m].z(point[m])))
                         for m, _ in h.evidence if m in point],
        })

    states = [h["state"] for h in hyps]
    yes = [h for h in hyps if h["state"] == "yes"]
    if "unsure" in states:
        status = "needs_zoom"
    elif len(yes) == 1:
        status = "grounded"
    elif yes:
        status = "ambiguous"
    elif any(h.get("score", 0.0) >= support / 2 for h in hyps):
        status = "mild"
    else:
        status = "mismatch"

    out = {"concern": concern_key, "status": status, "hypotheses": hyps}
    if status == "needs_zoom":
        out["zoom"] = _zoom_order(lm, sigma, [h["key"] for h in hyps if h["state"] == "unsure"], n, seed)
    elif status == "ambiguous":
        out["question"] = "您说的更接近哪一种：" + "，还是".join(h["meaning"] for h in yes) + "？"
    elif status == "mismatch":
        cited = {m for hk in concern.hypotheses for m, _ in HYPOTHESES[hk].evidence}
        out["other_findings"] = [(m, float(v), float(MEASURES[m].z(v))) for m, v in point.items()
                                 if m not in cited and abs(MEASURES[m].z(v)) >= 2.0]
    return out


def _zoom_order(lm, sigma, hyp_keys, n, seed):
    """Landmarks ranked by how much of the undecided hypotheses' score variance each one causes."""
    used = set(FRAME_LANDMARKS)
    for hk in hyp_keys:
        for m, _ in HYPOTHESES[hk].evidence:
            used.update(MEASURES[m].needs)
    var = {}
    for name in sorted(used & set(lm)):
        s = sigma.get(name, 0.0) if isinstance(sigma, dict) else float(sigma)
        if not s:
            continue
        dist = distribution(lm, {name: s}, n=n, seed=seed)
        var[name] = sum(float(np.var(_scores(HYPOTHESES[hk], dist))) for hk in hyp_keys)
    total = sum(var.values()) or 1.0
    return [(k, v / total) for k, v in sorted(var.items(), key=lambda kv: -kv[1])]

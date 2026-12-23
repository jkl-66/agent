"""Shared pieces of the 2D experiments: one consultation of one image, its label, and the calibration of the radii.

Everything is real except the complaint: the coarse detector and the zoom tool are trained models
(cephlink/tools/detector.py), the clinician's hand placement is the junior orthodontists' annotation, and the reference
conclusion is the same rule on the senior orthodontists' landmarks. Each image is consulted once per complaint
(chin_long, chin_short, underbite); what the patient means when two explanations fit is drawn at random.

Importing this module switches cephlink.core to the lateral-film (2D) measures for the whole process (L.use()).
"""
import math

import numpy as np

from cephlink.core import lateral as L

L.use()
from cephlink.core.bounds import calibrate_scale, conformal_radius
from cephlink.core.consult import Consultation
from cephlink.core.simulate import SimulatedSite
from cephlink.sim.policies import DiagnosisOnly, wilson

Q2 = 2.1460  # 90% quantile of the length of a 2D standard normal vector
T = 1.5      # cfg:support


def errors(ims, src):
    """{landmark: (n, 3) errors in the patient frame of the true landmarks}."""
    out = {}
    for im in ims:
        rot = L.patient_frame(im["truth"])[0]
        for n, t in im["truth"].items():
            out.setdefault(n, []).append(rot @ (im[src][n] - t))
    return {n: np.array(v) for n, v in out.items()}


def iso_radii(err, alpha):
    return {n: conformal_radius(np.linalg.norm(e, axis=1), alpha) for n, e in err.items()}


def axis_radii(err):
    return {n: tuple(Q2 * np.sqrt((e ** 2).mean(0))) for n, e in err.items()}


def consult(lm, radius, ck, site, ctrl, q, intent_first=False):
    c = Consultation(lm, radius, cfg={"bound_scale": q, "intent_first": intent_first})
    c.say(L.TEXT[ck])
    res = c.run(site, ctrl)
    return c, res


def label(c, ck):
    d = c.h.claims[f"concern:{ck}"].decision
    if d.startswith("grounded:"):
        return d.split(":", 1)[1]
    return "not_supported" if d in ("mild", "mismatch") else "undecided"


def hyp_eval(lm, radius, ck, q=0.0):
    c = Consultation(lm, radius, cfg={"bound_scale": q})
    c.say(L.TEXT[ck])
    c.evaluate()
    return {hk: (c.h.claims[f"hyp:{hk}"].value[0], c.h.claims[f"hyp:{hk}"].detail["spread"])
            for hk in L.CONCERNS[ck].hypotheses}


def calib_q(ims, setup, alpha=0.1):
    """Normalized conformal scale of the hypothesis scores; setup(im, ck) -> (landmarks, radii)."""
    errs, spreads = [], []
    for im in ims:
        seen = set()
        for ck in L.CONCERNS:
            true = hyp_eval(im["truth"], 0.0, ck)
            lm, rad = setup(im, ck)
            for hk, (v, s) in hyp_eval(lm, rad, ck).items():
                if hk not in seen:
                    seen.add(hk)
                    errs.append(abs(v - true[hk][0]))
                    spreads.append(s)
    return calibrate_scale(errs, spreads, alpha)


class RealSite(SimulatedSite):
    """Zoom = the trained local model (started from the coarse point); clinician = the junior orthodontist's point."""

    def __init__(self, im, intent, r_zoom, r_manual):
        super().__init__(im["truth"], intent, manual=(0.0, r_manual))
        self.im, self.r_zoom, self.moves = im, r_zoom, []

    def refine_landmark(self, name, xyz, radius):
        self.moves.append(("zoom", name))
        return self.im["zoom"][name], self.r_zoom[name]

    def _near(self, name, sd):
        self.moves.append(("clinician", name))
        return self.im["junior"][name]


def cases(ims, seed, one=False):
    """Each image with every complaint, or (one=True) with one complaint drawn at random."""
    rng = np.random.default_rng(seed)
    out = []
    for im in ims:
        cks = [str(rng.choice(list(L.CONCERNS)))] if one else list(L.CONCERNS)
        for ck in cks:
            out.append((im, ck, {ck: str(rng.choice(L.CONCERNS[ck].hypotheses))}))
    return out


def truth_of(im, ck, intent):
    c, _ = consult(im["truth"], 0.0, ck, SimulatedSite(im["truth"], intent), DiagnosisOnly(), 0.0)
    true = hyp_eval(im["truth"], 0.0, ck)
    return label(c, ck), {hk: v for hk, (v, _) in true.items()}


def run_arm(arm, im, ck, intent, cfg):
    site = RealSite(im, intent, cfg["r_zoom"], cfg["r_manual"])
    lm, extra = dict(im["coarse"]), 0
    if arm == "pipeline":
        c, res = consult(lm, 0.0, ck, site, DiagnosisOnly(), 0.0)
    elif arm == "junior_rule":  # reference: the rule on the junior orthodontists' points, taken as they are
        c, res = consult(dict(im["junior"]), 0.0, ck, site, DiagnosisOnly(), 0.0)
    elif arm == "refine_all_bound":
        used = L.reads(ck, lm)
        for n in used:
            lm[n] = site.refine_landmark(n, lm[n], 0.0)[0]
            extra += 1
        rad = {n: cfg["r_zoom"][n] if n in used else cfg["radius"][n] for n in lm}
        c, res = consult(lm, rad, ck, site, DiagnosisOnly(max_refine=0, max_independent=0), cfg["q_zoom"])
    else:
        ctrl = DiagnosisOnly(floor=cfg["floor"], max_independent=0, max_refine=0 if arm.endswith("nozoom") else 1)
        c, res = consult(lm, cfg["radius"], ck, site, ctrl, cfg["q"])
    counts, cost = c.cost()
    used = L.reads(ck, im["truth"])
    final = c.landmarks()
    return {"label": label(c, ck) if res["status"] == "committed" else "unfinished", "cost": cost + extra,
            "zooms": counts.get("refine_landmark", 0) + extra,
            "manual": sum(1 for k, n in site.moves if k == "clinician"), "moves": site.moves,
            "lm_err": float(np.mean([np.linalg.norm(final[n] - im["truth"][n]) for n in used]))}


def verdict(r, truth):
    return r["label"] if r["label"] in ("undecided", "unfinished") else "correct" if r["label"] == truth else "wrong"


def sign_p(a, b):
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def table(rows, arms, title):
    n = len(rows)
    print(f"\n{title} ({n} cases)")
    print("arm               correct  wrong(silent) [95% CI]   undecided  unfinished  zooms  by hand  cost  "
          "landmark err at submission (mm)")
    out = {}
    for a in arms:
        v = [verdict(r["arms"][a], r["truth"]) for r in rows]
        lo, hi = wilson(v.count("wrong"), n)
        out[a] = {k: v.count(k) / n for k in ("correct", "wrong", "undecided", "unfinished")}
        out[a].update(cost=float(np.mean([r["arms"][a]["cost"] for r in rows])),
                      zooms=float(np.mean([r["arms"][a]["zooms"] for r in rows])),
                      manual=float(np.mean([r["arms"][a]["manual"] for r in rows])),
                      lm_err=float(np.mean([r["arms"][a]["lm_err"] for r in rows])), wrong_ci=(lo, hi))
        o = out[a]
        print(f"{a:16s} {100 * o['correct']:6.1f}%  {100 * o['wrong']:5.1f}% [{lo:4.1f}, {hi:4.1f}]        "
              f"{100 * o['undecided']:5.1f}%     {100 * o['unfinished']:5.1f}%   {o['zooms']:4.2f}   {o['manual']:4.2f}  "
              f"{o['cost']:5.2f}  {o['lm_err']:.2f}")
    return out


def paired(rows, a, b):
    va = [verdict(r["arms"][a], r["truth"]) for r in rows]
    vb = [verdict(r["arms"][b], r["truth"]) for r in rows]
    out = {}
    for k in ("correct", "wrong", "undecided"):
        x = sum(p == k and q != k for p, q in zip(va, vb))
        y = sum(q == k and p != k for p, q in zip(va, vb))
        out[k] = (x, y, sign_p(x, y))
    d = np.array([r["arms"][a]["cost"] - r["arms"][b]["cost"] for r in rows])
    bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1)
    out["cost"] = (float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)))
    print(f"  {a} vs {b}: " + "; ".join(f"{k} only {a} {x}, only {b} {y} (p = {p:.3f})" for k, (x, y, p) in
                                        ((k, out[k]) for k in ("correct", "wrong", "undecided")))
          + f"; cost {out['cost'][0]:+.2f} [{out['cost'][1]:+.2f}, {out['cost'][2]:+.2f}]")
    return out


def tool_table(ims, label_):
    used = sorted({n for ck in L.CONCERNS for n in L.reads(ck, ims[0]["truth"])})
    out = {}
    for src in ("coarse", "zoom", "junior"):
        e = np.array([np.linalg.norm(im[src][n] - im["truth"][n]) for im in ims for n in used])
        out[src] = {"mean": float(e.mean()), "median": float(np.median(e)), "p90": float(np.quantile(e, 0.9)),
                    "gt4": float(np.mean(e > 4))}
        print(f"  {label_:12s} {src:7s} on the {len(used)} landmarks the complaints read: mean {e.mean():.2f} mm, "
              f"median {np.median(e):.2f}, 90th pct {np.quantile(e, 0.9):.2f}, > 4 mm {100 * np.mean(e > 4):.1f}%")
    return out


def calibrate(cal, alpha):
    """Radii, zoom radii, clinician radius and q's from labelled calibration images."""
    ec, ez, ej = errors(cal, "coarse"), errors(cal, "zoom"), errors(cal, "junior")
    used = sorted({n for ck in L.CONCERNS for n in L.reads(ck, cal[0]["truth"])})
    cfg = {"iso": iso_radii(ec, alpha), "axis": axis_radii(ec), "r_zoom": iso_radii(ez, alpha),
           "r_manual": max(0.5, conformal_radius(np.concatenate([np.linalg.norm(ej[n], axis=1) for n in used]), alpha)),
           "m2": {n: (e ** 2).mean(0) for n, e in ec.items()}, "m2_zoom": {n: (e ** 2).mean(0) for n, e in ez.items()},
           "m2_junior": {n: (e ** 2).mean(0) for n, e in ej.items()}}
    cfg["floor"] = float(np.median([cfg["r_zoom"][n] for n in used])) + 0.05
    cfg["q_iso"] = calib_q(cal, lambda im, ck: (im["coarse"], cfg["iso"]), alpha)
    cfg["q_axis"] = calib_q(cal, lambda im, ck: (im["coarse"], cfg["axis"]), alpha)

    def zsetup(im, ck):
        u = set(L.reads(ck, im["truth"]))
        lm = {n: im["zoom"][n] if n in u else im["coarse"][n] for n in im["coarse"]}
        return lm, {n: cfg["r_zoom"][n] if n in u else cfg["iso"][n] for n in lm}
    cfg["q_zoom"] = calib_q(cal, zsetup, alpha)
    return cfg

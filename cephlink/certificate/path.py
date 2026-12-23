"""Controller-aware certificate: the path-wise score of one controller, or of a family of controllers.

RouteCert's Prop. 1: a controller that reads the calibrated scale is not covered by calibration done for it at a fixed
scale. The fix that keeps it tight: score the case by the WHOLE path over the scale,
    S_pi = sup { Q in grid : controller pi, run with scale Q, commits a wrong conclusion },
and calibrate Q_hat = the smallest grid point above the conformal quantile of S_pi. Then {pi wrong at Q_hat} is
contained in {S_pi >= Q_hat}, a subset of {S_pi > quantile}, so P(pi commits wrong) <= alpha, although pi reads Q_hat.
For a family Pi of controllers, S_Pi = max_pi S_pi covers every member (and any data-dependent switch among them).
Hierarchy:  S_pi <= S_Pi <= S_dec (every controller).  Smaller score -> smaller Q -> fewer undecided; the price is
that a controller outside Pi needs recalibration (S_dec needs none).

  cephlink cert path [--procs 8]   -> outputs/cert_path_same.json
"""
import json
import time

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.certificate import shape as S_
from cephlink.certificate.decision import X, E, L

OUT = config.out_dir()
GRID = np.round(np.r_[0.0, np.arange(0.1, 3.0001, 0.1), np.arange(3.5, 8.01, 0.5)], 4)
FAMILY = ("agent_restart20", "agent_restart20_i", "agent_gate20")
W = {}


def _job(k):
    im, ck, intent, arm = W["jobs"][k]
    out = []
    for q in GRID:
        if W.get("phi") is not None:  # learned width shape (cephlink/certificate/shape.py), the deployed agent with rescaled radii
            r = S_.run_scaled(im, ck, intent, W["m"], W["phi"], float(q))
            out.append((r["label"], r["cost"], r["manual"]))
            continue
        mm = dict(W["m"])
        mm["ell"] = dict(W["m"]["ell"], q=max(float(q), 1e-9))
        r = X.run(arm, im, ck, intent, mm)
        out.append((r["label"], r["cost"], r["manual"]))
    return out


def qhat(S, alpha):
    q = C.conformal_radius(S, alpha) if len(S) else np.inf
    above = GRID[GRID > q]
    return float(above[0]) if len(above) else np.inf


def main(a):
    old = json.loads((OUT / "cert_decision_same_all.json").read_text())
    rows = old["rows"]
    cert_ids, test_ids = set(old["cert_ids"]), set(old["test_ids"])
    ims = X.load("all")
    pool = [im for im in ims if im["split"] in ("valid", "test")]
    perm = np.random.default_rng(a.seed).permutation(len(pool))
    shape_ims, rest = [pool[i] for i in perm[:100]], [pool[i] for i in perm[100:]]
    m = X.calibrate(shape_ims, 0.1)
    case_of = {(im["id"], ck): (im, ck, intent) for im, ck, intent in E.cases(rest, a.seed)}
    keys = [(r["id"], r["concern"]) for r in rows]
    truth = np.array([r["truth"] for r in rows])
    con = np.array([r["concern"] for r in rows])
    is_cert = np.array([k[0] in cert_ids for k in keys])
    global GRID
    if a.shape:  # the learned shape shrinks the zoom's width ~30x, so the scale runs much higher
        GRID = np.round(np.r_[0.0, np.geomspace(0.05, 120.0, 70)], 4)
    labs = {}
    fam = tuple(a.arms.split(",")) if a.arms else FAMILY
    if a.shape:
        shp = json.loads((OUT / f"cert_shape_same{a.shape_tag}.json").read_text())
        W["phi"] = np.array(shp["thetas"]["stage1"])
        per = shp["per_case"]["stage1"]
        sd = {(i, c): s for i, c, s in zip(shp["ids"], shp["concern"], per["S_dec_all"])}
        fam = ("agent_restart20",)
    for arm in fam:
        t0 = time.time()
        W.update(jobs=[case_of[k] + (arm,) for k in keys], m=m)
        with config.Pool(a.procs) as p:
            labs[arm] = p.map(_job, range(len(keys)), chunksize=2)
        print(f"{arm}: {len(keys)} cases x {len(GRID)} scales in {time.time() - t0:.0f} s", flush=True)
    wrong = {arm: np.array([[C.verdict(x[0], t) == "wrong" for x in L_] for L_, t in zip(labs[arm], truth)])
             for arm in fam}
    S = {arm: np.array([GRID[w].max() if w.any() else 0.0 for w in wrong[arm]]) for arm in fam}
    S["family"] = np.max([S[arm] for arm in fam], axis=0)
    S["dec"] = np.array([sd[k] for k in keys]) if a.shape else np.array([r["S_dec"] for r in rows])
    # non-monotonicity: cases whose wrong commits do not form an initial segment of the grid (adaptivity at work)
    nonmono = float(np.mean([w.any() and not w[:np.argmax(GRID >= GRID[w].max()) + 1].all() for w in wrong[fam[0]]]))
    print(f"cases where the agent's wrong commits are not an initial segment of the Q grid: {100 * nonmono:.1f}%")
    res = {}
    for alpha in (0.02, 0.05, 0.1, 0.2):
        for sname in ("agent_restart20", "family", "dec"):
            Qd = {ck: qhat(S[sname][is_cert & (con == ck)], alpha) for ck in L.CONCERNS}
            gi = {ck: int(np.searchsorted(GRID, Qd[ck])) if np.isfinite(Qd[ck]) else len(GRID) for ck in L.CONCERNS}
            # outcome of the deployed agent (agent_restart20) at that Q, on test, read off its grid run; a Q beyond
            # the grid = the certificate never lets this concern commit (counted undecided, cost of the largest Q)
            lab_at = lambda k: labs["agent_restart20"][k][gi[con[k]]][0] if gi[con[k]] < len(GRID) else "undecided"  # noqa
            cost_at = lambda k: labs["agent_restart20"][k][min(gi[con[k]], len(GRID) - 1)][1]  # noqa
            v = [C.verdict(lab_at(k), truth[k]) for k in range(len(keys)) if not is_cert[k]]
            cost = [cost_at(k) for k in range(len(keys)) if not is_cert[k]]
            n = len(v)
            res[f"{sname}|{alpha}"] = {"Q": Qd, "correct": v.count("correct") / n, "wrong": v.count("wrong") / n,
                                       "undecided": (v.count("undecided") + v.count("unfinished")) / n,
                                       "cost": float(np.mean(cost))}
            s = res[f"{sname}|{alpha}"]
            print(f"  alpha {alpha} score {sname:16s} Q {' / '.join(f'{Qd[c]:.2f}' for c in L.CONCERNS)}: agent "
                  f"correct {100 * s['correct']:.1f} wrong {100 * s['wrong']:.1f} undecided {100 * s['undecided']:.1f} "
                  f"cost {s['cost']:.2f}", flush=True)
    # validity of each score for the deployed agent over random cert/test splits
    ids = np.array(sorted(cert_ids | test_ids))
    idk = np.array([k[0] for k in keys])
    sr = np.random.default_rng(a.seed + 1)
    splits = {}
    gidx = lambda q: int(np.searchsorted(GRID, q))  # noqa: E731
    for _ in range(a.splits):
        p = sr.permutation(len(ids))
        cm = np.isin(idk, ids[p[:100]])
        for alpha in (0.02, 0.05, 0.1, 0.2):
            for sname in ("agent_restart20", "family", "dec"):
                Qd = {ck: qhat(S[sname][cm & (con == ck)], alpha) for ck in L.CONCERNS}
                gq = {ck: gidx(q) if np.isfinite(q) else len(GRID) for ck, q in Qd.items()}
                wr = [gq[con[k]] < len(GRID) and wrong["agent_restart20"][k][gq[con[k]]]
                      for k in range(len(keys)) if not cm[k]]
                und = [gq[con[k]] >= len(GRID) or labs["agent_restart20"][k][gq[con[k]]][0] in ("undecided", "unfinished")
                       for k in range(len(keys)) if not cm[k]]
                splits.setdefault(f"{sname}|{alpha}", []).append((float(np.mean(wr)), float(np.mean(und))))
    for k, v in splits.items():
        v = np.array(v)
        print(f"  splits {k:24s}: agent wrong mean {100 * v[:, 0].mean():.2f}% (p95 {100 * np.percentile(v[:, 0], 95):.2f}%,"
              f" splits above alpha {100 * np.mean(v[:, 0] > float(k.split('|')[1])):.0f}%), undecided {100 * v[:, 1].mean():.1f}%")
    (OUT / f"cert_path_same{'_shape' + a.shape_tag if a.shape else ''}.json").write_text(json.dumps({
        "grid": GRID.tolist(), "family": fam, "S": {k: v.tolist() for k, v in S.items()}, "nonmono": nonmono,
        "res": res, "splits": {k: np.array(v).mean(0).tolist() for k, v in splits.items()},
        "labels": {arm: [[x[0] for x in L_] for L_ in labs[arm]] for arm in fam}, "truth": truth.tolist(),
        "concern": con.tolist(), "is_cert": is_cert.tolist()}))


def add_args(ap):
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--splits", type=int, default=1000)
    ap.add_argument("--shape_tag", default="")
    ap.add_argument("--arms", default="", help="comma-separated subset of FAMILY")
    ap.add_argument("--shape", action="store_true", help="the learned width shape of cephlink/certificate/shape.py (stage 1)")

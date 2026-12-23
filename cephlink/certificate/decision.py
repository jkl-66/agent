"""Decision-level certificate that holds for any controller.

Setting. The chain commits hypothesis h when its interval v_h(x) +- Q * U_h(x) clears the threshold t (yes if the
lower end is >= t, no if the upper end is < t) and commits the complaint when every hypothesis is decided. U_h is the
spread of cephlink.core.bounds with the case's radii: U_h = sqrt(sum_i |R_i grad_i h|^2), R_i the semi-axes of landmark i's
ellipse for the tool that placed it. Every tool's answer is fixed per case (the zoom starts at the coarse point, the
restart at the shape prediction, the clinician is the junior's point), so whatever a controller does, it ends in a
state sigma that picks, per landmark, one of {coarse, zoom, restart, clinician}: the reachable set is a product.

Score. For a case with true scores v*_h, S_dec = max over states sigma whose point-estimate conclusion is wrong of
min_h |v_h(sigma) - t| / U_h(sigma)   (0 if no reachable state is wrong). A controller can commit a wrong conclusion
at scale Q iff Q < S_dec (commits are monotone in Q: at a larger Q an interval only widens). Calibrating
Q = the ceil((n+1)(1-alpha))-th smallest S_dec over n calibration cases gives, for any controller, adaptive or not,
reading Q or not:  P(commit and wrong) <= P(S_dec > Q) <= alpha, and the oracle controller attains P(S_dec > Q).
Looser valid scores, for comparison (each >= S_dec):
  S_hyp   max_h max over states where h is on the wrong side of t of |v_h - t| / U_h    (one hypothesis at a time)
  S_cont  max_h max_sigma |v_h(sigma) - v*_h| / U_h(sigma)                              (every interval holds)
  S_geo   max_h sqrt(sum_i max_tool z_i^2), z the Mahalanobis error in the tool's ellipse (landmark level; valid
          only to first order)
Scores valid only for one fixed controller (the price of adaptivity is Q_dec over these):
  S_coarse  the state all-coarse (a controller that never acts)
  S_fix     zoom every landmark, restart where the coarse radius is above 20 mm (fixed, does not read Q)
The chain's current q (q0) is the normalized conformal scale of |v_h - v*_h| / U_h at the coarse state.

  cephlink cert decision --setting check          vectorized measures and spreads against ceph's, a few images
  cephlink cert decision --setting same  [--procs 6]   all-machine tools; valid+test images: 100 shape, 100 cert, 100 test
  cephlink cert decision --setting shift [--procs 6]   ART tools; shapes = ART test, Q = ART valid, the 539-case stream
  -> outputs/cert_decision_<setting>.json, report on stdout
"""
import json
import time

import numpy as np

from cephlink import config
from cephlink.agent import evaluate as X
from cephlink.agent.evaluate import E, L
from cephlink.core.bounds import conformal_radius
from cephlink.core.consult import DEFAULT_CFG

T = DEFAULT_CFG["support"]
H = 1e-3
SRC = ("coarse", "zoom", "restart", "junior")
GATE = 20.0


# ---- the measures of cephlink.core.lateral on arrays of 2D points (embedded y, z = film x, -y) -------------------------------
def _ang(a, v, b):
    u, w = a - v, b - v
    c = (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _u(P):
    d = P["Or"] - P["Po"]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _py(v, u):  # patient y (anterior) of a difference vector
    return (v * u).sum(-1)


def _pz(v, u):  # patient z (up); z = x cross y with x out of the film
    return -u[..., 1] * v[..., 0] + u[..., 0] * v[..., 1]


def _conv(up, mid, lo):
    d1, d2 = mid - up, lo - mid
    cr = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    return np.degrees(np.arctan2(-cr, (d1 * d2).sum(-1)))


VM = {
    "SNA": (("S", "N", "A"), lambda P: _ang(P["S"], P["N"], P["A"])),
    "SNB": (("S", "N", "B"), lambda P: _ang(P["S"], P["N"], P["B"])),
    "ANB": (("S", "N", "A", "B"), lambda P: _ang(P["S"], P["N"], P["A"]) - _ang(P["S"], P["N"], P["B"])),
    "lower_face_ratio_bony": (("N", "ANS", "Me", "Po", "Or"),
                              lambda P: 100 * _pz(P["ANS"] - P["Me"], _u(P)) / _pz(P["N"] - P["Me"], _u(P))),
    "pog_s_to_sn_vertical": (("Sn", "Pog_s", "Po", "Or"), lambda P: _py(P["Pog_s"] - P["Sn"], _u(P))),
    "chin_height_ratio": (("ANS", "UIT", "LIT", "Me", "Po", "Or"),
                          lambda P: _pz(P["LIT"] - P["Me"], _u(P)) / _pz(P["ANS"] - P["UIT"], _u(P))),
    "facial_convexity": (("N_s", "Sn", "Pog_s"), lambda P: _conv(P["N_s"], P["Sn"], P["Pog_s"])),
}


def hyp_names(hk):
    out = []
    for m, _ in L.HYPOTHESES[hk].evidence:
        out += [n for n in VM[m][0] if n not in out]
    return out


def _grid(names, cand):
    shp = [len(cand[n]) for n in names]
    P = {}
    for j, n in enumerate(names):
        idx = [1] * len(names)
        idx[j] = shp[j]
        P[n] = np.broadcast_to(cand[n].reshape(idx + [2]), shp + [2])
    return P, shp


def mtable(key, cand):
    """Value and central-difference gradient of a measure over every combination of its landmarks' candidates."""
    names, fn = VM[key]
    P, shp = _grid(names, cand)
    val = fn(P)
    grad = np.zeros(shp + [len(names), 2])
    for j, n in enumerate(names):
        for a in range(2):
            e = np.zeros(2)
            e[a] = H
            grad[..., j, a] = (fn({**P, n: P[n] + e}) - fn({**P, n: P[n] - e})) / (2 * H)
    return names, val, grad


def _place(arr, names, order, trailing=0):
    """Put an array whose leading axes follow `names` onto the grid of `order` (size-1 axes elsewhere)."""
    pos = [order.index(n) for n in names]
    perm = list(np.argsort(pos))
    arr = np.transpose(arr, perm + list(range(len(names), len(names) + trailing)))
    shape = [1] * len(order)
    for k, p in enumerate(sorted(pos)):
        shape[p] = arr.shape[k]
    return arr.reshape(shape + list(arr.shape[len(names):]))


def hgrid(hk, cand, R, tabs):
    """v_h and U_h over every state of h's landmarks (axes in hyp_names(hk) order)."""
    order = hyp_names(hk)
    ev = L.HYPOTHESES[hk].evidence
    shp = [len(cand[n]) for n in order]
    v = np.zeros(shp)
    g = {n: np.zeros(shp + [2]) for n in order}
    for m, d in ev:
        names, val, grad = tabs[m]
        w = d / (len(ev) * L.MEASURES[m].sd)
        v = v + w * (_place(val, names, order) - L.MEASURES[m].mean)
        for j, n in enumerate(names):
            g[n] = g[n] + w * _place(grad[..., j, :], names, order, trailing=1)
    u2 = np.zeros(shp)
    for n in order:
        Rn = _place(R[n], [n], order, trailing=2)  # (..., S_n at n's axis, ..., 3, 2): semi-axes as rows
        u2 = u2 + ((Rn @ g[n][..., None])[..., 0] ** 2).sum(-1)
    return order, v, np.sqrt(u2)


# ---- per image: candidates, radii and the scores --------------------------------------------------------------------
def image_inputs(im, m):
    rc, rz = m["ell"]["rc"](im), m["ell"]["rz"](im)
    rman = m["base"]["r_manual"]
    cand, R, srcs = {}, {}, {}
    for n in im["truth"]:
        pts, rad, ss = [im["coarse"][n][1:], im["zoom"][n][1:]], [np.asarray(rc[n])[:, 1:], np.asarray(rz[n])[:, 1:]], \
            ["coarse", "zoom"]
        if "zs" in im and n in im["zs"]:
            pts.append(im["zs"][n][1:])
            rad.append(X.restart_radius(im, n, m["zq_ell"][n])[:, 1:])
            ss.append("restart")
        if G.get("tools", "all") == "all":  # "auto": the certificate covers tool-only (autonomous) states
            pts.append(im["junior"][n][1:])
            rad.append(rman * np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))
            ss.append("junior")
        cand[n], R[n], srcs[n] = np.array(pts, float), np.array(rad, float), ss
    truth = {n: np.asarray(im["truth"][n][1:], float)[None] for n in im["truth"]}
    return cand, R, srcs, truth, rc


def label_of(yes, hyps, intent_h):
    """Conclusion from which hypotheses hold (all decided): the chain's _concern with the patient's answer."""
    ys = [h for h, y in zip(hyps, yes) if y]
    if len(ys) == 1:
        return ys[0]
    if len(ys) > 1:
        return intent_h if intent_h in ys else "undecided"
    return "not_supported"


def scores_for(im, cases_here, m):
    """Every score for this image's (concern, intent) cases, plus its coarse-state hypothesis ratios (for q0)."""
    cand, R, srcs, truth, rc = image_inputs(im, m)
    keys = {mk for ck in L.CONCERNS for hk in L.CONCERNS[ck].hypotheses for mk, _ in L.HYPOTHESES[hk].evidence}
    tabs = {mk: mtable(mk, cand) for mk in keys}
    ttabs = {mk: mtable(mk, truth) for mk in keys}
    one = {n: R[n][:1] for n in R}
    grids, vstar = {}, {}
    for hk in L.HYPOTHESES:
        grids[hk] = hgrid(hk, cand, R, tabs)
        vstar[hk] = float(hgrid(hk, truth, one, ttabs)[1].reshape(-1)[0])
    # fixed policy: zoom, or restart where the coarse radius is beyond the zoom's reach
    fix_idx = {n: (srcs[n].index("restart") if X.rmax(rc[n]) > GATE and "restart" in srcs[n] else min(1, len(srcs[n]) - 1)) for n in cand}
    out = []
    for ck, intent in cases_here:
        hyps = list(L.CONCERNS[ck].hypotheses)
        ih = intent[ck]
        tyes = [vstar[h] >= T for h in hyps]
        tlab = label_of(tyes, hyps, ih)
        (o1, v1, U1), (o2, v2, U2) = grids[hyps[0]], grids[hyps[1]]
        shared = [n for n in o1 if n in o2]
        A = []
        for o, v, U in ((o1, v1, U1), (o2, v2, U2)):
            a = np.abs(v - T) / U
            side = v >= T
            priv = tuple(k for k, n in enumerate(o) if n not in shared)
            keep = [n for n in o if n in shared]
            perm = [keep.index(n) for n in shared]
            As = []
            for s in (False, True):
                x = np.where(side == s, a, -np.inf)
                x = x.max(axis=priv) if priv else x
                As.append(np.transpose(x, perm))
            A.append(As)
        s_dec = 0.0
        for s1 in (False, True):
            for s2 in (False, True):
                if label_of([s1, s2], hyps, ih) != tlab:
                    s_dec = max(s_dec, float(np.minimum(A[0][s1], A[1][s2]).max()))
        s_hyp = max(float(A[k][not tyes[k]].max()) for k in range(2))
        s_hyp = max(s_hyp, 0.0)
        s_cont = max(float((np.abs(v - vstar[h]) / U).max()) for h, (o, v, U) in zip(hyps, (grids[x] for x in hyps)))

        def at(idx):  # (label at Q -> 0, largest Q at which it is committed) for one state
            vv, uu = [], []
            for h in hyps:
                o, v, U = grids[h]
                ii = tuple(idx[n] for n in o)
                vv.append(v[ii])
                uu.append(U[ii])
            lab = label_of([x >= T for x in vv], hyps, ih)
            return lab, min(abs(x - T) / u for x, u in zip(vv, uu))

        lab_c, qc = at({n: 0 for n in cand})
        lab_f, qf = at(fix_idx)
        z2 = {}
        for n in cand:
            e = cand[n] - truth[n]
            M = np.transpose(R[n], (0, 2, 1)) @ R[n]
            z2[n] = float(max(e[s] @ np.linalg.solve(M[s], e[s]) for s in range(len(e))))
        used = {h: [n for n in grids[h][0]] for h in hyps}
        s_geo = max(float(np.sqrt(sum(z2[n] for n in used[h]))) for h in hyps)
        out.append({"id": im["id"], "machine": im["machine"], "concern": ck, "intent": intent, "truth": tlab,
                    "S_dec": s_dec, "S_hyp": s_hyp, "S_cont": s_cont, "S_geo": s_geo,
                    "S_coarse": qc if lab_c != tlab else 0.0, "S_fix": qf if lab_f != tlab else 0.0,
                    "coarse_label": lab_c, "fix_label": lab_f})
    # q0: the chain's own calibration, |v - v*| / spread at the coarse state, once per image and hypothesis
    q0 = {}
    for ck in L.CONCERNS:
        true = E.hyp_eval(im["truth"], 0.0, ck)
        for hk, (v, s) in E.hyp_eval(im["coarse"], rc, ck).items():
            if hk not in q0 and s > 0:
                q0[hk] = abs(v - true[hk][0]) / s
    return out, q0


# ---- parallel plumbing ----------------------------------------------------------------------------------------------
G = {}


def _score_job(i):
    im, cs = G["jobs"][i]
    return scores_for(im, cs, G["m"])


def _run_job(args):
    i, q = args
    im, ck, intent = G["runs"][i]
    mm = dict(G["m"])
    mm["ell"] = dict(G["m"]["ell"], q=max(q, 1e-9))  # bound_scale 0 would switch ceph to its worst-case bound
    r = X.run("agent_restart20", im, ck, intent, mm)
    return {k: r[k] for k in ("label", "cost", "zooms", "manual", "lm_err")}


def qcal(scores, alpha):
    return conformal_radius(scores, alpha) if len(scores) else float("inf")


def score_all(jobs, m, procs):
    G.update(jobs=jobs, m=m)
    with config.Pool(procs) as p:
        return p.map(_score_job, range(len(jobs)))


def run_all(runs, qs, m, procs):
    G.update(runs=runs, m=m)
    with config.Pool(procs) as p:
        return p.map(_run_job, list(enumerate(qs)))


CERTS = ("S_dec", "S_hyp", "S_cont", "S_geo")


def calibrate_all(cert_rows, cert_q0, alphas):
    """Q per certificate, concern and alpha from the calibration cases; q0 as the chain has it (alpha 0.1)."""
    Q = {}
    for c in CERTS + ("S_coarse", "S_fix"):
        for a in alphas:
            Q[(c, a)] = {ck: qcal([r[c] for r in cert_rows if r["concern"] == ck], a) for ck in L.CONCERNS}
    pooled = [v for d in cert_q0 for v in d.values()]
    for a in sorted(set(alphas) | {0.1}):
        Q[("q0", a)] = {ck: qcal(pooled, a) for ck in L.CONCERNS}
    return Q


def adv_rate(rows, Qd):
    return float(np.mean([r["S_dec"] > Qd[r["concern"]] for r in rows]))


def verdict(lab, truth):
    return lab if lab in ("undecided", "unfinished") else "correct" if lab == truth else "wrong"


def summarize_runs(rows, res):
    v = [verdict(r["label"], t["truth"]) for r, t in zip(res, rows)]
    n = len(v)
    auto = [r["manual"] == 0 for r in res]
    return {"correct": v.count("correct") / n, "wrong": v.count("wrong") / n,
            "wrong_auto": sum(x == "wrong" and a for x, a in zip(v, auto)) / n,
            "wrong_assisted": sum(x == "wrong" and not a for x, a in zip(v, auto)) / n,
            "assisted": 1 - float(np.mean(auto)),
            "undecided": (v.count("undecided") + v.count("unfinished")) / n,
            "cost": float(np.mean([r["cost"] for r in res])), "n": n}


def report_table(title, rows, Q, alphas, runs=None):
    print(f"\n{title}: {len(rows)} cases")
    print("  certificate        alpha   Q (chin_long / chin_short / underbite)   oracle-controller wrong   "
          "agent: correct  wrong  undecided  cost")
    for key in [("q0", 0.1)] + [(c, a) for a in alphas for c in ("q0",) + CERTS + ("S_coarse", "S_fix")
                                if (c, a) != ("q0", 0.1)]:
        if key not in Q:
            continue
        qd = Q[key]
        qs = " / ".join(f"{qd[ck]:6.2f}" for ck in L.CONCERNS)
        line = f"  {key[0]:16s} {key[1]:6.3f}   {qs}                 {100 * adv_rate(rows, qd):5.1f}%"
        if runs and key in runs:
            s = runs[key]
            line += (f"        {100 * s['correct']:5.1f}%  {100 * s['wrong']:5.1f}% (auto {100 * s['wrong_auto']:.1f}%, "
                     f"assisted {100 * s['wrong_assisted']:.1f}%)  {100 * s['undecided']:6.1f}%  {s['cost']:.2f}  "
                     f"clinician on {100 * s['assisted']:.0f}%")
        print(line)


# ---- settings -------------------------------------------------------------------------------------------------------
def check(a):
    ims = X.load("all")
    m = X.calibrate([im for im in ims if im["split"] == "valid"], 0.1)
    worst_v, ratios = 0.0, []
    for im in ims[:20]:
        lm3 = {k: np.asarray(v, float) for k, v in im["coarse"].items()}
        p = L.to_patient_frame(lm3)
        cand = {n: np.asarray(im["coarse"][n][1:], float)[None] for n in im["coarse"]}
        for k, (names, fn) in VM.items():
            mine = float(mtable(k, cand)[1].reshape(-1)[0])
            ref = L.MEASURES[k].fn(p)
            worst_v = max(worst_v, abs(mine - ref) / max(1.0, abs(ref)))
        cand, R, srcs, truth, rc = image_inputs(im, m)
        one = {n: cand[n][:1] for n in cand}
        Rone = {n: R[n][:1] for n in R}
        tabs = {mk: mtable(mk, one) for mk in VM}
        for ck in L.CONCERNS:
            for hk, (v, s) in E.hyp_eval(im["coarse"], rc, ck).items():
                _, vv, uu = hgrid(hk, one, Rone, tabs)
                ratios.append((abs(float(vv.reshape(-1)[0]) - v), float(uu.reshape(-1)[0]) / s))
    r = np.array(ratios)
    print(f"measures: worst relative difference {worst_v:.2e}")
    print(f"hypothesis value: worst |difference| {r[:, 0].max():.2e}; spread ours / ceph: min {r[:, 1].min():.4f}, "
          f"median {np.median(r[:, 1]):.4f}, max {r[:, 1].max():.4f}  (ceph's one-sided slopes are >= ours)")


def same(a):
    ims = X.load("all")
    pool = [im for im in ims if im["split"] in ("valid", "test")]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(pool))
    shape_ims = [pool[i] for i in perm[:100]]
    rest = [pool[i] for i in perm[100:]]
    m = X.calibrate(shape_ims, 0.1)
    cases = E.cases(rest, a.seed)  # every image with every complaint
    by_im = {}
    for im, ck, intent in cases:
        by_im.setdefault(im["id"], (im, []))[1].append((ck, intent))
    jobs = list(by_im.values())
    t0 = time.time()
    res = score_all(jobs, m, a.procs)
    print(f"scores: {len(jobs)} images in {time.time() - t0:.0f} s")
    rows = [r for out, _ in res for r in out]
    q0 = {jobs[k][0]["id"]: res[k][1] for k in range(len(jobs))}
    ids = [j[0]["id"] for j in jobs]
    alphas = [float(x) for x in a.alphas.split(",")]
    # canonical split: first half of `rest` calibrates, second half tests
    cert_ids, test_ids = set(ids[:100]), set(ids[100:])
    cert = [r for r in rows if r["id"] in cert_ids]
    test = [r for r in rows if r["id"] in test_ids]
    Q = calibrate_all(cert, [q0[i] for i in cert_ids], alphas)
    # the chain's own agent under each certificate's Q, on the test cases
    run_keys = [("q0", 0.1)] + [(c, x) for x in alphas for c in ("q0", "S_dec", "S_hyp", "S_geo")
                                if (c, x) != ("q0", 0.1)]
    case_of = {(im["id"], ck): (im, ck, intent) for im, ck, intent in cases}
    runs_in = [case_of[(r["id"], r["concern"])] for r in test]
    summ, raw = {}, {}
    for key in run_keys:
        qs = [Q[key][r["concern"]] for r in test]
        if not all(np.isfinite(qs)):
            continue
        t0 = time.time()
        out = run_all(runs_in, qs, m, a.procs)
        summ[key], raw["|".join(map(str, key))] = summarize_runs(test, out), out
        print(f"  agent under {key}: {time.time() - t0:.0f} s")
    report_table("same distribution, canonical split (100 calibration images x 3 complaints, 100 test x 3)",
                 test, Q, alphas, summ)
    # many random calibration/test splits of the 200 images: the oracle controller's wrong rate under each Q
    print(f"\n{a.splits} random splits of the 200 images into 100 calibration / 100 test (x 3 complaints each):")
    print("  certificate        alpha   mean oracle wrong   95th pct   splits with wrong > alpha")
    sr = np.random.default_rng(a.seed + 1)
    acc = {}
    for _ in range(a.splits):
        p = sr.permutation(len(ids))
        ci, ti = {ids[k] for k in p[:100]}, {ids[k] for k in p[100:]}
        c_rows = [r for r in rows if r["id"] in ci]
        t_rows = [r for r in rows if r["id"] in ti]
        Qs = calibrate_all(c_rows, [q0[i] for i in ci], alphas)
        for key, qd in Qs.items():
            acc.setdefault(key, []).append(adv_rate(t_rows, qd))
    for key in sorted(acc, key=lambda k: (k[1], k[0])):
        x = np.array(acc[key])
        print(f"  {key[0]:16s} {key[1]:6.3f}   {100 * x.mean():6.2f}%          {100 * np.percentile(x, 95):6.2f}%"
              f"     {100 * np.mean(x > key[1]):5.1f}%")
    (config.out_dir() / f"cert_decision_same_{a.tools}.json").write_text(json.dumps({
        "rows": rows, "q0": {str(k): v for k, v in q0.items()}, "cert_ids": sorted(cert_ids),
        "test_ids": sorted(test_ids), "Q": {"|".join(map(str, k)): v for k, v in Q.items()},
        "runs": {"|".join(map(str, k)): v for k, v in summ.items()}, "raw_runs": raw,
        "splits": {"|".join(map(str, k)): v for k, v in acc.items()}}))


def shift(a):
    ims = X.load("art")
    art = [im for im in ims if im["machine"] == "ART Plus"]
    shape_ims = [im for im in art if im["split"] == "test"]
    cal_ims = [im for im in art if im["split"] == "valid"] if a.cal == "A" else \
        [im for im in ims if im["machine"] != "ART Plus" and im["split"] == "valid"]  # B: 95 labelled new-machine images
    stream = [im for im in ims if im["machine"] != "ART Plus" and im["split"] != "valid"]
    m = X.calibrate(shape_ims, 0.1)
    alphas = [float(x) for x in a.alphas.split(",")]
    cal_cases = E.cases(cal_ims, a.seed)
    jobs_c = {}
    for im, ck, intent in cal_cases:
        jobs_c.setdefault(im["id"], (im, []))[1].append((ck, intent))
    res_c = score_all(list(jobs_c.values()), m, a.procs)
    cert = [r for out, _ in res_c for r in out]
    Q = calibrate_all(cert, [q for _, q in res_c], alphas)
    s_cases = E.cases(stream, a.seed, one=True)  # the same 539 cases and intents as `cephlink agent eval --setting shift`
    t0 = time.time()
    res_s = score_all([(im, [(ck, intent)]) for im, ck, intent in s_cases], m, a.procs)
    print(f"scores: {len(s_cases)} stream cases in {time.time() - t0:.0f} s")
    test = [out[0] for out, _ in res_s]
    run_keys = [("q0", 0.1)] + [(c, x) for x in alphas for c in ("q0", "S_dec", "S_hyp") if (c, x) != ("q0", 0.1)]
    summ, raw = {}, {}
    for key in run_keys:
        qs = [Q[key][r["concern"]] for r in test]
        if not all(np.isfinite(qs)):
            continue
        out = run_all(s_cases, qs, m, a.procs)
        summ[key], raw["|".join(map(str, key))] = summarize_runs(test, out), out
    report_table(f"shift: ART Plus tools, shapes from ART test (55), Q from {a.cal} valid ({len(cal_ims)} x 3), "
                 f"tools {a.tools}, stream of the six other machines", test, Q, alphas, summ)
    (config.out_dir() / f"cert_decision_shift_{a.cal}_{a.tools}.json").write_text(json.dumps({
        "cert": cert, "rows": test, "Q": {"|".join(map(str, k)): v for k, v in Q.items()},
        "runs": {"|".join(map(str, k)): v for k, v in summ.items()}, "raw_runs": raw}))


def add_args(ap):
    ap.add_argument("--setting", choices=("same", "shift", "check"), default="same",
                    help="check: compare the vectorized measures with cephlink.core on a few images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--alphas", default="0.1,0.05,0.02")
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--tools", choices=("all", "auto"), default="all",
                    help="auto: the reachable set has no clinician points; the guarantee is on autonomous commits")
    ap.add_argument("--cal", choices=("A", "B"), default="A", help="shift: calibrate Q on ART valid (A) or the six "
                    "new machines' valid images (B)")


def main(a):
    G["tools"] = a.tools
    {"check": check, "same": same, "shift": shift}[a.setting](a)

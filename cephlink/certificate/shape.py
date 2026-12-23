"""Learning the width shape of the decision certificate.

The certificate of cephlink/certificate/decision.py holds for ANY nested family of commit regions fixed before calibration: Theorem 1
only needs (i) commits at scale Q are monotone in Q, (ii) the family does not look at the calibration cases. So the
width W_h(sigma; theta) may be learned on a separate split (here: the 100 images that fit the radii) and Q calibrated
afterwards on the certificate split; validity is untouched, only the wrong/undecided frontier moves.

Family (realizable by the agent without touching its code: it only rescales the radii it is handed)
    W_h(sigma; theta)^2 = sum_i exp(2 phi[tool(sigma_i), i]) * |R_i^{sigma_i} grad_i h(sigma)|^2
    phi[t, i] = a_t + b_i + c_{t,i}   (t in coarse/zoom/restart; the clinician has one global a_junior)
Forms beyond it, scored at the oracle level only (the agent's bound would have to change): a floor
W^2 + c0^2 and a power W^gamma.

Search: CMA-ES on the shape split, objective = 1 - P(first committed state along coarse -> zoom/restart -> clinician
is correct), averaged over alpha in {0.05, 0.1}, Q re-calibrated inside the objective on the shape split itself.

  cephlink cert shape [--procs 8] [--iters1 40] [--iters2 60]
  -> outputs/cert_shape_same.json
"""
import json
import multiprocessing as mp
import time

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.certificate.decision import X, E, L, T, SRC, GATE, VM, mtable, hgrid, _place, label_of
from cephlink.core.bounds import conformal_radius

LMS = sorted({n for k in VM for n in VM[k][0]})
LIDX = {n: i for i, n in enumerate(LMS)}
NT = len(SRC)  # coarse, zoom, restart, junior
OUT = config.out_dir()


# ---- cache: per image, per hypothesis, v and the per-landmark variance terms over every state ----------------------
def hterms(hk, cand, R, tabs):
    order = C.hyp_names(hk)
    ev = L.HYPOTHESES[hk].evidence
    shp = [len(cand[n]) for n in order]
    v = np.zeros(shp)
    g = {n: np.zeros(shp + [2]) for n in order}
    for mk, d in ev:
        names, val, grad = tabs[mk]
        w = d / (len(ev) * L.MEASURES[mk].sd)
        v = v + w * (_place(val, names, order) - L.MEASURES[mk].mean)
        for j, n in enumerate(names):
            g[n] = g[n] + w * _place(grad[..., j, :], names, order, trailing=1)
    terms = []
    for n in order:
        Rn = _place(R[n], [n], order, trailing=2)
        terms.append(((Rn @ g[n][..., None])[..., 0] ** 2).sum(-1).astype(np.float32))
    return order, v, terms


def cache_image(im, cases_here, m):
    cand, R, srcs, truth, rc = C.image_inputs(im, m)
    hk_need = sorted({h for ck, _ in cases_here for h in L.CONCERNS[ck].hypotheses})
    mk_need = {mk for hk in hk_need for mk, _ in L.HYPOTHESES[hk].evidence}
    tabs = {mk: mtable(mk, cand) for mk in mk_need}
    ttabs = {mk: mtable(mk, truth) for mk in mk_need}
    one = {n: R[n][:1] for n in R}
    Hs = {}
    for hk in hk_need:
        order, v, terms = hterms(hk, cand, R, tabs)
        Hs[hk] = (order, v, terms, float(hgrid(hk, truth, one, ttabs)[1].reshape(-1)[0]))
    fix = {n: (srcs[n].index("restart") if X.rmax(rc[n]) > GATE and "restart" in srcs[n] else min(1, len(srcs[n]) - 1))
           for n in cand}
    return {"id": im["id"], "machine": im["machine"], "H": Hs,
            "tid": {n: np.array([SRC.index(s) for s in srcs[n]]) for n in cand}, "fix": fix,
            "jun": {n: srcs[n].index("junior") if "junior" in srcs[n] else fix[n] for n in cand},
            "nauto": {n: sum(s != "junior" for s in srcs[n]) for n in cand},
            "cases": [(ck, intent[ck]) for ck, intent in cases_here]}


def _factor(g, c, auto):
    """A[k][side]: over the shared landmarks' states, the best margin of hypothesis k with its value on `side`."""
    (o1, a1, s1), (o2, a2, s2) = [(x[0], x[2], x[3]) for x in g]
    shared = [n for n in o1 if n in o2]
    A = []
    for o, a, side in ((o1, a1, s1), (o2, a2, s2)):
        if auto:
            sl = tuple(slice(0, c["nauto"][n]) for n in o)
            a, side = a[sl], side[sl]
        priv = tuple(k for k, n in enumerate(o) if n not in shared)
        keep = [n for n in o if n in shared]
        perm = [keep.index(n) for n in shared]
        As = []
        for s in (False, True):
            x = np.where(side == s, a, -np.inf)
            x = x.max(axis=priv) if priv else x
            As.append(np.transpose(x, perm))
        A.append(As)
    return A


def eval_image(c, P):
    phi = P["phi"]
    floor2, gamma = float(P.get("c0", 0.0)) ** 2, float(P.get("gamma", 1.0))
    W = {}
    for hk, (order, v, terms, vstar) in c["H"].items():
        u2 = np.full(v.shape, floor2)
        for k, n in enumerate(order):
            sh = [1] * len(order)
            sh[k] = -1
            u2 = u2 + np.exp(2 * phi[c["tid"][n], LIDX[n]]).reshape(sh) * terms[k]
        wd = np.sqrt(u2) if gamma == 1.0 else u2 ** (gamma / 2)
        W[hk] = (order, v, np.abs(v - T) / wd, v >= T, vstar)
    out = []
    for ck, ih in c["cases"]:
        hyps = list(L.CONCERNS[ck].hypotheses)
        g = [W[h] for h in hyps]
        tlab = label_of([x[4] >= T for x in g], hyps, ih)
        pairs = [(s1, s2) for s1 in (False, True) for s2 in (False, True)]
        wrong = [p for p in pairs if label_of(list(p), hyps, ih) != tlab]
        good = [p for p in pairs if p not in wrong]
        r = {}
        for mode in ("all", "auto"):
            A = _factor(g, c, mode == "auto")
            best = {p: float(np.minimum(A[0][p[0]], A[1][p[1]]).max()) for p in pairs}
            r["S_dec_" + mode] = max([best[p] for p in wrong] + [0.0])
            r["S_good_" + mode] = max([best[p] for p in good] + [0.0])
        for nm, idx in (("coarse", {n: 0 for n in c["tid"]}), ("fix", c["fix"]), ("jun", c["jun"])):
            ii = [tuple(idx[n] for n in x[0]) for x in g]
            r["m_" + nm] = float(min(x[2][i] for x, i in zip(g, ii)))
            r["ok_" + nm] = label_of([bool(x[3][i]) for x, i in zip(g, ii)], hyps, ih) == tlab
        out.append(r)
    return out


# ---- a farm of workers that keep their images' caches -----------------------------------------------------------------
def _worker(conn, jobs, m):
    C.G["tools"] = "all"
    caches = [cache_image(im, cs, m) for im, cs in jobs]
    conn.send([(cc["id"], cc["machine"], ck) for cc in caches for ck, _ in cc["cases"]])
    while True:
        P = conn.recv()
        if P is None:
            break
        conn.send([r for cc in caches for r in eval_image(cc, P)])


class Farm:
    KEYS = ("S_dec_all", "S_dec_auto", "S_good_all", "S_good_auto", "m_coarse", "ok_coarse", "m_fix", "ok_fix",
            "m_jun", "ok_jun")

    def __init__(self, jobs, m, procs):
        self.conns, self.ps = [], []
        for k in range(procs):
            a, b = mp.Pipe()
            p = mp.Process(target=_worker, args=(b, jobs[k::procs], m), daemon=True)
            p.start()
            self.conns.append(a)
            self.ps.append(p)
        meta = [x for a in self.conns for x in a.recv()]
        self.ids = np.array([x[0] for x in meta])
        self.machine = np.array([x[1] for x in meta])
        self.concern = np.array([x[2] for x in meta])
        self.n_evals = 0

    def __call__(self, P):
        for a in self.conns:
            a.send(P)
        rows = [r for a in self.conns for r in a.recv()]
        self.n_evals += 1
        return {k: np.array([r[k] for r in rows]) for k in self.KEYS}

    def close(self):
        for a in self.conns:
            a.send(None)
        for p in self.ps:
            p.join()


# ---- parameters, objective, CMA-ES ----------------------------------------------------------------------------------
NL = len(LMS)


def unpack(x, stage):
    """x -> phi[4, 13]. Stage 1: 3 tool offsets (zoom, restart, junior; coarse = 0) + 13 landmark offsets.
    Stage 2: + 39 tool-by-landmark interactions for coarse/zoom/restart."""
    x = np.asarray(x, float)
    phi = np.zeros((NT, NL))
    phi[:3] = np.r_[0.0, x[0], x[1]][:, None] + x[3:3 + NL][None, :]
    phi[3] = x[2]
    if stage == 2:
        phi[:3] += x[3 + NL:3 + NL + 3 * NL].reshape(3, NL)
    return phi


def dim(stage):
    return 3 + NL + (3 * NL if stage == 2 else 0)


def qcal_by(concern, S, mask, alpha):
    q = np.full(len(S), np.inf)
    for ck in L.CONCERNS:
        sel = mask & (concern == ck)
        q[concern == ck] = conformal_radius(S[sel], alpha)
    return q


def outcome(D, q):
    """First committed state along coarse -> fix (zoom / restart) -> clinician: correct, wrong, undecided."""
    cc, cf, cj = D["m_coarse"] >= q, D["m_fix"] >= q, D["m_jun"] >= q
    ok = np.where(cc, D["ok_coarse"], np.where(cf, D["ok_fix"], np.where(cj, D["ok_jun"], False)))
    dec = cc | cf | cj
    return {"correct": ok.mean(), "wrong": (dec & ~ok).mean(), "undecided": (~dec).mean(),
            "coarse_undecided": (~cc).mean(), "clinician": (~cc & ~cf).mean()}


def proxy(D, concern, cal_mask, ev_mask, alpha, mode="all"):
    q = qcal_by(concern, D["S_dec_" + mode], cal_mask, alpha)
    sub = {k: v[ev_mask] for k, v in D.items()}
    o = outcome(sub, q[ev_mask])
    o["oracle_wrong"] = float((D["S_dec_" + mode][ev_mask] > q[ev_mask]).mean())
    o["oracle_undecided"] = float((D["S_good_" + mode][ev_mask] < q[ev_mask]).mean())
    o["Q"] = {ck: float(q[concern == ck][0]) for ck in L.CONCERNS}
    return o


def cmaes(f, x0, sigma0, iters, popsize=None, seed=0, log=None):
    """Plain CMA-ES (Hansen 2016 tutorial defaults), minimization."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    lam = popsize or 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, sig = np.array(x0, float), sigma0
    pc, ps, Cm = np.zeros(n), np.zeros(n), np.eye(n)
    best = (f(m), m.copy())
    hist = [(0, best[0], best[0])]
    for it in range(1, iters + 1):
        d2, B = np.linalg.eigh(Cm)
        Dg = np.sqrt(np.maximum(d2, 1e-20))
        z = rng.standard_normal((lam, n))
        y = z @ (B * Dg).T
        xs = m + sig * y
        fs = np.array([f(x) for x in xs])
        idx = np.argsort(fs)
        if fs[idx[0]] < best[0]:
            best = (fs[idx[0]], xs[idx[0]].copy())
        yw = (w[:, None] * y[idx[:mu]]).sum(0)
        m = m + sig * yw
        Cinvh = B @ np.diag(1 / Dg) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (Cinvh @ yw)
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * it)) / chiN < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        Cm = (1 - c1 - cmu) * Cm + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * Cm) + \
            cmu * (w[:, None, None] * np.einsum("ki,kj->kij", y[idx[:mu]], y[idx[:mu]])).sum(0)
        sig *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        hist.append((it, float(fs[idx[0]]), float(best[0])))
        if log:
            log(it, fs[idx[0]], best[0], sig)
    return best[1], best[0], hist


# ---- agent with rescaled radii (the gate keeps the unscaled coarse radius, so the policy's reach is unchanged) ----
def run_scaled(im, ck, intent, m, phi, q):
    b, sh = m["base"], m["ell"]
    rc0, rz0 = sh["rc"](im), sh["rz"](im)

    def mul(t, n):
        return float(np.exp(phi[t, LIDX[n]])) if n in LIDX else 1.0
    rc = {n: mul(0, n) * np.asarray(r) for n, r in rc0.items()}
    rz = {n: mul(1, n) * np.asarray(r) for n, r in rz0.items()}
    zq = {n: mul(2, n) * v for n, v in m["zq_ell"].items()}
    rman = b["r_manual"] * float(np.exp(phi[3, 0]))
    site = X.RestartSite(im, intent, rz, rman, rc0, 20.0, zq)
    c, res = X.consult(dict(im["coarse"]), rc, ck, site,
                       X.DiagnosisOnly(floor=sh["floor"], max_independent=0, max_refine=1), max(q, 1e-9), False)
    counts, cost = c.cost()
    return {"label": X.label(c, ck) if res["status"] == "committed" else "unfinished", "cost": cost,
            "zooms": counts.get("refine_landmark", 0), "manual": sum(1 for k, _ in site.moves if k == "clinician")}


R = {}


def _run_job(i):
    im, ck, intent, phi, q = R["jobs"][i]
    return run_scaled(im, ck, intent, R["m"], phi, q)


def run_agent(jobs, m, procs):
    R.update(jobs=jobs, m=m)
    with config.Pool(procs) as p:
        return p.map(_run_job, range(len(jobs)), chunksize=4)


# ---- the experiment -------------------------------------------------------------------------------------------------
def same(a):
    C.G["tools"] = "all"
    ims = X.load("all")
    pool = [im for im in ims if im["split"] in ("valid", "test")]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(pool))
    shape_ims = [pool[i] for i in perm[:100]]
    rest = [pool[i] for i in perm[100:]]
    m = X.calibrate(shape_ims, 0.1)
    cases_rest = E.cases(rest, a.seed)  # exactly cephlink/certificate/decision.py same's cases
    cases_shape = E.cases(shape_ims, a.seed + 7)
    by_im = {}
    for im, ck, intent in cases_rest + cases_shape:
        by_im.setdefault(im["id"], (im, []))[1].append((ck, intent))
    ids_rest = []
    for im, _, _ in cases_rest:
        if im["id"] not in ids_rest:
            ids_rest.append(im["id"])
    cert_ids, test_ids, shape_ids = set(ids_rest[:100]), set(ids_rest[100:]), {im["id"] for im in shape_ims}
    t0 = time.time()
    farm = Farm(list(by_im.values()), m, a.procs)
    print(f"caches: {len(by_im)} images, {len(farm.ids)} cases in {time.time() - t0:.0f} s", flush=True)
    msk = {k: np.isin(farm.ids, list(s)) for k, s in (("shape", shape_ids), ("cert", cert_ids), ("test", test_ids))}
    con = farm.concern
    phi0 = unpack(np.zeros(dim(1)), 1)
    t0 = time.time()
    D0 = farm({"phi": phi0})
    print(f"one evaluation: {time.time() - t0:.2f} s", flush=True)
    # sanity: theta = 0 reproduces cert_decision's S_dec on the certificate/test images
    old = json.loads((OUT / "cert_decision_same_all.json").read_text())["rows"]
    ref = {(r["id"], r["concern"]): r["S_dec"] for r in old}
    diff = max(abs(ref[(i, ck)] - s) for i, ck, s in zip(farm.ids, con, D0["S_dec_all"]) if (i, ck) in ref)
    print(f"sanity: max |S_dec - cert_decision S_dec| = {diff:.2e}", flush=True)
    alphas_obj = tuple(float(x) for x in a.obj_alphas.split(","))
    # cross-fitting inside the shape split: Q from one half of its images, the objective on the other, both ways
    sids = np.array(sorted(shape_ids))
    hr = np.random.default_rng(a.seed + 5).permutation(len(sids))
    halves = [np.isin(farm.ids, sids[hr[:len(sids) // 2]]), np.isin(farm.ids, sids[hr[len(sids) // 2:]])]
    folds = [(halves[0], halves[1]), (halves[1], halves[0])] if a.crossfit else [(msk["shape"], msk["shape"])]

    def J(x, stage, lam=0.0):
        D = farm({"phi": unpack(x, stage)})
        v = 0.0
        for al in alphas_obj:
            for cm_, em_ in folds:
                o = proxy(D, con, cm_, em_, al)
                # cost_w: price of a clinician call (the share of cases that no tool state commits)
                v += (1 - o["correct"] + a.cost_w * o["clinician"]) / (len(alphas_obj) * len(folds))
        if stage == 1:
            v += a.lam1 * float((np.asarray(x) ** 2).mean())
        if stage == 2:
            v += lam * float((np.asarray(x[3 + NL:]) ** 2).mean())
        return v

    def logger(tag):
        def f(it, fb, best, sig):
            if it % 5 == 0:
                print(f"  [{tag}] iter {it}: gen best {fb:.4f}, best {best:.4f}, sigma {sig:.3f}", flush=True)
        return f

    t0 = time.time()
    x1, f1, h1 = cmaes(lambda x: J(x, 1), np.zeros(dim(1)), 0.3, a.iters1, seed=a.seed, log=logger("stage 1"))
    print(f"stage 1: J {J(np.zeros(dim(1)), 1):.4f} -> {f1:.4f} in {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    x2i = np.r_[x1, np.zeros(3 * NL)]
    x2, f2, h2 = cmaes(lambda x: J(x, 2, a.lam), x2i, 0.15, a.iters2, seed=a.seed + 1, log=logger("stage 2"))
    print(f"stage 2: -> {f2:.4f} in {time.time() - t0:.0f} s", flush=True)
    thetas = {"theta0": phi0, "stage1": unpack(x1, 1), "stage2": unpack(x2, 2)}
    Ds = {k: farm({"phi": v}) for k, v in thetas.items()}
    # frontier on the test images, Q from the certificate images
    alphas = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
    front = {}
    for k, D in Ds.items():
        for mode in ("all", "auto"):
            front[f"{k}|{mode}"] = [dict(alpha=al, **proxy(D, con, msk["cert"], msk["test"], al, mode)) for al in alphas]
    print("\nproxy frontier on test (Q from cert): alpha, correct / wrong / undecided, oracle wrong / undecided")
    for key, rows in front.items():
        print(" ", key)
        for r in rows:
            print(f"    {r['alpha']:.3f}  {100 * r['correct']:5.1f} / {100 * r['wrong']:4.1f} / {100 * r['undecided']:5.1f}"
                  f"   oracle {100 * r['oracle_wrong']:4.1f} / {100 * r['oracle_undecided']:5.1f}")
    # validity under random cert/test splits of the 200 images, learned shape
    ids_r = np.array(ids_rest)
    sr = np.random.default_rng(a.seed + 1)
    splits = {}
    for k in ("theta0", "stage2"):
        D = Ds[k]
        acc = {al: [] for al in (0.02, 0.05, 0.1, 0.2)}
        for _ in range(a.splits):
            p = sr.permutation(len(ids_r))
            cm, tm = np.isin(farm.ids, ids_r[p[:100]]), np.isin(farm.ids, ids_r[p[100:]])
            for al in acc:
                q = qcal_by(con, D["S_dec_all"], cm, al)
                acc[al].append(float((D["S_dec_all"][tm] > q[tm]).mean()))
        splits[k] = {str(al): [float(np.mean(v)), float(np.percentile(v, 95))] for al, v in acc.items()}
        print(f"  splits {k}: " + ", ".join(f"alpha {al}: mean {100 * v[0]:.2f}%" for al, v in splits[k].items()))
    # other forms at the oracle/proxy level: floor c0 and power gamma, around the stage-2 shape
    forms = []
    for gamma in (0.5, 0.75, 1.0, 1.25, 1.5)[:a.forms_n]:
        for c0 in (0.0, 0.05, 0.1, 0.2, 0.4)[:a.forms_n]:
            D = farm({"phi": thetas["stage2"], "c0": c0, "gamma": gamma})
            for al in (0.05, 0.1):
                sh_ = proxy(D, con, msk["shape"], msk["shape"], al)
                te = proxy(D, con, msk["cert"], msk["test"], al)
                forms.append({"gamma": gamma, "c0": c0, "alpha": al, "shape_correct": sh_["correct"],
                              "test_correct": te["correct"], "test_wrong": te["wrong"],
                              "test_undecided": te["undecided"], "test_oracle_wrong": te["oracle_wrong"]})
    # landscape: clinician and zoom offsets on top of stage 1 (2D slices for the figures)
    land = []
    for aj in np.linspace(-1.5, 1.5, a.land_n):
        for az in np.linspace(-1.5, 1.5, a.land_n):
            x = x1.copy()
            x[2], x[0] = x1[2] + aj, x1[0] + az
            D = farm({"phi": unpack(x, 1)})
            sh_ = proxy(D, con, msk["shape"], msk["shape"], 0.05)
            te = proxy(D, con, msk["cert"], msk["test"], 0.05)
            land.append({"d_junior": float(aj), "d_zoom": float(az), "shape_correct": sh_["correct"],
                         "test_correct": te["correct"], "test_undecided": te["undecided"], "test_wrong": te["wrong"]})
    farm.close()
    # the real agent on the test cases, Q from cert, for each shape and alpha (plus the chain's q0 reference)
    case_of = {(im["id"], ck): (im, ck, intent) for im, ck, intent in cases_rest}
    test_keys = [(i, ck) for i, ck in zip(farm.ids, con) if i in test_ids]
    old_truth = {(r["id"], r["concern"]): r["truth"] for r in old}
    agent = {}
    for k in ("theta0", "stage1", "stage2"):
        for al in a.agent_alphas:
            q = qcal_by(con, Ds[k]["S_dec_all"], msk["cert"], al)
            qd = {ck: float(q[con == ck][0]) for ck in L.CONCERNS}
            if not all(np.isfinite(list(qd.values()))):
                continue
            jobs = [case_of[key] + (thetas[k], qd[key[1]]) for key in test_keys]
            t0 = time.time()
            res = run_agent(jobs, m, a.procs)
            v = [C.verdict(r["label"], old_truth[key]) for r, key in zip(res, test_keys)]
            agent[f"{k}|{al}"] = {"Q": qd, "correct": v.count("correct") / len(v), "wrong": v.count("wrong") / len(v),
                                  "undecided": (v.count("undecided") + v.count("unfinished")) / len(v),
                                  "wrong_auto": sum(x == "wrong" and r["manual"] == 0 for x, r in zip(v, res)) / len(v),
                                  "cost": float(np.mean([r["cost"] for r in res])),
                                  "assisted": float(np.mean([r["manual"] > 0 for r in res]))}
            s = agent[f"{k}|{al}"]
            print(f"  agent {k} alpha {al}: correct {100 * s['correct']:.1f}  wrong {100 * s['wrong']:.1f} "
                  f"(auto {100 * s['wrong_auto']:.1f})  undecided {100 * s['undecided']:.1f}  cost {s['cost']:.2f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    (OUT / f"cert_shape_same{a.tag}.json").write_text(json.dumps({
        "landmarks": LMS, "tools": list(SRC), "x1": x1.tolist(), "x2": x2.tolist(),
        "thetas": {k: v.tolist() for k, v in thetas.items()}, "hist1": h1, "hist2": h2,
        "front": front, "splits": splits, "forms": forms, "land": land, "agent": agent,
        "per_case": {k: {kk: vv.tolist() for kk, vv in D.items()} for k, D in Ds.items()},
        "ids": farm.ids.tolist(), "concern": con.tolist(), "machine": farm.machine.tolist(),
        "split": ["shape" if s else "cert" if c else "test" for s, c in zip(msk["shape"], msk["cert"])]}))


def add_args(ap):
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--iters1", type=int, default=40)
    ap.add_argument("--iters2", type=int, default=60)
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--land_n", type=int, default=13)
    ap.add_argument("--forms_n", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cost_w", type=float, default=0.0)
    ap.add_argument("--obj_alphas", default="0.05,0.1")
    ap.add_argument("--crossfit", action="store_true")
    ap.add_argument("--lam1", type=float, default=0.0)
    ap.add_argument("--agent_alphas", type=lambda s: [float(x) for x in s.split(",")], default="0.02,0.05,0.1,0.2")


def main(a):
    same(a)

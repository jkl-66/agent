"""Site memory for the decision certificate: online (ACI-style) recalibration under scanner shift.

Why it is sound for any controller. Every tool's answer is fixed per case, so one audited case (truth landmarks
from a senior reader) reveals the WHOLE score S_dec,t = max over the reachable wrong states, whatever the controller
did on that case (full-information feedback, no bandit problem). Lemma 2 gives, case by case and for any controller
that may read Q_t:  1{commit_t and wrong_t} <= err_t := 1{S_dec,t > Q_t}.  With the update
    psi_{t+1} = psi_t + eta * (Z_t / p) * (err_t - alpha),   Q_t = max(0, Q_A[concern] + psi_t[site])
(Z_t ~ Bernoulli(p) = the case is audited), ACI's argument (Gibbs & Candes 2021) gives for p = 1 and ANY sequence of
cases (drift, adversarial order):   (1/T) sum_t 1{commit_t and wrong_t} <= (1/T) sum_t err_t <= alpha + (B + eta)/(eta T)
with B = max S; per site with site memory. With p < 1 the same holds in expectation, up to O(1/(p sqrt T)).

  cephlink cert online [--procs 8] [--perms 200]
  -> outputs/cert_online.json
"""
import json
import time

import numpy as np

from cephlink import config
from cephlink.certificate import decision as C
from cephlink.certificate.decision import X, E, L
from cephlink.core.bounds import conformal_radius

OUT = config.out_dir()


def tracker(S, con, site, QA, order, alpha, eta, p=1.0, per_site=True, warm=True, rng=None):
    """Q_t along `order`; returns Q (in stream index), err, audited."""
    psi, pooled = {}, 0.0
    Q, err, aud = np.zeros(len(S)), np.zeros(len(S), bool), np.zeros(len(S), bool)
    for i in order:
        key = site[i] if per_site else "_"
        if key not in psi:
            psi[key] = pooled if warm else 0.0
        Q[i] = max(0.0, QA[con[i]] + psi[key])
        err[i] = S[i] > Q[i]
        z = rng.random() < p if p < 1 else True
        aud[i] = z
        if z:
            g = eta * (float(err[i]) - alpha) / p
            psi[key] += g
            pooled += g / (len(psi) if per_site else 1)  # a slow pooled memory for warm starts of new sites
    return Q, err, aud


def site_blocked(site, rng):
    ms = sorted(set(site))
    rng.shuffle(ms)
    return np.concatenate([rng.permutation(np.where(site == mm)[0]) for mm in ms])


G = {}


def _job(args):
    k, q = args
    im, ck, intent = G["cases"][k]
    mm = dict(G["m"])
    mm["ell"] = dict(G["m"]["ell"], q=max(float(q), 1e-9))
    r = X.run("agent_restart20", im, ck, intent, mm)
    return {k2: r[k2] for k2 in ("label", "cost", "manual")}


def main(a):
    A = json.loads((OUT / "cert_decision_shift_A_auto.json").read_text())
    B = json.loads((OUT / "cert_decision_shift_B_auto.json").read_text())
    rows = A["rows"]
    S = np.array([r["S_dec"] for r in rows])
    con = np.array([r["concern"] for r in rows])
    site = np.array([r["machine"] for r in rows])
    n = len(rows)
    out = {"machines": sorted(set(site)), "n": n, "alpha": {}, "site_counts": {m: int((site == m).sum()) for m in set(site)}}
    for alpha in a.alphas:
        QA = {ck: conformal_radius([r["S_dec"] for r in A["cert"] if r["concern"] == ck], alpha) for ck in L.CONCERNS}
        QB = {ck: conformal_radius([r["S_dec"] for r in B["cert"] if r["concern"] == ck], alpha) for ck in L.CONCERNS}
        Bmax = float(S.max())
        res = {"QA": QA, "QB": QB, "B": Bmax, "fixed_A": float(np.mean([S[i] > QA[con[i]] for i in range(n)])),
               "fixed_B": float(np.mean([S[i] > QB[con[i]] for i in range(n)])), "methods": {}}
        rng = np.random.default_rng(a.seed)
        orders = {"random": [rng.permutation(n) for _ in range(a.perms)],
                  "site_blocked": [site_blocked(site, rng) for _ in range(a.perms)]}
        methods = {}
        for eta in a.etas:
            methods[f"pooled|eta{eta}"] = dict(eta=eta, per_site=False)
            methods[f"site|eta{eta}"] = dict(eta=eta, per_site=True)
        for p in a.budgets:
            methods[f"site|eta{a.eta_main}|p{p}"] = dict(eta=a.eta_main, per_site=True, p=p)
        for name, kw in methods.items():
            for oname, ords in orders.items():
                tot, worst, Qmean, curve, labels = [], [], [], np.zeros(n), []
                for o in ords:
                    Q, err, aud = tracker(S, con, site, QA, o, alpha, rng=rng, **kw)
                    tot.append(err.mean())
                    worst.append(max(err[site == mm].mean() for mm in set(site)))
                    Qmean.append(float(np.mean(Q - np.array([QA[c] for c in con]))))
                    curve += np.cumsum(err[o]) / np.arange(1, n + 1)
                    labels.append(aud.mean())
                res["methods"][f"{name}|{oname}"] = {
                    "mean_err": float(np.mean(tot)), "p95_err": float(np.percentile(tot, 95)),
                    "mean_worst_site": float(np.mean(worst)), "Q_minus_QA": float(np.mean(Qmean)),
                    "labels_per_case": float(np.mean(labels)), "running_err": (curve / len(ords)).tolist()}
        out["alpha"][str(alpha)] = res
        print(f"\nalpha {alpha}: fixed A {100 * res['fixed_A']:.1f}%, fixed B {100 * res['fixed_B']:.1f}%, "
              f"B = {Bmax:.2f}", flush=True)
        for k, v in res["methods"].items():
            print(f"  {k:34s} wrong-bound rate {100 * v['mean_err']:5.2f}% (p95 {100 * v['p95_err']:5.2f}%), worst site "
                  f"{100 * v['mean_worst_site']:5.2f}%, Q-QA {v['Q_minus_QA']:+.2f}, labels/case {v['labels_per_case']:.2f}")
    # the real agent along one random order and one site-blocked order, alpha = a.agent_alpha
    alpha = a.agent_alpha
    QA = out["alpha"][str(alpha)]["QA"]
    QB = out["alpha"][str(alpha)]["QB"]
    ims = X.load("art")
    art = [im for im in ims if im["machine"] == "ART Plus"]
    m = X.calibrate([im for im in art if im["split"] == "test"], 0.1)
    stream = [im for im in ims if im["machine"] != "ART Plus" and im["split"] != "valid"]
    cases = E.cases(stream, 0, one=True)
    assert [im["id"] for im, _, _ in cases] == [r["id"] for r in rows]
    G.update(cases=cases, m=m)
    rng = np.random.default_rng(a.seed + 99)
    agent = {}
    for oname, o in (("random", rng.permutation(n)), ("site_blocked", site_blocked(site, rng))):
        runs = {"fixed_A": np.array([QA[c] for c in con]), "fixed_B": np.array([QB[c] for c in con])}
        for name, kw in (("pooled", dict(eta=a.eta_main, per_site=False)), ("site", dict(eta=a.eta_main, per_site=True)),
                         (f"site_p{a.budgets[-1]}", dict(eta=a.eta_main, per_site=True, p=a.budgets[-1]))):
            runs[name] = tracker(S, con, site, QA, o, alpha, rng=rng, **kw)[0]
        for name, Q in runs.items():
            t0 = time.time()
            with config.Pool(a.procs) as pool:
                res = pool.map(_job, list(enumerate(Q)), chunksize=4)
            v = np.array([C.verdict(r["label"], row["truth"]) for r, row in zip(res, rows)])
            vo = v[o]
            agent[f"{name}|{oname}"] = {
                "correct": float((v == "correct").mean()), "wrong": float((v == "wrong").mean()),
                "undecided": float(np.isin(v, ("undecided", "unfinished")).mean()),
                "wrong_auto": float(np.mean([(x == "wrong") and r["manual"] == 0 for x, r in zip(v, res)])),
                "cost": float(np.mean([r["cost"] for r in res])),
                "per_site": {mm: {"wrong": float((v[site == mm] == "wrong").mean()),
                                  "undecided": float(np.isin(v[site == mm], ("undecided", "unfinished")).mean())}
                             for mm in sorted(set(site))},
                "running_wrong": (np.cumsum(vo == "wrong") / np.arange(1, n + 1)).tolist(),
                "running_undecided": (np.cumsum(np.isin(vo, ("undecided", "unfinished"))) / np.arange(1, n + 1)).tolist(),
                "Q_path": (Q[o] - np.array([QA[c] for c in con[o]])).tolist(), "site_path": site[o].tolist()}
            s = agent[f"{name}|{oname}"]
            print(f"  agent {name:12s} {oname:12s}: correct {100 * s['correct']:.1f}  wrong {100 * s['wrong']:.1f} "
                  f"(auto {100 * s['wrong_auto']:.1f})  undecided {100 * s['undecided']:.1f}  cost {s['cost']:.2f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    out["agent"] = agent
    out["agent_alpha"] = alpha
    (OUT / "cert_online.json").write_text(json.dumps(out))


def add_args(ap):
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--alphas", type=lambda s: [float(x) for x in s.split(",")], default="0.05,0.1")
    ap.add_argument("--etas", type=lambda s: [float(x) for x in s.split(",")], default="0.02,0.05,0.1,0.2,0.5")
    ap.add_argument("--eta_main", type=float, default=0.1)
    ap.add_argument("--budgets", type=lambda s: [float(x) for x in s.split(",")], default="1,0.5,0.25")
    ap.add_argument("--agent_alpha", type=float, default=0.05)

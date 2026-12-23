"""Closed-loop operator policy by fitted Q-iteration on the cached counterfactual outputs.

Why: cephlink/operators/policy.py's pi_theta was a static ranking imitating a clairvoyant teacher that peeks at the outcomes of the
calls. Here the problem is an MDP (active feature acquisition with a certified stop):
  state   s_t = case + revealed operator outputs, summarised by: current search margin / Q, its last change, steps,
                cost so far, whether a clinician was already called, per landmark how many sources are revealed and how
                far the revealed candidates disagree (in units of the coarse radius) -- information only known AFTER
                calls, which a static list cannot use
  action  reveal one unrevealed operator (zoom / restart / doctor on a landmark), or STOP (hand to the clinician)
  commit  automatic: `search` after every reveal; the certificate (S_dec quantile Q) decides, never the policy
  reward  -cost per call (doctor 3 first, 1 after; +1 if the patient must be asked); terminal 0 if the commit is right,
          -lambda_w if wrong, -lambda_u if the case ends undecided.  Q(s, STOP) = -lambda_u exactly.
Every operator output is cached per case, so the environment is an exact offline simulator (no model of outcomes).
Learning: fitted Q-iteration (Ernst et al. 2005) with gradient-boosted trees; data from random, heuristic and static-
ranking behaviour (with Gumbel noise), plus one round of epsilon-greedy on the first fit. Sweeping lambda_u gives the
cost / undecided frontier (replaces the static list's tau). P(commit and wrong) <= alpha holds for every policy here,
because S_dec covers any controller that commits only through `search`.
Same split, same Q (S_dec, alpha 5%), same cost table as cephlink/operators/policy.py --setting same.
  cephlink ops rl [--procs 6]   (after cephlink ops train)  -> outputs/op_rl_same.json
"""
import json
import pickle
import time

import numpy as np

from cephlink import config
from cephlink.operators import policy as P
from cephlink.operators.policy import C, X

W = P.W
AL = "0.05"
H = 40  # every operator of a case can be revealed (15 in the first run cut long cases short)
LAMS = (8.0, 32.0, 128.0)
LAM0 = 32.0  # the fit used for the epsilon-greedy round
LAM_W = 2.0  # lambda_w = LAM_W * lambda_u


def setup(im, ck, intent):
    q = W["Q"][AL][ck]
    g = P.grids(im, ck, intent)
    cand = C.image_inputs(im, W["m"])[0]
    ops = P.op_list(g)
    return dict(g=g, q=max(q, 1e-3), ops=ops, F0=P.features(g, ck, q).astype(np.float32),
                cand={n: np.asarray(cand[n], float) for n in g["order"]},
                rad={n: float(X.rmax(g["rc"][n])) for n in g["order"]})


def search(E, allowed):
    g, q = E["g"], E["q"]
    sub = g["A"][np.ix_(*allowed)]
    k = int(np.argmax(sub))
    best = float(sub.reshape(-1)[k])
    if best <= q:
        return best, None, 0.0
    st = np.unravel_index(k, sub.shape)
    c = int(g["code"][tuple(allowed[j][st[j]] for j in range(len(st)))])
    return best, g["names"][c], (1.0 if c == 3 else 0.0)


def feats(E, S):
    order, q = E["g"]["order"], E["q"]
    dis = {}
    for j, n in enumerate(order):
        al = S["allowed"][j]
        if len(al) > 1:
            p = E["cand"][n][al]
            dis[n] = float(np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)).max()) / max(E["rad"][n], 0.5)
        else:
            dis[n] = 0.0
    dmax = max(dis.values())
    last_n = E["ops"][S["last"]][1] if S["last"] >= 0 else None
    avail = [i for i in range(len(E["ops"])) if i not in S["rev"]]
    rows = []
    for i in avail:
        t, n, j, k = E["ops"][i]
        al, srcs = S["allowed"][j], E["g"]["srcs"][n]
        has = lambda s: float(s in srcs and srcs.index(s) in al)
        first_doc = t == "doctor" and not S["doc"]
        dyn = [S["m"] / q, S["dm"] / q, S["steps"], S["cost"], float(S["doc"]), len(al) - 1,
               has("zoom"), has("restart"), has("junior"), dis[n], dmax, float(n == last_n), float(first_doc),
               3.0 if first_doc else 1.0, S["m"] / q - E["F0"][i][-2]]
        rows.append(np.concatenate([E["F0"][i], np.asarray(dyn, np.float32)]))
    return avail, (np.array(rows, np.float32) if rows else np.zeros((0, E["F0"].shape[1] + 15), np.float32))


def episode(E, choose, rng):
    """Runs one episode; returns (transitions, outcome, cost). choose(avail, Fs, S, rng) -> position or None (stop)."""
    order = E["g"]["order"]
    S = dict(allowed=[[0] for _ in order], cost=0.0, doc=False, dm=0.0, steps=0, last=-1, rev=set())
    m, lab, ask = search(E, S["allowed"])
    S["m"] = m
    truth = E["g"]["tlab"]
    if lab is not None:
        return [], ("correct" if lab == truth else "wrong"), ask
    trans = []
    avail, Fs = feats(E, S)
    while avail and S["steps"] < H:
        pos = choose(avail, Fs, S, rng)
        if pos is None:
            break
        i = avail[pos]
        t, n, j, k = E["ops"][i]
        c = (3.0 if not S["doc"] else 1.0) if t == "doctor" else 1.0
        S["doc"] = S["doc"] or t == "doctor"
        S["cost"] += c
        S["allowed"][j].append(k)
        S["rev"].add(i)
        S["steps"] += 1
        S["last"] = i
        m, lab, ask = search(E, S["allowed"])
        S["dm"], S["m"] = m - S["m"], m
        fa = Fs[pos]
        if lab is not None:
            out = "correct" if lab == truth else "wrong"
            trans.append((fa, c + ask, out, None))
            return trans, out, S["cost"] + ask
        avail, Fs = feats(E, S)
        nxt = Fs if (avail and S["steps"] < H) else None
        trans.append((fa, c, "undecided" if nxt is None else None, nxt))
    return trans, "undecided", S["cost"]


def gumbel_choice(score):
    def f(avail, Fs, S, rng):
        s = score(Fs) + rng.gumbel(size=len(avail))
        return int(np.argmax(s))
    return f


def heur_score(Fs):
    nb = 3 + len(P.ALL_LM) + len(P.CKS)
    w = np.where(Fs[:, 2] > 0.5, 0.3, np.where(Fs[:, 1] > 0.5, 0.7, 1.0))
    return np.log((Fs[:, nb + 2] + 1e-3) * np.exp(Fs[:, nb]) * w) * 2.0


def q_choice(model, lam, eps=0.0):
    def f(avail, Fs, S, rng):
        if eps and rng.random() < eps:
            return int(rng.integers(len(avail)))
        qv = model.predict(Fs)
        b = int(np.argmax(qv))
        return b if (eps or qv[b] > -lam) else None
    return f


def _collect(args):
    k, mode, seed = args
    im, ck, intent = W["jobs"][k]
    E = setup(im, ck, intent)
    rng = np.random.default_rng(seed)
    out = []
    if mode == "init":
        static = W["static"]
        pols = [lambda a, F, S, r: int(r.integers(len(a)))] * 8 + [gumbel_choice(heur_score)] * 8 + \
               [gumbel_choice(lambda F: np.log(static.predict_proba(F[:, :E["F0"].shape[1]])[:, 1] + 1e-4) * 2.0)] * 8
    else:
        pols = [q_choice(W["Qm"][LAM0], LAM0, eps=0.25)] * 8
    for pol in pols:
        tr, _, _ = episode(E, pol, rng)
        out += tr
        if not tr:
            break  # commits at the start: nothing to learn from this case
    return out


def _evaluate(k):
    im, ck, intent = W["jobs"][k]
    E = setup(im, ck, intent)
    rng = np.random.default_rng(0)
    res = {}
    for lam in LAMS:
        _, out, cost = episode(E, q_choice(W["Qm"][lam], lam), rng)
        res[lam] = (out, cost)
        m = W["Qm"][lam]  # ordering only: stopping disabled, reveal until the certificate commits
        _, out, cost = episode(E, lambda a, F, S, r, m=m: int(np.argmax(m.predict(F))), rng)
        res[("ns", lam)] = (out, cost)
    return res


def _fqi_lam(lam):
    return fqi(W["data"], lam)


def fqi(data, lam, iters=H):  # one iteration propagates values one step: iterations = horizon
    from sklearn.ensemble import HistGradientBoostingRegressor
    Xs = np.array([d[0] for d in data], np.float32)
    c = np.array([d[1] for d in data], np.float32)
    term = [d[2] for d in data]
    tv = np.array([0.0 if t == "correct" else (-LAM_W * lam if t == "wrong" else -lam) for t in term], np.float32)
    nt = np.array([t is None for t in term])
    blocks = [d[3] for d in data]
    NX = np.concatenate([b for b in blocks if b is not None]) if nt.any() else None
    seg = np.cumsum([0] + [len(b) for b in blocks if b is not None])
    V = np.full(len(data), -lam, np.float32)
    model = None
    for it in range(iters):
        y = -c + np.where(nt, V, tv)
        model = HistGradientBoostingRegressor(max_iter=80, max_depth=5, learning_rate=0.15, random_state=it).fit(Xs, y)
        if NX is None:
            break
        qn = model.predict(NX)
        mx = np.maximum.reduceat(qn, seg[:-1])
        V = np.full(len(data), -lam, np.float32)
        V[nt] = np.maximum(-lam, mx)
    return model


def hard_cases():
    """Test cases that cannot be committed before any operator is called (path longer than its starting point)."""
    te = json.loads((config.out_dir() / "op_policy_same_cases.json").read_text())
    return [k for k, r in enumerate(te) if len(r[f"learned|{AL}"]) > 1]


def summarize(rows):
    n = len(rows)
    o = [r[0] for r in rows]
    return {"correct": o.count("correct") / n, "wrong": o.count("wrong") / n, "undecided": o.count("undecided") / n,
            "cost": float(np.mean([r[1] for r in rows]))}


def main(a):
    a.setting = "same"
    C.G["tools"] = "all"
    m, train, test, Q, rule = P.data(a)
    W.update(m=m, Q=Q, static=pickle.loads((config.out_dir() / "op_policy_same_model.pkl").read_bytes())[AL])
    W["jobs"] = train
    t0 = time.time()
    with config.Pool(a.procs) as p:
        parts = p.map(_collect, [(k, "init", k) for k in range(len(train))], chunksize=1)
    data = [t for part in parts for t in part]
    print(f"round 0: {len(data)} transitions from {sum(1 for x in parts if x)} train cases that need operators "
          f"({time.time() - t0:.0f} s)", flush=True)
    t0 = time.time()
    W["Qm"] = {LAM0: fqi(data, LAM0)}
    print(f"first fit (lambda {LAM0}): {time.time() - t0:.0f} s", flush=True)
    t0 = time.time()
    with config.Pool(a.procs) as p:
        parts = p.map(_collect, [(k, "eps", 10_000 + k) for k in range(len(train))], chunksize=1)
    data += [t for part in parts for t in part]
    print(f"round 1 (eps-greedy on lambda {LAM0}): {len(data)} transitions ({time.time() - t0:.0f} s)", flush=True)
    W["data"] = data
    t0 = time.time()
    with config.Pool(min(a.procs, len(LAMS))) as p:
        W["Qm"] = dict(zip(LAMS, p.map(_fqi_lam, LAMS, chunksize=1)))
    del W["data"]
    print(f"fits for {len(LAMS)} lambdas: {time.time() - t0:.0f} s", flush=True)
    (config.out_dir() / "op_rl_same_model.pkl").write_bytes(pickle.dumps(W["Qm"]))
    W["jobs"] = test
    t0 = time.time()
    with config.Pool(a.procs) as p:
        te = p.map(_evaluate, range(len(test)), chunksize=1)
    print(f"test: {len(te)} cases in {time.time() - t0:.0f} s\n", flush=True)
    stat = json.loads((config.out_dir() / "op_policy_same.json").read_text())["report"][AL]
    r = rule[AL]
    print(f"alpha {AL}, same split, 300 test cases (%); rule agent {100*r['correct']:.1f}/{100*r['wrong']:.2f}/"
          f"{100*r['undecided']:.1f} cost {r['cost']:.2f}")
    print("  closed-loop FQI                     | static ranking at cost <=        | heuristic at cost <=")
    rep = {"rule": r, "closed": {}}
    for lam in LAMS:
        s = summarize([x[lam] for x in te])
        rep["closed"][str(lam)] = s
        line = f"  lam {lam:5.1f}: {100*s['correct']:5.1f}/{100*s['wrong']:4.2f}/{100*s['undecided']:5.1f} c{s['cost']:5.2f} |"
        for name in ("learned", "heuristic"):
            b = min((c for c in stat[name] if c["cost"] <= s["cost"] + 1e-9), key=lambda c: c["undecided"], default=None)
            line += f" {100*b['correct']:5.1f}/{100*b['wrong']:4.2f}/{100*b['undecided']:5.1f} c{b['cost']:5.2f} |" if b \
                else "   (none)                         |"
        print(line, flush=True)
    rep["static"] = {k: stat[k] for k in ("learned", "heuristic", "random") if k in stat}
    rep["cases"] = [{str(lam): x[lam] for lam in LAMS} for x in te]
    hard = hard_cases()
    print(f"\n{len(hard)} hard cases (cannot commit at the start), closed-loop FQI:")
    for lam in LAMS:
        s = summarize([te[i][lam] for i in hard])
        print(f"  lam {lam:5.1f}: {100*s['correct']:5.1f}/{100*s['wrong']:4.2f}/{100*s['undecided']:5.1f} c{s['cost']:5.2f}")
    print("ordering only (stopping disabled, until commit): all 300 | 78 hard")
    for lam in LAMS:
        s, h = summarize([x[("ns", lam)] for x in te]), summarize([te[i][("ns", lam)] for i in hard])
        print(f"  lam {lam:5.1f}: {100*s['correct']:5.1f}/{100*s['wrong']:4.2f}/{100*s['undecided']:5.1f} c{s['cost']:5.2f} | "
              f"{100*h['correct']:5.1f}/{100*h['wrong']:4.2f}/{100*h['undecided']:5.1f} c{h['cost']:5.2f}")
    print("done", flush=True)
    (config.out_dir() / "op_rl_same.json").write_text(json.dumps(rep))


def add_args(ap):
    ap.add_argument("--procs", type=int, default=6)

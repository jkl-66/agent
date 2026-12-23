"""Diagnostic for cephlink/operators/rl.py: is the closed-loop policy weak at ORDERING or at STOPPING?
Runs the saved Q models with stopping disabled (reveal the arg-max-Q operator until the certificate commits or every
operator is used) and compares cost-to-commit with the static ranking run until commit (cephlink/operators/policy.py).
  OMP_NUM_THREADS=1 cephlink ops rl-diagnose [--procs 6]"""
import pickle

import numpy as np

from cephlink import config
from cephlink.operators import rl as R
from cephlink.operators.rl import C, P, W

LAMS = (8.0, 32.0)


def _ev(k):
    im, ck, intent = W["jobs"][k]
    E = R.setup(im, ck, intent)
    rng = np.random.default_rng(0)
    res = {}
    for lam in LAMS:
        m = W["Qm"][lam]
        _, out, cost = R.episode(E, lambda a, F, S, r, m=m: int(np.argmax(m.predict(F))), rng)
        res[lam] = (out, cost)
    return res


def main(a):
    a.setting = "same"
    C.G["tools"] = "all"
    R.H = 60
    m, train, test, Q, rule = P.data(a)
    W.update(m=m, Q=Q, Qm=pickle.loads((config.out_dir() / "op_rl_same_model.pkl").read_bytes()), jobs=test)
    with config.Pool(a.procs) as p:
        te = p.map(_ev, range(len(test)), chunksize=1)
    hard = R.hard_cases()
    print("closed-loop order, stopping disabled (until commit): correct/wrong/undecided cost")
    for lam in LAMS:
        s, h = R.summarize([x[lam] for x in te]), R.summarize([te[i][lam] for i in hard])
        print(f"  Q model lam {lam:5.1f}: all 300 {100*s['correct']:5.1f}/{100*s['wrong']:4.2f}/{100*s['undecided']:5.1f} "
              f"c{s['cost']:5.2f} | 78 hard {100*h['correct']:5.1f}/{100*h['wrong']:4.2f}/{100*h['undecided']:5.1f} "
              f"c{h['cost']:5.2f}")
    print("done", flush=True)


def add_args(ap):
    ap.add_argument("--procs", type=int, default=6)

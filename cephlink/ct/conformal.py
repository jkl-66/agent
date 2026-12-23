"""Conformal error radius of each landmark program on PDDCA, and whether it holds on cases it was not computed from.

Usage: cephlink ct conformal [--variants kshot2_deepseek-flash,tsmask] [--alpha 0.1]
Reads outputs/pddca_tsmask_<variant>.json (cephlink/ct/evaluate.py output; `tsmask` alone is the hand-written programs).
For every landmark: the radius from all cases, and leave-one-out coverage, i.e. the share of cases whose error is
within the radius computed from the other cases. Coverage should be at least 1 - alpha.
"""
import json

import numpy as np

from cephlink import config
from cephlink.core.bounds import conformal_radius

NAMES = ("chin", "condyle_R", "condyle_L")

def add_args(ap):
    ap.add_argument("--variants", default="kshot2_deepseek-flash,tsmask")
    ap.add_argument("--alpha", type=float, default=0.1)


def main(a):
    for v in a.variants.split(","):
        f = config.out_dir() / (f"pddca_{v}.json" if v == "tsmask" else f"pddca_tsmask_{v}.json")
        rows = json.loads(f.read_text())
        print(f"\n{f.name}: {len(rows)} cases, alpha {a.alpha}")
        print("  landmark     mean   max   radius  leave-one-out coverage  LOO radius range")
        for n in NAMES:
            e = np.array([r[n] for r in rows if r[n] is not None])
            loo = np.array([conformal_radius(np.delete(e, i), a.alpha) for i in range(len(e))])
            cov = float(np.mean(e <= loo))
            print(f"  {n:10s} {e.mean():5.2f} {e.max():5.2f}  {conformal_radius(e, a.alpha):6.2f}"
                  f"   {100 * cov:5.1f}% of {len(e)}            {loo.min():.2f}-{loo.max():.2f}")

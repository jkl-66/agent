"""Find what the patient wants by pairwise choices instead of asking for a number.

Patients cannot state a target in mm but can say which of two candidates they prefer. Candidates
differ along one measurable axis and the step shrinks each round, the same coarse-to-fine scheme
used for landmark refinement.
"""
from __future__ import annotations

import numpy as np


def coarse_to_fine(lo, hi, prefers, rounds=5, shrink=0.6):
    """Preferred value in [lo, hi] after `rounds` pairwise choices. `prefers(a, b)` is True if a is preferred.

    The target stays within one step of the current value as long as answers are right, so the
    error after k rounds is at most (hi - lo) / 4 * shrink**(k - 1). shrink > 0.5 leaves slack for
    a wrong answer.
    """
    x, step = (lo + hi) / 2, (hi - lo) / 4
    for _ in range(rounds):
        a, b = max(lo, x - step), min(hi, x + step)
        x = a if prefers(a, b) else b
        step *= shrink
    return x


def random_candidates(lo, hi, prefers, rounds, rng):
    """Baseline: keep regenerating a random candidate and keep it if the patient prefers it."""
    best = rng.uniform(lo, hi)
    for _ in range(rounds):
        c = rng.uniform(lo, hi)
        if prefers(c, best):
            best = c
    return best


def simulated_patient(target, jnd, rng):
    """A patient with a hidden target who cannot reliably tell apart differences below `jnd` mm."""
    def prefers(a, b):
        return (abs(b - target) - abs(a - target)) + rng.normal(0.0, jnd) > 0
    return prefers


def compare(lo=0.0, hi=12.0, rounds=5, jnd=1.0, trials=2000, seed=0):
    """Mean absolute error (mm) of both strategies for the same number of questions, simulated patients only."""
    rng = np.random.default_rng(seed)
    err = {"coarse_to_fine": [], "random_candidates": []}
    for _ in range(trials):
        target = rng.uniform(lo, hi)
        ask = simulated_patient(target, jnd, rng)
        err["coarse_to_fine"].append(abs(coarse_to_fine(lo, hi, ask, rounds) - target))
        err["random_candidates"].append(abs(random_candidates(lo, hi, ask, rounds, rng) - target))
    return {k: float(np.mean(v)) for k, v in err.items()}

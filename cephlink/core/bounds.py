"""Bounds instead of estimates: how far a landmark can be off, and how far that moves a number built from it.

Landmark radius: a split-conformal bound. If a landmark program made errors e_1..e_n on n calibration cases, the
ceil((n+1)(1-alpha))-th smallest of them bounds its error on a new case from the same population with probability
at least 1 - alpha. The guarantee is marginal over cases, not per case.

Derived quantity f(landmarks), two kinds of bound:
  worst case (scale 0): when every landmark i may sit anywhere within its radius r_i, f moves by at most
    U = sum_i r_i * |grad_i f| to first order. The gradient is taken from one-sided differences so that kinks such as
    |x| at 0 are not missed, and f is also evaluated at the two worst corners the slopes point to; the larger of the
    linear bound and the observed corner deviations is returned. Always valid when the radii hold, but it assumes all
    landmarks are off by their full radius in the worst direction at once, which almost never happens.
  calibrated (scale q > 0): U = q * spread, spread = sqrt(sum_i (r_i * |grad_i f|)^2). The spread gives the shape
    (which landmarks matter, how refined they are); q is a normalized split-conformal quantile of |error| / spread
    over calibration cases with known truth (calibrate_scale), so U covers 1 - alpha of new cases, marginally.
    With a radius per patient axis the i-th term is sum_a (r_ia * d f / d x_ia)^2: the shape then also says along
    which direction each landmark is uncertain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def conformal_radius(errors, alpha=0.1):
    """Error bound holding on a new case with probability >= 1 - alpha; inf if there are too few errors."""
    e = np.sort(np.asarray(errors, float))
    k = math.ceil((len(e) + 1) * (1 - alpha))
    return float("inf") if k > len(e) else float(e[k - 1])


def calibrate_scale(errors, spreads, alpha=0.1):
    """q such that |error| <= q * spread on a new case with probability >= 1 - alpha (normalized split conformal)."""
    return conformal_radius([e / s for e, s in zip(errors, spreads) if s > 0], alpha)


@dataclass(frozen=True)
class Bounded:
    value: float
    bound: float
    shares: tuple                # (landmark, share of the bound it causes), largest first
    worst: float = math.nan      # first-order worst case over the radius balls, with the corner check
    spread: float = math.nan     # root-sum-square of the per-landmark parts r_i * |grad_i f|


def bounded(fn, lm, radius, h=1e-3, scale=0.0, axes=None):
    """Value of fn(lm) and how far it can move when landmark i moves by up to radius[i] mm: the worst case if
    scale is 0, else scale * spread (see the module docstring). Shares are of the linear bound in the first case
    and of the variance spread^2 in the second.

    A radius may also be three numbers, one along each row of axes (the patient axes in the scanner frame, for a
    detector whose error differs by direction). The slopes are then taken along those axes and the landmark's part
    of the spread is sqrt(sum_a (radius_a * slope_a)^2); the worst case uses the largest of the three.

    A radius may also be a 3 x 3 matrix whose rows are the semi-axes of an ellipsoid in the scanner frame (zero rows
    allowed): a per-case error shape of the landmark's own (e.g. from the detector's heatmap). Its slopes are taken
    along its own semi-axes; the part is computed as for three numbers, the worst case uses the longest semi-axis."""
    base = {k: np.asarray(v, float) for k, v in lm.items()}
    value = float(fn(base))
    rad = {n: np.asarray(radius.get(n, 0.0), float) for n in base}
    names = [n for n in base if np.abs(rad[n]).max() > 0]
    per_axis = axes is not None and any(rad[n].ndim == 1 for n in names)
    glob = np.asarray(axes, float) if per_axis else np.eye(3)
    dirs, rlen = {}, {}
    for n in names:
        if rad[n].ndim == 2:  # ellipsoid: unit directions and lengths of its non-zero semi-axes
            ln = np.linalg.norm(rad[n], axis=1)
            dirs[n], rlen[n] = rad[n][ln > 0] / ln[ln > 0, None], ln[ln > 0]
        else:
            dirs[n], rlen[n] = glob, rad[n]
    rmax = {n: float(np.max(rlen[n])) for n in names}
    slope, up, down = {}, {}, {}
    for n in names:
        k = len(dirs[n])
        lip, rise, fall = np.zeros(k), np.zeros(k), np.zeros(k)
        for a in range(k):
            moved = dict(base)
            moved[n] = base[n] + h * dirs[n][a]
            plus = float(fn(moved)) - value
            moved[n] = base[n] - h * dirs[n][a]
            minus = float(fn(moved)) - value
            lip[a] = max(abs(plus), abs(minus)) / h
            # per axis, the signed step that raises (rise) or lowers (fall) f the most
            rise[a] = max(plus, 0.0) / h if plus >= minus else -max(minus, 0.0) / h
            fall[a] = max(-plus, 0.0) / h if plus <= minus else -max(-minus, 0.0) / h
        slope[n], up[n], down[n] = lip, rise, fall
    worst = sum(rmax[n] * float(np.linalg.norm(slope[n])) for n in names)
    for direction in (up, down):  # the two corners of the radius balls that move f the most either way
        moved = dict(base)
        for n in names:
            norm = np.linalg.norm(direction[n])
            if norm > 0:
                moved[n] = base[n] + rmax[n] * (dirs[n].T @ direction[n]) / norm
        worst = max(worst, abs(float(fn(moved)) - value))
    parts = {n: float(np.linalg.norm(rlen[n] * slope[n])) if rad[n].ndim else rmax[n] * float(np.linalg.norm(slope[n]))
             for n in names}
    spread = math.sqrt(sum(p * p for p in parts.values()))
    lin = {n: rmax[n] * float(np.linalg.norm(slope[n])) for n in names}
    weight = {n: p * p for n, p in parts.items()} if scale > 0 else lin
    total = sum(weight.values()) or 1.0
    shares = tuple(sorted(((n, w / total) for n, w in weight.items() if w > 0), key=lambda t: -t[1]))
    return Bounded(value, scale * spread if scale > 0 else worst, shares, worst, spread)

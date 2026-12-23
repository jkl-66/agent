"""Deterministic landmark programs on a mandible mask. No learning: each point is its written definition.

Masks are indexed (x, y, z) in RAS+ voxel order (+x right, +y anterior, +z superior); results are
voxel coordinates in the same order. The definitions follow the PDDCA annotation convention:
  chin     lowest point of the symphysis on the midsagittal plane
  condyle  centre of the top of the condylar head
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Params:
    front_q: float = 0.90     # the most anterior 10% of the mask is taken as the symphysis region
    slab: float = 2.0         # mm, half-width of the midsagittal slab
    chin_band: float = 3.0    # mm, the chin point is the centre of the slab within this height of its lowest voxel
    side_min: float = 10.0    # mm from the midline before a voxel counts as left or right
    head_radius: float = 15.0  # mm, the condylar head lies within this distance of the point farthest from the chin
    top_band: float = 0.5     # mm, thickness of the top of the head that is averaged


def chin(mask, spacing, p=Params()):
    sp = np.asarray(spacing, float)
    mm = np.argwhere(mask) * sp
    front = mm[mm[:, 1] >= np.quantile(mm[:, 1], p.front_q)]
    mid = np.median(front[:, 0])
    slab = mm[np.abs(mm[:, 0] - mid) <= max(p.slab, sp[0])]
    low = slab[slab[:, 2] <= slab[:, 2].min() + p.chin_band]
    return low.mean(axis=0) / sp


def condyles(mask, spacing, chin_voxel, p=Params()):
    """{"R": voxel, "L": voxel}. The condyle is found as the part of each half farthest from the chin,
    which does not depend on how the head is tilted in the scanner; a side with no mask gives None."""
    sp = np.asarray(spacing, float)
    mm = np.argwhere(mask) * sp
    c = np.asarray(chin_voxel, float) * sp
    out = {}
    for name, sign in (("R", 1), ("L", -1)):
        side = mm[sign * (mm[:, 0] - c[0]) > p.side_min]
        if len(side) == 0:
            out[name] = None
            continue
        far = side[np.linalg.norm(side - c, axis=1).argmax()]
        head = side[np.linalg.norm(side - far, axis=1) <= p.head_radius]
        top = head[head[:, 2] >= head[:, 2].max() - p.top_band]
        out[name] = top.mean(axis=0) / sp
    return out


def detect(mask, spacing, p=Params()):
    c = chin(mask, spacing, p)
    co = condyles(mask, spacing, c, p)
    return {"chin": c, "condyle_R": co["R"], "condyle_L": co["L"]}

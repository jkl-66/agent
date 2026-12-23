"""Evaluate the deterministic mandible landmark programs on PDDCA.

Usage: cephlink ct eval [--mask gt|DIR] [--programs DIR] [--out results.json]
  --mask gt   use the dataset's manual mandible mask (isolates the landmark programs)
  --mask DIR  use predicted masks DIR/<case>.nii.gz (binary mandible, same grid as the image)
The first DEV cases (sorted ids) are the development set the programs were written against; the rest are
held out. Errors are in mm.
"""
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from cephlink.ct.mandible import Params
from cephlink.ct.mandible import detect as mandible_detect
from cephlink.ct.pddca_io import NAMES, cases, load

DEV = 8


def summarise(title, rows):
    print(f"\n{title}: {len(rows)} cases")
    if not rows:
        return
    allerr = []
    for key, name in NAMES.items():
        e = np.array([r[name] for r in rows if r[name] is not None])
        v = np.array([r[name + "_xyz"] for r in rows if r[name] is not None])
        allerr.extend(e)
        print(f"  {name:10s} n {len(e):2d}  mean {e.mean():5.2f}  median {np.median(e):5.2f}  max {e.max():5.2f}"
              f"  SDR 2/3/4 mm {100 * (e <= 2).mean():3.0f}/{100 * (e <= 3).mean():3.0f}/{100 * (e <= 4).mean():3.0f}%"
              f"  mean |dx| |dy| |dz| {np.abs(v).mean(axis=0).round(2)}")
    e = np.array(allerr)
    print(f"  all        n {len(e):2d}  mean {e.mean():5.2f}  median {np.median(e):5.2f}"
          f"  SDR 2/3/4 mm {100 * (e <= 2).mean():3.0f}/{100 * (e <= 3).mean():3.0f}/{100 * (e <= 4).mean():3.0f}%")


def add_args(ap):
    ap.add_argument("--mask", default="gt")
    ap.add_argument("--out")
    ap.add_argument("--programs", help="folder of JSON landmark programs to run instead of cephlink/ct/mandible.py")


def main(a):
    detect = mandible_detect
    if a.programs:
        from cephlink.ct.program import load_library, run_all
        library = load_library(a.programs)
        detect = lambda man, sp, _p: run_all(library, {"mandible": man}, sp)  # noqa: E731
    rows = []
    for cid in cases():
        vol, man, lm, sp = load(cid)
        if a.mask != "gt":
            f = Path(a.mask) / f"{cid}.nii.gz"
            man = sitk.GetArrayFromImage(sitk.ReadImage(str(f))).transpose(2, 1, 0) > 0 if f.exists() else None
        if man is None or not man.any():
            continue
        pred = detect(man, sp, Params())
        row = {"case": cid, "spacing": sp.tolist()}
        for key, name in NAMES.items():
            d = None if pred[name] is None else (pred[name] - lm[key]) * sp
            row[name] = None if d is None else float(np.linalg.norm(d))
            row[name + "_xyz"] = None if d is None else d.tolist()
        rows.append(row)
        print(cid, {n: (None if row[n] is None else round(row[n], 1)) for n in NAMES.values()})
    dev = set(cases()[:DEV])
    with_gt_mask = {c for c in cases() if (a.mask == "gt") or load(c)[1] is not None}
    summarise("development", [r for r in rows if r["case"] in dev])
    summarise("held out", [r for r in rows if r["case"] not in dev])
    if a.mask != "gt":
        summarise("held out, cases that also have a manual mask", [r for r in rows if r["case"] not in dev and r["case"] in with_gt_mask])
    summarise("all", rows)
    print("\nslice thickness (mm):", sorted({round(r["spacing"][2], 2) for r in rows}))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows))

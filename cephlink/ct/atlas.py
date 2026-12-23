"""Atlas-registration baseline on PDDCA: carry an annotated case's landmarks to a new case by registration.

Usage: cephlink ct atlas --out outputs/pddca_atlas.json [--res 2.0] [--pairs N]
Each of the first DEV cases (the same development cases the landmark programs saw) serves as an atlas.
Registration is ANTs affine + SyN on bone-window volumes resampled to --res mm. Reported on the held-out cases:
  single atlas   error of every (atlas, target) pair: what one annotated case buys
  multi atlas    per-axis median of the DEV atlases' predictions: what all development cases buy
Finished pairs are kept in --out, so the run can be resumed.
"""
import json
import time
from pathlib import Path

import ants
import numpy as np
import pandas as pd
import SimpleITK as sitk

from cephlink import config
from cephlink.ct.pddca_io import NAMES, ROOT, cases, load

DEV = 8


def prepared(cid, res):
    img = ants.image_read(str(ROOT / "Images" / f"{cid}.nii.gz"))
    img = ants.resample_image(img, (res, res, res), use_voxels=False, interp_type=0)
    return img.new_image_like(np.clip(img.numpy(), -200.0, 1500.0))


def geometry(cid):
    """(SimpleITK image header for index<->physical conversion, {name: voxel xyz}, spacing)."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(ROOT / "Images" / f"{cid}.nii.gz"))
    reader.ReadImageInformation()
    ref = sitk.Image([1, 1, 1], sitk.sitkUInt8)
    ref.SetSpacing(reader.GetSpacing()); ref.SetOrigin(reader.GetOrigin()); ref.SetDirection(reader.GetDirection())
    _, _, lm, sp = load(cid)
    return ref, {name: lm[key] for key, name in NAMES.items() if key in lm}, sp


def carry(atlas_img, atlas_geo, target_img, target_geo, check=False):
    """Atlas landmarks in the target's voxel coordinates. ANTs moves points opposite to images, so the atlas is
    the fixed image and the forward transforms take its points to the target."""
    ref_a, lm_a, _ = atlas_geo
    ref_t, lm_t, sp_t = target_geo
    reg = ants.registration(fixed=atlas_img, moving=target_img, type_of_transform="SyN")
    names = list(lm_a)
    phys = pd.DataFrame([ref_a.TransformContinuousIndexToPhysicalPoint([float(v) for v in lm_a[n]]) for n in names],
                        columns=["x", "y", "z"])
    out = ants.apply_transforms_to_points(3, phys, reg["fwdtransforms"])
    pred = {n: np.array(ref_t.TransformPhysicalPointToContinuousIndex([float(v) for v in out.loc[i, ["x", "y", "z"]]]))
            for i, n in enumerate(names)}
    if check:  # the other convention, printed once so a wrong direction cannot go unnoticed
        alt = ants.apply_transforms_to_points(3, phys, reg["invtransforms"], whichtoinvert=[True, False])
        for i, n in enumerate(names):
            q = np.array(ref_t.TransformPhysicalPointToContinuousIndex([float(v) for v in alt.loc[i, ["x", "y", "z"]]]))
            print(f"  direction check {n}: forward {np.linalg.norm((pred[n] - lm_t[n]) * sp_t):.1f} mm,"
                  f" inverse {np.linalg.norm((q - lm_t[n]) * sp_t):.1f} mm", flush=True)
    return {n: p.tolist() for n, p in pred.items()}


def report(done, geo, ids):
    held = [c for c in ids if c not in ids[:DEV]]
    single = {n: [] for n in NAMES.values()}
    multi = {n: [] for n in NAMES.values()}
    for t in held:
        _, lm, sp = geo[t]
        for n in NAMES.values():
            preds = [np.array(done[f"{a}>{t}"][n]) for a in ids[:DEV] if f"{a}>{t}" in done and n in done[f"{a}>{t}"]]
            single[n] += [float(np.linalg.norm((p - lm[n]) * sp)) for p in preds]
            if len(preds) == DEV:
                multi[n].append(float(np.linalg.norm((np.median(preds, axis=0) - lm[n]) * sp)))
    for title, table in (("single atlas (every atlas-target pair)", single), (f"multi atlas (median of {DEV})", multi)):
        print(f"\nheld out, {title}")
        every = []
        for n, e in table.items():
            every += e
            if e:
                e = np.array(e)
                print(f"  {n:10s} n {len(e):3d}  mean {e.mean():5.2f}  median {np.median(e):5.2f}  max {e.max():6.2f}"
                      f"  SDR 2/4 mm {100 * (e <= 2).mean():3.0f}/{100 * (e <= 4).mean():3.0f}%")
        if every:
            e = np.array(every)
            print(f"  all        n {len(e):3d}  mean {e.mean():5.2f}  median {np.median(e):5.2f}"
                  f"  SDR 2/4 mm {100 * (e <= 2).mean():3.0f}/{100 * (e <= 4).mean():3.0f}%")


def add_args(ap):
    ap.add_argument("--out", default="", help="default <out-dir>/pddca_atlas.json")
    ap.add_argument("--res", type=float, default=2.0)
    ap.add_argument("--pairs", type=int, help="stop after this many new registrations")


def main(a):
    out = Path(a.out or config.out_dir() / "pddca_atlas.json")
    done = json.loads(out.read_text()) if out.exists() else {}
    ids = cases()
    geo = {c: geometry(c) for c in ids}
    imgs, new = {}, 0
    for atlas in ids[:DEV]:
        for target in ids:
            key = f"{atlas}>{target}"
            if target == atlas or key in done or (a.pairs is not None and new >= a.pairs):
                continue
            for c in (atlas, target):
                if c not in imgs:
                    imgs[c] = prepared(c, a.res)
            t0 = time.time()
            done[key] = carry(imgs[atlas], geo[atlas], imgs[target], geo[target], check=new == 0)
            new += 1
            _, lm, sp = geo[target]
            err = {n: round(float(np.linalg.norm((np.array(p) - lm[n]) * sp)), 1) for n, p in done[key].items()}
            print(key, err, f"{time.time() - t0:.0f}s", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(done))
    report(done, geo, ids)

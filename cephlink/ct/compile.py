"""Turn a landmark's written definition into a landmark program with a language model.

The model sees text only: the vocabulary, the definition, and - when it has to try again - the problems
with its previous attempt (validation messages, or error statistics aggregated over development cases).
It never sees an image, a mask, a coordinate of an individual patient or a case identifier.

Two settings, to be reported separately:
  zero-shot  no reference points; a program is accepted once it is valid and returns a point on every case
  k-shot     reference points on k development cases; aggregate error is fed back until `target_mm` is met
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .program import DIRECTIONS, Context, independent_of, spec_text, validate

SYSTEM = """You write landmark programs for 3D craniofacial CT.
A landmark program expresses an anatomical landmark's written definition as a short sequence of geometric \
steps over segmented structures. It is run unchanged on every patient, so it must rely on anatomy that holds \
across patients (extremes, midlines, relations between structures), not on absolute positions or sizes of one \
head. Distances are in millimetres. Patients may be tilted a few degrees in the scanner and slice thickness \
may be up to 3 mm, so prefer averaging a small region over picking a single voxel.
Reply with one JSON object and nothing else."""

EXAMPLE = {
    "landmark": "example_top_of_s",
    "definition": "The highest point of structure S on its own midline.",
    "steps": [
        {"id": "s", "op": "structure", "name": "S"},
        {"id": "mid", "op": "median_point", "in": "s"},
        {"id": "plane", "op": "slab", "in": "s", "through": "mid", "direction": "right", "half_width_mm": 2.0},
        {"id": "top", "op": "extreme_band", "in": "plane", "direction": "superior", "width_mm": 1.0},
        {"id": "p", "op": "centroid", "in": "top"},
    ],
    "output": "p",
}


def build_prompt(name, definition, structures, library=None, variant=None):
    known = "\n".join(f"- {k}: {p.get('definition', '')}" for k, p in (library or {}).items() if k != name)
    parts = [
        "Coordinates: +x is the patient's right, +y anterior, +z superior. Directions you may name: " + ", ".join(DIRECTIONS) + ".",
        "Segmented structures available to the `structure` op: " + ", ".join(sorted(structures)) + ".",
        "Landmarks that already have programs (available to the `landmark` op):\n" + (known or "- none"),
        "Vocabulary (the only ops that exist):\n" + spec_text(),
        "Program format, shown on an unrelated example:\n" + json.dumps(EXAMPLE, indent=1),
        f"Write the program for this landmark.\nlandmark: {name}\ndefinition: {definition}",
    ]
    if variant:
        parts.append(f"This is variant {variant}. The definition can be read geometrically in more than one valid way; "
                     "choose a reading that differs from the most obvious one while staying faithful to the definition.")
    return "\n\n".join(parts)


def extract_json(text):
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[a:b + 1])


@dataclass
class Case:
    structures: dict           # {name: boolean mask}
    spacing: tuple
    target: object = None      # reference voxel coordinates, when a development case has them


def evaluate(program, cases, library=None):
    """{"n", "failed", "mean_mm", "offset_mm"} over the cases; error fields are None without reference points."""
    lib = dict(library or {})
    lib[program["landmark"]] = program
    failed, diffs = 0, []
    for c in cases:
        p = Context(c.structures, c.spacing, lib).run(program)
        if p is None:
            failed += 1
        elif c.target is not None:
            diffs.append((p - np.asarray(c.target, float)) * np.asarray(c.spacing, float))
    d = np.array(diffs)
    return {"n": len(cases), "failed": failed,
            "mean_mm": float(np.linalg.norm(d, axis=1).mean()) if len(d) else None,
            "offset_mm": d.mean(axis=0).round(2).tolist() if len(d) else None,
            "abs_mm": np.abs(d).mean(axis=0).round(2).tolist() if len(d) else None}


def _problems(score, target_mm):
    out = []
    if score["failed"]:
        out.append(f"the program returned no point on {score['failed']} of {score['n']} development cases "
                   "(a step selected no voxels)")
    if target_mm is not None and score["mean_mm"] is not None and score["mean_mm"] > target_mm:
        shift = ", ".join(f"{abs(v):.1f} mm too far {pos if v > 0 else neg}"
                          for v, (pos, neg) in zip(score["offset_mm"], (("right", "left"), ("anterior", "posterior"), ("superior", "inferior"))))
        ax, ay, az = score["abs_mm"]
        out.append(f"on the development cases the point is on average {score['mean_mm']:.1f} mm from the reference "
                   f"(target {target_mm} mm). Systematic shift (mean signed error): {shift}. "
                   f"Mean absolute error per axis: left-right {ax:.1f} mm, front-back {ay:.1f} mm, up-down {az:.1f} mm. "
                   "On an axis where the absolute error is large but the systematic shift is small, the point is not "
                   "shifted but unstable from case to case: change how that coordinate is constructed, not a threshold")
    return out


@dataclass
class Result:
    program: object = None     # best valid program, or None
    score: object = None
    attempts: list = field(default_factory=list)   # [{"reply", "problems", "score"}]

    @property
    def accepted(self):
        return self.program is not None and not self.attempts[-1]["problems"]


def compile_landmark(name, definition, llm, structures, library=None, cases=(), rounds=3, target_mm=None, variant=None):
    """Ask the model for a program, feeding problems back for up to `rounds` attempts; the best valid attempt is kept."""
    library = independent_of(library or {}, name)
    base = build_prompt(name, definition, structures, library, variant)
    prompt, res = base, Result()
    for _ in range(rounds):
        reply = llm(SYSTEM, prompt)
        score = None
        try:
            program = extract_json(reply)
        except ValueError as e:
            problems = [f"the reply was not one JSON object ({e})"]
        else:
            if isinstance(program, dict):
                program.update(landmark=name, definition=definition)
                program.pop("provenance", None)
            problems = validate(program, structures=set(structures), landmarks=set(library))
            if not problems:
                score = evaluate(program, cases, library)
                problems = _problems(score, target_mm)
                better = res.score is None or (score["failed"], score["mean_mm"] or 0) < (res.score["failed"], res.score["mean_mm"] or 0)
                if better:
                    res.program, res.score = program, score
        res.attempts.append({"reply": reply, "problems": problems, "score": score})
        if not problems:
            break
        history = "".join(f"\n\nAttempt {i}:\n{a['reply'][:2500]}\nProblems with attempt {i}:\n" + "\n".join(f"- {p}" for p in a["problems"])
                          for i, a in enumerate(res.attempts, 1))
        prompt = base + "\n\nYour attempts so far, in order:" + history + "\n\nReturn a corrected program. Do not repeat an earlier attempt."
    return res


def save(program, folder, model, setting, score=None, suffix=""):
    """Freeze a program as folder/<landmark><suffix>.json with a record of where it came from."""
    out = dict(program)
    out["provenance"] = {"author": model, "date": time.strftime("%Y-%m-%d"), "setting": setting, "dev_score": score}
    path = Path(folder) / f"{program['landmark']}{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path

"""Landmark programs: a landmark's written definition expressed as a short list of geometric steps.

A program is plain data (JSON), not code. A language model writes it once per landmark from the text
definition; it is validated against the fixed vocabulary below, frozen in programs/<name>.json, and then
run on every patient by `run` with no model in the loop. Nothing a model returns is ever executed as code.

Geometry convention: masks are indexed (x, y, z) in RAS+ voxel order (+x right, +y anterior, +z superior).
Inside a program everything is in millimetres; `run` returns voxel coordinates.

Program layout:
    {"landmark": "chin", "definition": "...",
     "steps": [{"id": "man", "op": "structure", "name": "mandible"}, ...],
     "output": "<id of a step that yields a point>"}
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIRECTIONS = {"right": (1, 0, 0), "left": (-1, 0, 0), "anterior": (0, 1, 0), "posterior": (0, -1, 0),
              "superior": (0, 0, 1), "inferior": (0, 0, -1)}
MAX_STEPS = 30


class EmptySet(Exception):
    """A step selected no voxels: the structure this landmark needs is not there."""


@dataclass
class Op:
    fn: object
    refs: dict      # argument name -> "set" | "point", each naming an earlier step
    params: dict    # argument name -> (low, high) for numbers | "direction" | "name"
    returns: str    # "set" | "point"
    doc: str


OPS: dict[str, Op] = {}


def op(refs, params, returns, doc):
    def register(fn):
        OPS[fn.__name__.lstrip("_")] = Op(fn, refs, params, returns, doc)
        return fn
    return register


def _along(pts, direction):
    return pts @ np.asarray(DIRECTIONS[direction], float)


def _nonempty(pts):
    if len(pts) == 0:
        raise EmptySet
    return pts


@op({}, {"name": "name"}, "set", "All voxels of a segmented structure.")
def _structure(ctx, name):
    if name not in ctx.sets:
        raise EmptySet
    return _nonempty(ctx.sets[name])


@op({}, {"name": "name"}, "point", "Another landmark, computed by its own program.")
def _landmark(ctx, name):
    return ctx.landmark(name)


@op({"in": "set"}, {"direction": "direction", "frac": (0.001, 1.0)}, "set",
    "The fraction `frac` of the voxels that lie farthest in `direction` (0.1 = the most extreme tenth).")
def _extreme_fraction(ctx, direction, frac, **r):
    t = _along(r["in"], direction)
    return r["in"][t >= np.quantile(t, 1 - frac)]


@op({"in": "set"}, {"direction": "direction", "width_mm": (0.0, 100.0)}, "set",
    "The voxels within `width_mm` of the most extreme voxel in `direction`.")
def _extreme_band(ctx, direction, width_mm, **r):
    t = _along(r["in"], direction)
    return r["in"][t >= t.max() - width_mm]


@op({"in": "set", "through": "point"}, {"direction": "direction", "half_width_mm": (0.0, 100.0)}, "set",
    "The voxels within `half_width_mm` of the plane through `through` whose normal is `direction` "
    "(never thinner than one voxel).")
def _slab(ctx, direction, half_width_mm, **r):
    d = np.asarray(DIRECTIONS[direction], float)
    width = max(half_width_mm, float(np.abs(d) @ ctx.spacing))
    return _nonempty(r["in"][np.abs((r["in"] - r["through"]) @ d) <= width])


@op({"in": "set", "of": "point"}, {"direction": "direction", "min_mm": (0.0, 200.0)}, "set",
    "The voxels lying more than `min_mm` beyond the point `of` in `direction`.")
def _beyond(ctx, direction, min_mm, **r):
    return _nonempty(r["in"][_along(r["in"] - r["of"], direction) > min_mm])


@op({"in": "set", "of": "point"}, {"radius_mm": (0.0, 200.0)}, "set",
    "The voxels within `radius_mm` of the point `of`.")
def _within(ctx, radius_mm, **r):
    return _nonempty(r["in"][np.linalg.norm(r["in"] - r["of"], axis=1) <= radius_mm])


@op({"in": "set", "of": "point"}, {}, "point", "The voxel farthest from the point `of`.")
def _farthest_from(ctx, **r):
    return r["in"][np.linalg.norm(r["in"] - r["of"], axis=1).argmax()]


@op({"in": "set", "of": "point"}, {}, "point", "The voxel nearest to the point `of`.")
def _nearest_to(ctx, **r):
    return r["in"][np.linalg.norm(r["in"] - r["of"], axis=1).argmin()]


@op({"in": "set"}, {}, "point", "The mean position of the voxels.")
def _centroid(ctx, **r):
    return r["in"].mean(axis=0)


@op({"in": "set"}, {}, "point", "The per-axis median position of the voxels (robust midline estimate).")
def _median_point(ctx, **r):
    return np.median(r["in"], axis=0)


@op({"a": "point", "b": "point"}, {}, "point", "The point halfway between `a` and `b`.")
def _midpoint(ctx, **r):
    return (r["a"] + r["b"]) / 2


def spec_text():
    """The vocabulary as text, for the prompt. Generated from OPS so the prompt cannot drift from the code."""
    lines = []
    for name, o in OPS.items():
        args = [f"{k}: <id of an earlier {v}>" for k, v in o.refs.items()]
        for k, v in o.params.items():
            args.append(f"{k}: one of {list(DIRECTIONS)}" if v == "direction" else
                        f"{k}: <name>" if v == "name" else f"{k}: number in [{v[0]}, {v[1]}]")
        lines.append(f"- {name} -> {o.returns}. {o.doc}\n    arguments: {'; '.join(args) or 'none'}")
    return "\n".join(lines)


def validate(program, structures=None, landmarks=None):
    """Problems found in a program, as sentences a model can act on. An empty list means it may run.
    `structures` / `landmarks`: names that exist, when known."""
    errs = []
    if not isinstance(program, dict):
        return ["the program must be a JSON object"]
    extra = set(program) - {"landmark", "definition", "steps", "output", "provenance"}
    if extra:
        errs.append(f"unknown top-level keys {sorted(extra)}")
    steps = program.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        return errs + [f"'steps' must be a list of 1 to {MAX_STEPS} steps"]
    types = {}
    for i, s in enumerate(steps):
        where = f"step {i + 1}"
        if not isinstance(s, dict) or not isinstance(s.get("id"), str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", s["id"]):
            errs.append(f"{where}: needs an 'id' made of lowercase letters, digits and underscores")
            continue
        where += f" ('{s['id']}')"
        if s["id"] in types:
            errs.append(f"{where}: id is used twice")
        o = OPS.get(s.get("op"))
        if o is None:
            errs.append(f"{where}: unknown op {s.get('op')!r}; allowed ops are {sorted(OPS)}")
            continue
        wanted = set(o.refs) | set(o.params)
        got = set(s) - {"id", "op"}
        if got != wanted:
            errs.append(f"{where}: op '{s['op']}' takes exactly {sorted(wanted)}, got {sorted(got)}")
            continue
        for k, kind in o.refs.items():
            if types.get(s[k]) != kind:
                errs.append(f"{where}: '{k}' must be the id of an earlier step that yields a {kind}, got {s[k]!r}")
        for k, rule in o.params.items():
            v = s[k]
            if rule == "direction":
                if v not in DIRECTIONS:
                    errs.append(f"{where}: '{k}' must be one of {list(DIRECTIONS)}, got {v!r}")
            elif rule == "name":
                known = structures if s["op"] == "structure" else landmarks
                if not isinstance(v, str) or (known is not None and v not in known):
                    errs.append(f"{where}: unknown {s['op']} {v!r}; available: {sorted(known or [])}")
                elif s["op"] == "landmark" and v == program.get("landmark"):
                    errs.append(f"{where}: a program cannot refer to its own landmark")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not rule[0] <= v <= rule[1]:
                errs.append(f"{where}: '{k}' must be a number in [{rule[0]}, {rule[1]}], got {v!r}")
        types[s["id"]] = o.returns
    if types.get(program.get("output")) != "point":
        errs.append("'output' must be the id of a step that yields a point")
    return errs


class Context:
    """One patient: structure masks turned into millimetre point sets, plus the landmarks computed so far."""

    def __init__(self, structures, spacing, library=None):
        self.spacing = np.asarray(spacing, float)
        self.sets = {k: np.argwhere(m) * self.spacing for k, m in structures.items() if m is not None}
        self.library = library or {}
        self._done, self._running = {}, set()

    def landmark(self, name):
        if name not in self._done:
            if name in self._running or name not in self.library:
                raise EmptySet  # circular or missing reference: this landmark cannot be computed
            self._running.add(name)
            try:
                self._done[name] = self._execute(self.library[name])
            finally:
                self._running.discard(name)
        return self._done[name]

    def _execute(self, program):
        values = {}
        for s in program["steps"]:
            o = OPS[s["op"]]
            refs = {k: values[s[k]] for k in o.refs}
            values[s["id"]] = o.fn(self, **{k: s[k] for k in o.params}, **refs)
        return np.asarray(values[program["output"]], float)

    def run(self, program):
        """Voxel coordinates, or None when a structure the program needs is absent."""
        try:
            name = program.get("landmark")
            mm = self.landmark(name) if self.library.get(name) is program else self._execute(program)
        except EmptySet:
            return None
        return mm / self.spacing


def run(program, structures, spacing, library=None):
    """Run one validated program on one patient. `structures`: {name: boolean mask}."""
    return Context(structures, spacing, library).run(program)


def run_all(library, structures, spacing):
    ctx = Context(structures, spacing, library)
    return {name: ctx.run(p) for name, p in library.items()}


def ensemble(programs, structures, spacing, library=None):
    """Several programs written for the same landmark: (per-axis median voxel, spread in mm, number that ran).
    The spread - the largest distance of any variant from the median - is the landmark's uncertainty."""
    ctx = Context(structures, spacing, library)
    pts = [p for p in (ctx.run(prog) for prog in programs) if p is not None]
    if not pts:
        return None, float("inf"), 0
    pts = np.array(pts)
    med = np.median(pts, axis=0)
    return med, float(np.linalg.norm((pts - med) * ctx.spacing, axis=1).max()), len(pts)


def independent_of(library, name):
    """The part of the library a new program for `name` may refer to: everything that does not itself
    depend, directly or through other landmarks, on `name`."""
    def needs(k, seen=()):
        refs = {s["name"] for s in library[k]["steps"] if s["op"] == "landmark"}
        return name in refs or any(r in library and r not in seen and needs(r, seen + (k,)) for r in refs)
    return {k: p for k, p in library.items() if k != name and not needs(k)}


def load_library(folder):
    """{landmark: program} from folder/*.json; every file must pass validation."""
    lib = {}
    for f in sorted(Path(folder).glob("*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        lib[p["landmark"]] = p
    for name, p in lib.items():
        errs = validate(p, landmarks=set(lib))
        if errs:
            raise ValueError(f"{name}: {errs}")
    return lib

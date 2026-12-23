"""The consultation chain on the harness: complaint -> concerns -> hypotheses -> measures -> landmarks, then the
patient's target -> plan -> predicted outcome. Every conclusion is bounded, checked, signed and versioned.

Inputs (versioned in the harness):
  complaint            what the patient said, free text
  lm:<name>, r:<name>  landmark position (any right-handed scanner frame, mm) and its error radius (mm)
  norm:<measure>       (mean, sd) for the target population; clinicians may change them
  cfg:<name>           support (hypothesis threshold, SD), ok (outcome band, SD), alarm (side effect, SD),
                       target_tol (plan vs patient target, mm), bound_scale (0: worst-case bounds; q > 0: q * spread,
                       q calibrated with bounds.calibrate_scale)
  answer:<concern>     the hypothesis the patient chose when several fit
  target:<dof>         the movement the patient wants along a surgical degree of freedom (mm)
  plan                 {dof: mm}, drafted by the system or set by the clinician
Claims:
  measure:<key>        value and bound                                                    evidence only
  hyp:<hypothesis>     score (mean signed z) and bound against cfg:support: yes/no/unsure evidence only
  concern:<concern>    grounded:<h> / mild / mismatch / ambiguous / uncertain / incomplete   needs approval
  plan:basis:<dof>     a concern still supports moving this degree of freedom
  plan:target:<dof>    plan within cfg:target_tol of the patient's target
  plan:<measure>       predicted z interval of a target measure: resolved / uncertain / not_resolved   approval
  plan:side            other measures pushed past cfg:alarm: none / possible                           approval
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np

from . import predict
from .bounds import bounded
from .concerns import CONCERNS, HYPOTHESES, parse
from .geometry import FRAME_LANDMARKS, patient_frame, to_patient_frame
from .harness import OUTCOME_ZH, Claim, Harness

# intent_first: when some hypothesis surely holds and another is unsure, ask the patient first; if they mean one that
# surely holds, the rule's conclusion is that one whatever the unsure ones turn out to be (off by default)
DEFAULT_CFG = {"support": 1.5, "ok": 1.0, "alarm": 2.0, "target_tol": 1.0, "bound_scale": 0.0, "intent_first": False}

# Closed action table: everything the controller may ask for, who carries it out, and a relative cost.
ACTIONS = {
    "screen_landmarks": ("工具", 0, "第二个自动检测模型复核点位，和现有位置不一致的点放大半径"),
    "refine_landmark": ("工具", 1, "局部精修一个点，缩小它的误差半径"),
    "independent_estimate": ("工具", 2, "用独立来源再定一次这个点，不一致就放大半径"),
    "request_landmark": ("工具", 1, "缺的点：调用打点工具或请医生补点"),
    "ask_patient": ("病人", 1, "几种解释都成立时，请病人选一个"),
    "elicit_target": ("病人", 1, "二选一、逐步缩小步长，得到病人想要的改变量"),
    "propose_plan": ("系统", 0, "按病人目标和几何可行范围起草方案"),
    "clinician_review": ("医生", 3, "批准、修改点位或方案，或接受已知的不确定性"),
}

DOF_ZH = {
    "genio_vertical": "颏成形（垂直，正值缩短颏部）",
    "genio_ap": "颏成形（前后，正值前移）",
    "genio_lateral": "颏成形（左右）",
    "bsso_ap": "下颌矢状劈开（前后，正值前移）",
    "lefort_ap": "Le Fort I（前后，正值前移）",
}
CONCERN_ZH = {"chin_long": "下巴太长", "chin_short": "下巴太短", "underbite": "地包天 / 下巴前突", "asymmetry": "脸歪 / 下巴歪"}
PLAN_ZH = {"resolved": "回到正常范围", "uncertain": "可能回到正常范围（区间跨过边界）", "not_resolved": "回不到正常范围"}


@dataclass
class Action:
    name: str
    keys: tuple = ()
    args: dict = field(default_factory=dict)
    reads: tuple = ()
    reason: str = ""


def _radius(r):
    """An error radius as stored: one number, three (x right, y anterior, z up in the patient frame), or a 3 x 3
    matrix whose rows are the semi-axes of an ellipsoid in the scanner frame (bounds.bounded)."""
    if np.ndim(r) == 2:
        return tuple(tuple(float(x) for x in row) for row in r)
    return float(r) if np.ndim(r) == 0 else tuple(float(x) for x in r)


def _moves(plan):
    out = {}
    for dof, mm in plan.items():
        for proc, v in predict.plan_for(dof, mm).items():
            out[proc] = out.get(proc, 0.0) + v
    return out


class Consultation:
    def __init__(self, landmarks, radius, norms=None, cfg=None, author="system"):
        from .measures import MEASURES
        self.h = Harness()
        for n, p in landmarks.items():
            self.h.set(f"lm:{n}", np.asarray(p, float), author)
            self.h.set(f"r:{n}", _radius(radius[n] if isinstance(radius, dict) else radius), author)
        for k, m in MEASURES.items():
            self.h.set(f"norm:{k}", tuple((norms or {}).get(k, (m.mean, m.sd))), author,
                       "" if m.confirmed else "占位常模，待医生确认")
        for k, v in {**DEFAULT_CFG, **(cfg or {})}.items():
            self.h.set(f"cfg:{k}", float(v), author)
        self._actions = {}

    # ---- edits from the outside --------------------------------------------------------------------------------
    def say(self, text, author="patient"):
        self.h.set("complaint", text, author)

    def answer(self, concern, hypothesis, author="patient"):
        self.h.set(f"answer:{concern}", hypothesis, author)

    def set_target(self, dof, mm, author="patient", note=""):
        self.h.set(f"target:{dof}", float(mm), author, note)

    def set_plan(self, plan, author="clinician", note=""):
        self.h.set("plan", {k: float(v) for k, v in plan.items()}, author, note)

    def correct_landmark(self, name, xyz, radius, author="clinician", note=""):
        self.h.set(f"lm:{name}", np.asarray(xyz, float), author, note)
        self.h.set(f"r:{name}", _radius(radius), author, note)

    def set_norm(self, measure, mean, sd, author="clinician", note=""):
        self.h.set(f"norm:{measure}", (float(mean), float(sd)), author, note)

    # ---- reading the state ---------------------------------------------------------------------------------------
    def landmarks(self):
        return {n[3:]: self.h.inputs.get(n) for n in self.h.inputs.names("lm:")}

    def radius(self, name):
        """The landmark's radius as one number: the largest when it has one per patient axis, the longest semi-axis
        of an ellipsoid."""
        r = np.asarray(self.h.inputs.get(f"r:{name}", 0.0), float)
        return float(np.linalg.norm(r, axis=1).max()) if r.ndim == 2 else float(np.max(r))

    def cfg(self, name):
        return self.h.inputs.get(f"cfg:{name}")

    def norm(self, measure):
        return self.h.inputs.get(f"norm:{measure}")

    def _used(self, needs):
        """Landmarks a quantity reads: its own, plus the frame landmarks when the frame can be built."""
        have = set(self.landmarks())
        extra = FRAME_LANDMARKS if all(n in have for n in FRAME_LANDMARKS) else ()
        return sorted(set(needs) | set(extra))

    @staticmethod
    def _lm_deps(names):
        return [f"{p}:{n}" for n in names for p in ("lm", "r")]

    def _sub(self, names):
        lm = self.landmarks()
        return {n: lm[n] for n in names if n in lm}

    def _radii(self, names):
        return {n: self.h.inputs.get(f"r:{n}", 0.0) for n in names}

    @staticmethod
    def _axes(sub):
        """Patient axes in the scanner frame, which per-axis radii refer to; None when the frame cannot be built."""
        return patient_frame(sub)[0] if all(n in sub for n in FRAME_LANDMARKS) else None

    def concerns(self):
        """Concerns heard in the complaint, plus any the patient picked when asked."""
        picked = list(self.h.inputs.get("picked") or [])
        return list(dict.fromkeys(parse(self.h.inputs.get("complaint") or "") + picked))

    def _intake(self):
        found = self.concerns()
        if found:
            return Claim("recognized", detail={"concerns": found})
        if not (self.h.inputs.get("complaint") or "").strip():
            return Claim("empty", acceptable=False, why="还没有主诉")
        options = [(k, CONCERN_ZH[k]) for k in CONCERNS]
        return Claim("unrecognized", acceptable=False, why="主诉里没听出具体关注点，需要追问",
                     detail={"options": options, "question": "您最在意的是下面哪一项：" + "、".join(m for _, m in options) + "？"})

    # ---- claims ----------------------------------------------------------------------------------------------
    def specs(self):
        """(key, inputs read, compute) for every claim the current state asks for. Consumed in order by
        Harness.evaluate, so the plan part below already sees this round's concern decisions."""
        from .measures import MEASURES
        have = set(self.landmarks())
        yield "intake", ["complaint", "picked"], self._intake
        for key, m in MEASURES.items():
            if all(n in have for n in m.needs):
                yield (f"measure:{key}", self._lm_deps(self._used(m.needs)) + [f"norm:{key}", "cfg:bound_scale"],
                       partial(self._measure, key))
        concerns = self.concerns()
        hyps = list(dict.fromkeys(hk for c in concerns for hk in CONCERNS[c].hypotheses))
        for hk in hyps:
            ev = HYPOTHESES[hk].evidence
            needs = {n for m, _ in ev for n in MEASURES[m].needs}
            deps = self._lm_deps(self._used(needs)) + [f"norm:{m}" for m, _ in ev] + ["cfg:support", "cfg:bound_scale"]
            yield f"hyp:{hk}", deps, partial(self._hyp, hk)
        for ck in concerns:
            deps = ["complaint", "picked", f"answer:{ck}", "cfg:support", "cfg:intent_first"]
            for hk in CONCERNS[ck].hypotheses:
                deps += list(self.h.claims[f"hyp:{hk}"].deps)
            yield f"concern:{ck}", deps, partial(self._concern, ck)

        plan = self.h.inputs.get("plan") or {}
        if not plan:
            return
        grounded = self._grounded()
        concern_deps = sorted({d for ck in concerns for d in self.h.claims[f"concern:{ck}"].deps})
        targets = []
        for dof in plan:
            yield f"plan:basis:{dof}", ["plan"] + concern_deps, partial(self._plan_basis, dof)
            if self.h.inputs.version(f"target:{dof}"):
                yield f"plan:target:{dof}", ["plan", f"target:{dof}", "cfg:target_tol"], partial(self._plan_target, dof)
            for hk in grounded.values():
                if dof in HYPOTHESES[hk].dof:
                    targets += [m for m, _ in HYPOTHESES[hk].evidence if all(n in have for n in MEASURES[m].needs)]
        targets = list(dict.fromkeys(targets))
        for mk in targets:
            deps = self._lm_deps(self._used(MEASURES[mk].needs)) + ["plan", f"norm:{mk}", "cfg:ok", "cfg:bound_scale"]
            yield f"plan:{mk}", deps, partial(self._plan_measure, mk)
        others = [k for k, m in MEASURES.items() if k not in targets and all(n in have for n in m.needs)]
        deps = self._lm_deps(self._used({n for k in others for n in MEASURES[k].needs}))
        deps += ["plan", "cfg:alarm", "cfg:bound_scale"] + [f"norm:{k}" for k in others]
        yield "plan:side", deps, partial(self._plan_side, tuple(others))

    def _grounded(self):
        """{concern: hypothesis} for concerns currently grounded (whether or not signed yet)."""
        out = {}
        for ck in self.concerns():
            c = self.h.claims.get(f"concern:{ck}")
            if c is not None and c.decision.startswith("grounded:"):
                out[ck] = c.decision.split(":", 1)[1]
        return out

    def _measure(self, key):
        from .measures import MEASURES
        m = MEASURES[key]
        names = self._used(m.needs)
        sub = self._sub(names)
        b = bounded(lambda x: m.fn(to_patient_frame(x)), sub, self._radii(names), scale=self.cfg("bound_scale"),
                    axes=self._axes(sub))
        mean, sd = self.norm(key)
        return Claim("value", (b.value,), (b.bound,), detail={
            "name": m.name, "unit": m.unit, "z": (b.value - mean) / sd, "z_bound": b.bound / sd,
            "shares": b.shares, "confirmed": m.confirmed})

    def _hyp(self, hk):
        from .measures import MEASURES
        h = HYPOTHESES[hk]
        have = set(self.landmarks())
        ev = [(m, d) for m, d in h.evidence if all(n in have for n in MEASURES[m].needs)]
        missing = sorted({n for m, _ in h.evidence for n in MEASURES[m].needs} - have)
        if not ev:
            return Claim("unmeasured", detail={"meaning": h.meaning, "missing": missing, "margin": -np.inf})
        names = self._used({n for m, _ in ev for n in MEASURES[m].needs})
        norms = {m: self.norm(m) for m, _ in ev}

        def score(x):
            p = to_patient_frame(x)
            return float(np.mean([d * (MEASURES[m].fn(p) - norms[m][0]) / norms[m][1] for m, d in ev]))

        sub = self._sub(names)
        b = bounded(score, sub, self._radii(names), scale=self.cfg("bound_scale"), axes=self._axes(sub))
        t = self.cfg("support")
        lo, hi = b.value - b.bound, b.value + b.bound
        if lo >= t:
            state, margin, toward = "yes", lo - t, -1
        elif hi < t:
            state, margin, toward = "no", t - hi, 1
        else:
            state, margin, toward = "unsure", -min(t - lo, hi - t), 0
        # The hypothesis is evidence for its concern; only the concern claim gates the case, so the harness
        # sees no margin here and the real one is kept in the detail.
        return Claim(state, (b.value,), (b.bound,), (toward,), detail={
            "meaning": h.meaning, "margin": margin, "shares": b.shares, "missing": missing,
            "evidence": [(m, d) for m, d in ev], "worst": b.worst, "spread": b.spread})

    def _concern(self, ck):
        hyps = {hk: self.h.claims[f"hyp:{hk}"] for hk in CONCERNS[ck].hypotheses}
        value = tuple(c.value[0] for c in hyps.values() if c.value)
        bound = tuple(c.bound[0] for c in hyps.values() if c.bound)
        toward = tuple(c.toward[0] for c in hyps.values() if c.toward)
        margin = min(c.detail["margin"] for c in hyps.values())
        base = dict(value=value, bound=bound, toward=toward, margin=margin, needs_approval=True)
        missing = sorted({n for c in hyps.values() for n in c.detail.get("missing", ())})
        if any(c.decision == "unmeasured" for c in hyps.values()) or missing:
            return Claim("incomplete", **{**base, "margin": -np.inf}, acceptable=False,
                         why="缺少点：" + "、".join(missing), detail={"missing": missing})
        unsure = [hk for hk, c in hyps.items() if c.decision == "unsure"]
        sure = [hk for hk, c in hyps.items() if c.decision == "yes"]
        if unsure and sure and self.cfg("intent_first"):
            # the rule: one holds -> that one; several -> the one the patient means. If the patient means a hypothesis
            # that surely holds, every way the unsure ones can fall gives that same conclusion.
            chosen = self.h.inputs.get(f"answer:{ck}")
            if chosen in sure:
                return Claim(f"grounded:{chosen}", **base, detail={"by": "patient", "options": sure + unsure})
            if chosen is None:
                options = [(hk, HYPOTHESES[hk].meaning) for hk in sure + unsure]
                return Claim("ambiguous", **base, acceptable=False, why="有的解释确定成立、有的不确定，先问病人指哪一种",
                             detail={"options": options,
                                     "question": "您说的更接近哪一种：" + "，还是".join(m for _, m in options) + "？"})
        if unsure:
            shares = {}
            for hk in unsure:
                c = hyps[hk]
                for n, s in c.detail["shares"]:
                    shares[n] = shares.get(n, 0.0) + s * c.bound[0]
            total = sum(shares.values()) or 1.0
            ranked = sorted(((n, s / total) for n, s in shares.items()), key=lambda t: -t[1])
            return Claim("uncertain", **base, acceptable=False,
                         why="结论取决于点位误差：" + "、".join(HYPOTHESES[h].meaning for h in unsure),
                         detail={"shares": ranked, "unsure": unsure})
        yes = [hk for hk, c in hyps.items() if c.decision == "yes"]
        if len(yes) == 1:
            return Claim(f"grounded:{yes[0]}", **base, detail={"by": "measures"})
        if yes:
            chosen = self.h.inputs.get(f"answer:{ck}")
            if chosen in yes:
                return Claim(f"grounded:{chosen}", **base, detail={"by": "patient", "options": yes})
            options = [(hk, HYPOTHESES[hk].meaning) for hk in yes]
            return Claim("ambiguous", **base, acceptable=False, why="几种解释都成立，需要问病人",
                         detail={"options": options,
                                 "question": "您说的更接近哪一种：" + "，还是".join(m for _, m in options) + "？"})
        t = self.cfg("support")
        if any(c.value and c.value[0] >= t / 2 for c in hyps.values()):
            return Claim("mild", **base)
        return Claim("mismatch", **base, detail={"other": self._other_findings(ck)})

    def _other_findings(self, ck):
        cited = {m for hk in CONCERNS[ck].hypotheses for m, _ in HYPOTHESES[hk].evidence}
        out = []
        for key, c in self.h.claims.items():
            if key.startswith("measure:") and key[8:] not in cited and abs(c.detail["z"]) - c.detail["z_bound"] >= 2.0:
                out.append((key[8:], c.value[0], c.detail["z"]))
        return out

    def _plan_basis(self, dof):
        grounded = self._grounded()
        why = [ck for ck, hk in grounded.items() if dof in HYPOTHESES[hk].dof]
        if why:
            return Claim("supported", detail={"concerns": why})
        return Claim("unsupported", acceptable=False, why=f"没有成立的结论支持移动 {DOF_ZH.get(dof, dof)}")

    def _plan_target(self, dof):
        diff = self.h.inputs.get("plan")[dof] - self.h.inputs.get(f"target:{dof}")
        tol = self.cfg("target_tol")
        if abs(diff) <= tol:
            return Claim("meets", (diff,), (0.0,), (int(np.sign(diff)),), margin=tol - abs(diff))
        return Claim("misses", (diff,), (0.0,), margin=abs(diff) - tol, acceptable=False,
                     why=f"方案和病人目标相差 {diff:+.1f} mm")

    def _predicted_z(self, key, moves):
        """z interval of a measure after the plan: soft-tissue response low..high, widened by the landmark bound."""
        from .measures import MEASURES
        m = MEASURES[key]
        names = self._used(m.needs)
        sub, rad = self._sub(names), self._radii(names)
        fns = [lambda x, lv=lv: m.fn(predict.apply(to_patient_frame(x), moves, lv)) for lv in range(3)]
        b = bounded(fns[1], sub, rad, scale=self.cfg("bound_scale"), axes=self._axes(sub))
        vals = [f(sub) for f in fns]
        mean, sd = self.norm(key)
        before = m.fn(to_patient_frame(sub))
        moved = max(abs(v - before) for v in vals)
        return (min(vals) - b.bound - mean) / sd, (max(vals) + b.bound - mean) / sd, (before - mean) / sd, moved

    def _plan_measure(self, key):
        zlo, zhi, zb, _ = self._predicted_z(key, _moves(self.h.inputs.get("plan")))
        ok = self.cfg("ok")
        worst = max(abs(zlo), abs(zhi))
        detail = {"z_before": zb, "z_after": (zlo, zhi)}
        if worst <= ok:
            return Claim("resolved", (zlo, zhi), (0.0, 0.0), (-1, 1), margin=ok - worst, needs_approval=True,
                         detail=detail)
        if zlo > ok or zhi < -ok:
            return Claim("not_resolved", (zlo, zhi), (0.0, 0.0), margin=min(abs(zlo), abs(zhi)) - ok,
                         acceptable=False, needs_approval=True, why="预测区间整体在正常范围外", detail=detail)
        return Claim("uncertain", (zlo, zhi), (0.0, 0.0), margin=ok - worst, needs_approval=True,
                     why="预测区间跨过正常范围边界（软组织反应和点位误差）", detail=detail)

    def _plan_side(self, others):
        moves = _moves(self.h.inputs.get("plan"))
        alarm = self.cfg("alarm")
        flagged, margin, rows = [], np.inf, []
        for key in others:
            zlo, zhi, zb, moved = self._predicted_z(key, moves)
            if abs(zb) >= alarm or moved < 1e-6:
                continue  # abnormal before the plan, or untouched by it: not a side effect of the plan
            worst = max(abs(zlo), abs(zhi))
            rows.append((key, zb, zlo, zhi))
            if worst >= alarm:
                flagged.append(key)
            margin = min(margin, alarm - worst)
        if flagged:
            return Claim("possible", margin=margin, needs_approval=True, acceptable=False,
                         why="可能的副作用：" + "、".join(flagged), detail={"flagged": flagged, "rows": rows})
        return Claim("none", margin=margin, needs_approval=True, detail={"rows": rows})

    # ---- running the chain -----------------------------------------------------------------------------------
    def evaluate(self):
        return self.h.evaluate(self.specs())

    def target_range(self, hk):
        """Range the patient chooses from along the hypothesis's first degree of freedom: from no movement up to
        the far end of the geometric range that brings its measures within ±ok SD. Partial correction is a valid
        choice; the plan claims then say whether it is enough."""
        from .measures import MEASURES
        dof = HYPOTHESES[hk].dof[0]
        have = set(self.landmarks())
        targets = [m for m, _ in HYPOTHESES[hk].evidence if all(n in have for n in MEASURES[m].needs)]
        best, good = predict.suggest(to_patient_frame(self.landmarks()), dof, targets, ok=self.cfg("ok"))
        far = (good[1] if best >= 0 else good[0]) if good else best
        return dof, best, ((0.0, max(far, 0.0)) if best >= 0 else (min(far, 0.0), 0.0))

    def next_steps(self, outcomes):
        """Moves along the chain once a concern is signed: the patient's target, then a draft plan."""
        plan = self.h.inputs.get("plan") or {}
        steps = []
        for key, o in outcomes.items():
            if not key.startswith("concern:") or o.outcome not in ("reuse", "carry", "ok"):
                continue
            if not o.claim.decision.startswith("grounded:"):
                continue
            hk = o.claim.decision.split(":", 1)[1]
            dof, best, (lo, hi) = self.target_range(hk)
            if not self.h.inputs.version(f"target:{dof}"):
                steps.append(Action("elicit_target", (key,), {"dof": dof, "lo": lo, "hi": hi},
                                    reason=f"结论已签，问病人想沿 {DOF_ZH[dof]} 改多少"))
            elif dof not in plan:
                steps.append(Action("propose_plan", (key,), {"dof": dof, "lo": lo, "hi": hi},
                                    reads=(f"target:{dof}", "plan"), reason="按病人目标起草方案"))
        return steps

    def attempts(self, action, **match):
        return sum(1 for r in self.h.requests
                   if r.action == action and all(r.args.get(k) == v for k, v in match.items()))

    def open(self, action):
        req = self.h.dispatch(action.name, action.keys, action.args, action.reads)
        self._actions[req.id] = action
        return req

    def deliver(self, req, result):
        return self.h.receive(req, partial(self._apply, self._actions[req.id], result))

    def execute(self, action, tools):
        req = self.open(action)
        if action.name == "propose_plan":
            result = None
        elif action.name == "clinician_review":
            result = tools.clinician_review(self.review_items(action.keys), self)
        else:
            result = getattr(tools, action.name)(**self._tool_args(action))
        self.deliver(req, result)
        return req

    def _tool_args(self, a):
        if a.name in ("refine_landmark", "independent_estimate"):
            n = a.args["name"]
            return {"name": n, "xyz": self.landmarks()[n], "radius": self.radius(n)}
        if a.name in ("request_landmark", "screen_landmarks"):
            return {"names": a.args["names"]}
        if a.name == "ask_patient":
            return {"concern": a.args["concern"], "question": a.args["question"], "options": a.args["options"]}
        if a.name == "elicit_target":
            return {"dof": a.args["dof"], "lo": a.args["lo"], "hi": a.args["hi"]}
        raise KeyError(a.name)

    def review_items(self, keys):
        return [{"key": k, "decision": self.h.claims[k].decision, "why": self.h.claims[k].why,
                 "robust": self.h.claims[k].robust, "acceptable": self.h.claims[k].acceptable,
                 "detail": self.h.claims[k].detail} for k in keys]

    def _apply(self, a, result):
        if a.name in ("refine_landmark", "request_landmark"):
            pairs = {a.args["name"]: result} if a.name == "refine_landmark" else result
            for n, (xyz, r) in pairs.items():
                self.correct_landmark(n, xyz, r, author=f"tool:{a.name}")
        elif a.name == "independent_estimate":
            self._second_opinion(a.args["name"], *result, author="tool:independent")
        elif a.name == "screen_landmarks":
            for n, (xyz, r) in result.items():
                self._second_opinion(n, xyz, r, author="tool:screen")
        elif a.name == "ask_patient" and a.args["concern"] == "_intake":
            self.h.set("picked", list(self.h.inputs.get("picked") or []) + [result], "patient", "追问时选的关注点")
        elif a.name == "ask_patient":
            self.answer(a.args["concern"], result)
        elif a.name == "elicit_target":
            self.set_target(a.args["dof"], result, note="二选一逐步缩小得到")
        elif a.name == "propose_plan":
            dof = a.args["dof"]
            mm = float(np.clip(self.h.inputs.get(f"target:{dof}"), a.args["lo"], a.args["hi"]))
            plan = dict(self.h.inputs.get("plan") or {})
            plan[dof] = round(mm, 1)
            self.set_plan(plan, author="system", note="草稿：病人目标截到几何可行范围内，待医生签字")
        elif a.name == "clinician_review":
            for verdict in result:
                kind = verdict[0]
                if kind == "approve":
                    self.h.approve(verdict[1], "医生", verdict[2] if len(verdict) > 2 else "")
                elif kind == "accept":
                    self.h.approve(verdict[1], "医生", verdict[2], override=True)
                elif kind == "correct":
                    _, n, xyz, r, note = verdict
                    self.correct_landmark(n, xyz, r, author="clinician", note=note)
                elif kind == "plan":
                    self.set_plan(verdict[1], note=verdict[2])
                elif kind == "norm":
                    _, m, (mean, sd), note = verdict
                    self.set_norm(m, mean, sd, note=note)
                else:
                    raise ValueError(kind)
        else:
            raise KeyError(a.name)

    def _second_opinion(self, n, xyz, r, author):
        """Another source's estimate of landmark n with its own radius r. Agreeing and sharper: adopt it. Agreeing:
        keep. Disagreeing (farther apart than both radii): at least one source is wrong and the true point lies in
        one of the two balls, so the radius grows to cover both."""
        cur, rc = self.landmarks()[n], self.radius(n)
        d = float(np.linalg.norm(np.asarray(xyz) - cur))
        if d <= r + rc:
            if r < rc:
                self.correct_landmark(n, xyz, r, author=author, note=f"两个来源一致（相距 {d:.1f} mm）")
            else:
                self.h.note("check", f"{n}：独立估计一致（相距 {d:.1f} mm），半径不变")
        else:
            self.h.set(f"r:{n}", d + max(r, rc), author, f"两个来源不一致（相距 {d:.1f} mm），放大半径")

    def run(self, tools, controller=None, max_rounds=40):
        """Evaluate, let the controller pick one action, carry it out; stop when nothing is left, then commit."""
        controller = controller or RuleController()
        for _ in range(max_rounds):
            actions = controller.choose(self, self.evaluate())
            if not actions:
                break
            self.execute(actions[0], tools)
        self.evaluate()
        return self.h.commit()

    def cost(self):
        counts = {}
        for r in self.h.requests:
            counts[r.action] = counts.get(r.action, 0) + 1
        return counts, sum(ACTIONS[a][1] * k for a, k in counts.items())

    # ---- report ----------------------------------------------------------------------------------------------
    def report(self):
        """The last committed version in plain Chinese. Only committed claims are cited."""
        from .measures import MEASURES
        if not self.h.commits:
            return "还没有提交的版本。"
        snap = self.h.commits[-1]
        claims, outcomes, approvals = snap["claims"], snap["outcomes"], snap["approvals"]
        inp = self.h.inputs

        def at(name):  # the input as it was when this version was committed
            hist = [e for e in inp.history(name) if e.state <= snap["state"]]
            return hist[-1] if hist else None

        unit = {"deg": "°", "mm": " mm", "%": "%", "": ""}
        support = at("cfg:support").value
        lines = [f"问诊记录 第 {snap['version']} 版（状态 {snap['state']}）"]
        comp = at("complaint")
        lines.append(f"主诉：「{comp.value}」（{comp.author}，第 {comp.version} 版）" if comp else "主诉：无")
        picked = at("picked")
        if picked:
            lines.append("追问后病人选的关注点：" + "、".join(CONCERN_ZH.get(k, k) for k in picked.value))
        for ck in [k.split(":", 1)[1] for k in claims if k.startswith("concern:")]:
            c = claims[f"concern:{ck}"]
            lines.append(f"\n关注点「{CONCERN_ZH.get(ck, ck)}」")
            if c.decision.startswith("grounded:"):
                hk = c.decision.split(":", 1)[1]
                by = "，几种解释都成立，按病人的选择" if c.detail.get("by") == "patient" else ""
                lines.append(f"  结论：测量支持“{HYPOTHESES[hk].meaning}”{by}")
            elif c.decision == "mild":
                lines.append("  结论：方向和病人说的一致，但仍在正常范围内")
            elif c.decision == "mismatch":
                lines.append("  结论：测量不支持这一说法")
                for m, v, z in c.detail.get("other", []):
                    lines.append(f"  另见异常：{MEASURES[m].name} {v:.1f}，{z:+.1f} SD")
            else:
                lines.append(f"  结论：未定（{c.why}）")
            lines.append("  " + self._signoff(f"concern:{ck}", outcomes, approvals))
            for hk in CONCERNS[ck].hypotheses:
                hc = claims[f"hyp:{hk}"]
                if not hc.value:
                    lines.append(f"  · {HYPOTHESES[hk].meaning}：缺少点，无法测量")
                    continue
                verdict = {"yes": "成立", "no": "不成立", "unsure": "不确定"}.get(hc.decision, hc.decision)
                lines.append(f"  · {HYPOTHESES[hk].meaning}：{verdict}（得分 {hc.value[0]:+.2f} ± {hc.bound[0]:.2f}，"
                             f"阈值 {support:.1f}）")
                for m, _ in hc.detail.get("evidence", []):
                    mc = claims[f"measure:{m}"]
                    lines.append(f"      {mc.detail['name']} {mc.value[0]:.2f}{unit.get(mc.detail['unit'], '')}"
                                 f"（误差界 ±{mc.bound[0]:.2f}），{mc.detail['z']:+.1f} ± {mc.detail['z_bound']:.1f} SD")
        pe = at("plan")
        plan = pe.value if pe else {}
        if plan:
            lines.append("\n方案")
            for dof, mm in plan.items():
                te = at(f"target:{dof}")
                tgt = te.value if te else None
                t = f"；病人目标 {tgt:+.1f} mm" if tgt is not None else ""
                lines.append(f"  {DOF_ZH.get(dof, dof)} {mm:+.1f} mm（{pe.author}，第 {pe.version} 版）{t}")
                tc = claims.get(f"plan:target:{dof}")
                if tc is not None:
                    lines.append(f"  与病人目标：{'在容差内' if tc.decision == 'meets' else '超出容差'}（差 {tc.value[0]:+.1f} mm）  "
                                 + self._signoff(f"plan:target:{dof}", outcomes, approvals))
            for key, c in claims.items():
                if key.startswith("plan:") and key[5:] in MEASURES:
                    lo, hi = c.detail["z_after"]
                    lines.append(f"  预测 {MEASURES[key[5:]].name}：术前 {c.detail['z_before']:+.1f} SD → 术后 "
                                 f"[{lo:+.1f}, {hi:+.1f}] SD，{PLAN_ZH[c.decision]}  " + self._signoff(key, outcomes, approvals))
            side = claims.get("plan:side")
            if side is not None:
                s = "无" if side.decision == "none" else "可能：" + "、".join(MEASURES[k].name for k in side.detail["flagged"])
                lines.append(f"  副作用：{s}  " + self._signoff("plan:side", outcomes, approvals))
        if snap["archived"]:
            lines.append("\n需人工检查（结果返回前输入已变，未采用）")
            for r in snap["archived"]:
                lines.append(f"  #{r.id} {r.action}：{r.note}")
        q = at("cfg:bound_scale").value
        lines.append("\n误差界：" + ("最坏情况（假设各点同时偏到半径边缘、方向最不利）" if not q else
                                   f"标定系数 q = {q:.2f} 乘以各点影响的平方和开方（在有真值的标定病例上覆盖 90%）"))
        edited = [n[3:] for n in inp.names("lm:") if at(n) and at(n).author != "system"]
        lines.append(f"\n来源：{len(inp.names('lm:'))} 个点，其中 {len(edited)} 个经过精修、补点或医生修改"
                     + (f"（{'、'.join(edited)}）" if edited else "") + "。")
        if any(not MEASURES[k].confirmed for k in MEASURES):
            lines.append("常模为占位值，未经医生确认；所有结论只用于验证流程。")
        return "\n".join(lines)

    def _signoff(self, key, outcomes, approvals):
        o, a = outcomes.get(key), approvals.get(key)
        if o is None:
            return ""
        if a is None:
            return "[自动核对通过]" if o.outcome in ("ok", "reuse", "carry") else f"[{OUTCOME_ZH[o.outcome]}]"
        extra = f"，接受不确定性：{a.note}" if a.override else ""
        if o.outcome == "carry":
            return f"[医生于状态 {a.state} 审核{extra}；之后的改动未越过余量，沿用：{o.reason}]"
        return f"[医生于状态 {a.state} 审核{extra}]"


class RuleController:
    """Picks the next action from the closed table by fixed priorities. An LLM controller has the same interface."""

    def __init__(self, floor=0.6, max_refine=1, max_independent=1, max_questions=2, min_share=0.05, screen=False):
        self.floor, self.max_refine, self.max_independent = floor, max_refine, max_independent
        self.max_questions, self.min_share, self.screen = max_questions, min_share, screen

    def choose(self, c, outcomes):
        if self.screen and not c.attempts("screen_landmarks") and any(k.startswith("concern:") for k in outcomes):
            # one pass of the second detector over every landmark a concern reads, before anything is refined
            names = sorted({d[3:] for k, o in outcomes.items() if k.startswith("concern:")
                            for d in o.claim.deps if d.startswith("lm:")})
            return [Action("screen_landmarks", (), {"names": names}, reads=tuple(f"lm:{n}" for n in names),
                           reason="第二个检测模型复核点位，找出超出半径的大错")]
        acts, review = [], []
        for key, o in outcomes.items():
            cl = o.claim
            if key == "intake":
                if cl.decision == "unrecognized" and c.attempts("ask_patient", concern="_intake") < self.max_questions:
                    acts.append(Action("ask_patient", (key,), {"concern": "_intake", "question": cl.detail["question"],
                                                               "options": cl.detail["options"]}, reason=cl.why))
                continue  # an empty complaint waits for the patient
            if o.outcome == "recheck" and key.startswith("concern:"):
                ck = key.split(":", 1)[1]
                if cl.decision == "incomplete":
                    acts.append(Action("request_landmark", (key,), {"names": cl.detail["missing"]}, reason=cl.why))
                elif cl.decision == "uncertain":
                    acts.append(self._resolve(c, key, cl))
                elif cl.decision == "ambiguous" and c.attempts("ask_patient", concern=ck) < self.max_questions:
                    acts.append(Action("ask_patient", (key,), {"concern": ck, "question": cl.detail["question"],
                                                               "options": cl.detail["options"]}, reason=cl.why))
                else:
                    review.append(key)
            elif o.outcome in ("recheck", "review"):
                review.append(key)
        if review:
            acts.append(Action("clinician_review", tuple(review), reason="；".join(
                f"{k}：{outcomes[k].reason}" for k in review)))
        return acts + c.next_steps(outcomes)

    def _resolve(self, c, key, cl):
        """Coarse to fine on the landmark that drives the undecided score most: refine it, then check it against an
        independent source, then hand the concern to the clinician."""
        for name, share in cl.detail["shares"]:
            if share < self.min_share:
                break  # the rest barely move the score; refining them would not settle it
            if c.radius(name) > self.floor and c.attempts("refine_landmark", name=name) < self.max_refine:
                return Action("refine_landmark", (key,), {"name": name},
                              reason=f"{name} 占不确定度的 {100 * share:.0f}%")
            if c.attempts("independent_estimate", name=name) < self.max_independent and c.radius(name) > self.floor:
                return Action("independent_estimate", (key,), {"name": name},
                              reason=f"{name} 已精修，用独立来源核对")
        return Action("clinician_review", (key,), reason="精修和独立核对后仍不确定")

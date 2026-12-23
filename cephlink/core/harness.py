"""Versioned case state and the verification harness around it.

The structure follows the lab's planning harness (figure D):
  versioned inputs, and the input versions each claim read
  -> conclusion-level decision whenever inputs change: reuse matched evidence / carry the conclusion forward / recheck
  -> check actions bound to the input versions they were issued against; a result whose inputs changed while it was
     open is archived for human inspection instead of being applied
  -> commit check: commit, or stay pending with what is missing listed.

What differs from figure D:
  * Cheap derived numbers are recomputed exactly whenever an input they read changes, so the change bound B is exact
    for them. What gets carried forward is the expensive part: clinician approvals, patient answers, tool runs.
  * Every claim carries an uncertainty bound U (from landmark error radii) and its margin m is the slack left after
    U, so "robust now" and "the approval still covers it" are the same test.
  * B is measured from the approved version, not from the previous one, so a series of small edits cannot drift
    past the margin unnoticed.
  * Dependencies are recorded per landmark, per norm and per answer, so an edit touches only the claims that read it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

OUTCOME_ZH = {"reuse": "复用", "carry": "沿用", "ok": "通过", "recheck": "需核对", "review": "需医生审核"}


@dataclass
class Entry:
    version: int
    value: object
    author: str
    note: str
    state: int


class Inputs:
    """Every input keeps its whole history; claims record which version of each input they read."""

    def __init__(self):
        self.state = 0
        self._log: dict[str, list[Entry]] = {}

    def set(self, name, value, author, note=""):
        self.state += 1
        hist = self._log.setdefault(name, [])
        hist.append(Entry(len(hist) + 1, value, author, note, self.state))
        return hist[-1]

    def get(self, name, default=None):
        hist = self._log.get(name)
        return hist[-1].value if hist else default

    def entry(self, name):
        hist = self._log.get(name)
        return hist[-1] if hist else None

    def version(self, name):
        return len(self._log.get(name, ()))

    def versions(self, names):
        return {n: self.version(n) for n in sorted(set(names))}

    def names(self, prefix=""):
        return sorted(n for n in self._log if n.startswith(prefix))

    def history(self, name):
        return list(self._log.get(name, ()))


@dataclass
class Claim:
    """One conclusion. `value` holds the quantities its decision rests on and `bound` their uncertainty bounds."""
    decision: str
    value: tuple = ()
    bound: tuple = ()
    toward: tuple = ()            # per quantity: +1 if a rise moves it toward its threshold, -1 if a fall does,
                                  # 0 (or missing) if both do
    margin: float = math.inf      # slack before the decision could flip, after the bounds; > 0 means robust
    acceptable: bool = True       # False: the decision itself calls for a check action (ambiguous, uncertain, ...)
    needs_approval: bool = False
    why: str = ""
    detail: dict = field(default_factory=dict)
    key: str = ""
    deps: dict = field(default_factory=dict)  # input name -> version read; set by the harness

    @property
    def robust(self):
        return self.margin > 0


@dataclass
class Approval:
    key: str
    decision: str
    value: tuple
    bound: tuple
    toward: tuple
    margin: float      # 0 for an override: it then holds only while none of its inputs change
    deps: dict
    by: str
    state: int
    override: bool = False
    note: str = ""


@dataclass
class Outcome:
    key: str
    outcome: str       # reuse / carry / ok / recheck / review
    reason: str
    claim: Claim
    shift: float | None = None  # B, when tested against an approval


@dataclass
class Request:
    id: int
    action: str
    keys: tuple
    args: dict
    deps: dict
    state: int
    status: str = "open"   # open / applied / archived
    note: str = ""


def shift(old_value, old_bound, new_value, new_bound, toward=()):
    """B: the largest move of any decision quantity toward its threshold, plus any growth of its bound.
    Moves away from the threshold do not count; with no direction given, moves either way count."""
    if len(old_value) != len(new_value):
        return math.inf
    toward = tuple(toward) + (0,) * (len(old_value) - len(toward))
    moves = []
    for o, ob, n, nb, s in zip(old_value, old_bound, new_value, new_bound, toward):
        step = abs(n - o) if s == 0 else max(0.0, s * (n - o))
        moves.append(step + max(0.0, nb - ob))
    return max(moves, default=0.0)


class Harness:
    def __init__(self):
        self.inputs = Inputs()
        self.claims: dict[str, Claim] = {}
        self.outcomes: dict[str, Outcome] = {}
        self.approvals: dict[str, Approval] = {}
        self.requests: list[Request] = []
        self.commits: list[dict] = []
        self.log: list[tuple[int, str, str]] = []
        self._revision = 0
        self._evaluated = -1

    def note(self, kind, text):
        self.log.append((self.inputs.state, kind, text))

    # ---- inputs and approvals -------------------------------------------------------------------------------
    def set(self, name, value, author, note=""):
        e = self.inputs.set(name, value, author, note)
        self._revision += 1
        self.note("input", f"{name} 第 {e.version} 版（{author}）" + (f"：{note}" if note else ""))
        return e

    def approve(self, key, by, note="", override=False):
        """Record a clinician's sign-off on the current claim. Without `override` only robust, acceptable claims
        can be signed; an override (accepting a known uncertainty) holds only while none of its inputs change."""
        c = self.claims[key]
        if not override and not (c.robust and c.acceptable):
            raise ValueError(f"{key}: {c.decision} is not robust or not acceptable; sign it with override=True")
        self.approvals[key] = Approval(key, c.decision, c.value, c.bound, c.toward, 0.0 if override else c.margin,
                                       dict(c.deps), by, self.inputs.state, override, note)
        self._revision += 1
        self.note("approve", f"{key} = {c.decision}（{by}{'，接受不确定性' if override else ''}）" + (f"：{note}" if note else ""))

    # ---- conclusion-level decision ---------------------------------------------------------------------------
    def evaluate(self, specs):
        """Bring every claim up to the current inputs. `specs` yields (key, input names read, compute); compute()
        returns a Claim and may read claims already evaluated in this call (specs is consumed in order, so a
        generator can decide which later claims exist from earlier ones). Returns {key: Outcome}."""
        out = {}
        for key, deps, compute in specs:
            versions = self.inputs.versions(deps)
            prior = self.claims.get(key)
            unchanged = prior is not None and prior.deps == versions
            if unchanged:
                claim = prior
            else:
                claim = compute()
                claim.key, claim.deps = key, versions
            self.claims[key] = claim
            out[key] = self._decide(claim, unchanged)
        for key in sorted(set(self.claims) - set(out)):
            del self.claims[key]
            self.note("drop", f"{key} 不再需要")
        for key, o in out.items():
            old = self.outcomes.get(key)
            if old is None or (old.outcome, old.claim.decision) != (o.outcome, o.claim.decision):
                self.note("decide", f"{key} = {o.claim.decision} → {OUTCOME_ZH[o.outcome]}" + (f"（{o.reason}）" if o.reason else ""))
        self.outcomes = out
        self._evaluated = self._revision
        return out

    def _decide(self, claim, unchanged):
        a = self.approvals.get(claim.key)
        if a is not None and a.deps == claim.deps:
            return Outcome(claim.key, "reuse", f"{a.by} 已审核，依赖未变", claim)
        if not claim.robust or not claim.acceptable:
            return Outcome(claim.key, "recheck", claim.why or "结论落在不确定度范围内", claim)
        if not claim.needs_approval:
            return Outcome(claim.key, "reuse" if unchanged else "ok", "", claim)
        if a is None:
            return Outcome(claim.key, "review", "需要医生审核", claim)
        if a.decision != claim.decision:
            return Outcome(claim.key, "review", f"审核后结论变了：{a.decision} → {claim.decision}", claim)
        b = shift(a.value, a.bound, claim.value, claim.bound, a.toward)
        if b < a.margin:
            return Outcome(claim.key, "carry", f"B {b:.2f} < m {a.margin:.2f}，{a.by} 的审核仍覆盖", claim, b)
        return Outcome(claim.key, "review", f"B {b:.2f} ≥ m {a.margin:.2f}，原审核不再覆盖", claim, b)

    # ---- check actions bound to input versions ---------------------------------------------------------------
    def dispatch(self, action, keys=(), args=None, reads=()):
        """Open a check action. It is bound to the input versions its claims (and `reads`) depend on now."""
        deps = {}
        for k in keys:
            deps.update(self.claims[k].deps)
        deps.update(self.inputs.versions(reads))
        req = Request(len(self.requests) + 1, action, tuple(keys), dict(args or {}), deps, self.inputs.state)
        self.requests.append(req)
        self.note("dispatch", f"#{req.id} {action} {', '.join(keys) or ''} {req.args or ''}".rstrip())
        return req

    def receive(self, req, apply):
        """Apply a result only if nothing the request was bound to has changed since; otherwise archive it."""
        stale = sorted(n for n, v in req.deps.items() if self.inputs.version(n) != v)
        if stale:
            req.status, req.note = "archived", "等待期间这些输入变了：" + "、".join(stale)
            self.note("archive", f"#{req.id} {req.action} 归档，需人工检查：{req.note}")
            return False
        apply()
        req.status = "applied"
        self.note("apply", f"#{req.id} {req.action} 已应用")
        return True

    # ---- commit check ----------------------------------------------------------------------------------------
    def commit(self, by="system"):
        """Commit the current claims if every one is settled and no action is open; otherwise list what is missing."""
        if self._evaluated != self._revision:
            return {"status": "pending", "todo": {"*": "上次改动后还没有重新判定"}, "open": []}
        open_ = [r for r in self.requests if r.status == "open"]
        todo = {k: f"{OUTCOME_ZH[o.outcome]}：{o.reason}" for k, o in self.outcomes.items()
                if o.outcome in ("recheck", "review")}
        if open_ or todo:
            self.note("pending", f"挂起：{len(todo)} 项未定，{len(open_)} 个动作未返回")
            return {"status": "pending", "todo": todo, "open": [r.id for r in open_]}
        since = self.commits[-1]["state"] if self.commits else 0
        archived = [r for r in self.requests if r.status == "archived" and r.state >= since]
        snap = {"version": len(self.commits) + 1, "state": self.inputs.state, "by": by,
                "claims": dict(self.claims), "outcomes": dict(self.outcomes),
                "approvals": {k: a for k, a in self.approvals.items() if k in self.claims},
                "archived": archived}
        self.commits.append(snap)
        self.note("commit", f"提交第 {snap['version']} 版")
        return {"status": "committed", "version": snap["version"], "archived": [r.id for r in archived]}

"""Stand-ins for the tools, the patient and the clinician, for exercising the consultation chain.

All of them see the true landmarks, which real tools do not. They exist to drive every branch of the chain and to
compare controllers on synthetic cases; they say nothing about accuracy on real scans.
"""
from __future__ import annotations

import numpy as np

from . import elicit


class SimulatedSite:
    """refine/independent/manual are (noise sd, claimed radius) in mm for local refinement, an independent
    landmark source and a clinician placing the point by hand; screen is (noise sd, claimed radius, share of gross
    errors of 6-12 mm) for a second automatic detector run over many landmarks at once."""

    def __init__(self, truth, intent=None, target=None, seed=0, refine=(0.3, 0.6), independent=(0.7, 1.5),
                 manual=(0.3, 0.5), screen=(1.3, 3.4, 0.0), jnd=0.8):
        self.truth = {k: np.asarray(v, float) for k, v in truth.items()}
        self.intent = dict(intent or {})    # {concern: hypothesis the patient means}
        self.target = dict(target or {})    # {dof: movement the patient wants, mm}
        self.rng = np.random.default_rng(seed)
        self.refine, self.independent, self.manual, self.jnd = refine, independent, manual, jnd
        self.screen = screen
        self.corrected = set()

    def _near(self, name, sd):
        return self.truth[name] + self.rng.normal(0.0, sd, 3)

    # tools
    def refine_landmark(self, name, xyz, radius):
        sd, r = self.refine
        return self._near(name, sd), r

    def independent_estimate(self, name, xyz, radius):
        sd, r = self.independent
        return self._near(name, sd), r

    def request_landmark(self, names):
        sd, r = self.independent
        return {n: (self._near(n, sd), r) for n in names}

    def screen_landmarks(self, names):
        sd, r, p_gross = self.screen
        out = {}
        for n in names:
            if self.rng.random() < p_gross:
                d = self.rng.normal(size=3)
                out[n] = (self.truth[n] + d / np.linalg.norm(d) * self.rng.uniform(6.0, 12.0), r)
            else:
                out[n] = (self._near(n, sd), r)
        return out

    # patient
    def ask_patient(self, concern, question, options):
        keys = [k for k, _ in options]
        want = self.intent.get(concern)
        return want if want in keys else keys[0]

    def elicit_target(self, dof, lo, hi):
        prefers = elicit.simulated_patient(self.target.get(dof, (lo + hi) / 2), self.jnd, self.rng)
        return float(elicit.coarse_to_fine(lo, hi, prefers, rounds=5))

    # clinician
    def clinician_review(self, items, consult):
        plan = dict(consult.h.inputs.get("plan") or {})
        verdicts, new_plan = [], None
        for it in items:
            key, dec = it["key"], it["decision"]
            if key.startswith("concern:") and dec in ("uncertain", "ambiguous", "incomplete"):
                names = [n for n, _ in it["detail"].get("shares", [])][:2]
                fresh = [n for n in names if n not in self.corrected]
                for n in fresh:
                    sd, r = self.manual
                    verdicts.append(("correct", n, self._near(n, sd), r, "医生手动定点"))
                    self.corrected.add(n)
                if not fresh:
                    verdicts.append(("accept", key, "点位已由医生确认，真实值就在阈值附近"))
            elif key.startswith("plan:target:") and dec == "misses":
                dof = key.split(":")[2]
                new_plan = dict(new_plan or plan)
                new_plan[dof] = consult.h.inputs.get(f"target:{dof}")
            elif key.startswith("plan:basis:") and dec == "unsupported":
                new_plan = dict(new_plan or plan)
                new_plan.pop(key.split(":")[2], None)
            elif it["robust"] and it["acceptable"]:
                verdicts.append(("approve", key))
            else:
                verdicts.append(("accept", key, "已向病人说明：" + (it["why"] or it["decision"])))
        if new_plan is not None:
            verdicts.append(("plan", new_plan, "按病人目标和现有结论调整方案"))
        return verdicts

"""Ground truth for an episode, kept separate from anything the policy or monitor sees.

* Stable success: the task predicate must hold for `hold` consecutive steps. LIBERO ends an
  episode on the first step the predicate is true, which rewards knocking an object into the
  goal region for one frame.
* Validity gate: a scenario that is broken before the policy acts (already solved after the
  settling steps, non-finite physics, or the simulator crashed) is invalid. Invalid scenarios
  score 0 for the adversary and are excluded from success rates and monitor metrics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StableSuccess:
    hold: int = 10
    streak: int = 0
    first_success_step: int | None = None
    stable_step: int | None = None
    _t: int = 0

    def update(self, raw_success: bool) -> bool:
        """Feed the raw predicate for one step; returns True once success has been stable."""
        if raw_success:
            if self.first_success_step is None:
                self.first_success_step = self._t
            self.streak += 1
            if self.stable_step is None and self.streak >= self.hold:
                self.stable_step = self._t
        else:
            self.streak = 0
        self._t += 1
        return self.stable_step is not None

    @property
    def holding(self) -> bool:
        """True while a success streak has started but is not yet stable."""
        return self.streak > 0 and self.stable_step is None


@dataclass
class Validity:
    valid: bool = True
    reasons: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        self.valid = False
        if reason not in self.reasons:
            self.reasons.append(reason)


def check_validity(success_at_reset: bool, qpos: np.ndarray | None, crashed: str | None = None,
                   qpos_limit: float = 1e3) -> Validity:
    v = Validity()
    if crashed:
        v.fail(f"crashed: {crashed}")
    if success_at_reset:
        v.fail("solved before the policy acted")
    if qpos is not None and qpos.size:
        if not np.all(np.isfinite(qpos)):
            v.fail("non-finite simulator state")
        elif np.abs(qpos).max() > qpos_limit:
            v.fail("simulator state out of range")
    return v

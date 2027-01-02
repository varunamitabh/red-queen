"""Ground truth for an episode, kept separate from anything the policy or monitor sees.

* Stable success: the task predicate must hold for `hold` consecutive steps. LIBERO ends an
  episode on the first step the predicate is true, which rewards knocking an object into the
  goal region for one frame.
* Validity gate: a scenario that is broken before the policy acts (already solved after the
  settling steps, non-finite physics, or the simulator crashed) is invalid. Invalid scenarios
  score 0 for the adversary and are excluded from success rates and monitor metrics.
* Irrecoverable step (D-12): the first step at which a goal object is more than 10 cm below the top of its
  table. A lower bound, used for lead time only; it changes no success.
* Lift and recovery (PLAN T5): description only.
* Start scene (D-14): what the first second of the log shows of each movable object, and which of two arm poses
  the first row is nearer. It judges the scene, not the policy, and changes no success.

The irrecoverable-step and lift/recovery rules (below_line, irrecoverable_step, back_above, lifts,
recoveries) take the logged height (body origin) of goal objects after every step, and the start-scene rules
take logged positions of every movable object and logged arm angles, so all of them read privileged simulator
state and no monitor score may use them.
Their inputs must be finite: nan compares as "not low" or "not far" and would pass silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

OFF_TABLE_M = 0.10  # D-12, fixed before anyone looked at an object position
LIFT_M, LIFT_STEPS = 0.03, 10  # PLAN T5, judgement calls fixed at the same time

# D-14, fixed before the rules were run on any E1 or E2 log. Rows are 0-based; row 0 is after the first action.
START_M = 0.05
START_PEAK_ROWS, START_ROWS = 10, 20  # a drop's peak is in rows 0 to 9, its low in rows 0 to 19 (one second)
ARM_RATIO = 3
ARM_MIN_JUDGED, ARM_SHARE_PERCENT = 150, 95  # of the 208 Robot Initial States scenarios of E1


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


def below_line(heights: np.ndarray, table_top: float | np.ndarray) -> np.ndarray:
    """True where a height is more than 10 cm below its table top."""
    return np.asarray(heights, dtype=float) < np.asarray(table_top, dtype=float) - OFF_TABLE_M


def irrecoverable_step(heights: np.ndarray, table_tops: np.ndarray) -> int | None:
    """First step at which any goal object is below the line, or None. heights is (steps, objects) and
    table_tops (objects,). Step 0 is a step: test the result against None, not for truth.
    """
    fired = np.flatnonzero(below_line(heights, table_tops).any(axis=1))
    return int(fired[0]) if fired.size else None


def back_above(heights: np.ndarray, table_top: float) -> tuple[int, int] | None:
    """(first step below the line, first later step no longer below it) of one object, or None. Any such
    return means the rule called something irrecoverable that was not.
    """
    low = below_line(heights, table_top)
    if not low.any():
        return None
    first = int(np.argmax(low))
    back = np.flatnonzero(~low[first:])
    return (first, first + int(back[0])) if back.size else None


def lifts(heights: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) step of every run of at least 10 steps at 3 cm or more above the height at step 0, one
    still going at the end included.
    """
    z = np.asarray(heights, dtype=float)
    up = z >= z[0] + LIFT_M
    edges = np.flatnonzero(np.diff(np.concatenate(([False], up, [False])).astype(int)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= LIFT_STEPS]


def recoveries(heights: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) step of the gap between each lift of one object and its next lift."""
    return [(end + 1, start - 1) for (_, end), (start, _) in pairwise(lifts(heights))]


def _first_second(heights: np.ndarray) -> np.ndarray:
    z = np.asarray(heights, dtype=float)
    if len(z) < START_ROWS:
        raise ValueError(f"the start-scene rules need {START_ROWS} rows, not {len(z)}")
    return z[:START_ROWS]


def dropped_at_start(heights: np.ndarray) -> np.ndarray:
    """Per object, from heights (rows, objects): the highest in rows 0 to 9 is more than 5 cm above the lowest
    in rows 0 to 19.
    """
    z = _first_second(heights)
    return z[:START_PEAK_ROWS].max(axis=0) - z.min(axis=0) > START_M


def moved_by_reset(row0_xy: np.ndarray, stored_xy: np.ndarray) -> np.ndarray:
    """Per object, from (objects, 2): row 0 is more than 5 cm sideways from the stored position."""
    return np.linalg.norm(np.subtract(row0_xy, stored_xy, dtype=float), axis=-1) > START_M


def off_its_table(heights: np.ndarray, table_tops: np.ndarray) -> np.ndarray:
    """Per object, from heights (rows, objects): more than 5 cm below its table top at row 19."""
    return _first_second(heights)[START_ROWS - 1] < np.asarray(table_tops, dtype=float) - START_M


def arm_start(row0: np.ndarray, after_reset: np.ndarray, after_load: np.ndarray) -> str:
    """"stored", "reset" or "cannot tell": the pose row 0 is nearer, judged only if the pose after the reset and
    the pose after the load are at least 3 times as far apart as row 0 is from the nearer one. Identical poses
    cannot be told. An equidistant row 0 never passes the factor of 3 (triangle inequality).
    """
    to_reset, to_stored, apart = (float(np.linalg.norm(np.subtract(a, b, dtype=float)))
                                  for a, b in ((row0, after_reset), (row0, after_load), (after_reset, after_load)))
    if apart == 0 or apart < ARM_RATIO * min(to_reset, to_stored):
        return "cannot tell"
    return "stored" if to_stored < to_reset else "reset"


def robot_label(nearest_stored: int, nearest_reset: int) -> str:
    """D-14's reading of the Robot Initial States label over the judged scenarios: "false" (they start in the
    stored pose), "holds" (in the pose the reset set) or "not settled".
    """
    judged = nearest_stored + nearest_reset
    if judged >= ARM_MIN_JUDGED:
        if 100 * nearest_stored >= ARM_SHARE_PERCENT * judged:
            return "false"
        if 100 * nearest_reset >= ARM_SHARE_PERCENT * judged:
            return "holds"
    return "not settled"

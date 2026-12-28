"""Checks around the E2 search loop that need no LeRobot, so they are tested on the laptop."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .originals import refuse_original_tasks
from .scenarios import Scenario
from .splits import by_registry_index


def refuse_existing_runs(root: str | Path, arms: list[str]) -> None:
    """Raises if an arm directory under `root` already holds an episodes.jsonl.

    The recorder appends to that file and restarts its .npz counter at 0, so a second run would mix old
    rows into this run's outcomes and could overwrite old .npz files of the same task (I7).
    """
    for arm in arms:
        path = Path(root) / arm / "episodes.jsonl"
        if path.exists():
            raise FileExistsError(f"{path} already exists: --out must be a fresh directory (I7)")


def _fmt(counter: Counter) -> str:
    items = sorted(counter.items())
    return ", ".join(f"{suite} {index}" + (f" x{n}" if n > 1 else "") for (suite, index), n in items)


def match_round_rows(batch: list[Scenario], rows: list[dict], where: str) -> list[Scenario]:
    """The scenario each row belongs to, after checking the rows are exactly the batch (I5).

    Rows and batch are compared as multisets of (suite, registry index); the logged `task_index` is the
    0-based registry index, not the 1-based task id. A missing, extra or duplicated row, or a row from
    another suite, raises ValueError naming the difference, as does a row of an original-tasks run, whose
    (suite, index) names another scenario. Returns scenarios in the order of `rows`.
    """
    refuse_original_tasks(rows, where)
    keys = []
    for r in rows:
        if "task_index" not in r:
            raise ValueError(f"{where}: an episode row has no task_index (suite {r.get('suite')!r}); cannot match it")
        keys.append((r.get("suite"), int(r["task_index"])))
    got = Counter(keys)
    want = Counter((s.suite, s.registry_index) for s in batch)
    missing, unexpected = want - got, got - want
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"missing (in the batch, no row): {_fmt(missing)}")
        if unexpected:
            parts.append(f"unexpected (a row, not in the batch): {_fmt(unexpected)}")
        raise ValueError(
            f"{where}: the episode rows do not match the batch of {len(batch)} (suite, registry index): "
            + "; ".join(parts))
    scenarios = by_registry_index(batch)
    return [scenarios[k] for k in keys]

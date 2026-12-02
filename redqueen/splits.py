"""The scenario splits that may be run, read from the sealed exam manifest.

Everything that chooses scenarios to roll out - the id sampler, the adversary search -
goes through this module, so the leak guard lives in one place: the sealed tiers cannot
be loaded here at all, whatever a caller passes.
"""
from __future__ import annotations

import json
from pathlib import Path

from .scenarios import Scenario, load_scenarios

OPEN_SPLITS = ("loop_pool", "validation")
MANIFEST = "configs/exam_manifest.json"
CLASSIFICATION = "configs/task_classification.json"


def load_split(
    split: str, manifest: str | Path = MANIFEST, classification: str | Path = CLASSIFICATION
) -> list[Scenario]:
    """Scenarios in one open split. Raises for a sealed tier or a manifest/registry mismatch."""
    if split not in OPEN_SPLITS:
        raise ValueError(f"{split!r} is sealed: only {OPEN_SPLITS} may be rolled out")
    keys = set(json.loads(Path(manifest).read_text())[split])
    suites = tuple(sorted({k.split("/")[0] for k in keys}))
    scenarios, _ = load_scenarios(classification, suites)
    picked = [s for s in scenarios if s.key in keys]
    missing = keys - {s.key for s in picked}
    if missing:
        raise ValueError(
            f"{len(missing)} manifest keys are not in {classification} "
            f"(first few: {sorted(missing)[:3]}): the manifest and the task registry disagree")
    return picked


def by_registry_index(scenarios: list[Scenario]) -> dict[tuple[str, int], Scenario]:
    """Maps (suite, lerobot's 0-based --env.task_ids index) back to the scenario it ran.

    Keyed by suite because LIBERO-plus numbers each suite from 1, so an index alone is
    ambiguous across suites.
    """
    return {(s.suite, s.registry_index): s for s in scenarios}

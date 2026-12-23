"""T2: does rewording the instruction cost success? Pairs the two arms of a language_check.sbatch run.

  python scripts/compare_language.py <run dir>

Reads <run dir>/ids.json (the scenarios drawn for the run), run.txt, reworded/episodes.jsonl and
original/episodes.jsonl. Scenarios are paired by (suite, 0-based registry index); each arm must hold exactly
the saved list. It stops, comparing nothing, unless the arms differ in the instruction and only in it: the two
texts of every pair differ, every original row carries its base task's instruction, the recorded settings match
the arm, and both ran one protocol. The measure is stable success; "touched" (a first_success_step) is reported
beside it. A pair with an invalid episode in either arm is dropped from every number and counted by reason.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

import redqueen
from redqueen.language import base_instruction
from redqueen.pairing import Key, check_ids, logged_rows, paired_lines, rate

SUITE = "libero_10"  # the suite language_check.sbatch runs
ARMS = {"reworded": False, "original": True}  # arm -> the original_language its rows must record
PROTOCOL = ("k_samples", "stable_steps", "clean_language", "lerobot_args")
ALPHA = 0.05
MIN_VERDICT_PAIRS = 54  # the PLAN 2.3 rule is set for 60 pairs; fewer than 54 is only a check of the pipeline
MEASURES = (("stable", "stable success (the measure):", lambda r: r["success"]),
            ("touched", "touched (predicate true at least once; beside the measure, not judged):",
             lambda r: r["first_success_step"] is not None))


def plan_rule(n: int, original_stable: int, only_reworded: int, only_original: int, p: float) -> str:
    """The branch of PLAN T2/2.3 the stable-success numbers fall in; the first case that applies decides."""
    if n < MIN_VERDICT_PAIRS:
        return (f"PIPELINE CHECK, not a verdict: {n} valid pairs, fewer than {MIN_VERDICT_PAIRS} "
                "(the rule is set for 60)")
    if 20 * original_stable <= n:  # at most 5%, in whole numbers
        return ("TEXT IS NOT THE CAUSE: original stable success is at most 5%, so the policy or our setup fails "
                "these base scenes even as shipped. Stop and investigate before any rerun.")
    if p < ALPHA and only_original > only_reworded:
        return "REWORDING COSTS SUCCESS: original is higher. The failures are real; the family stays in the pool."
    if p < ALPHA:
        return "REWORDED HIGHER: unexpected. Stop and investigate."
    return "INCONCLUSIVE: report the paired difference and its interval, and claim nothing."


def check_arms(saved: list[Key], rows: dict[str, dict[Key, dict]]) -> None:
    """Stops unless the arms ran the same scenarios under one protocol and differ in the text they were given."""
    reworded, original = rows["reworded"], rows["original"]
    checks = {
        "not the same scenario in both arms (task_name or init_state_id differ)":
            [k for k in saved if any(reworded[k][f] != original[k][f] for f in ("task_name", "init_state_id"))],
        "the same instruction in both arms":
            [k for k in saved if reworded[k]["instruction"] == original[k]["instruction"]],
        "original rows are not their base task's instruction":
            [k for k in saved if original[k]["instruction"] != base_instruction(original[k]["task_name"])],
    }
    for arm, setting in ARMS.items():
        checks[f"{arm} rows do not record original_language {setting}"] = [
            k for k in saved if rows[arm][k].get("original_language") is not setting]
    first = {f: reworded[saved[0]][f] for f in PROTOCOL}
    checks[f"rows not run under the protocol of the first reworded row, {first}"] = [
        k for k in saved if any({f: rows[arm][k][f] for f in PROTOCOL} != first for arm in ARMS)]
    problems = [f"{what}: " + ", ".join(f"{s} {i}" for s, i in bad) for what, bad in checks.items() if bad]
    if problems:
        raise SystemExit("the arms are not the intended comparison:\n  " + "\n  ".join(problems))


def pair_lines(key: Key, rows: dict[str, dict[Key, dict]]) -> list[str]:
    head = f"pair {key[0]} {key[1]}"
    for name, _, outcome in MEASURES:
        head += f"  {name} " + " ".join(f"{arm} {int(outcome(rows[arm][key]))}" for arm in ARMS)
    bad = [f"{arm}: {reason}" for arm in ARMS for reason in rows[arm][key]["invalid_reasons"]]
    if bad:
        head += "  DROPPED: " + "; ".join(bad)
    return [head] + [f"  {arm}: {rows[arm][key]['instruction']!r}" for arm in ARMS]


def measure_lines(outcome: Callable[[dict], bool], valid: list[Key],
                  rows: dict[str, dict[Key, dict]]) -> tuple[list[str], tuple]:
    """Both arms' rates and the paired comparison; also (original count, only reworded, only original, p)."""
    hit = {arm: np.array([outcome(rows[arm][k]) for k in valid], dtype=bool) for arm in ARMS}
    out = [rate(arm, int(hit[arm].sum()), len(valid)) for arm in ARMS]
    paired, only_r, only_o, p_value = paired_lines("reworded", hit["reworded"], "original", hit["original"])
    return out + paired, (int(hit["original"].sum()), only_r, only_o, p_value)


def task_table(saved: list[Key], valid: list[Key], rows: dict[str, dict[Key, dict]]) -> list[str]:
    """Counts per base task, both measures and both arms."""
    base = {k: base_instruction(rows["original"][k]["task_name"]) for k in saved}
    out = []
    for text in sorted(set(base.values())):
        keys = [k for k in valid if base[k] == text]
        out.append(f"task: {text}  (valid pairs {len(keys)})")
        if not keys:
            out.append("  no valid pair")
            continue
        for name, _, outcome in MEASURES:
            out += ["  " + rate(f"{arm} {name}", sum(bool(outcome(rows[arm][k])) for k in keys), len(keys))
                    for arm in ARMS]
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run", help="run directory written by language_check.sbatch")
    run = Path(p.parse_args(argv).run)

    record = (run / "run.txt").read_text().rstrip()
    saved = [(SUITE, int(i)) for i in json.loads((run / "ids.json").read_text())]
    logged = {arm: logged_rows(run / arm / "episodes.jsonl") for arm in ARMS}
    check_ids(saved, {arm: [k for k, _ in r] for arm, r in logged.items()})
    rows = {arm: dict(r) for arm, r in logged.items()}
    check_arms(saved, rows)

    print(record)
    print(f"redqueen imported from: {Path(redqueen.__file__).resolve()}")
    print(f"ids: {len(saved)} saved; reworded {len(saved)}, original {len(saved)}, all match")
    first = rows["reworded"][saved[0]]
    print("protocol (both arms): " + ", ".join(f"{f} {first[f]!r}" for f in PROTOCOL))
    for key in saved:
        print("\n".join(pair_lines(key, rows)))
    texts = {rows["original"][k]["instruction"] for k in saved}
    print(f"\ntext check: {len(saved)} of {len(saved)} pairs have different instructions; {len(saved)} of "
          f"{len(saved)} original rows carry their base task's instruction; {len(texts)} distinct original "
          "instructions")

    valid = [k for k in saved if all(rows[arm][k]["valid"] for arm in ARMS)]
    n = len(valid)
    reasons = Counter(f"{arm}: {r}" for k in saved for arm in ARMS for r in rows[arm][k]["invalid_reasons"])
    print(f"valid pairs: {n}   dropped invalid pairs: {len(saved) - n} {dict(reasons)}")
    if not n:
        raise SystemExit("no valid pairs: nothing to compare")

    judged = {}
    for name, title, outcome in MEASURES:
        out, judged[name] = measure_lines(outcome, valid, rows)
        print("\n" + title)
        print("\n".join("  " + line for line in out))
    print("\nper base task (valid pairs):")
    print("\n".join(task_table(saved, valid, rows)))
    print(f"\nLimit: the {n} original-text episodes come from at most {len(texts)} base scenes, so they are not "
          "independent; McNemar treats them as if they were.")
    print("PLAN 2.3 rule (stable success): " + plan_rule(n, *judged["stable"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

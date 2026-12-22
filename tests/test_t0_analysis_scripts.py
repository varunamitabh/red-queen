"""sample_ids.py, summarize_rollouts.py and analyze_search.py: one split loader, one index conversion, and a count for rows they cannot match.

Runs are written by the real EpisodeRecorder, so rows are what the scripts meet in practice.
Registry facts come from configs/task_classification.json (the real file): libero_10 task id 289 is
"Background Textures" level 2 and id 290 is "Robot Initial States" level 2, so registry indices 288 and 289
(lerobot's --env.task_ids is 0-based, the file's ids are 1-based) name different families, and a +1 slip in
either direction moves a row to the wrong family. `GOLDEN` holds sha256 digests of the stdout of the base
commit's scripts/sample_ids.py (59f60f1), captured before the script was changed, for the arguments shown;
the default one is checked against the ids themselves as well, since rollout.sbatch and diagnose.sbatch feed them to lerobot.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder

ROOT = Path(__file__).resolve().parent.parent
SAMPLE, SUMMARIZE, ANALYZE = (ROOT / "scripts" / f"{n}.py" for n in ("sample_ids", "summarize_rollouts", "analyze_search"))
A_INDEX, B_INDEX = 288, 289
ORPHAN_INDEX = 5000  # libero_10 has 2519 registered tasks, so no scenario has this index
DEFAULT_IDS = ("[324,366,385,441,473,597,1226,1275,1307,1381,1985,2126,2137,2155,2178,2298,2324,2441,2456,2498]\n")
GOLDEN = [
    ([], "fedc712a18bbffafe4ac47d5ed570f444b2bb418f63b02957cfc9f814ee25956"),
    (["--split", "validation", "--n", "12", "--seed", "3"], "d6a8940c795453f2a76ceae8e799a9ab87d4dd08fca4c840928aae45f3d73046"),
    (["--table", "--n", "9", "--seed", "1"], "c8c8110d72bdb5345a69e18d1da82fd3624615cc55e494d9d39c72aad7159e89"),
    (["--n-all", "--shard", "1/4"], "e5f57058d3752f53c167c7bc43b0bfef338fc8150b16dd010ec177c209d57c30"),
    (["--n-all", "--split", "validation", "--shard", "0/3", "--seed", "2"],
     "e26f835d03b3a46bae0e4e801b5dd09b413097d127f83927951e1d20ef15a87a"),
    (["--levels", "1", "2", "--families", "Light Conditions", "Objects Layout", "--n", "11", "--seed", "4"],
     "8b08b87bf3d174591786c62302315f90cb3161f485e535cba6017ddc2daf6fb2"),
]


def run(script, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(script), *map(str, args)], cwd=ROOT, env=env,
                          capture_output=True, text=True)


def sample(*args):
    r = run(SAMPLE, *args)
    assert r.returncode == 0, r.stderr
    return r.stdout


def ids(out):
    return json.loads(out)


# --- sample_ids.py -------------------------------------------------------------------------------

def test_sample_ids_default_output_is_unchanged():
    assert sample() == DEFAULT_IDS
    assert sample("--n", 20, "--seed", 0) == DEFAULT_IDS  # diagnose.sbatch LONG
    # rollout.sbatch with N=20 and its defaults: the ids the 0.5 CLUSTER CHECK reruns
    assert sample("--split", "loop_pool", "--seed", 0, "--shard", "0/1", "--n", 20) == DEFAULT_IDS


@pytest.mark.parametrize("args,digest", GOLDEN)
def test_sample_ids_output_matches_the_base_commit(args, digest):
    assert hashlib.sha256(sample(*args).encode()).hexdigest() == digest


def test_sample_ids_validation_split_draws_only_validation_scenarios():
    manifest = json.loads((ROOT / "configs" / "exam_manifest.json").read_text())
    expected = {int(k.split("/")[1]) - 1 for k in manifest["validation"] if k.startswith("libero_10/")}
    drawn = ids(sample("--split", "validation", "--n-all"))
    assert len(drawn) == len(manifest["validation"])
    assert set(drawn) & expected and not set(drawn) & {int(k.split("/")[1]) - 1 for k in manifest["loop_pool"]
                                                         if k.startswith("libero_10/")}


def test_sample_ids_doc_says_validation_can_be_sampled():
    doc = SAMPLE.read_text().split('"""')[1]
    assert "never sampled" not in doc and "--split validation" in doc


def test_sample_ids_goes_through_the_split_loader():
    r = run(SAMPLE, "--split", "exam")
    assert r.returncode == 2 and "invalid choice" in r.stderr  # sealed tiers are not even a choice
    source = SAMPLE.read_text()
    assert "load_split(" in source and "import json" not in source  # it no longer reads the manifest itself


def test_sample_ids_stops_when_the_manifest_names_a_task_the_registry_lacks(tmp_path):
    manifest = json.loads((ROOT / "configs" / "exam_manifest.json").read_text())
    manifest["loop_pool"] = [*manifest["loop_pool"], "libero_10/999999"]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    r = run(SAMPLE, "--manifest", path)
    assert r.returncode != 0 and r.stdout == ""
    assert "1 manifest keys are not in" in r.stderr and "libero_10/999999" in r.stderr


def _classification_with_extra_suite(tmp_path):
    raw = json.loads((ROOT / "configs" / "task_classification.json").read_text())
    raw["libero_extra"] = [
        {"id": i, "name": f"EXTRA_{i}", "category": "Light Conditions", "difficulty_level": 1 + i % 2}
        for i in (3, 4, 7)
    ]
    path = tmp_path / "classification.json"
    path.write_text(json.dumps(raw))
    return path


def test_sample_ids_suite_option_still_samples_a_suite_outside_the_manifest(tmp_path):
    cls = _classification_with_extra_suite(tmp_path)
    # ids 3, 4, 7 -> registry indices 2, 3, 6; the split's own scenarios are not mixed in
    assert ids(sample("--classification", cls, "--suite", "libero_extra", "--n-all")) == [2, 3, 6]
    assert ids(sample("--classification", cls, "--suite", "libero_extra", "--n-all", "--levels", 2)) == [2, 6]
    r = run(SAMPLE, "--classification", cls, "--suite", "libero_10")
    assert r.returncode != 0 and "libero_10 is covered by the exam manifest" in r.stderr


# --- fixtures for the two analysis scripts -------------------------------------------------------

OUTCOMES = {"fail": [False, False, False], "success": [False, True, True], "touch": [False, True, False]}


def write_run(out_dir, episodes):
    """episodes: (suite, task_index, outcome) with outcome in fail / success / touch / invalid.

    hold=2: `success` holds and is stable, `touch` fires once and breaks (a raw hit that is not a success),
    `invalid` succeeds at reset (the validity gate rejects it).
    """
    rec = EpisodeRecorder(out_dir, {"run_tag": Path(out_dir).name}, hold=2)
    for suite, index, outcome in episodes:
        rec.start({"suite": suite, "task_index": index}, success_at_reset=outcome == "invalid", state0=np.zeros(4))
        for raw in OUTCOMES.get(outcome, OUTCOMES["fail"]):
            rec.add_step(np.zeros(7), np.zeros(4), raw)
        rec.finish()


def test_the_fixture_indices_name_different_families():
    from redqueen.scenarios import load_scenarios
    from redqueen.splits import by_registry_index

    at = by_registry_index(load_scenarios(ROOT / "configs" / "task_classification.json")[0])
    a, b = at[("libero_10", A_INDEX)], at[("libero_10", B_INDEX)]
    assert (a.task_id, a.family, a.level) == (289, "Background Textures", 2)
    assert (b.task_id, b.family, b.level) == (290, "Robot Initial States", 2)
    assert ("libero_10", ORPHAN_INDEX) not in at and ("libero_zzz", A_INDEX) not in at


# --- summarize_rollouts.py -----------------------------------------------------------------------

SUMMARY_RUN = [
    ("libero_10", A_INDEX, "fail"), ("libero_10", A_INDEX, "success"), ("libero_10", A_INDEX, "touch"),
    ("libero_10", B_INDEX, "fail"),
    ("libero_10", ORPHAN_INDEX, "fail"),     # valid, not in the registry
    ("libero_zzz", A_INDEX, "success"),      # valid, suite not in the registry
    ("libero_10", ORPHAN_INDEX + 1, "invalid"),  # invalid rows are reported as invalid, not as unmatched
]


def summarize(tmp_path, episodes):
    write_run(tmp_path / "run", episodes)
    r = run(SUMMARIZE, tmp_path / "run")
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_summarize_counts_valid_rows_it_cannot_put_in_a_family_row(tmp_path):
    out = summarize(tmp_path, SUMMARY_RUN)
    assert re.search(r"^episodes 7, invalid 1", out, re.M)
    assert re.search(r"^all valid\s+2/6\s", out, re.M)
    assert re.search(r"^valid episodes in no family row\s+2\b", out, re.M), out
    # the two rows with registry index 288 sit in Background Textures (1 success of 3), index 289 in Robot Initial States
    assert re.search(r"^Background Textures\s+1/3\s", out, re.M), out
    assert re.search(r"^Robot Initial States\s+0/1\s", out, re.M), out
    assert re.search(r"^  level 2\s+1/3\s", out, re.M) and re.search(r"^  level 2\s+0/1\s", out, re.M)
    assert re.search(r"^touched success but not stable\s+1\b", out, re.M)


def test_summarize_prints_a_zero_count_when_every_row_matches_and_all_when_none_do(tmp_path):
    out = summarize(tmp_path / "all", [("libero_10", A_INDEX, "fail"), ("libero_10", B_INDEX, "success")])
    assert re.search(r"^valid episodes in no family row\s+0\b", out, re.M)
    assert re.search(r"^Background Textures\s+0/1\s", out, re.M) and re.search(r"^Robot Initial States\s+1/1\s", out, re.M)
    out = summarize(tmp_path / "none", [("libero_10", ORPHAN_INDEX, "fail"), ("libero_10", ORPHAN_INDEX, "success")])
    assert re.search(r"^valid episodes in no family row\s+2\b", out, re.M)
    assert not re.search(r"^Background Textures|^Robot Initial States|^  level", out, re.M)


def test_summarize_uses_the_registry_index_helper_not_its_own_conversion():
    source = SUMMARIZE.read_text()
    assert "by_registry_index" in source and "+ 1" not in source


# --- analyze_search.py ---------------------------------------------------------------------------

ADVERSARY = [
    ("libero_10", A_INDEX, "fail"), ("libero_10", A_INDEX, "success"), ("libero_10", B_INDEX, "fail"),
    ("libero_10", ORPHAN_INDEX, "fail"),       # unmatched, valid failure
    ("libero_zzz", A_INDEX, "touch"),          # unmatched, valid failure with a raw hit
    ("libero_10", ORPHAN_INDEX + 1, "invalid"),
]
UNIFORM = [("libero_10", A_INDEX, "fail"), ("libero_10", A_INDEX, "fail"), ("libero_10", B_INDEX, "success")]


def analyze(tmp_path, adversary=ADVERSARY, uniform=UNIFORM):
    write_run(tmp_path / "search" / "adversary", adversary)
    write_run(tmp_path / "search" / "uniform", uniform)
    r = run(ANALYZE, tmp_path / "search")
    assert r.returncode == 0, r.stderr
    return r.stdout


def table(out):
    """The header line (labels checked, in order) and one dict per arm row (the two lines under it)."""
    lines = out.splitlines()
    head = lines[0]
    labels = ["arm", "episodes", "invalid", "failures", "rate", "95% interval", "raw hits", "cells hit", "cells failing",
              "unmatched"]
    for lab in labels:
        assert lab in head, (lab, head)
    assert [head.index(lab) for lab in labels] == sorted(head.index(lab) for lab in labels)
    rows = {}
    for ln in lines[1:3]:
        t = ln.split()
        rows[t[0]] = {"episodes": int(t[1]), "invalid": int(t[2]), "failures": int(t[3]), "rate": float(t[4]),
                      "raw hits": int(t[-4]), "cells hit": int(t[-3]), "cells failing": int(t[-2]), "unmatched": int(t[-1])}
    return head, rows


def test_analyze_counts_unmatched_rows_apart_from_cells(tmp_path):
    head, rows = table(analyze(tmp_path))
    # adversary: 5 valid, 4 failures; cells A and B are the only ones reached, and both have a failure.
    # The two unmatched valid rows are counted once each as unmatched, not as a third cell named None.
    assert rows["adversary"] == {"episodes": 6, "invalid": 1, "failures": 4, "rate": 0.8, "raw hits": 2,
                                 "cells hit": 2, "cells failing": 2, "unmatched": 2}
    # uniform: A failed twice, B succeeded: 2 cells hit, 1 with a failure, nothing unmatched
    assert rows["uniform"] == {"episodes": 3, "invalid": 0, "failures": 2, "rate": 0.667, "raw hits": 1,
                               "cells hit": 2, "cells failing": 1, "unmatched": 0}
    assert "touched" not in head


def test_analyze_unmatched_rows_stay_in_the_failure_rate(tmp_path):
    out = analyze(tmp_path)
    assert "(budget 5 vs 3 valid episodes)" in out  # unmatched valid rows are still valid episodes


def test_analyze_with_only_unmatched_rows_reports_no_cells(tmp_path):
    only = [("libero_10", ORPHAN_INDEX, "fail"), ("libero_zzz", B_INDEX, "success")]
    _, rows = table(analyze(tmp_path, only, only))
    assert rows["adversary"]["cells hit"] == 0 and rows["adversary"]["cells failing"] == 0
    assert rows["adversary"]["unmatched"] == 2 and rows["adversary"]["failures"] == 1


def test_analyze_saturation_message_points_at_the_column_that_exists(tmp_path):
    fail_all = [("libero_10", A_INDEX, "touch"), ("libero_10", B_INDEX, "fail")]
    out = analyze(tmp_path, fail_all, fail_all)
    assert "saturated" in out and "'raw hits' above" in out and "'touched'" not in out


def test_analyze_docstring_counts_its_numbers():
    doc = ANALYZE.read_text().split('"""')[1]
    assert "three more numbers" in doc and "two more numbers" not in doc
    assert "  touched " not in doc and "raw hits" in doc and "unmatched" in doc

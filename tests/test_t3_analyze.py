"""T3 step 3.2: analyze_search.py shows where the lift comes from and prints the verdict of PLAN T3, step 3.3.

The logs are written by hand with the fields the analysis reads; one test uses the real EpisodeRecorder, so the
field names are the ones a run writes. Registry facts come from configs/task_classification.json (the real file),
by 0-based registry index (the logged `task_index`; the file's ids are 1-based). Every index below sits on a
family boundary, so a +1 or -1 slip moves the row to another family: libero_10 indices 288 | 289 are Background
Textures | Robot Initial States, 1100 | 1101 Camera Viewpoints | Language Instructions, 1483 | 1484 Language
Instructions | Sensor Noise, 1932 | 1933 Sensor Noise | Objects Layout, 2244 | 2245 Objects Layout | Light
Conditions.
"""
import json
import re
import runpy
import sys

import pytest
import test_t0_job_scripts as jobs
from test_t0_analysis_scripts import ANALYZE, ROOT, run, write_run

import redqueen.stats

ROBOT, LANG_FIRST, LANG_LAST, OBJECTS, LIGHT = 289, 1101, 1483, 1933, 2245
ORPHAN = 5000  # libero_10 has 2519 registered tasks, so no scenario has this index
SHARED = 2500  # Light Conditions in libero_10; libero_goal has only 2470 tasks, so none at this index
BOTH = ("adversary", "uniform")


def episode(index, outcome, round_=0, reasons=("solved before the policy acted",), suite="libero_10"):
    """outcome: "fail", "success" or "invalid" (an invalid row also did not succeed)."""
    return {"suite": suite, "task_index": index, "round": round_, "valid": outcome != "invalid",
            "success": outcome == "success", "first_success_step": 3 if outcome == "success" else None,
            "invalid_reasons": list(reasons) if outcome == "invalid" else []}


def group(index, fail=0, success=0, invalid=0, **kw):
    return [episode(index, o, **kw) for o, n in (("fail", fail), ("success", success), ("invalid", invalid))
            for _ in range(n)]


def arm(valid=200, fail=120, language=60, invalid=0):
    """`language` of the valid episodes are Language ones (failures first), the rest and the invalid ones are not."""
    lang_fail = min(fail, language)
    other_fail = fail - lang_fail
    return (group(LANG_FIRST, fail=lang_fail, success=language - lang_fail)
            + group(OBJECTS, fail=other_fail, success=valid - language - other_fail, invalid=invalid))


def write_logs(root, arms):
    for name, rows in arms.items():
        (root / name).mkdir(parents=True)
        (root / name / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def analyze(tmp_path, **arms):
    r = run(ANALYZE, write_logs(tmp_path / "search", arms))
    assert r.returncode == 0, r.stderr
    return r.stdout


def verdict(out):
    (line,) = [ln for ln in out.splitlines() if ln.startswith("VERDICT: ")]
    return line


def has_line(out, *cells):
    """A line holding exactly these cells, in this order, separated by spaces."""
    return re.search(r"^\s*" + r"\s+".join(map(re.escape, cells)) + r"\s*$", out, re.M)


def test_the_boundary_indices_name_the_families_the_tests_assume():
    from redqueen.scenarios import load_scenarios
    from redqueen.splits import by_registry_index

    at = by_registry_index(load_scenarios(ROOT / "configs" / "task_classification.json")[0])
    family = {i: at[("libero_10", i)].family for i in (ROBOT, LANG_FIRST, LANG_LAST, OBJECTS, LIGHT)}
    assert family == {ROBOT: "Robot Initial States", LANG_FIRST: "Language Instructions",
                      LANG_LAST: "Language Instructions", OBJECTS: "Objects Layout", LIGHT: "Light Conditions"}
    assert ("libero_10", ORPHAN) not in at
    assert at[("libero_10", SHARED)].family == "Light Conditions" and ("libero_goal", SHARED) not in at


# --- the family table ----------------------------------------------------------------------------

# 9 episodes per arm, with different counts in every family. Adversary: 8 valid, so a share over valid episodes
# (Language 5/8) would differ from the share over all episodes (5/9).
MIXED = {
    "adversary": group(LANG_FIRST, fail=4, success=1) + group(OBJECTS, fail=1, invalid=1)
    + group(LIGHT, success=1) + group(ORPHAN, fail=1),
    "uniform": group(LANG_LAST, fail=2) + group(OBJECTS, success=3) + group(ROBOT, fail=2, success=2),
}


def test_family_table_counts_shares_over_all_episodes_and_rates_over_valid_ones(tmp_path):
    out = analyze(tmp_path, **MIXED)
    #        family,            arm, episodes, share, valid, failures, rate, Wilson interval (by hand)
    for cells in [
        ("Objects Layout", "adversary", "2", "22.2%", "1", "1", "1.000", "0.207 to 1.000"),
        ("Objects Layout", "uniform", "3", "33.3%", "3", "0", "0.000", "0.000 to 0.562"),
        ("Robot Initial States", "adversary", "0", "0.0%", "0", "0", "-", "-"),
        ("Robot Initial States", "uniform", "4", "44.4%", "4", "2", "0.500", "0.150 to 0.850"),
        ("Language Instructions", "adversary", "5", "55.6%", "5", "4", "0.800", "0.376 to 0.964"),
        ("Language Instructions", "uniform", "2", "22.2%", "2", "2", "1.000", "0.342 to 1.000"),
        ("Light Conditions", "adversary", "1", "11.1%", "1", "0", "0.000", "0.000 to 0.793"),
        ("Light Conditions", "uniform", "0", "0.0%", "0", "0", "-", "-"),
        ("unmatched", "adversary", "1", "11.1%", "1", "1", "1.000", "0.207 to 1.000"),
        ("unmatched", "uniform", "0", "0.0%", "0", "0", "-", "-"),
    ]:
        assert has_line(out, *cells), (cells, out)
    assert "Sensor Noise" not in out and "Camera Viewpoints" not in out  # no episodes in either arm
    note = " ".join(out.split())
    assert "budget share: of all the arm's episodes, invalid ones included" in note
    assert "failure rate: of its valid episodes" in note


def test_a_row_is_matched_by_suite_and_index_so_another_suites_row_is_unmatched(tmp_path):
    adversary = group(SHARED, success=1) + group(SHARED, fail=2, suite="libero_goal")
    out = analyze(tmp_path, adversary=adversary, uniform=group(SHARED, fail=1))
    assert has_line(out, "Light Conditions", "adversary", "1", "33.3%", "1", "0", "0.000", "0.000 to 0.793")
    assert has_line(out, "unmatched", "adversary", "2", "66.7%", "2", "2", "1.000", "0.342 to 1.000")
    assert "  adversary: 0 of 1 valid episodes failed" in out


def test_outside_language_rate_is_a_labelled_diagnostic_without_unmatched_rows(tmp_path):
    out = analyze(tmp_path, **MIXED)
    section = out[out.index("outside Language Instructions"):]
    assert "diagnostic, not a fair test" in section.splitlines()[0] and "unmatched" in section.splitlines()[0]
    # adversary: Objects 1/1 and Light 0/1; uniform: Objects 0/3 and Robot 2/4
    assert "  adversary: 1 of 2 valid episodes failed, rate 0.500, 95% interval 0.095 to 0.905" in section
    assert "  uniform: 2 of 7 valid episodes failed, rate 0.286, 95% interval 0.082 to 0.641" in section


def test_an_arm_with_only_language_episodes_has_no_outside_rate(tmp_path):
    out = analyze(tmp_path, adversary=group(LANG_FIRST, fail=3), uniform=group(LANG_LAST, success=2))
    assert "  adversary: 0 of 0 valid episodes failed, no rate" in out
    assert "  uniform: 0 of 0 valid episodes failed, no rate" in out


# --- invalid episodes ----------------------------------------------------------------------------

def test_invalid_episodes_are_counted_by_reason(tmp_path):
    adversary = (group(OBJECTS, fail=2)
                 + group(OBJECTS, invalid=3, reasons=("solved before the policy acted",))
                 + group(LIGHT, invalid=1,
                         reasons=("solved before the policy acted", "non-finite simulator state"))
                 + group(ROBOT, invalid=2, reasons=("crashed: EGL error",)))
    out = analyze(tmp_path, adversary=adversary, uniform=group(OBJECTS, fail=2))
    assert "invalid episodes by reason" in out
    assert ("  adversary: 6 invalid; crashed: EGL error x2, non-finite simulator state x1, "
            "solved before the policy acted x4") in out
    assert "  uniform: 0 invalid\n" in out
    # an invalid episode still used budget: Robot Initial States has 2 of 8 episodes and no rate
    assert has_line(out, "Robot Initial States", "adversary", "2", "25.0%", "0", "0", "-", "-")


def test_an_invalid_row_without_a_reason_is_still_counted(tmp_path):
    adversary = group(OBJECTS, fail=1, invalid=2, reasons=())
    out = analyze(tmp_path, adversary=adversary, uniform=group(OBJECTS, fail=1))
    assert "  adversary: 2 invalid; no reason recorded x2" in out


def test_reasons_are_read_from_the_rows_the_recorder_writes(tmp_path):
    write_run(tmp_path / "search" / "adversary",
              [("libero_10", OBJECTS, "invalid"), ("libero_10", OBJECTS, "fail")])
    write_run(tmp_path / "search" / "uniform", [("libero_10", LIGHT, "fail")])
    r = run(ANALYZE, tmp_path / "search")
    assert r.returncode == 0, r.stderr
    assert "  adversary: 1 invalid; solved before the policy acted x1" in r.stdout
    assert has_line(r.stdout, "Objects Layout", "adversary", "2", "100.0%", "1", "1", "1.000", "0.207 to 1.000")


# --- the verdict rule, on logs -------------------------------------------------------------------

def test_above_one_with_a_larger_language_share_is_finding_the_language_weakness(tmp_path):
    out = analyze(tmp_path, adversary=arm(fail=180, language=150), uniform=arm(fail=120, language=60))
    line = verdict(out)
    assert "the adversary finds failures faster than uniform sampling" in line
    assert "lift 1.50x" in line
    assert "Objects Layout 25.0% vs 70.0%, Language Instructions 75.0% vs 30.0%, unmatched 0.0% vs 0.0%" in line
    assert "it finds the Language weakness" in line and "no claim about finer learning" in line
    assert out.rstrip().endswith(line)


@pytest.mark.parametrize("language", [60, 30])  # equal to uniform's share, and below it
def test_above_one_without_a_larger_language_share_makes_no_language_claim(tmp_path, language):
    out = analyze(tmp_path, adversary=arm(fail=180, language=language), uniform=arm(fail=120, language=60))
    line = verdict(out)
    assert "the adversary finds failures faster than uniform sampling" in line
    assert f"Language Instructions {language / 2:.1f}% vs 30.0%" in line
    assert "is not above uniform's" in line
    assert "weakness" not in line and "finer learning" not in line


def claim_arm(lang, other, lang_invalid=0, other_invalid=0, unmatched=0):
    """`lang` and `other` are (failures, successes) of valid episodes; unmatched episodes are valid failures."""
    return (group(LANG_FIRST, fail=lang[0], success=lang[1], invalid=lang_invalid)
            + group(OBJECTS, fail=other[0], success=other[1], invalid=other_invalid)
            + group(ORPHAN, fail=unmatched))


U35 = claim_arm(lang=(40, 30), other=(80, 50))  # 70 of 200 episodes are Language ones


# Every case is above 1; only the Language budget shares (adversary %, uniform %) decide the claim.
@pytest.mark.parametrize("adversary,uniform,shares,claims", [
    # invalid rows spend budget: over valid episodes alone, each of these four would come out the other way
    pytest.param(claim_arm((60, 0), (120, 20), lang_invalid=40), U35, ("41.7", "35.0"), True,
                 id="adversary-invalid-language"),
    pytest.param(claim_arm((80, 0), (100, 20), other_invalid=100), U35, ("26.7", "35.0"), False,
                 id="adversary-invalid-other"),
    pytest.param(claim_arm((80, 0), (100, 20)), claim_arm((40, 20), (80, 60), lang_invalid=100),
                 ("40.0", "53.3"), False, id="uniform-invalid-language"),
    pytest.param(claim_arm((60, 0), (120, 20)), claim_arm((40, 40), (80, 40), other_invalid=100),
                 ("30.0", "26.7"), True, id="uniform-invalid-other"),
    pytest.param(claim_arm((80, 0), (100, 20), unmatched=100), U35, ("26.7", "35.0"), False,
                 id="unmatched-rows-are-in-the-total"),
    pytest.param(claim_arm((70, 0), (110, 20)), claim_arm((60, 30), (120, 90)), ("35.0", "30.0"), True,
                 id="higher-share-lower-count"),
    pytest.param(claim_arm((61, 0), (119, 20)), claim_arm((40, 20), (80, 60)), ("30.5", "30.0"), True,
                 id="one-episode-above"),
    pytest.param(claim_arm((80, 20), (100, 0)), claim_arm((60, 0), (60, 80)), ("50.0", "30.0"), True,
                 id="smaller-share-of-failures"),
    pytest.param(claim_arm((40, 0), (140, 20)), claim_arm((6, 54), (114, 26)), ("20.0", "30.0"), False,
                 id="larger-share-of-failures"),
    pytest.param(claim_arm((110, 0), (70, 20)), claim_arm((70, 60), (50, 20)), ("55.0", "65.0"), False,
                 id="both-above-half"),
    pytest.param(claim_arm((40, 0), (140, 20)), claim_arm((10, 10), (110, 70)), ("20.0", "10.0"), True,
                 id="both-small"),
])
def test_the_language_claim_compares_budget_shares_over_all_episodes(tmp_path, adversary, uniform, shares, claims):
    line = verdict(analyze(tmp_path, adversary=adversary, uniform=uniform))
    assert "the adversary finds failures faster than uniform sampling" in line
    assert f"Language Instructions {shares[0]}% vs {shares[1]}%" in line
    assert ("it finds the Language weakness" in line) is claims
    assert ("is not above uniform's" in line) is not claims


def test_below_one_is_unexpected(tmp_path):
    line = verdict(analyze(tmp_path, adversary=arm(fail=120), uniform=arm(fail=180)))
    assert "unexpected" in line and "Stop and investigate" in line and "lift 0.67x" in line
    assert "faster than uniform" not in line


def test_an_interval_over_one_is_inconclusive(tmp_path):
    out = analyze(tmp_path, adversary=arm(fail=130), uniform=arm(fail=120))
    line = verdict(out)
    assert "inconclusive" in line and "Nothing is claimed" in line and "lift 1.08x" in line
    assert "Do not rerun with new seeds" in line
    assert "faster than uniform" not in line and "Language" not in line
    assert "The interval covers 1.0" in out


@pytest.mark.parametrize("short", BOTH)
def test_179_valid_in_either_arm_is_a_pipeline_check_and_invalid_episodes_do_not_count(tmp_path, short):
    arms = {"adversary": arm(fail=170, language=100), "uniform": arm(fail=100)}
    arms[short] = arm(valid=179, fail=100, invalid=30)  # 209 episodes, but only 179 valid
    line = verdict(analyze(tmp_path, **arms))
    assert "pipeline check, not a verdict" in line and f"{short} 179 valid, 30 invalid" in line
    assert "Explain the invalid episodes first" in line
    assert "faster than uniform" not in line


def test_180_valid_in_both_arms_is_enough(tmp_path):
    line = verdict(analyze(tmp_path, adversary=arm(valid=180, fail=160), uniform=arm(valid=180, fail=100)))
    assert "faster than uniform" in line and "pipeline" not in line


@pytest.mark.parametrize("valid,fail", [(200, 190), (180, 171)])  # exactly 95%
def test_uniform_failing_95_percent_is_saturated_even_if_the_interval_is_above_one(tmp_path, valid, fail):
    out = analyze(tmp_path, adversary=arm(fail=200), uniform=arm(valid=valid, fail=fail, invalid=10))
    line = verdict(out)
    assert "saturated, no verdict" in line and f"0.950 ({fail}/{valid})" in line
    assert "faster than uniform" not in line
    assert re.search(r"^lift 1\.05x +95% interval 1\.0[1-9] to ", out, re.M)  # it would otherwise be above 1


@pytest.mark.parametrize("valid,fail", [(200, 189), (190, 180)])  # 94.5%, and 94.7%, which rounds to 95%
def test_uniform_failing_just_under_95_percent_is_not_saturated(tmp_path, valid, fail):
    line = verdict(analyze(tmp_path, adversary=arm(fail=200), uniform=arm(valid=valid, fail=fail)))
    assert "saturated" not in line and "faster than uniform" in line


def test_too_few_episodes_is_decided_before_saturation(tmp_path):
    eight = arm(valid=8, fail=8, language=2)
    line = verdict(analyze(tmp_path, adversary=eight, uniform=eight))
    assert "pipeline check, not a verdict" in line and "saturated" not in line
    assert "adversary 8 valid, 0 invalid; uniform 8 valid, 0 invalid" in line


# --- the lift ceiling and the undefined cases ----------------------------------------------------

def test_the_ceiling_is_one_over_the_uniform_failure_rate(tmp_path):
    # 120 failures of 200 valid: 1.67. The adversary's rate (0.9) would give 1.11.
    out = analyze(tmp_path, adversary=arm(fail=180), uniform=arm(fail=120, invalid=20))
    assert "lift ceiling (1 / uniform failure rate): 1.67x" in out


def test_no_uniform_failure_gives_no_lift_and_no_claim(tmp_path):
    out = analyze(tmp_path, adversary=arm(fail=20), uniform=arm(fail=0))
    assert "lift ceiling (1 / uniform failure rate): undefined, uniform sampling has no valid failures" in out
    line = verdict(out)
    assert "inconclusive" in line and "the lift is undefined" in line and "0 of 200" in line
    assert "Nothing is claimed" in line and "faster than uniform" not in line


@pytest.mark.parametrize("dead", [("adversary",), ("uniform",), BOTH])
def test_an_arm_with_no_valid_episode_is_a_pipeline_check_not_a_crash(tmp_path, dead):
    arms = {name: group(OBJECTS, invalid=4) if name in dead else arm() for name in BOTH}
    out = analyze(tmp_path, **arms)
    assert "pipeline check, not a verdict" in verdict(out)
    for name in dead:
        assert f"  {name}: 4 invalid; solved before the policy acted x4" in out
        assert has_line(out, "Objects Layout", name, "4", "100.0%", "0", "0", "-", "-")


def test_an_arm_with_an_empty_log_does_not_crash(tmp_path):
    out = analyze(tmp_path, adversary=[], uniform=arm())
    assert "adversary 0 valid, 0 invalid" in verdict(out)


# --- runs with one arm or other arms -------------------------------------------------------------

@pytest.mark.parametrize("names", [("adversary",), ("uniform",), ("random", "uniform"), ("random",)])
def test_without_both_arms_there_are_tables_but_no_verdict(tmp_path, names):
    out = analyze(tmp_path, **{name: group(LIGHT, fail=2, invalid=1) for name in names})
    assert "VERDICT" not in out and "lift ceiling" not in out
    assert "no verdict: the rule compares the adversary and uniform arms" in out
    for name in names:
        assert has_line(out, "Light Conditions", name, "3", "100.0%", "2", "2", "1.000", "0.342 to 1.000")


def test_a_third_arm_is_tabulated_and_the_verdict_compares_adversary_with_uniform(tmp_path):
    out = analyze(tmp_path, adversary=arm(fail=180, language=150), other=group(LIGHT, fail=4),
                  uniform=arm(fail=120, language=60))
    assert has_line(out, "Light Conditions", "other", "4", "100.0%", "4", "4", "1.000", "0.510 to 1.000")
    assert has_line(out, "Light Conditions", "adversary", "0", "0.0%", "0", "0", "-", "-")
    line = verdict(out)
    assert "faster than uniform" in line and "Light Conditions 0.0% vs 0.0%" in line


# --- the verdict rule, at the interval's boundaries ----------------------------------------------

def analyze_with_interval(tmp_path, monkeypatch, capsys, lo, hi):
    """Runs the script in this process with the bootstrap replaced, so the endpoints are exact."""
    root = write_logs(tmp_path / "search", {"adversary": arm(fail=150, language=100), "uniform": arm(fail=120)})
    monkeypatch.setattr(redqueen.stats, "bootstrap_lift_ci", lambda *a, **k: (1.25, lo, hi))
    monkeypatch.setattr(sys, "argv", [str(ANALYZE), str(root)])
    monkeypatch.chdir(ROOT)
    runpy.run_path(str(ANALYZE), run_name="__main__")
    return verdict(capsys.readouterr().out)


@pytest.mark.parametrize("lo,hi,says", [
    (1.0, 1.4, "inconclusive"),
    (0.8, 1.0, "inconclusive"),
    (1.0, 1.0, "inconclusive"),
    (1.0001, 1.4, "faster than uniform"),
    (0.8, 0.9999, "unexpected"),
])
def test_an_endpoint_equal_to_one_is_inconclusive(tmp_path, monkeypatch, capsys, lo, hi, says):
    line = analyze_with_interval(tmp_path, monkeypatch, capsys, lo, hi)
    assert says in line
    assert f"95% interval {lo:.4f} to {hi:.4f}" in line  # enough digits to see which side of 1 an end is on


# --- what the script printed before this step is unchanged ---------------------------------------

# stdout of scripts/analyze_search.py at the base commit (433aa0e) for these two runs.
BASE_MIXED = """\
arm          episodes  invalid failures    rate      95% interval  raw hits  cells hit  cells failing  unmatched
adversary           9        1        6   0.750    0.409 to 0.929         2          3              2          1
uniform             9        0        4   0.444    0.189 to 0.733         5          3              2          0

lift 1.69x  95% interval 0.75 to 5.62  (budget 8 vs 9 valid episodes)
The interval covers 1.0: this run does not show the adversary beating uniform.

cumulative valid failures by round
round      adversary     uniform
0                  6           4
"""
BASE_SATURATED = """\
arm          episodes  invalid failures    rate      95% interval  raw hits  cells hit  cells failing  unmatched
adversary           4        0        4   1.000    0.510 to 1.000         0          1              1          0
uniform             4        0        4   1.000    0.510 to 1.000         0          1              1          0

lift 1.00x  95% interval 1.00 to 1.00  (budget 4 vs 4 valid episodes)
The interval covers 1.0: this run does not show the adversary beating uniform.
Every valid episode failed in both arms, so the rate is saturated: the lift is 1.0
by construction and no episode budget can separate the arms. Compare the failure
count with 'raw hits' above, then move to scenarios the policy sometimes solves
(search.py --levels) before reading this as a result.

cumulative valid failures by round
round      adversary     uniform
0                  2           2
1                  4           4
"""
SATURATED = {name: group(OBJECTS, fail=2) + group(OBJECTS, fail=2, round_=1) for name in BOTH}


@pytest.mark.parametrize("arms,before", [(MIXED, BASE_MIXED), (SATURATED, BASE_SATURATED)])
def test_the_output_of_the_base_script_is_an_unchanged_prefix(tmp_path, arms, before):
    out = analyze(tmp_path, **arms)
    assert out[:len(before)] == before
    assert len(out) > len(before)


# --- search.sbatch -------------------------------------------------------------------------------

def test_the_job_fails_when_the_analysis_fails(tmp_path, monkeypatch):
    stub = jobs.STUB_PYTHON.replace("esac\nexit 0", "  scripts/analyze_search.py) exit 3;;\nesac\nexit 0")
    assert stub != jobs.STUB_PYTHON
    monkeypatch.setattr(jobs, "STUB_PYTHON", stub)
    rc, lines = jobs.run_sbatch(tmp_path, "search.sbatch")
    assert jobs.called(lines, "scripts/analyze_search.py") and rc == 3

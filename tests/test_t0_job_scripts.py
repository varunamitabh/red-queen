"""Job scripts call run_eval.py and search.py with flags they define, and check logs before the job passes.

Source of the LeRobot prefixes: run_eval.py forwards every argument it does not define to `lerobot-eval`,
so a misspelt or removed project flag is not rejected, it silently reaches LeRobot (diagnose.sbatch, P9).
"""
import ast
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HPC = ROOT / "scripts" / "hpc"
LEROBOT_PREFIXES = ("--policy.", "--env.", "--eval.", "--output_dir")
# lerobot-eval flags without a prefix, exempt only for the script that forwards them: hook_check.sbatch gives
# run_eval.py lerobot-eval's rollout seed. search.py forwards nothing, so its --seed must be its own.
LEROBOT_FLAGS = {"run_eval.py": ("--seed",)}
SCRIPTS = ("run_eval.py", "search.py")


def defined_options(script: Path) -> set[str]:
    """Option strings that `script` registers with argparse (read from the source, the script is not run)."""
    found = set()
    for node in ast.walk(ast.parse(script.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            found.update(a.value for a in node.args
                         if isinstance(a, ast.Constant) and str(a.value).startswith("--"))
    return found


def logical_lines(text: str) -> list[str]:
    return re.sub(r"\\\n\s*", " ", text).splitlines()


def options_passed(text: str) -> dict[str, set[str]]:
    """Options on each command line that runs run_eval.py or search.py, by script name.

    A command inside a shell function that forwards `"$@"` also gets the options at the function's call sites.
    """
    lines = logical_lines(text)
    passed: dict[str, set[str]] = {s: set() for s in SCRIPTS}
    for i, line in enumerate(lines):
        tokens = shlex.split(line, comments=True)
        for script in SCRIPTS:
            if not any(t.endswith("/" + script) for t in tokens):
                continue
            passed[script].update(t.split("=")[0] for t in tokens if t.startswith("--"))
            if '"$@"' not in line:
                continue
            heads = (re.match(r"(\w+)\(\)\s*\{", ln) for ln in reversed(lines[:i]))
            fn = next((m.group(1) for m in heads if m), None)
            assert fn, f"'$@' outside a function: {line!r}"
            for call in lines:
                call_tokens = shlex.split(call, comments=True)
                if call_tokens and call_tokens[0] == fn:
                    passed[script].update(t.split("=")[0] for t in call_tokens if t.startswith("--"))
    return passed


def unknown_options(text: str) -> list[str]:
    defined = {s: defined_options(HPC / s) for s in SCRIPTS}
    return sorted(f"{s}: {o}" for s, opts in options_passed(text).items() for o in opts
                  if o not in defined[s] and o not in LEROBOT_FLAGS.get(s, ())
                  and not o.startswith(LEROBOT_PREFIXES))


def test_option_extractor_flags_a_flag_the_script_lacks():
    # The bug this step fixes, in miniature: a function that forwards "$@" and a call site with a removed flag.
    text = (
        "run() {\n"
        "  python scripts/hpc/run_eval.py \"$@\" \\\n"
        "    --policy.path=x --env.task=\"$s\" --output_dir=\"$o\"\n"
        "}\n"
        "run a libero_object \"$OBJ\" --raw-language\n"
        "run b libero_object \"$OBJ\" --clean-language\n"
        "python scripts/hpc/search.py --out d --rounds 1 --bogus 3\n"
    )
    assert unknown_options(text) == ["run_eval.py: --clean-language", "search.py: --bogus"]


def test_option_extractor_accepts_defined_and_lerobot_options():
    text = ("python scripts/hpc/run_eval.py --log-dir d --k-samples 4 --raw-language \\\n"
            "  --policy.n_action_steps=10 --eval.n_episodes=1 --output_dir=o --stable-steps 10 --run-tag t\n")
    assert unknown_options(text) == []


def test_seed_is_lerobots_only_on_run_eval_lines(monkeypatch):
    # search.py forwards nothing to lerobot-eval, so a --seed it stopped defining must be reported.
    monkeypatch.setitem(globals(), "defined_options", lambda script: set())
    text = ("python scripts/hpc/search.py --seed 1\n"
            "python scripts/hpc/run_eval.py --seed=1\n")
    assert unknown_options(text) == ["search.py: --seed"]


def test_every_job_script_passes_only_defined_options():
    sbatch = sorted(HPC.glob("*.sbatch"))
    assert sbatch, "no .sbatch files found"
    bad = {p.name: unknown_options(p.read_text()) for p in sbatch}
    assert {k: v for k, v in bad.items() if v} == {}


def test_job_scripts_that_run_run_eval_or_search_were_actually_parsed():
    # Guards the extractor itself: if it stopped finding the command lines, the test above would pass vacuously.
    seen = {p.name: options_passed(p.read_text()) for p in HPC.glob("*.sbatch")}
    assert "--raw-language" in seen["diagnose.sbatch"]["run_eval.py"]
    assert "--env.task_ids" in seen["rollout.sbatch"]["run_eval.py"]
    assert "--k-samples" in seen["search.sbatch"]["search.py"]


def test_diagnose_raw_arm_is_the_only_arm_that_turns_cleaning_off():
    text = (HPC / "diagnose.sbatch").read_text()
    calls = {m.group(1): m.group(0) for m in re.finditer(r"^run (\w+) .*$", text, re.M)}
    assert set(calls) == {"obj_raw", "obj_clean", "long_clean"}
    assert {k: "--raw-language" in v for k, v in calls.items()} == {
        "obj_raw": True, "obj_clean": False, "long_clean": False}


def test_no_job_script_swallows_a_failed_log_check():
    for p in HPC.glob("*.sbatch"):
        for line in logical_lines(p.read_text()):
            assert not ("check_logs.py" in line and "|| true" in line), f"{p.name}: {line}"


STUB_PYTHON = """#!/usr/bin/env bash
# Stand-in for `python`: logs argv; check_logs.py fails when its directory's basename is in $FAIL_CHECKS.
echo "$*" >> "$STUB_LOG"
case "$1" in
  scripts/check_logs.py) case " $FAIL_CHECKS " in *" $(basename "$2") "*) exit 1;; esac;;
  scripts/sample_ids.py) case "$*" in *--table*) printf 'id\\n';; *) echo "1,2,3";; esac;;
esac
exit 0
"""


def run_sbatch(tmp_path: Path, script: str, fail_checks: str = "", **env: str) -> tuple[int, list[str]]:
    """Run an .sbatch with bash in a scratch cwd where `python`, `git` and scripts/hpc/env.sh are stubs.

    Returns the exit code and the logged `python` argv lines. SLURM itself is not involved: only the shell logic
    (set -e, `||`, ordering) is exercised, so a real LeRobot run is not covered here.
    """
    (tmp_path / "scripts" / "hpc").mkdir(parents=True)
    (tmp_path / "scripts" / "hpc" / "env.sh").write_text("")
    (tmp_path / "bin").mkdir()
    stub = tmp_path / "bin" / "python"
    stub.write_text(STUB_PYTHON)
    stub.chmod(0o755)
    git = tmp_path / "bin" / "git"  # rollout.sbatch records the commits it ran; the scratch cwd is no repository
    git.write_text("#!/usr/bin/env bash\necho c0ffee1234\n")
    git.chmod(0o755)
    log = tmp_path / "python.log"
    log.touch()
    full_env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "STUB_LOG": str(log), "FAIL_CHECKS": fail_checks,
                "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src"), "HOME": str(tmp_path), **env}
    done = subprocess.run(["bash", str(HPC / script)], cwd=tmp_path, env=full_env, capture_output=True, text=True)
    return done.returncode, log.read_text().splitlines()


def called(lines: list[str], script: str) -> list[int]:
    return [i for i, ln in enumerate(lines) if ln.startswith(script)]


def test_search_passes_when_every_arm_check_passes(tmp_path):
    rc, lines = run_sbatch(tmp_path, "search.sbatch")
    assert rc == 0
    assert len(called(lines, "scripts/check_logs.py")) == 2 and len(called(lines, "scripts/analyze_search.py")) == 1


def test_search_checks_every_arm_and_analyses_then_fails_when_one_check_failed(tmp_path):
    rc, lines = run_sbatch(tmp_path, "search.sbatch", fail_checks="adversary")
    checks = [lines[i] for i in called(lines, "scripts/check_logs.py")]
    assert [Path(c.split()[1]).name for c in checks] == ["adversary", "uniform"]  # uniform is checked after the failure
    (analysis,) = called(lines, "scripts/analyze_search.py")
    assert analysis > max(called(lines, "scripts/check_logs.py"))
    assert rc != 0


def test_search_fails_when_only_the_second_arm_check_failed(tmp_path):
    rc, lines = run_sbatch(tmp_path, "search.sbatch", fail_checks="uniform")
    assert called(lines, "scripts/analyze_search.py") and rc != 0


def test_rollout_passes_and_summarises_only_after_a_passing_check(tmp_path):
    rc, lines = run_sbatch(tmp_path, "rollout.sbatch")
    (run,), (check,), (summary,) = (called(lines, f"scripts/{n}") for n in
                                    ("hpc/run_eval.py", "check_logs.py", "summarize_rollouts.py"))
    assert rc == 0 and run < check < summary


def test_rollout_fails_the_job_on_a_failed_check_and_does_not_summarise(tmp_path):
    rc, lines = run_sbatch(tmp_path, "rollout.sbatch", fail_checks="shard0")
    assert called(lines, "scripts/check_logs.py"), "the check must have run, or this test proves nothing"
    assert rc != 0
    assert not called(lines, "scripts/summarize_rollouts.py")

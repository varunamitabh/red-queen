# BUILD_LOG t0-audit

## 0.1 micro-plan
Files: scripts/hpc/diagnose.sbatch, search.sbatch, rollout.sbatch; tests/test_t0_job_scripts.py (new);
docs/IMPLEMENTATION.md (script table rows, step 3 of the flow).
Invariants/patterns at risk: P8 (`|| true` after a log check), P9 (stale flag), I2/P4 (the obj_raw arm must really be
raw: cleaning is the default in run_eval.py, only `--raw-language` turns it off), I6 (clean_language recorded; unchanged).
Edge cases: diagnose passes extra flags through a shell function (`"$@"`), so the test must also check the call sites
of that function; line continuations (`\`); `--opt=value` forms; options in `$(...)` of other scripts (sample_ids.py) are not run_eval/search options.
Worked example (diagnose): `run obj_raw libero_object "$OBJ"` -> after the fix `run obj_raw libero_object "$OBJ" --raw-language`;
run_eval.py then sets clean_language=False for that arm only. obj_clean and long_clean pass nothing -> cleaned (default).
search.sbatch with ARMS="adversary uniform": adversary check fails (rc 1), uniform passes (rc 0): analysis still runs, job exits 1.
Impact: none on logged numbers (job scripts only). The diagnostic's obj_raw arm now actually uses shipped text (it did not before).

## 0.1 result
Files: scripts/hpc/diagnose.sbatch, search.sbatch, rollout.sbatch, tests/test_t0_job_scripts.py (new), docs/IMPLEMENTATION.md.
Failing first: 6 of 8 new tests failed on the base scripts (key line: `run_eval.py: --clean-language` unknown option in
diagnose.sbatch; rollout had no check_logs.py; search had `|| true`).
After: full suite 36 passed; py_compile, bash -n x3, ruff (E9,F,B,BLE,S110) clean.
Behaviour of search.sbatch tail simulated in bash with a stub `python` (scratchpad): adversary check rc1 + uniform rc0 ->
both checks and analyze_search ran, job rc=1; all pass -> rc=0. (Tests on the sbatch text are textual; they cannot run SLURM.)
Mutants (scratch copies): M1 obj_raw loses --raw-language (2 tests fail); M2 search `|| true` back (1 fail);
M3 rollout check_logs removed (1 fail); M4 `--clean-language` back on obj_clean (1 fail). All caught.
Decisions: diagnose.sbatch grep of "clean-language" keeps `|| true` with a reason (raw arm prints no such line).
rollout.sbatch line 40 `|| true` (grep of log banner) left as was. No RESULTS entry: no logged number changes; a
diagnose run made after cleaning became default had a cleaned obj_raw arm and should not be read as raw vs clean.
No CLUSTER CHECK.

## 0.1 retry (reviewer FAIL 1)
Blockers fixed: (1) tests/test_t0_job_scripts.py now RUNS search.sbatch and rollout.sbatch with bash in a tmp cwd, a stub
`python` first on PATH (logs argv, check_logs.py rc 1 when the dir basename is in FAIL_CHECKS) and a stub env.sh. The three
text-search order tests were replaced by 5 behavioural ones: search all-pass rc0; search adversary fails -> both checks +
analyze_search run, rc!=0; search uniform fails -> rc!=0; rollout pass -> run<check<summary, rc0; rollout fail -> rc!=0,
summarize_rollouts never run. (2) `|| true` on rollout.sbatch:40 and search.sbatch:34 now carry a reason comment.
Nits: diagnose.sbatch trailing newline added; stale "[--clean-language]" in its run() comment fixed to "[--raw-language]".
Mutants (scratch copies): `|| :` in search (2 fail), `|| echo bad` in rollout (1 fail), rollout check removed (2 fail),
search final exit 1 -> exit 0 (2 fail), search `|| true` after the check (3 fail). All caught.
Not covered (Tier C): SLURM itself and real check_logs.py rc; the stub only exercises the shell control flow.

## 0.2 micro-plan
Files: scripts/check_logs.py (rewrite of the row loop into functions), tests/test_t0_check_logs.py (new, runs the script as a
subprocess with PYTHONPATH=worktree, runs written by EpisodeRecorder), docs/IMPLEMENTATION.md (check_logs row).
Invariants/patterns: P8 (skipped rows must be counted: --max-episodes cap printed; a row whose file is missing is a problem, not a skip),
P12 (file lookups relative to the row's own episodes.jsonl), I7 (arms/shards are separate dirs with identical names `{suite}_{task}_{n}`),
P2 (a check that can never fire: first-5 cap). Interface kept: `check_logs.py <dir>`, exit 1 on any problem, 0 clean (rollout/search.sbatch).
Edge cases: row with missing file; npz missing an array or unreadable (reported as a problem, others still checked);
empty episodes.jsonl in one of several dirs (problem, not silent); no episodes.jsonl at all (exit as before).
Worked example: arms A/ and B/ both hold episodes/libero_10_3_00000.npz. A row of B/episodes.jsonl points at that name; the old code
took the first dir containing the name (A/, alphabetical) and checked A's file, so a broken B file passed and B's rows
misreported A. New: B's row is read from B/episodes/...; problem text is prefixed with B/'s path. 6th episode example: 7 rows, row index 5 broken, old cap 5 -> rows 0..4 only.
Impact: none on logged numbers or log format (checker only). It now fails on logs that used to pass.

## 0.2 result
Files: scripts/check_logs.py (now main()/check_episode(); `if __name__ == "__main__": sys.exit(main())`), tests/test_t0_check_logs.py (new, 10 tests),
docs/IMPLEMENTATION.md (check_logs row).
Failing first: 10 of 10 failed on the base script. Honest note: 9 failed only because the script had no importable main() (the tests call it
in-process to read stdout and the npz handles); the one behavioural failure through the real CLI was
test_command_line_exit_codes...: a broken 7th episode returned rc 0 (`assert 0 == 1`). The behaviour tests were then confirmed by the mutants below.
Changes: all rows checked by default; each row resolved against the directory of its own episodes.jsonl; messages prefixed with the npz path
relative to the checked root (`b/episodes/...`) so the broken arm is named; `with np.load(...)` closes each file; a missing array or an unreadable
npz (OSError/ValueError/EOFError/BadZipFile/zlib.error, listed in UNREADABLE) is a problem and the loop continues; an empty episodes.jsonl is a problem
while another has rows; prints "checked N of M episodes in J episodes.jsonl"; --max-episodes prints "--max-episodes N: checking the first n of M".
Checks: full suite 49 passed; py_compile ok; ruff (E9,F,B,BLE,S110) clean on both files; interface unchanged (dir arg; rc 0/1; no jsonl -> sys.exit(str) rc 1),
tests/test_t0_job_scripts.py still passes (in the 49).
Mutants (scratch copy outside the worktree): M1 cap default back to 5 (3 fail); M2 first-directory lookup (3 fail); M3 np.load not closed (1 fail);
M4 always exit 0 (7 fail); M5 empty episodes.jsonl ignored (1 fail). All caught. (A first M3 broke indentation and failed everything; redone properly.)
Decisions: the cap keeps its meaning (first N rows in sorted-path order) so with several arms a cap covers the first arm only; it is printed. Default is no cap.
README line 143 needs no change. Impact: none on logged numbers or log format; the checker now fails logs that used to pass. No CLUSTER CHECK.

## 0.3 micro-plan
Files: scripts/analyze_monitor.py (flat script; row loop), tests/test_t0_analyze_monitor.py (new; runs the script as a subprocess with
PYTHONPATH=worktree on runs written by EpisodeRecorder), docs/IMPLEMENTATION.md (analyze_monitor row).
Patterns: P8 (silent skip of a missing npz), I3/P5 (suite limit for the timestep baseline; unknown suite got 520), P12 (lookup per own jsonl:
already `jl.parent / row["file"]`, so no widening needed). Edge cases: missing file, several missing, same name in two arms where only one is gone,
unknown suite, invalid row whose file is missing (still excluded, not "missing"), known-suite coverage.
Worked example: 30 episodes, tasks 0..29, files libero_10_{i}_{i:05d}.npz; delete 7 -> stderr starts "1 of 30 valid episodes have no .npz",
names episodes/libero_10_7_00007.npz, rc 1, no table. Delete 2, 9, 11 -> "3 of 30".
Impact: none on numbers a complete run prints (checked); a run with missing files now exits 1 instead of reporting a smaller sample.

## 0.3 result
Files: scripts/analyze_monitor.py, tests/test_t0_analyze_monitor.py (7 tests), docs/IMPLEMENTATION.md (analyze_monitor row).
Failing first: 4 of 7 failed on the base script (key line: `assert 0 != 0`, base returned rc 0 with a missing file / unknown suite). The other 3
(golden table, invalid row excluded, every known suite accepted) are regression tests that must pass on both, and do.
Golden: GOLDEN_TABLE/TAIL in the test is the base-commit script's stdout on the fixture (30 episodes, 10 successes so the conformal rows are real numbers).
Also compared base vs new directly on a 2-arm fixture (40 + 25 episodes, mixed suites), two argument sets: stdout identical, rc 0 both.
Changes: missing .npz paths are collected, the script exits (SystemExit, rc 1, message on stderr: count of valid rows, then each path relative to the root)
after the loop and before any table; unknown suite of a valid row raises ValueError naming the suite, the jsonl and the known suites;
SUITE_MAX_STEPS[...] replaces .get(..., 520); F541 fixed. No --allow-missing.
Checks: full suite 56 passed; py_compile ok; ruff (E9,F,B,BLE,S110) clean on both files.
Mutants (scratch copy outside the worktree): M1 missing check disabled (3 fail); M2 fallback to 520 and no suite check (1 fail); M3 a missing file
excused by the same name in another arm (1 fail); M4 exit never raised after table (3 fail); M5 print instead of exit (3 fail). All caught.
(A first M2 that kept the suite check and only changed .get was equivalent; first M3 still crashed on np.load; both redone.)
Decisions: (a) analyze_monitor already resolved each row against its own episodes.jsonl directory; nothing widened. (b) invalid rows are still dropped
without being counted or listed with reasons in this script's output (I3 says they should be reported); left alone because adding a line changes the table
the step says must stay the same. Worth a later step. (c) The unknown-suite check only applies to valid rows, because invalid rows are not scored.
Impact: none on reported numbers; logs of complete runs analyse identically. No CLUSTER CHECK.

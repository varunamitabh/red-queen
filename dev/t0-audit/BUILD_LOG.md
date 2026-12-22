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

## 0.4 micro-plan
Files: redqueen/search_checks.py (new: `refuse_existing_runs`, `match_round_rows`), scripts/hpc/search.py (call both; drop the pool-wide `index`),
tests/test_t0_search_checks.py (new), docs/IMPLEMENTATION.md (E2 search loop paragraph), docs/RESULTS.md only if numbers change (they do not).
Invariants/patterns: I5 (attribution by (suite, registry index); a missing or extra row stops the run), I7/P12 (arm dir already holding episodes.jsonl is refused,
because the recorder's counter restarts at 0 and `collect` would read old rows as this run's outcomes), P8 (nothing skipped), P7 (the logged `task_index`
is compared with `Scenario.registry_index`, which is task_id - 1; test uses task ids 1102 / 1103 so id and index differ).
Edge cases: empty batch/empty rows (match, nothing to do), duplicate rows for one scenario (multiset: extra), same index in two suites (suite is part of the key),
a row with no task_index (named error, not KeyError), rows with a missing suite key, sbatch's DIR already holds search.log (only episodes.jsonl in an ARM dir is refused,
not the --out directory itself), --arms with one arm (only that arm's dir is checked), an unrelated arm dir that holds episodes.jsonl is not this run's concern.
Worked example: pool scenario task_id 1103 -> registry_index 1102. Batch = {libero_10/1103, libero_10/1106}; expected multiset {(libero_10,1102),(libero_10,1105)}.
Rows logged with task_index 1102 and 1105 match. Rows 1102 and 1103 -> missing (libero_10, 1105), unexpected (libero_10, 1103). Rows (libero_goal,1102),(libero_10,1105) ->
missing (libero_10,1102), unexpected (libero_goal,1102).
Wiring test: runner script patches `importlib.metadata.entry_points` and `redqueen.lerobot_hooks`, then runpy's the real search.py, so the loop itself is exercised on the laptop.
Impact: none on logged numbers or format. Runs that used to finish with a missing/extra row now stop; --out with an old arm file is refused.

## 0.4 result
Files: redqueen/search_checks.py (new: `refuse_existing_runs(root, arms)` raises FileExistsError naming the file; `match_round_rows(batch, rows, where)` raises ValueError
naming missing/unexpected `suite index`, returns the scenario of each row), scripts/hpc/search.py (refusal right after parse_args, before the language rewrite and any directory is made;
per-round rows go through match_round_rows; the pool-wide `index` and the by_registry_index import are gone), tests/test_t0_search_checks.py (new, 22 tests), docs/IMPLEMENTATION.md (E2 search loop paragraph).
Failing first: before the implementation (stubs that check nothing) 18 of 22 failed on behaviour: `DID NOT RAISE ValueError/FileExistsError`, and through the real search.py `assert 0 != 0`
(a round with a dropped row, an extra in-pool row, a duplicated row, ran to rc 0: the bug). The other-suite case was already stopped by the old pool lookup (rc != 0) but without a round or a named difference, so it failed on the message check.
Wiring: tests run the real scripts/hpc/search.py through a runner that stubs `importlib.metadata.entry_points` (lerobot-eval) and `redqueen.lerobot_hooks`, 2 rounds x batch 3 on the real loop pool.
Clean run: 6 rows per arm, sampler_stats totals equal the rows' own outcomes (stand-in succeeds on even indices). Bad round injected at call 0 (round 0 adversary) and call 3 (round 1 uniform).
Checks: full suite 78 passed; py_compile ok; ruff (E9,F,B,BLE,S110) clean on the three Python files; bash -n search.sbatch ok (unchanged); tests/test_t0_job_scripts.py still passes.
Mutants (scratch copy outside the worktree, new test file only): set instead of multiset (3 fail); check skipped in round 0 (4 fail); missing rows ignored (3 fail); suite ignored (4 fail);
task_id instead of registry_index (7 fail); refusal not wired in search.py (1 fail); refusal looks for the wrong file name (2 fail); rows paired with the batch by position, no check (8 fail). All caught. (An earlier round-0 mutant used an undefined name and so crashed everything; redone.)
Decisions: (a) the refusal duplicates search.sbatch's guard (a `meta.json` test that picks a fresh directory name) for direct runs; the sbatch guard is kept, and the two do not depend on each other.
(b) only `episodes.jsonl` in the arms being run is refused, as the step says; a leftover `meta.json`/`sampler_stats.json` in --out is still overwritten (they carry no outcomes). (c) the logged
`task_index` is compared with `Scenario.registry_index` exactly as before (this step adds no new reliance on id - 1 beyond what search.py already had).
(d) a collected row without `task_index` is a named ValueError, not a KeyError.
Impact: none on logged numbers or the log format. A run whose round yields a missing/extra row now stops (it used to continue); --out with an old arm log is refused.

CLUSTER CHECK 0.4/search-rows
PURPOSE: the new exact-match check is only right if real LeRobot logs, for a batch of --env.task_ids [a,b,c] with --eval.n_episodes=1, exactly one episode per id, with `task_index` equal to that id and `suite` equal to the suite name (the
laptop stand-in assumes this; UNVERIFIED). If LeRobot runs extra episodes or numbers tasks differently, a real round will now stop with "missing"/"unexpected" naming the indices.
COMMAND: from the repo root on the cluster: sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,ROUNDS=2,BATCH=4,TAG=check04 scripts/hpc/search.sbatch
RUN LENGTH: 2 rounds x 4 episodes x 2 arms = 16 episodes, about 20 min.
PASS IF: the job completes; search.log has "round 0 adversary", "round 0 uniform", "round 1 ..." lines and no "do not match the batch"; each arm's episodes.jsonl has 8 rows;
`python - <<< "import json;print(sorted((r['suite'],r['task_index']) for r in map(json.loads,open('$DIR/adversary/episodes.jsonl'))))"` lists 8 distinct pairs, all suite libero_10.
FAIL IF: search.log ends with `ValueError: round N <arm>: the episode rows do not match the batch ...`: then the message names which (suite index) was missing or unexpected; compare with the --env.task_ids of that round
(in search.log or lerobot/roundN) to see whether LeRobot ran extra/fewer episodes or logged another index.
PASTE BACK: the last 30 lines of search.log, and the printed pairs above.
Also: running search.py a second time with the same --out must stop at once with "episodes.jsonl already exists".

## 0.5 micro-plan
Files: tests/test_t0_hooks_policy.py (new, 14 tests), tests/test_core.py (`_hooks_on` takes optional vla_cls/vlm_cls/k_samples and saves/restores `_INSTALLED_K`; defaults unchanged),
redqueen/lerobot_hooks.py (re-install check; `# noqa: BLE001[, S110] - pending PROGRESS U3` on the three blind excepts; nothing else), docs/IMPLEMENTATION.md (Tests section, hooks paragraph).
At risk: I9 (K chunks, sample 0 executed), P1 (capture must fire, raise on empty), P8 (the swallowing excepts stay, noqa only), I6 (K is recorded, so a silently kept first K would mislabel rows).
Edge cases: K=1, explicit noise with K>1, B=2 (to tell `repeat_interleave` from `repeat`), no action_feature (default 7), forward never called / suffix-only / unreadable prefix output, denoise calls after the prefix, re-install same K / other K.
Worked example: B=2, K=3. State rows s0,s1 -> batched rows [s0,s0,s0,s1,s1,s1] (index tensor [0,0,0,1,1,1]); fake action [row,h,d] = 10000*state0 + 100*row + 10*h + d, so executed chunks are
rows 0 and 3 (state0 1.0 and 4.0), logged chunk is rows 0..2 only, shape (3,3,6) with D_PAD 9 -> D_ACT 6. Prefix_out[row,t,h] = 1000*row + 10*t + h; the feature is row 0 mean over 4 tokens = 15 + h.
Impact: none (re-install with a different k_samples used to be ignored; run_eval.py and search.py each call install once).

## 0.5 result
Failing first: with the tests and the `_hooks_on` extension in place and the code unchanged, 13 of 14 passed and the re-install test failed on behaviour (`DID NOT RAISE ValueError`). The other 13 test existing,
unchanged behaviour (regression tests); their power is shown by the mutants below, not by failing first.
Code: install() refuses (ValueError naming both k_samples) when already installed with another K, before touching the recorder; same K still just switches the recorder. New module state `_INSTALLED_K`.
Checks: full suite 92 passed; py_compile ok on lerobot_hooks.py, test_core.py, the new test; ruff (E9,F,B,BLE,S110, --isolated, py310) clean on the three files (it was 4 errors on lerobot_hooks.py before the noqa).
Mutants (scratch copy outside the worktree, only lerobot_hooks.py changed): execute sample 1 (caught); no repeat_interleave on lang_masks (caught); `repeat` tiling instead of interleave (caught); feature from the last row (caught);
sum instead of mean (caught); action dim hard-coded 7 (caught); re-install silently keeps first K (caught); capture the suffix call (caught); no raise on missing feature (caught, suffix-only case); log only sample 0 (caught);
same-K re-install falls through to double wrap (caught); same-K re-install keeps the old recorder (caught). 12 of 12.
Decisions: (a) tests import torch (installed in /opt/anaconda3, 2.5.1) for real `repeat_interleave`/reshape semantics; torch is not in ENGINEERING 3.1's package list, so a machine without it fails the module loudly, not skipped.
(b) fakes' claims are in the test module docstring; the forward call pattern and return shape are UNVERIFIED (CLUSTER CHECK 0.5/features shows only that a prefix feature was captured, not the call pattern), action_feature semantics and the default 7 also UNVERIFIED.
(c) the swallowing `except Exception` in the capture is pinned by one test (unreadable prefix output -> RuntimeError from the empty-capture check), so narrowing it under U3 must keep that path.
No bug exposed in the hooks.

CLUSTER CHECK 0.5/features
PURPOSE: what the pasted lines can show about the real policy, and nothing more: (1) the dim of the logged K chunks equals the dim of the actions the simulator received (the second dimension of
`actions` on the same check_logs `features ... actions ... state` line), so the cut of the model's padded output to `action_feature.shape[0]` (or the default 7) did not drop or invent action dimensions;
(2) the prefix hook captured one feature row per policy call, with one hidden size throughout, finite and non-zero (so the prefix call did arrive with the expected output at least in shape);
(3) the K chunks of a call differ (disagreement max > 0), so the K rows differ by something other than the call; (4) the horizon is stable across episodes and at least NAS=10.
STAYS UNVERIFIED after this check, and the test docstring keeps it so: the forward call pattern (`forward` called once on the prefix, then once per denoising step; nothing here counts calls, only
that a prefix output was captured); the padded dim the model returns (never printed; only that the cut result matches the executed action dim); that `config.action_feature` exists and is what supplied
the dim rather than the default 7 (the dim is not logged from the config; do not add a print for it); SmolVLA's default chunk_size of 50 (the horizon is recorded, not asserted).
COMMAND (repo root on the cluster; `scripts/hpc/rollout.sbatch` reads SPLIT, N, SEED, NAS, K, TAG; this is a single shard, no --array):
  sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,SPLIT=loop_pool,N=20,K=4,TAG=cc05 scripts/hpc/rollout.sbatch
The job itself runs `python scripts/check_logs.py "$DIR"` (a failed check fails the job) and `scripts/summarize_rollouts.py`, where DIR=$RQ_OUT/rollouts/cc05/shard0 (if $DIR/episodes.jsonl already exists, rollout.sbatch appends `.$(date +%s)`, a Unix timestamp such as shard0.1766400000, so a rerun never mixes with old rows).
RUN LENGTH: 20 episodes of up to 520 steps. Calibration measured about 27 s per episode at n_action_steps=10 (RESULTS, calibration table), so about 10 min of episodes plus model load, and K=4 sampling adds
cost that was not measured: expect 15 to 30 min; the sbatch limit is 12 h.
PASS IF (judged from the PASTE BACK lines below; check_logs prints, per episode, a label line `<file>  task T  steps S  success X`, then `  chunks (calls, K, horizon, dim)`, then
`  features (calls, hidden)  actions (steps, adim)  state (...)`, then `  calls N, K k, horizon H, dim D`, then `  disagreement: min .. median .. max ..`):
  - the job exits 0 (the paste has the `wall=...s` line and the `OK:` verdict; a missing prefix feature makes the job die, and then the tail of eval.log is pasted instead);
  - in every episode K = 4 on its `calls` line, and the chunk dim D equals adim, the second number of `actions` on that episode's `features ... actions ... state` line (7 for LIBERO), and D and adim are the
    same in all episodes (adim is the dim of the actions sent to the simulator, so it does not come from the hook's cut);
  - in every episode the first number of `features` equals that episode's `calls` N, and the second number (hidden size) is the same in all episodes;
  - the horizon H is the same on every `calls` line and H >= 10 (NAS); record H, do not compare it with 50;
  - check_logs ends with "OK: logs carry chunks, features and state" and no problem line, and its `checked 20 of 20 episodes` line shows every episode was checked. The OK verdict is what shows disagreement max
    > 0 (1e-6 in check_logs) in every episode and features non-zero and finite in every episode; the disagreement lines of the first two episodes are pasted only so the size of the spread can be read.
FAIL IF: the job dies with "no VLM prefix features captured" or a ValueError from install/hooks; check_logs prints any "<file>: <problem>" line, namely "no VLM features captured", "<n> feature rows for <m> calls",
"features are zero or non-finite", "all <k> chunks identical, sampling is not varying the noise", "only <k> chunk per call, no disagreement signal", "chunks should be (calls, K, horizon, dim)", "<s> steps over <c> calls
exceeds the horizon", "<n> states for <m> actions", "file has no ...", "cannot read (...)", "missing"; or the verdict is not OK; "checked" shows fewer episodes than 20; K is not 4 in any episode; D differs from adim in
any episode, or D or adim differs between episodes; H differs between episodes or is below 10; the hidden size differs between episodes.
PASTE BACK: run in the directory you submitted from (slurm-rq-roll-*.out is written there, from `#SBATCH --output=slurm-%x-%A_%a.out`; if more than one exists, name the right file instead of the newest):
    F=$(ls -t slurm-rq-roll-*.out | head -1); echo "$F"; grep -hE '^(shard |wall=|checked |OK:|FAILED)|  task [0-9]+  steps|^  (calls|features) ' "$F"; grep -hE '^  (chunks|disagreement)' "$F" | head -4; grep -hA30 '^FAILED' "$F"
  The first grep gives the DIR line (`shard 0/1: 20 variants -> $DIR`), `wall=`, then for EVERY episode its label line and its `features ... actions ... state` and `calls ... K ... horizon ... dim` lines, then the `checked`
  line and the verdict; the second gives the `chunks` and `disagreement` lines of the first two episodes only (they alternate, two per episode); the third gives the problem lines when the verdict is FAILED.
  If the job failed before check_logs ran, instead paste `tail -60 $DIR/eval.log` (rollout.sbatch already prints it into the slurm output file, so `tail -80 "$F"` is enough).
NOTE: the command is meant to be the planned 20-id rerun in PROGRESS, so one job can serve both; its success count then answers the rerun question and this block only judges shapes and spread. RESULTS
2026-12-02 gives only N=20 and "the same twenty ids as diagnose.sbatch"; it does not record SEED, NAS or K. The ids are the same: I ran on the laptop (no simulator needed) `sample_ids.py --n 20 --seed 0`
(what diagnose.sbatch runs as LONG) and `sample_ids.py --split loop_pool --seed 0 --shard 0/1 --n 20` (what rollout.sbatch runs with N=20 and its defaults SEED=0, shard 0/1): byte-identical output,
[324,366,385,441,473,597,1226,1275,1307,1381,1985,2126,2137,2155,2178,2298,2324,2441,2456,2498]. SEED=0, NAS=10 and K=4 are rollout.sbatch defaults; K=4 is the default the 12-02 run most likely used (RESULTS
does not say), and K matters little for comparing a 20-episode success rate.


## 0.6 micro-plan
Files: scripts/sample_ids.py (docstring; `load_split`; no manifest reading; `--suite` kept), scripts/summarize_rollouts.py (`by_registry_index`, count of valid rows in no family row),
scripts/analyze_search.py (key `touched` -> `cells_hit`, heading `touched` -> `raw hits`, new `unmatched` column, None no longer a cell, docstring "three more numbers"), tests/test_t0_analysis_scripts.py (new), docs/IMPLEMENTATION.md.
At risk: I5/P7 (0-based registry index vs 1-based id: the old summarizer did `task_index + 1` on its own), P8 (unmatched rows dropped silently), P9 (a renamed heading read by a consumer), I1 (sample_ids must not reach sealed tiers; load_split guards it).
Edge cases: zero matched rows, zero unmatched rows, invalid unmatched row (not counted as unmatched: it is in the invalid count), unknown suite with a real index, index beyond the registry, manifest key missing from the registry.
Worked example: libero_10 task id 289 -> registry index 288 (Background Textures, level 2), id 290 -> 289 (Robot Initial States, level 2); a row with task_index 288 must land in Background Textures; with the old +1 on an index it would be id 290's family.
Consumers of renamed names (grep over *.py, *.sbatch, *.sh, *.md, tests): `touched` heading/key only in analyze_search.py itself; RESULTS 2026-12-02 mentions "a `touched` column" (same number as `raw hits`, meaning unchanged); no sbatch/test/README parses the table.
Impact: none for logs/comparability. sample_ids output byte-identical (below).

## 0.6 result
Failing first: new tests against the BASE scripts in a scratch copy: 10 failed (docstring, manifest-mismatch not stopping, summarize prints no unmatched line / groups unchanged, analyze table lacks `raw hits`/`unmatched`, None counted as a cell: "cells hit 3"), 11 passed (the unchanged-output regression tests).
Code: sample_ids loads `load_split(a.split, a.manifest, a.classification)`; for `--suite` the in-manifest check uses the split's own suites, and a suite outside it is loaded with load_scenarios as before. summarize: `scenario_at = by_registry_index(...)`, prints
`valid episodes in no family row  N  (suite and task index not in the registry)` always (0 included) to stdout. analyze: per-arm `unmatched` (valid rows with no scenario) printed as a column; cells counted over matched rows only.
Output check against base: ran base and new sample_ids over 11 argument sets (default, --n 20 --seed 0, --split loop_pool --seed 0 --shard 0/1 --n 20, validation, --table, --n-all --shard, levels, --suite libero_10, unknown suite, bad split, bad manifest): identical except argparse prog name and the traceback frames
of the missing-manifest case. Default and the 0.5 path both give [324,366,385,441,473,597,1226,1275,1307,1381,1985,2126,2137,2155,2178,2298,2324,2441,2456,2498].
Checks: full suite 113 passed; py_compile ok; ruff (E9,F,B,BLE,S110, --isolated, py310) clean on the 4 files (B905 fixed with zip strict=True).
Mutants (scratch copy, only one script changed each): summarize task_index+1 (caught, 3 tests); analyze counts None as a cell (caught); analyze unmatched counts invalid rows too (caught); summarize counts invalid rows as unmatched (caught); sample_ids ignores --split (caught);
summarize silent drop (caught); analyze cells failing counts unmatched (caught); --suite in-manifest check removed (caught). 8 of 8.
Decisions: (a) unmatched counts go to stdout, not stderr: they are a number about the table printed beside them, rollout.sbatch/search.sbatch results are read from the job's output and a `> file` redirect of the summary keeps the count with the table; the job's slurm .out holds both streams either way.
They are not an error exit: ENGINEERING 4 allows "count it and print the count", the rows are valid episodes and stay in the rates. (b) Heading `touched` renamed `raw hits` (matches the dict key raw_hits); the summarize line "touched success but not stable" is unchanged. No RESULTS entry: no past number was mislabelled
(the old `cells hit` could only differ by one when a valid row was unmatched, which search.py's batch matching, step 0.4, now stops). (c) Seen, left alone: `sample_ids.py --suite <unknown suite>` prints `[]` silently (the base did too); out of this step's text.
No CLUSTER CHECK needed.

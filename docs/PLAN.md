# Plan: tasks, steps and checkpoints

**Status:** v0.1 (2026-12-22). Only steps that [../PROGRESS.md](../PROGRESS.md) lists as approved may run. Everything below is **proposed** until the user approves it.

Rules: [ENGINEERING.md](ENGINEERING.md), with the step loop in §11.2. Each step lists:

- its **checkpoint**: the Tier L commands the builder runs and the reviewer re-runs;
- any **CLUSTER CHECK**: Tier C, run by the user.

Every Tier L command runs from the worktree root with the import check of ENGINEERING §3.1:

```
cd <worktree> && W="$PWD" && (cd / && PYTHONPATH="$W" /opt/anaconda3/bin/python -c "import redqueen; print(redqueen.__file__)")
cd <worktree> && PYTHONPATH="$PWD" /opt/anaconda3/bin/python -m pytest -q
```

Ticking: `[ ]` open, `[x]` done (reviewer PASS + checkpoint commit), `[C]` done and its CLUSTER CHECK confirmed by the user.

How this relates to DESIGN's phase plan: DESIGN §Phase plan lists the research steps (E0 to E4). Each becomes a task here when it is planned in detail and approved. T0 comes first because it fixes defects in the tools every later step reads its numbers through.

---

## T0: Audit fixes (worktree `t0-audit`, branch `rq-t0-audit`, from `main`) — APPROVED 2026-12-22

Fixes the defects found in the 2026-12-22 audit that need no decision from the user. The steps run in order in one worktree: their code files are mostly separate, but several update `docs/IMPLEMENTATION.md`. Each step puts its tests in a new file `tests/test_t0_<step topic>.py` and imports shared fakes from `tests/test_core.py` instead of copying them.

- [x] **0.1 Job scripts call `run_eval.py` with flags it has, and a failed log check fails the job.**
  - `scripts/hpc/diagnose.sbatch` passes `--clean-language`, a flag `run_eval.py` does not define (it has `--raw-language`, and cleaning is the default). The flag falls through to `lerobot-eval`, and the `obj_raw` arm now gets cleaned instructions, so the diagnostic no longer compares raw with clean. Fix: `obj_raw` passes `--raw-language`; the other two arms pass nothing. Update the comment on `run()`.
  - `scripts/hpc/search.sbatch` runs `check_logs.py ... || true`, so a run whose logs are broken still exits 0. Fix: run every check and the analysis, then exit non-zero if any check failed.
  - `scripts/hpc/rollout.sbatch` never runs `check_logs.py`, though README and RESULTS describe logged runs as checked. Fix: run it on the shard after the rollout, before the summary; a failure fails the job.
  - Test: a pytest that reads every `scripts/hpc/*.sbatch`, extracts the options passed to `run_eval.py` and `search.py` on their command lines, and checks each one is either defined by that script's argparse or starts with a LeRobot prefix (`--policy.`, `--env.`, `--eval.`, `--output_dir`). It fails on today's `diagnose.sbatch`.
  - Checkpoint: the suite passes; `bash -n` on the three scripts; §11.6 ruff on the new test.
  - No CLUSTER CHECK: the next diagnostic or search run shows the behaviour.

- [x] **0.2 `check_logs.py` checks every episode, each against its own file.**
  - Today it checks only the first 5 rows (`--max-episodes 5`), so a capture that breaks later in a 400-episode run passes.
  - It resolves `row["file"]` against the first directory that has a file of that name. Arms and shards each number files from 0 (`{suite}_{task}_{n}.npz`), so a row can be checked against another arm's file.
  - Fix: check all rows by default (`--max-episodes` stays as an explicit cap, printed when used); resolve each row relative to the directory of the `episodes.jsonl` it came from; close each `.npz`.
  - Tests (with `tmp_path` runs written by `EpisodeRecorder`): a defect in the sixth episode is reported; two arm directories with identically named files, one broken, report the broken one and only it; exit code 1 on any problem and 0 on a clean run.
  - Checkpoint: the suite passes; §11.6 gates on the changed files.

- [x] **0.3 `analyze_monitor.py` stops dropping episodes silently.**
  - A row whose `.npz` is missing is skipped with no message, which changes the AUROC sample without saying so. Fix: count missing files, print the count, and exit non-zero if any are missing (a `--allow-missing` flag is **not** added).
  - An unknown suite silently gets a 520-step limit for the timestep baseline. Fix: raise naming the suite.
  - Fix the f-string with no placeholders at line 73 (ruff F541), which the lint gate requires once the file changes.
  - Tests: a run with one missing file exits non-zero and names it; an unknown suite raises; a complete run prints the same table as before.
  - Out of scope: the in-sample false-alarm count of the conformal alarm (PROGRESS U2).

- [C] **0.4 `search.py` refuses to mix runs and checks each round's outcomes against its batch.**
  - If `--out` already holds an arm's `episodes.jsonl`, round 0 reads the old rows as new outcomes and feeds them to the adversary, and the recorder, whose file counter restarts at 0, can overwrite old `.npz` files of the same task (I7). `search.sbatch` guards against this; `search.py` run by hand does not. Fix: refuse an `--out` whose arm directories already hold `episodes.jsonl`.
  - Each round only checks that a row's `(suite, task_index)` is in the pool. A row for a scenario outside this round's batch, or a missing row, goes unnoticed (I5). Fix: the rows a round collects must match its batch exactly, as a multiset of `(suite, registry index)`; anything else stops the run naming the difference. Put this check in a small function in `redqueen/` so it is tested without LeRobot.
  - Tests: exact match passes; a missing row, an extra row, and a row from another suite each raise with a message naming it; a pre-existing `episodes.jsonl` is refused.
  - Checkpoint: the suite passes; §11.6 gates.

- [C] **0.5 Tests for the K-sample patch and feature capture.**
  - No test covers `VLAFlowMatching.sample_actions` with K > 1 or the prefix-feature capture; the existing hook tests run with `k_samples=1` and a stub `sample_actions`. These paths decide what the disagreement and drift scores see.
  - Tests with fakes (each fake behaviour labelled with its source or `UNVERIFIED`): inputs are repeated K times along the batch axis; the returned action is sample 0 of K; the logged chunk is `(K, H, D)` with D taken from the action feature; the captured feature is the mean-pooled prefix output and only the prefix call is captured; a call with no captured feature raises; `install()` called again with a different `k_samples` raises instead of silently keeping the first value.
  - Code change allowed in `lerobot_hooks.py`: only the re-install check, plus a `# noqa: BLE001` (and `S110` on the `pass`) on each of the three existing blind excepts with the reason "pending PROGRESS U3", so the file passes the lint gate without changing behaviour before U3 is answered. Every other line stays as it is; if a test exposes a bug, return `BLOCKED` with it rather than fixing it here.
  - Checkpoint: the suite passes; mutants (execute sample 1 instead of 0; drop `repeat_interleave` on one input) are caught.

- [x] **0.6 Small correctness and wording fixes in the analysis scripts.**
  - `scripts/sample_ids.py` docstring says the validation split is never sampled; `--split validation` samples it. It also reads the manifest directly instead of through `redqueen/splits.py`, which claims to be the only loader. Fix the docstring, and load through `load_split`, keeping the `--suite` diagnostics path that samples a suite outside the manifest.
  - `scripts/summarize_rollouts.py` re-implements the registry-index conversion (`task_index + 1`) and silently drops rows it cannot match from the family table. Fix: use `splits.by_registry_index`; print the count of unmatched rows.
  - `scripts/analyze_search.py` stores "cells hit" under the key `touched` and prints the raw-hit count under the heading `touched`; unmatched rows count as a `None` cell. Fix the names, and count unmatched rows separately. The docstring says "two more numbers" and lists three.
  - Tests for the two behaviour changes (unmatched counts; `sample_ids.py` output unchanged for the default arguments, compared against the base commit's output).

**Gate T0:** all steps PASS, and the CLUSTER CHECKs the builders added (0.4 search-rows, 0.5 features; both in `dev/t0-audit/BUILD_LOG.md`) confirmed by the user. Then the user decides on the merge. **Met 2026-12-22** (`check04`, `cc05`).

## Next tasks (to be planned after T0 and the open questions)

Follow-ups found during T0 (proposed, not approved): `analyze_monitor.py` still drops rows the validity gate rejected without counting them or giving reasons (I3; a stderr line would leave the table unchanged); its missing-file test would not catch counting by distinct file name (reviewer nit, 0.3); `search.py`'s refusal does not catch leftover `episodes/*.npz` or `lerobot/round*` without an `episodes.jsonl`, and no test repeats a scenario within one batch (reviewer nits, 0.4). `analyze_search.py`'s docstring wrongly says `raw hits` was called "touched" in RESULTS 2026-12-02; two 0.6 tests grep source text (reviewer nits, 0.6). `sample_ids.py --suite <unknown>` prints `[]` silently (builder note, 0.6).

From DESIGN §Phase plan, in order: the 20-id rerun (user, Tier C) and E1/E2 reruns; step 4's irrecoverable-failure rule for lead time; step 5's feature probe with a task-level split; step 6's failure map and phase taxonomy; step 7's first release with E0.

## Change log

- 2026-12-22 v0.1: first draft; T0 from the audit.

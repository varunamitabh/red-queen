# Engineering practices (Red Queen)

Read this before any feature, fix or experiment change. It ranks above habit and below the user's explicit instructions. If a rule here conflicts with what the user asks, ask the user; don't pick one silently.

Companion files:

- [DESIGN.md](DESIGN.md): what the project measures and why, including the anti-gaming table.
- [IMPLEMENTATION.md](IMPLEMENTATION.md): how the code works today.
- [RESULTS.md](RESULTS.md): the dated log of runs.
- [PLAN.md](PLAN.md): approved tasks, their steps and checkpoints.
- [DECISIONS.md](DECISIONS.md): decisions that are costly to reverse.
- [../PROGRESS.md](../PROGRESS.md): orchestrator state.

**Why this document is strict.** This project exists to produce numbers that cannot be inflated, and its own history shows how easily a number goes wrong without any error:

- a feature hook that could never fire logged empty features for a whole batch;
- a termination rule made stable success unreachable, so every episode scored a failure and the E2 lift read 1.00 (1.00 to 1.00);
- instruction suffixes left in by LIBERO-plus produced a 0/20 that looked like a policy result;
- suppressing one predicate evaluation per step took the success rate from about 20% to zero.

§6 lists these patterns, and every review checks for them.

---

## 1. Principles

1. **First principles.** Start from what the change has to get right: which episodes, which steps, which scenarios, what the metric counts, and which split it reads. Don't start from a pattern you have seen before. Ask: what is the smallest change that fully solves this, and how will I *prove* it does?
2. **Simplicity first.** Use the plainest construct that works: a function before a class, a dict before a framework. Add an abstraction only when a second real caller exists today.
3. **Minimal and complete.** Do everything the step needs and nothing else: no speculative flags or options. "Minimal" never means skipping edge cases, error paths or tests.
4. **Long-term best.** When two options cost about the same, pick the one that is easier to read, test and delete later.
5. **Goal-driven.** Every line serves the stated goal of the current step.
6. **Sound measurement over a better number.** A number counts only if the split, the oracle and the evaluation path are sound. Never make a number look better by:
   - touching the sealed exam outside the exam runner, or selecting anything on it;
   - changing what a metric counts without saying so;
   - dropping, skipping or relabelling episodes quietly (missing files, crashes, invalid episodes);
   - reading a setup artefact as a result about the policy.

   A change that moves results is labelled as such (§7).

## 2. Workflow: plan, review, approve, execute

Work on one main task at a time per builder, split into small sequential steps (two builders may share one step, §11.2).

**2.1 Plan (written before any code).** Each step in PLAN.md states:

- **Goal:** one sentence, and what "done" looks like in checkable terms.
- **Approach:** how, and why this way rather than the obvious alternative.
- **Checkpoint:** the exact Tier L commands (§3) and, where needed, a CLUSTER CHECK (§11.5).
- **Files touched**, **edge cases** (§5), **failure patterns at risk** (§6), and **result impact** (§7).
- **Out of scope:** what is deliberately not done.

**2.2 Review the plan as a skeptical senior engineer.** Cut abstractions with one caller, flags for values that never change, new dependencies, and steps that don't serve the goal. Then check for the opposite failure: a missing edge case, error path, verification step or cluster check.

**2.3 Approve.** The user's yes is needed for:

- a new task or step, or a change to an approved one;
- anything that changes what a metric counts, the oracle, the validity gate, the splits, the exam, the adversary's reward or the evaluation protocol (DESIGN anti-gaming table, IMPLEMENTATION evaluation protocol);
- anything that costs cluster time.

Trivial, reversible doc edits by the orchestrator need no separate approval.

**2.4 Execute one step at a time.** For each:

1. Write the failing test first and run it. Confirm it fails **for the expected reason**: an assertion on the behaviour, not an import error.
2. Write the minimum code to make it pass.
3. Run the checkpoint and read the actual output.
4. Re-read the diff and remove anything not needed.
5. Only then start the next step. Never start step N+1 while N is red or unverified.

If a checkpoint fails twice for an unclear reason, stop and find the root cause. Don't stack fixes on a guess.

## 3. Evidence and invariants

### 3.1 What counts as evidence

The laptop has no LeRobot, LIBERO, LIBERO-plus, MuJoCo or GPU. Evidence comes in two tiers, and every step says which tier proves what.

- **Tier L (local, run by the builder and re-run by the reviewer).** `pytest` tests under `tests/`, run with `/opt/anaconda3/bin/python` (Python 3.12, numpy 1.26, pytest 7.4; torch 2.5.1 for the hook tests only, D-08). LeRobot and LIBERO are replaced by fakes injected into `sys.modules` (see `tests/test_core.py::_hooks_on`). Tier L can prove logic, indexing, file formats, determinism, statistics, error paths, and how the hooks behave *against the fakes*.
- **Tier C (cluster, run only by the user).** A SLURM job on the real stack, launched by the user, with the output pasted back. Tier C is the only proof of:
  - what LeRobot, LIBERO and LIBERO-plus actually do (termination, `done`, reset, predicate semantics, task numbering);
  - that the hooks fire and capture what they should;
  - success rates, timings, GPU and memory.

  Any claim of that kind is **unverified** until a Tier C run confirms it, and the step and the final reply must say so.

**Import trap.** `redqueen` is installed editable from the main checkout (`/Users/amitabh/red-queen`). In a worktree, a plain `pytest` or `python scripts/x.py` silently imports the main checkout's `redqueen`, so the tests would pass against code that is not in the diff. Every Tier L command in a worktree is therefore run as:

```
cd <worktree> && W="$PWD" && (cd / && PYTHONPATH="$W" /opt/anaconda3/bin/python -c "import redqueen; print(redqueen.__file__)")
cd <worktree> && PYTHONPATH="$PWD" /opt/anaconda3/bin/python -m pytest -q
```

The first line must print a path inside the worktree. It runs from `/` on purpose: `python -c` and `python -m` put the current folder first on the import path, so run from the worktree they always find the worktree's copy and prove nothing, while `python scripts/x.py` and a plain `pytest` do not and fall through to the editable install (checked on 2026-12-22). If it prints the main checkout, nothing after it counts. Scripts run in a worktree also need `PYTHONPATH="$PWD"`.

### 3.2 Rules for tests

- **Test-first.** Write the test for the specific behaviour and see it fail before writing the code. A test you have never seen fail has proved nothing. If a test was written after the code, say so in the BUILD_LOG and show it failing against a named wrong implementation (a mutant applied in a scratch copy outside the worktree); the reviewer re-runs at least one of those mutants.
- **Real, not easy.** A test must fail on a plausible wrong implementation. For each test ask: *which bug would this catch?* For example: an off-by-one between 0-based registry indices and 1-based task ids; a hold that ends one step early; a sealed key reachable from a loader; a score that reads the clock; an outcome credited to the wrong scenario.
- **Independent expected values.** Derive expected values by hand or from a hand-built fixture, never by copying the code's output.
- **Fakes are claims about the real library.** Every behaviour a fake `LiberoEnv`, SmolVLA module or LIBERO registry relies on gets a comment saying where it comes from: a source file and revision, the library docs, or a dated RESULTS.md observation. If it is inferred rather than read, label it `UNVERIFIED` and list it in PROGRESS.md "Unverified assumptions" with the CLUSTER CHECK that would close it.

  Example: "LIBERO reports the first success frame as `done`" was inferred from step counts on 2026-12-02 and is encoded in `_fake_libero_env`. It is `UNVERIFIED` until read off LIBERO's source or confirmed on the cluster.
- **Forbidden:**
  - assertions that are always true, or that check only type or shape when the value matters;
  - loosened tolerances, skipped tests, or special cases in the code just to pass;
  - tests that pass because an exception was swallowed;
  - tests that download data or touch the network.
- **Determinism.** Seed every random source (`np.random.default_rng(seed)`, `random.Random(seed)`). A test that fails one run in twenty is a failing test.
- **Speed.** The whole suite runs in seconds today; keep it under a minute.

### 3.3 Invariants (must always hold; reviewers check every diff against them)

These restate the DESIGN anti-gaming table as checkable rules.

- **I1 Sealed exam.**
  - `configs/exam_manifest.json` and its `.sha256` are never rebuilt or edited. `scripts/build_exam.py` refuses to overwrite them; keep it that way.
  - Sealed tiers are reachable only through the exam runner, which records every query in `ExamLedger`. Every other path that chooses scenarios goes through `redqueen/splits.py` (or enforces the same `OPEN_SPLITS` restriction) and cannot load a tier.
  - Nothing selects a checkpoint, threshold or setting on the exam. Selection uses the validation split.
- **I2 Oracle.**
  - Success is stable success over the raw goal predicate, held for `stable_steps` consecutive steps.
  - The hooks read the predicate result `LiberoEnv` already computed. They never add, skip or suppress an evaluation inside `step` (RESULTS 2026-12-02).
  - Episodes end on stable success, on a genuine `done`, or on the time limit; never on the first success frame.
- **I3 Validity.** Invalid episodes are excluded from success rates and monitor metrics, counted, and reported with their reasons. The adversary's reward for an invalid scenario equals that of a success (0).
- **I4 Monitor.**
  - Scores use only the policy's own outputs (chunks, features). They never read the predicate, reward or simulator state.
  - No score enters any training loss.
  - Every detector is reported beside the timestep baseline, normalised by the suite's step limit, and with time-matched AUROC.
- **I5 Attribution.** Outcomes are matched to scenarios by `(suite, registry index)`, never by position in a batch. A row that cannot be matched stops the run.
- **I6 Protocol recorded.** Every episode row records the settings that move the score: `clean_language`, `k_samples`, `stable_steps`, `n_action_steps` or the full LeRobot argument string, and the run tag. Instruction cleaning is on by default.
- **I7 Runs never overwrite.** A job never writes into a directory that already holds a finished or partial run, and two runs never share an `episodes.jsonl`.
- **I8 Intervals.** Every reported rate carries a Wilson interval and its `n`. Paired comparisons on the same scenarios use exact McNemar. Small samples are labelled as such in RESULTS.md.
- **I9 Hooks run as LeRobot expects them to.** One environment at a time (`--eval.batch_size=1`), synchronous environments, and K sampled chunks of which sample 0 is executed.

## 4. Code rules

- **Delete, don't comment out.** Git and RESULTS.md keep the history.
- **No new dependencies.** The library stays pure numpy (except `lerobot_hooks.py`). A new dependency needs a DECISIONS entry and the user's yes, and is pinned in `pyproject.toml` or `scripts/hpc/setup_login.sh`.
- **Fail loudly.**
  - No bare `except:`, no `except Exception: pass`, no `|| true` and no `2>/dev/null` unless the failure is expected *and* a comment on that line says why.
  - Never fabricate data to keep going. A missing value is either an error or an explicit invalid flag that every consumer respects (the `valid` / `invalid_reasons` pattern).
  - Analysis scripts never skip a missing file, an unknown suite or an unmatched row silently: raise, or count it and print the count.
  - Validate inputs at boundaries (CLI flags, split names, suite names, paths) and raise with a message that names the bad value.
  - Scripts and SLURM jobs exit non-zero on failure. A job whose log check fails is a failed job.
- **Flags and settings.** Every CLI flag changes behaviour and is used by at least one job script or documented command. A flag rename updates every caller, including `scripts/hpc/*.sbatch` and the README.
- **Python version.** Library code must be valid for 3.10 (`requires-python >= 3.10`); the cluster env runs 3.12.
- **No duplication.** One implementation of the registry-index conversion (`Scenario.registry_index`, `splits.by_registry_index`), of split loading (`redqueen/splits.py`) and of Wilson intervals (`redqueen/stats.py`).
- **Names say what things are.**
- **Comments explain why, not what.** History belongs in RESULTS.md and commit messages. A comment must describe what the code does today.

## 5. Edge-case checklist

Go through it for every step. Write a test for each item that applies, or say in the plan why it doesn't:

- **Sizes:** zero episodes, one episode, an episode with no policy calls, a pool smaller than the budget, an exhausted sampler, a single cell.
- **Indices and time:** 0-based registry index vs 1-based task id; suite ambiguity of a bare index; first and last step; the step a success first fires vs the step it becomes stable; `n_action_steps` vs chunk horizon; prefix-only (causal) scores.
- **Statistics:** one class only (AUROC is nan), all failures or all successes (lift saturates), zero uniform failures (lift undefined), ties, tiny `n`.
- **Missing or malformed data:** missing `.npz`, empty features, K=1, non-finite state, a crashed episode, an unknown suite, an unmatched row.
- **Runs:** an output directory that already exists, a job killed mid-round, two arms or shards writing files with the same name.
- **Determinism:** seeds, `sorted()` before shuffling, dict and set iteration order.
- **Interaction:** hooks installed twice, recorder switched between arms, cleaning on and off, logging on and off.

## 6. Known failure patterns in this codebase (mandatory review list)

Each item below happened here or was found in an audit. The reviewer checks every changed line against this list, and so does the builder before handing off.

| # | Pattern | How it happened here | Check |
|---|---|---|---|
| P1 | Instrument that never fires | `register_forward_hook` on a module whose `forward` is called directly: features empty for a whole batch (RESULTS 2026-12-01) | Every capture path has a test that it fires, and a run-time check that raises on the first empty capture |
| P2 | Unreachable or saturated metric | Terminating on `done` ended episodes on the first success frame, so stable success could never be reached; lift 1.00 (1.00 to 1.00) | For each metric, name an input that would make it non-trivial and test it; print a warning when a metric is saturated or undefined |
| P3 | Observing changes the system | Suppressing or repeating the predicate evaluation changed the success rate from ~20% to 0 | Hooks read, never re-evaluate or suppress; any new instrumentation states what it calls on the simulator and gets a Tier C before/after comparison |
| P4 | Setup artefact read as policy result | Instruction suffixes produced 0/20; the 0/20 was treated as a likely bug, not a result | A surprising number gets a diagnostic run before it enters RESULTS as a finding |
| P5 | Clock leak | Failed episodes run to the time limit, so elapsed time predicts failure | Timestep baseline beside every detector; time-matched AUROC; baseline normalised by the suite limit, not the episode length |
| P6 | Exam or selection leak | Any set used for a choice becomes a training set | Sealed tiers unreachable from loaders; checkpoint and threshold choices on validation only; exam queries logged |
| P7 | Mis-attribution | 1-based ids vs 0-based `--env.task_ids`; indices are ambiguous across suites | Match on `(suite, registry index)`; test with an id that differs between the two conventions |
| P8 | Silent skip or swallow | `except Exception: pass` around captures and state reads; `|| true` after a log check | No broad except without a reason on the line; skipped items are counted and printed |
| P9 | Stale flag or doc after a default flipped | `diagnose.sbatch` still passes `--clean-language` after cleaning became the default and the flag was removed | Grep every caller of a changed flag, including `.sbatch`, README and docs |
| P10 | Monitor sees the oracle | A score computed from state or the predicate would "detect" failure by reading the answer | Scores take only chunks and features; grep the score code for state, predicate and reward |
| P11 | Adversary paid for broken scenes | Raw failure reward drifts toward impossible scenarios | Invalid = success for the reward; test a cell the gate always rejects |
| P12 | Runs overwrite or mix | Recorder file names restart per process (`{suite}_{task}_{n}`); arms or shards can collide | Fresh directory per run; file lookups relative to their own `episodes.jsonl` |
| P13 | Inferred library semantics | "`done` carries the predicate" was inferred from step counts, not read from LIBERO | Label `UNVERIFIED`, list in PROGRESS, close with a CLUSTER CHECK |
| P14 | In-sample evaluation | A conformal threshold scored for false alarms on the episodes it was fitted on | Fit and evaluate on disjoint episodes (split by task, DESIGN E1) |
| P15 | Small-sample overclaim | 20-episode runs | Wilson interval and `n` on every rate; "direction, not measurement" wording in RESULTS |

## 7. Results integrity

- **Comparability.** A change that alters what a logged or reported number means gets a `!! BREAKS COMPARABILITY` line in its RESULTS.md entry, naming the numbers affected. That covers:
  - the oracle, validity gate or termination rule;
  - splits, the scenario pool, or the exam;
  - the evaluation protocol (cleaning, K, `n_action_steps`, `stable_steps`);
  - score or metric code;
  - the adversary's reward.
- **Log-format changes.** A change to the `.npz` arrays or the `episodes.jsonl` fields gets `!! BREAKS LOG FORMAT` and updates IMPLEMENTATION "Episode log format" and `scripts/check_logs.py` in the same step.
- **Exam discipline.** The exam is scored only by the exam runner, once per round, with the ledger. Nothing is chosen on it.
- **Traceability.** Every number in RESULTS.md names its run directory, the commit, and the protocol settings.

## 8. Review

After every step, before it is committed, the diff is reviewed by the `reviewer` agent ([../.claude/agents/reviewer.md](../.claude/agents/reviewer.md)). Only the orchestrator spawns it; a builder never reviews its own work.

The reviewer returns `PASS`, `FAIL` (with a `BLOCKERS` list) or `INCOMPLETE`. It:

1. re-runs the step's Tier L checkpoint and the full suite, with the import check of §3.1;
2. checks §6 P1–P15, the §3.3 invariants and §5 on every changed line;
3. looks for dead code, unused files or flags, over-abstraction, duplication and silent failures;
4. looks for weak or dishonest tests and unlabelled fake behaviour;
5. checks for drift from DESIGN and PLAN, and for missing §7 labels.

Every BLOCKER is fixed before the commit. NITS are reported and may stay.

## 9. Logs of decisions and changes

- **[DECISIONS.md](DECISIONS.md):** every decision that is costly to reverse (structure, splits, oracle, metric definitions, log format, dependencies, workflow). Written by the orchestrator.
- **[RESULTS.md](RESULTS.md):** every run that produced a number, and every code change that changes what a number means, with its §7 labels. The builder adds the code-change entry as part of the reviewed diff; the orchestrator adds run entries from what the user pastes back.
- **[IMPLEMENTATION.md](IMPLEMENTATION.md):** updated by the builder in the same step whenever the code it describes changes.
- **`dev/<task>/BUILD_LOG.md`:** the builder's working log for each task (micro-plans, commands, mutants, handoffs, CLUSTER CHECK blocks).

## 10. Definition of done (per step)

- [ ] Plan approved where §2.3 requires it.
- [ ] Tests written first and seen failing for the right reason (or the mutant evidence of §3.2); they would catch a realistic bug.
- [ ] §5 edge cases covered and §6 patterns checked.
- [ ] Tier L checkpoint run with the import check, output read; any Tier C claim written as a CLUSTER CHECK block.
- [ ] Reviewer returned `PASS`.
- [ ] No dead, commented-out, duplicated or unused code, files or flags.
- [ ] RESULTS.md entry with §7 labels if numbers change meaning; IMPLEMENTATION.md updated if described code changed; DECISIONS, PLAN and PROGRESS updated by the orchestrator.
- [ ] Final reply says plainly what was done, what was verified and how (Tier L or Tier C), and what was not.

A **task** is done only when every step is done *and* every CLUSTER CHECK has a pasted result that matches its expected outcome. Until then its branch is not merged into `main`.

## 11. Orchestration

Work runs as one **orchestrator** session that never edits code itself, plus disposable subagents:

- `feature-builder` ([../.claude/agents/feature-builder.md](../.claude/agents/feature-builder.md)) builds one step;
- `reviewer` ([../.claude/agents/reviewer.md](../.claude/agents/reviewer.md)) audits it.

State lives in `PROGRESS.md` and each task's `dev/<task>/BUILD_LOG.md`, never in a session's memory.

### 11.1 Layout and paths

- **Repository:** `/Users/amitabh/red-queen`, its own git repo, default branch `main`. This main checkout holds the only current copy of `docs/`, `CLAUDE.md`, `PROGRESS.md` and `.claude/agents/`. Start the orchestrator session here so the agents load. Worktrees carry stale copies of these files, which no agent reads.
- **Task worktree:** one per task, created by the orchestrator from the current `main`:

  ```
  git -C /Users/amitabh/red-queen worktree add /Users/amitabh/red-queen/.worktrees/<task-id> -b rq-<task-id> main
  ```

  `.worktrees/` is git-ignored. Builders and reviewers work inside the worktree.
- **Python for Tier L:** `/opt/anaconda3/bin/python`, always with `PYTHONPATH=<worktree>` (§3.1). Never `pip install` anything without the user's yes.
- **Searching for references:** `grep -rn --exclude-dir=.worktrees --exclude-dir=.git --exclude-dir=__pycache__ <name> <worktree>`. Include `*.sbatch`, `*.sh` and `*.md`: flags and file names are referenced from job scripts and docs.

### 11.2 Step loop

1. **One numbered step at a time per task; never batch two steps into one builder run.** **At most 3 subagents at once: two builders and one reviewer** (D-01). The two builders either split one step, in the same worktree and on disjoint files named in each brief, or work on different tasks, each in its own worktree and on disjoint files. When two builders split a step, the reviewer gets the combined diff, once both have returned `DONE`. If two tasks must touch the same file, they run one after the other. Only steps PROGRESS.md lists as approved may run.
2. **Spawn `feature-builder`** with: the task id; the absolute worktree path; the base commit (the worktree's `HEAD` when the step starts, unchanged across FAIL retries); the exact step text; the DESIGN, IMPLEMENTATION and PLAN sections it must meet.
3. **When the builder returns `DONE`**, spawn `reviewer` with the same worktree, base, step text and sections. `NEEDS_USER` and `BLOCKED` go to the user before anything else.
4. **If the reviewer returns `FAIL`,** spawn a fresh builder with the exact `BLOCKERS`, then a fresh reviewer. After a second `FAIL` on the same step, stop and ask the user; continue only on their explicit yes, and record it in PROGRESS. If it returns `INCOMPLETE`, spawn a fresh reviewer for the part that is left.
5. **If the reviewer returns `PASS`,** commit a checkpoint in the worktree:

   ```
   git -C <worktree> add -A && git -C <worktree> commit -m "<task>/<step>: <summary>"
   ```

   Then, in the main checkout, record the step, hash and the builder's DECISIONS line in PROGRESS.md, tick PLAN.md, add any DECISIONS entry, and commit those files by name. Doc edits on `main` happen only between steps.
6. **CLUSTER CHECK.** Give the user the block from the builder's response. When the user pastes the result, compare it with PASS IF / FAIL IF, record it in PROGRESS.md and, if it produced a number, in RESULTS.md. A mismatch is a new defect: plan a fix step and get the user's yes.
7. **Merging** a task branch into `main` needs the user's explicit OK, after every step and every CLUSTER CHECK of the task has passed. Before the merge, if `main` moved since the branch was cut, merge `main` into the task branch in its worktree, re-run the full suite there, and have a reviewer `AUDIT` the merge commit. Conflicts in code, tests or RESULTS.md are resolved by a builder, never by the orchestrator. Then merge, and remove the worktree: `git -C /Users/amitabh/red-queen worktree remove <worktree>`.
8. **Pushing** to `origin` happens only on the user's explicit request.
9. **Audit** (catch-up review of commits no reviewer passed): spawn `reviewer` with `AUDIT`, the worktree and the base, with no builder run.
10. **Builder status:** a builder that returns `HANDOFF` is replaced by a fresh builder told to resume from the `BUILD_LOG.md` HANDOFF section.

### 11.3 What the orchestrator may read

The orchestrator never reads implementation files (code, tests, job scripts, `BUILD_LOG.md`). It reads only:

- `PROGRESS.md`, `CLAUDE.md`, `README.md`, the docs in `docs/`, and the agent definitions;
- `git log`, `git status` and `git diff --stat`.

To learn something from implementation files, it spawns an `Explore` or `general-purpose` subagent that answers in at most 15 lines (40 for design research).

### 11.4 Subagent rules

- **Short final response.** At most 15 lines. Never paste file contents, diffs or long logs back.
- **60% context limit.** At about 60% context use (rule of thumb: about 40 tool calls, about 300 KB read, or any context warning): a builder writes a HANDOFF section and returns `HANDOFF`; a reviewer writes nothing and returns `INCOMPLETE`; the orchestrator updates PROGRESS.md and asks the user to start a fresh session with "Resume from PROGRESS.md".
- **No git beyond reading.** Builders and reviewers never commit, stage, stash, reset, checkout, merge or push.
- **Builders never edit** `docs/DESIGN.md`, `docs/ENGINEERING.md`, `docs/PLAN.md`, `docs/DECISIONS.md`, `CLAUDE.md`, `PROGRESS.md` or `.claude/`. They do edit `docs/IMPLEMENTATION.md` and `docs/RESULTS.md` when the step's code changes what those describe (§9). The orchestrator never edits code, tests, job scripts or `configs/`.
- **Secrets:** nobody opens `.hf_token`, `$RQ_ROOT/.hf_token` or any credentials file, or prints environment variables. No network access, downloads or installs.
- **Cluster:** only the user runs cluster jobs. Subagents write CLUSTER CHECK blocks; they never claim a Tier C result.

### 11.5 CLUSTER CHECK block

A step whose correctness depends on the real simulator, LeRobot, the GPU or real success rates ends with this block, written in `BUILD_LOG.md` and summarised in the builder's response:

```
CLUSTER CHECK <task>/<step>
PURPOSE: <the claim Tier L could not prove>
COMMAND: <exact sbatch or python command from the repo root on the cluster, with env vars>
RUN LENGTH: <episodes, expected wall time>
PASS IF: <log lines, check_logs.py output, counts or value ranges that confirm the claim>
FAIL IF: <what would show it is wrong>
PASTE BACK: <exact lines or files the user should return>
```

Prefer existing job scripts and their env vars (`N`, `SEED`, `NAS`, `K`, `ROUNDS`, `BATCH`, `TAG`). A new flag or env var is added only when an approved step says so.

### 11.6 Lint gates

These apply to the files in the step's diff.

- **Python:** `ruff check --isolated --target-version py310 --select E9,F,B,BLE,S110 <files>` must report nothing. Use `--isolated` so the result doesn't depend on a personal ruff config. A `noqa` is allowed only with the reason on the same line.
- **Formatting:** no reformatting of existing code; new code follows the surrounding style (line length up to about 110). There is no `ruff format` gate.
- **All changed Python:** `python -m py_compile <files>`.
- **Shell and SLURM scripts:** `bash -n <file>` for every changed `.sh` or `.sbatch`. Every `|| true` has a reason on the line.
- **Style in new code:** type hints on new library functions; functions under about 50 lines; no single-implementation interfaces.

# Decision log

One entry per decision that is costly to reverse (ENGINEERING §9). Newest last. Written by the orchestrator between steps.

Format: **D-nn — title** (date, decided by) · Decision · Alternatives · Why · Affects · Implemented in.

Decisions made before 2026-12-22 are recorded in [DESIGN.md](DESIGN.md) (anti-gaming table, family split, scope), [IMPLEMENTATION.md](IMPLEMENTATION.md) ("Differences from the design", "Evaluation protocol") and [RESULTS.md](RESULTS.md) (instruction cleaning, termination fix, predicate suppression backed out). They are not repeated here.

---

**D-01 — Orchestrated build loop** (2026-12-22, user)

- **Decision:** one orchestrator session plus disposable `feature-builder` and `reviewer` subagents. One step at a time per task; up to 3 tasks in parallel. Reviewer PASS before every checkpoint commit.
- **Amended 2026-12-27 (user):** at most three subagents at once, two building and one reviewing. The two builders may split one step on disjoint files. This replaces the limit of 3 builders.
- **Alternatives:** a single session that edits and self-reviews.
- **Why:** the project's past defects ran without errors and only showed up as wrong numbers (RESULTS 2026-12-01, 2026-12-02). An independent reviewer with a fixed checklist catches them before they cost cluster time.
- **Affects:** every change.
- **Implemented in:** `.claude/agents/`, ENGINEERING §11, `CLAUDE.md`.

**D-02 — One git worktree per task, inside the repo** (2026-12-22, user)

- **Decision:** `git worktree add /Users/amitabh/red-queen/.worktrees/<task> -b rq-<task> main`. `.worktrees/` is git-ignored.
- **Alternatives:** a sibling folder outside the repo (outside the session folder, so permission prompts); branches in the main checkout (no parallel tasks).
- **Why:** isolates up to 3 parallel builders and keeps paths inside the session folder.
- **Affects:** builder and reviewer paths, commits, merges.
- **Implemented in:** ENGINEERING §11.1, `.gitignore`.

**D-03 — Two evidence tiers, with the import rule** (2026-12-22, orchestrator setup following the project's existing practice)

- **Decision:** Tier L is laptop `pytest` with fakes for LeRobot and LIBERO; Tier C is cluster jobs launched by the user, reported through CLUSTER CHECK blocks. Every Tier L command in a worktree sets `PYTHONPATH` to the worktree and prints where `redqueen` was imported from.
- **Alternatives:** a local simulator install (needs Linux and a GPU); cluster-only verification.
- **Why:** the laptop can prove logic, formats and statistics cheaply; only the cluster can prove what LeRobot and LIBERO actually do. `redqueen` is installed editable from the main checkout, so without the import rule a worktree's tests would silently run against `main`.
- **Affects:** every checkpoint and the definition of done.
- **Implemented in:** ENGINEERING §3.1, §11.5; both agents.

**D-04 — Lint gates** (2026-12-22, orchestrator setup; the user may overrule)

- **Decision:** changed Python must be clean under `ruff check --isolated --target-version py310 --select E9,F,B,BLE,S110`; `bash -n` on changed shell and SLURM scripts; no `ruff format` gate and no reformatting of existing files.
- **Alternatives:** the full personal ruff rule set (20 findings today, mostly style); `ruff format` everywhere (would reformat 25 of 30 files and hide real changes in review).
- **Why:** the selected rules catch real defects (undefined names, unused code, blind excepts, `try/except/pass`) and the codebase is already nearly clean under them (one F541 today). `--isolated` makes the result the same for every agent.
- **Affects:** builder and reviewer checks.
- **Implemented in:** ENGINEERING §11.6.

**D-05 — Doc layout** (2026-12-22, user)

- **Decision:** keep DESIGN, IMPLEMENTATION and RESULTS as they are. Add ENGINEERING (rules), PLAN (tasks and checkpoints), DECISIONS (this file), PROGRESS (orchestrator state) and CLAUDE.md.
- **Alternatives:** restructure IMPLEMENTATION.md into the step plan.
- **Why:** the existing docs already serve readers of the project; the process files are for the build loop.
- **Affects:** where each kind of information lives.
- **Implemented in:** this commit.

**D-06 — Audit fixes go through the loop** (2026-12-22, user)

- **Decision:** the code defects found in the 2026-12-22 audit are fixed as task T0 by the builder and reviewer, not edited directly by the orchestrating session.
- **Alternatives:** fix directly, unreviewed.
- **Why:** every code change is reviewed before commit, including the first ones.
- **Affects:** T0.
- **Implemented in:** PLAN T0.

**D-07 — `search.py` guards its own output dir** (2026-12-22, builder in T0/0.4, reviewer PASS)

- **Decision:** `search.py` refuses an `--out` whose arm directories already hold `episodes.jsonl`, independently of `search.sbatch`'s `meta.json` guard. Both stay.
- **Alternatives:** rely on the sbatch guard only; remove the sbatch guard.
- **Why:** a hand-run `search.py` mixed old rows into round 0 and could overwrite old `.npz` files (I7). Two independent guards cost nothing.
- **Affects:** anyone rerunning a search into an existing directory.
- **Implemented in:** `rq-t0-audit` T0/0.4.

**D-08 — Tier L tests may import torch** (2026-12-22, builder in T0/0.5, reviewer PASS)

- **Decision:** `tests/test_t0_hooks_policy.py` imports torch (2.5.1, installed) to exercise the real `repeat_interleave` and reshape behaviour of the K-sample patch. No `importorskip`: a missing torch fails the module rather than skipping it (§3.2 forbids skipped tests).
- **Alternatives:** numpy fakes (would not test the torch semantics the patch relies on); skip when torch is absent (hides the K path).
- **Why:** the module under test is torch code, and the batch-axis order is the thing being tested.
- **Affects:** the laptop environment for Tier L; ENGINEERING §3.1's package list should mention torch.
- **Implemented in:** `rq-t0-audit` T0/0.5.

**D-09 — The hook comparison gives a verdict only with at least 90 valid pairs** (2026-12-22, builder in T1/1.2, reviewer PASS; fixed before the N=100 run)

- **Decision:** `compare_hooks.py` labels a run with fewer than 90 valid pairs "pipeline check, not a verdict". The PLAN 1.3 limit of 5 unhooked touches per 100 scales to 5% of the valid pairs.
- **Alternatives:** judge any N (a 2-pair proving run would print a verdict); require all 100 pairs (one invalid episode would void the run).
- **Why:** PLAN 1.3's power figures are for 100 pairs. 90 tolerates a few invalid episodes and keeps power close to them.
- **Affects:** if more than 10 pairs are invalid, the full run gives no verdict and must be explained first.
- **Implemented in:** `rq-t1-hook-check` T1/1.2.

**D-10 — E1's alarm is judged on tasks its threshold never saw** (2026-12-24, user; settles PROGRESS U2)

- **Decision:** for each of the 10 LIBERO-10 base tasks, fit the conformal threshold on the successful episodes of the other nine and apply it to that task's episodes, failures included. Catch rate, false alarms and lead time all come from these held-out judgements. False alarms are reported pooled and per task, with `n`, and with an interval that resamples whole tasks. A second row holds out episodes within the same tasks; the gap between the rows is the cost of an unseen task. E1 also gets a baseline that knows only the perturbation family, and AUROC within each family.
- **Alternatives:** one fixed task split (with 10 tasks, depends heavily on which land where); a random episode split only (says nothing about unseen tasks, and Language variants of a task share a scene); one threshold per task (too few successes); calibrating on the validation split (needs new rollouts, and that split is for choosing checkpoints); AUROC only (drops the lead time DESIGN E1 asks for).
- **Why:** today the threshold is fitted and scored on the same episodes, so the false-alarm count is bounded by construction (P14). The family baseline is there because Language fails almost always, so a score could look good by recognising the family.
- **Limits:** the conformal guarantee needs exchangeable episodes, which unseen tasks are not, so the false-alarm rate is measured, not guaranteed. A task with no successes gives no false-alarm estimate, and the table says so. A threshold at 10% needs at least 9 calibration successes.
- **Affects:** the meaning of E1's alarm numbers (`!! BREAKS COMPARABILITY` when implemented). The AUROCs of the current untrained scores use no threshold and do not change.
- **Implemented in:** `rq-t4-e1-rerun` T4/4.2 (`deba101`), without lead time (PLAN T4, "Not in T4"); the family baseline and within-family AUROC in T4/4.3 (`af9d617`).

**D-11 — E1's verdict compares episodes within the same perturbation family and base task** (2026-12-24, user; settles PROGRESS U7; fixed before any E1 data)

- **Decision:** a score's headline is its time-matched AUROC within each family-and-task stratum, averaged by success-failure pairs. It is judged by a two-sided permutation test that shuffles outcomes within strata, at 0.05 / 3 because three scores are judged. The interval that resamples tasks is only descriptive.
- **Alternatives:** within family only, judged by a 98.3% interval that resamples tasks (the rule first approved in PLAN T4); that rule with the family-and-task AUROC as a diagnostic.
- **Why:** only 6 of the 10 base tasks succeeded in T1 and T3, the same 6. In simulation, a score with no failure signal that recognises the other four passed the first rule 18% of the time (41% if it recognises them strongly) and this one about 1%. With so few contributing tasks, the resampled interval is also too narrow (4% to 6% false passes where 0.8% was intended). Power at AUROC 0.6 is 57%, and at 0.7 above 99%. One-off simulation, not committed: task rates guessed from T1 and T3 success counts, normal scores, no time matching, and a normal approximation of the permutation test.
- **Limits:** a pass covers only tasks the policy sometimes solves. The test asks whether the score separates outcomes in these tasks, not whether it would in a new task; the held-out alarm of D-10 speaks to that.
- **Affects:** E1's verdict only. No earlier number uses it.
- **Implemented in:** `rq-t4-e1-rerun` T4/4.3 (`af9d617`).

**D-12 — A failure is irrecoverable once a goal object is 10 cm below its table top** (2026-12-26, user; amended the same day from "below the table top"; both fixed before anyone looked at an object position)

- **Decision:** the irrecoverable step is the first step at which the logged position (body origin) of any goal object is more than 10 cm below the top surface of the table it started on. A goal object is a movable object named in the scenario's goal, receiving objects such as plates and the basket included. Lead time is that step minus the first-alarm step, and 0 or less counts as no warning. Running out of time is never irrecoverable.
- **Amended 2026-12-27 (user), scenes broken from the start:** a scenario in which any goal object is more than 5 cm below its table top at any of the first 10 logged steps (`off_at_start` in the object map) is left out of lead time and recovery time, and is counted and named in the output. The policy did not cause it, so counting it as "no warning" would blame the alarm for a broken scene. Decided after seeing the count, 1 of the 663 E1 scenarios (`libero_10` task_index 1958), and before any later drop or lead time was seen. That 10 steps is too soon for the arm to cause a drop is a judgement. The E1 alarms, verdict and failure count keep the scenario.
- **Alternatives:** the table top itself (the first version: an object whose origin is at its base rests at that height, so the rule could fire with nothing dropped); also count an object on the table but beyond the arm's reach (covers more failures, but needs a reach limit that has to be chosen and defended); count toppled objects (may be recoverable); measure against the episode's end (ruled out by DESIGN, flatters every detector).
- **Why:** it reads only the current simulator state, not later steps or the outcome. The 10 cm is a chosen margin, not tuned on data: well under the height of the tables (0.41 m and up), and in free fall it adds about 0.14 s, or 3 steps.
- **Limits:** a lower bound. Failures that never meet it get no lead time and are counted. If an object comes back above the table after the rule fired, or the episode then succeeds, the rule is wrong and no lead time is reported (PLAN 5.5). The E1 alarm results were already known when the rule was fixed. No LIBERO-10 goal lies below its table (goals read 2026-12-26, PLAN 5.1).
- **Affects:** lead time in E1 (D-10). The E1 verdict (D-11) does not change.
- **Implemented in:** `redqueen/oracle.py`, `scripts/analyze_lead.py`, `scripts/hpc/map_objects.py` (`off_at_start`); T5, merged into `main` 2026-12-27.

**D-13 — E0 is judged on the paper's protocol, by lines fixed before the run** (2026-12-27, user, with the approval of T6)

- **Decision:** E0 runs our checkpoint, `HuggingFaceVLA/smolvla_libero`, on the 40 original LIBERO tasks inside the installed LIBERO-plus. The judged number is first-frame success when replanning after every action, start states 0 to 9 of each task (400 episodes), averaged over the four suites with equal weight. 77.3% or more is in line with the paper; 62.5% or more is below the paper but in line with one user's report for this checkpoint; below that our setup is suspect. A second arm uses our own protocol (replanning every 10 actions, start states 0 to 29, 1200 episodes) and is description only. Full rules: PLAN T6.
- **Alternatives:** also run `lerobot/smolvla_libero`, which is closer to the paper's model (a download and up to 20 more GPU-hours); DESIGN's 3 seeds, which would repeat the same 10 start states; stock LIBERO in its own environment (tests another setup than the one E1 and E2 used).
- **Why:** the paper's 87.3% belongs to a differently built model, so missing it would not by itself show a fault in our setup. The second line separates "this checkpoint is weaker" from "our setup is broken".
- **A crashed episode means no verdict** (user, 2026-12-28, before any E0 data was seen): it counts as a missing episode under rule 1, in either arm, until that job is rerun. A crash is a fault in the run, not a failure of the policy, and counting it as one would pull the score down. Episodes that ran to their end but are invalid for another reason still count in the judged mean.
- **MuJoCo stays at 3.8.1** (user, 2026-12-27): E0 is meant to test the setup we have. From 3.4.0 some stored start states settle differently (Spatial task 5; LIBERO-10 tasks 0, 1 and 7). Those four are listed separately and stay in the judged mean; losing all of Spatial task 5 would lower it by at most 2.5 points. The alternative, a version below 3.4 in a separate environment, would no longer test our setup.
- **Limits:** the second line rests on one user's run of 100 trials per suite. E0 tests our install, not stock LIBERO.
- **Affects:** what E0 reports. No earlier number changes.
- **Implemented in:** the launcher, `scripts/hpc/run_eval.py --original-tasks`, `redqueen/originals.py` and `scripts/hpc/e0.sbatch` (T6/6.2, branch `rq-t6-e0`); the analysis, `scripts/analyze_e0.py` (T6/6.3, same branch).

**D-14 — A start scene is judged by what the log shows in its first second** (2026-12-29, user, with the approval of T10; fixed before the rules were run on any E1 or E2 log)

- **Decision:** an object is *dropped at the start* if its highest point in logged rows 0 to 9 is more than 5 cm above its lowest in rows 0 to 19; *moved by the reset* if it is more than 5 cm sideways from its stored position at row 0; *off its table* if it is more than 5 cm below the table top at row 19. All movable objects count, not only goal objects. The arm's logged row 0 is compared with the pose after the environment's reset and the pose after the stored state is loaded, and is judged only if those two are at least three times as far apart as row 0 is from the nearer one. The Robot Initial States label is false if at least 95% of the judged scenarios start nearest the stored pose, true if at least 95% start nearest the reset pose, and otherwise, or with fewer than 150 of 208 judged, not settled. Full rules: PLAN T10.
- **Alternatives:** rerun under a MuJoCo below 3.4 (GPU time, and another setup than the one E1 and E2 used); state both faults in the release without measuring them; recompute E2's lift without the affected scenarios (not valid, since the adversary chose its next batch from their outcomes).
- **Why:** it needs no new rollouts, and T8 would otherwise publish E1 and E2 with a known, unmeasured fault.
- **Limits:** the log starts 11 control steps after the load. That one second is too soon for the arm to be the cause is a judgement. The thrown objects were already known from T9, on base scenes and 40 layout variants, when the rules were fixed. The check cannot say whether they changed the success rate.
- **Affects:** what is said beside E1 and E2. D-11's verdict and E2's lift do not change.
- **Implemented in:** T10, branch `rq-t10-start-scenes` (not built yet).

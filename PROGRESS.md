# PROGRESS — orchestrator state

Resume point for a fresh orchestrator session. Read this file, `CLAUDE.md` and `docs/ENGINEERING.md` (§11 first), then the PLAN, DESIGN and IMPLEMENTATION sections the next step names. Update this file after every checkpoint commit and every CLUSTER CHECK result.

- **Repo / main checkout:** `/Users/amitabh/red-queen`, branch `main`, remote `origin`. Start the orchestrator session here so `.claude/agents/` loads.
- **Workflow:** ENGINEERING §11 (orchestrator → `feature-builder` → `reviewer` PASS → checkpoint commit), up to 3 builders in parallel (D-01). Worktrees under `.worktrees/` (D-02).
- **Evidence:** Tier L = `pytest` with `PYTHONPATH` set to the worktree (D-03); Tier C = cluster jobs launched by the user.
- **Merging** a task branch into `main`: only on the user's explicit OK, after all its CLUSTER CHECKs pass. **Pushing:** only when the user asks.
- **Commit messages:** one short imperative line, no body.

## Current state (2026-12-22)

- Code base: `661b135` on `main` (T0 merged 2026-12-22). 113 tests pass locally in about 10 s; the hook tests need torch (D-08).
- Harness added on 2026-12-22: `CLAUDE.md`, `PROGRESS.md`, `docs/ENGINEERING.md`, `docs/PLAN.md`, `docs/DECISIONS.md`, `.claude/agents/`.
- **Cluster:** the 20-id rerun ran on 2026-12-22 (`cc05`, RESULTS 2026-12-22): 0/20 again, and 0 touched success, against 4/20 unhooked on the same ids. The hooked policy never reaches the goal, so the hooks are the main suspect. E1 and E2 results so far are all discarded; E2 cannot be measured until this is explained.
- Harness committed on `main` as `119c85d`. T0 worktree created from it.

## Next steps

**Approved:** T0 — audit fixes, steps 0.1–0.6 (PLAN.md), user, 2026-12-22. Worktree `.worktrees/t0-audit`, branch `rq-t0-audit`, base `119c85d`. **All six steps PASS and committed (head `67fb44e`).** CLUSTER CHECKs T0/0.4 search-rows (`check04`) and T0/0.5 features (`cc05`) confirmed by the user 2026-12-22. Gate T0 met. **Merged into `main` 2026-12-22** (user's OK; merge `661b135`, reviewer AUDIT PASS, 113 tests). Not pushed.

**Proposed, waiting for the user's yes:**

1. **Find why the hooked policy scores 0/20 where unhooked scores 4/20** on the same twenty ids (RESULTS 2026-12-22). U1 (the extra `check_success` at reset) is one candidate; the K-sample patch and the feature-capture wrapper are others. Needs a plan and the user's yes before any step.

## Open questions for the user

- **U1** — `lerobot_hooks.reset` calls `self._env.check_success()` to fill the validity gate's "solved before the policy acted". That is one extra predicate evaluation per episode, and RESULTS 2026-12-02 found that adding or suppressing evaluations inside `step` changes the success rate (cause not traced). It also swallows any exception as "not solved", which silently disables that gate check. The pre-fix E2 run (about 20% touching success) already had this call, so it is not the cause of the 0/20. Options: keep it and confirm with a CLUSTER CHECK (same ids with and without it), or take "solved at reset" from LeRobot's own reset info if it carries it. Either way the exception should become an invalid reason, not `False`.
- **U2** — `analyze_monitor.py` fits the conformal threshold on the successful episodes and then counts false alarms on those same episodes, so the false-alarm count is in-sample and bounded by construction (P14). DESIGN E1 asks for a task-level split. Change the analysis to fit on some tasks and evaluate on others? This changes what the reported E1 numbers mean.
- **U3** — `_sim_state` and the VLM feature capture in `lerobot_hooks.py` swallow every exception (`except Exception`). A missing state is caught later by `check_logs.py`, and a missing feature raises, so neither is silent end to end. Narrow them to the exceptions actually expected (needs the LeRobot source or a Tier C run to know which), or leave them with a comment saying why?
- **U5** — Since T0/0.2, `check_logs.py` checks every row, and a crashed episode is logged with empty chunks (shape `(0,)`), so one crashed episode in a 400-episode shard now fails `rollout.sbatch` after the rollout has finished and before the summary (the episodes stay on disk). Keep that, or have the checker count crashed rows and report them without failing the job?
- **U4** — `shellcheck` is not installed. It would catch quoting bugs in the SLURM scripts. Install it (Homebrew), or keep `bash -n` only?

## Unverified assumptions (close each with a Tier C result or a source read)

| Assumption | Relied on by | Closed by |
|---|---|---|
| LIBERO reports the first frame the predicate holds as `done` | the termination rule in `lerobot_hooks.step`; `_fake_libero_env` | open: inferred from step counts (RESULTS 2026-12-02); read LIBERO's source; the 20-id rerun (`cc05`) had no success frames, so it could not confirm this |
| The installed LeRobot revision does not reset inside `step` (lerobot#4152) | the reset guard | the guard never fired on the 2026-12-02 run (RESULTS) |
| `--env.task_ids` index = task id − 1 | `Scenario.registry_index` | "checked on the cluster for id 1 → index 0" (code comment); one id only |
| `SmolVLMWithExpertModel.forward` returns `[prefix_out, None]` on the prefix call | feature capture | closed 2026-12-22: `cc05` logged `features (52, 960)` in all 20 episodes and `check_logs` printed OK |
| LeRobot logs exactly one row per `--env.task_ids` entry, with `task_index` equal to that id and `suite` equal to the suite name | `redqueen/search_checks.py` round check (T0/0.4); its stubs are labelled UNVERIFIED | closed 2026-12-22: CHECK T0/0.4 `check04`, 8 rows per arm, the per-round multiset check never raised, `analyze_search` unmatched 0 in both arms |
| The logged action dim is `action_feature.shape[0]` of the real SmolVLA config (the hooks fall back to 7 when it is absent) | `lerobot_hooks` K-sample patch; tests in T0/0.5 | closed 2026-12-22: CHECK T0/0.5 `cc05`, dim 7 = actions dim 7 in all 20 episodes |
| `sample_actions` returns `(batch, horizon, padded dim)`, and SmolVLA's chunk horizon is 50 | T0/0.5 fakes | closed 2026-12-22: CHECK T0/0.5 `cc05`, `chunks (52, 4, 50, 7)`, horizon 50 in all 20 episodes |
| The K rows of one call differ only by their noise sample | disagreement score; T0/0.5 fakes | closed 2026-12-22: CHECK T0/0.5 `cc05`, disagreement min 0.018–0.068 on the two episodes printed, never 0 |
| One extra `check_success()` at reset does not change the episode | validity gate | open (U1) |

## Decisions already made by the user (do not re-ask)

| When | Decision |
|---|---|
| 2026-12-22 | Orchestrated build loop with `reviewer` and `feature-builder` subagents, up to 3 builders in parallel (D-01). |
| 2026-12-22 | Worktrees inside the repo under `.worktrees/` (D-02). |
| 2026-12-22 | Keep DESIGN/IMPLEMENTATION/RESULTS; add ENGINEERING, PLAN, DECISIONS, PROGRESS, CLAUDE.md (D-05). |
| 2026-12-22 | Audit fixes go through the builder/reviewer loop as T0 (D-06). |
| 2026-12-22 | No cluster runs since 2026-12-02. |

## Step log

| Task/step | Commit | Reviewer | Cluster check | Notes / DECISIONS |
|---|---|---|---|---|
| T0/0.1 | `09fae83` (rq-t0-audit) | FAIL (behavioural exit-code tests missing; `\|\| true` without reason), then PASS; 39 tests, 7 reviewer mutants caught | none | Textual `\|\| true` ban kept as a cheap guard; behavioural sbatch tests (stub `python`, stub `env.sh`) prove P8. Shell control flow only; SLURM not exercised. |
| T0/0.2 | `3946326` (rq-t0-audit) | PASS; 49 tests, 4 reviewer mutants caught | none | All rows checked by default; each row resolved against its own `episodes.jsonl` dir. Also reports a missing array, an unreadable npz (narrow `UNREADABLE` tuple) and an empty `episodes.jsonl`. `--max-episodes` caps in sorted-path order (first arm only). Raised U5. |
| T0/0.3 | `ed66ef2` (rq-t0-audit) | PASS; 56 tests, 4 of 5 reviewer mutants caught (distinct-name dedupe survived: nit) | none | Missing npz → count + paths, exit 1, before any table; unknown suite → ValueError; complete-run stdout byte-identical to base. Invalid rows still dropped uncounted (I3), deferred to a follow-up in PLAN. |
| T0/0.4 | `dee0358` (rq-t0-audit) | PASS; 78 tests, 4 reviewer mutants caught | PASS 2026-12-22 (`check04`) | New `redqueen/search_checks.py`: multiset match of each round's rows to its batch; `--out` with an arm `episodes.jsonl` refused (duplicates the `search.sbatch` guard on purpose: D-07). No new reliance on id − 1. |
| T0/0.5 | `59f60f1` (rq-t0-audit) | FAIL ×3 on the CLUSTER CHECK block only (code and tests passed every review), PASS on the 4th try with the user's yes after the 2nd and 3rd FAILs; 92 tests | PASS 2026-12-22 (`cc05`; 20 of 20 checked, OK) | 14 tests for the K-sample patch and prefix-feature capture; `install()` with a different K raises; U3 noqa comments only. New Tier L tests import torch (D-08). |
| T0/0.6 | `67fb44e` (rq-t0-audit) | PASS; 113 tests, 10 reviewer mutants caught; `sample_ids.py` byte-identical to base on 9 argument sets | none | Unmatched rows counted on stdout, exit 0 (§4). `analyze_search` heading `touched` → `raw hits`, new `unmatched` column; no consumers, no past number changes meaning. A manifest key missing from the registry now raises. |

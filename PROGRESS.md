# PROGRESS — orchestrator state

Resume point for a fresh orchestrator session. Read this file, `CLAUDE.md` and `docs/ENGINEERING.md` (§11 first), then the PLAN, DESIGN and IMPLEMENTATION sections the next step names. Update this file after every checkpoint commit and every CLUSTER CHECK result.

- **Repo / main checkout:** `/Users/amitabh/red-queen`, branch `main`, remote `origin`. Start the orchestrator session here so `.claude/agents/` loads.
- **Workflow:** ENGINEERING §11 (orchestrator → `feature-builder` → `reviewer` PASS → checkpoint commit), up to 3 builders in parallel (D-01). Worktrees under `.worktrees/` (D-02).
- **Evidence:** Tier L = `pytest` with `PYTHONPATH` set to the worktree (D-03); Tier C = cluster jobs launched by the user.
- **Merging** a task branch into `main`: only on the user's explicit OK, after all its CLUSTER CHECKs pass. **Pushing:** only when the user asks.
- **Commit messages:** one short imperative line, no body.

## Current state (2026-12-24)

- **Resume here:** T0 to T3 are merged into `main`. **T4, the E1 rerun (PLAN T4), is approved and in progress** (user, 2026-12-24), in worktree `.worktrees/t4-e1-rerun`, branch `rq-t4-e1-rerun`. Step 4.1 is being built. The user is still considering how to define lead time (a cut-off from success times, and telling inactivity from active failure); that is not part of the approved steps.
- **Pushed:** `main` (2026-12-24, user's request, with the T3 merge), `rq-t0-audit` (at `67fb44e`), `rq-t1-hook-check` (at `02fcdb9`) `rq-t2-language` (at `9c4a02e`) and `rq-t3-e2-rerun` (at `830d260`). The user's cluster clone is on `rq-t3-e2-rerun` (`830d260`).
- Code base: `3e44cd2` on `main` (T3 merged 2026-12-24). 322 tests pass locally in about 45 to 60 s, at the edge of the one-minute limit (ENGINEERING §3.2); the hook tests need torch (D-08).
- Harness added on 2026-12-22: `CLAUDE.md`, `PROGRESS.md`, `docs/ENGINEERING.md`, `docs/PLAN.md`, `docs/DECISIONS.md`, `.claude/agents/`.
- **Cluster:** T1 (2026-12-23) found no effect of the hooks on 100 paired scenarios: 23/100 touched unhooked, 19/100 hooked, difference -4 points (-13 to +5). Stable success is 18/100. All E1 and E2 results before T1 are discarded; E2 has been rerun (T3), E1 still needs it.
- **Cluster:** T2 (2026-12-23) found that rewording the instruction costs success on the Language scenarios: stable success 1/60 reworded, 20/60 with the original text (exact McNemar p = 3.8e-06; by base task, p = 0.031).
- **Cluster:** T3 (2026-12-24), the E2 rerun: the adversary finds failures faster than uniform sampling, lift 1.13x (1.06 to 1.22; 187/200 against 165/200), with 61.5% of its budget on Language against 25.0%. The claim is "it finds the Language weakness", nothing finer.

## Next steps

**Done:** T0 — audit fixes, steps 0.1–0.6 (PLAN.md), user, 2026-12-22. Branch `rq-t0-audit`, base `119c85d`; worktree removed after the merge. **All six steps PASS and committed (head `67fb44e`).** CLUSTER CHECKs T0/0.4 search-rows (`check04`) and T0/0.5 features (`cc05`) confirmed by the user 2026-12-22. Gate T0 met. **Merged into `main` 2026-12-22** (user's OK; merge `661b135`, reviewer AUDIT PASS, 113 tests). Pushed with `main` 2026-12-23.

**Done:** T1 — do the logging hooks change the success rate (PLAN T1), user, 2026-12-22. Branch `rq-t1-hook-check`; worktree removed after the merge. Step 1.1 done (old ids confirmed, RESULTS 2026-12-22 correction). Step 1.2 PASS and committed (`02fcdb9`). Branch pushed 2026-12-22 (user's OK). CLUSTER CHECK T1/1.3 run A (`t1_proving`, N=2) passed all ten items 2026-12-22. Run B (`t1_n100`, N=100) 2026-12-23: all items hold, verdict NO EFFECT DETECTED (RESULTS 2026-12-23). Gate T1 met. **Merged into `main` 2026-12-23** (user's OK; merge `149fb98`, reviewer AUDIT PASS, 160 tests). Pushed with `main` 2026-12-23.

**Done:** T2 — why the Language Instructions scenarios almost never succeed (PLAN T2), user, 2026-12-23. Branch `rq-t2-language`; worktree removed after the merge. Step 2.1 PASS 2026-12-23 (user, T1 log `t1_n100/hooked`): 30 rows, each a rewording of its own task, no suffix, none empty or equal to the original; 1401 shows the junk text as predicted. About half stay close to the original wording (for example 1317, 1160, 1295), and the 30 cover 8 of the 10 base tasks. Step 2.2 PASS and committed (`9c4a02e`), pushed 2026-12-23; step 2.3 PASS 2026-12-23 (`n60_ss1_es1000`): 1/60 reworded, 20/60 original. Gate T2 met. **Merged into `main` 2026-12-23** (user's OK; merge `f34cfb2`, nits `48e8ee4`, reviewer AUDIT PASS, 234 tests). Pushed with `main`.

**Done:** T3 — the E2 rerun (PLAN T3), user, 2026-12-23. Full loop pool minus ids 1401 and 1292, 200 episodes per arm. All steps and CLUSTER CHECKs passed 2026-12-24; Gate T3 met. Settles U6 for E2 only. **Merged into `main` 2026-12-24** (user's OK; merge `3e44cd2`, reviewer AUDIT PASS, 322 tests); worktree removed. Pushed with `main` 2026-12-24.

**Approved, in progress:** T4 — the E1 rerun (PLAN T4), steps 4.1 to 4.4, user, 2026-12-24. Ids 1401 and 1292 are left out (settles U6 for E1), and all 663 scenarios are run (about 5.7 GPU-hours).

**Proposed, waiting for the user's yes:** nothing.

## Open questions for the user

- **U1** — `lerobot_hooks.reset` calls `self._env.check_success()` to fill the validity gate's "solved before the policy acted". That is one extra predicate evaluation per episode, and whether extra evaluations affect the success rate is untested on its own (the RESULTS 2026-12-02 claim that they do is withdrawn; T1 found no effect of all the hooks together, this check included). It also swallows any exception as "not solved", which silently disables that gate check. The pre-fix E2 run (about 20% touching success) already had this call, so it is not the cause of the 0/20. Options: keep it and confirm with a CLUSTER CHECK (same ids with and without it), or take "solved at reset" from LeRobot's own reset info if it carries it. Either way the exception should become an invalid reason, not `False`.
- **U3** — `_sim_state` and the VLM feature capture in `lerobot_hooks.py` swallow every exception (`except Exception`). A missing state is caught later by `check_logs.py`, and a missing feature raises, so neither is silent end to end. Narrow them to the exceptions actually expected (needs the LeRobot source or a Tier C run to know which), or leave them with a comment saying why?
- **U5** — Since T0/0.2, `check_logs.py` checks every row, and a crashed episode is logged with empty chunks (shape `(0,)`), so one crashed episode in a 400-episode shard now fails `rollout.sbatch` after the rollout has finished and before the summary (the episodes stay on disk). Keep that, or have the checker count crashed rows and report them without failing the job?
- **U4** — `shellcheck` is not installed. It would catch quoting bugs in the SLURM scripts. Install it (Homebrew), or keep `bash -n` only?
- **U6** — LIBERO-plus ships at least one Language variant whose text never states the task (loop-pool id 1401) and one that probably exceeds SmolVLA's token limit (1292). A failure there says nothing about the policy, but the validity gate passes them. Exclude such ids from the loop pool by a named list, or keep them and report them separately? The exam ids were deliberately not inspected; the same defect may be there, and the exam manifest cannot be changed.

## Unverified assumptions (close each with a Tier C result or a source read)

| Assumption | Relied on by | Closed by |
|---|---|---|
| LIBERO reports the first frame the predicate holds as `done` | the termination rule in `lerobot_hooks.step`; `_fake_libero_env` | open: inferred from step counts (RESULTS 2026-12-02); read LIBERO's source; the 20-id rerun (`cc05`) had no success frames, so it could not confirm this |
| Unhooked LeRobot success means the goal predicate fired at least once, and `step` ends the episode on that frame (`e581c1d`) | the "touched" measure in `compare_hooks.py`; `eval_info.json` fixtures in `tests/test_t1_hook_check.py` (shape from the user's `check04` log, 2026-12-22) | closed 2026-12-22: CHECK T1/1.3 run A; the installed `step` sets `is_success = self._env.check_success()` and `terminated = done or is_success`, with no reset inside `step` |
| The installed LeRobot revision does not reset inside `step` (lerobot#4152) | the reset guard | the guard never fired on the 2026-12-02 run (RESULTS) |
| `--env.task_ids` index = task id − 1 | `Scenario.registry_index` | "checked on the cluster for id 1 → index 0" (code comment); one id only |
| `SmolVLMWithExpertModel.forward` returns `[prefix_out, None]` on the prefix call | feature capture | closed 2026-12-22: `cc05` logged `features (52, 960)` in all 20 episodes and `check_logs` printed OK |
| LeRobot logs exactly one row per `--env.task_ids` entry, with `task_index` equal to that id and `suite` equal to the suite name | `redqueen/search_checks.py` round check (T0/0.4); its stubs are labelled UNVERIFIED | closed 2026-12-22: CHECK T0/0.4 `check04`, 8 rows per arm, the per-round multiset check never raised, `analyze_search` unmatched 0 in both arms |
| The logged action dim is `action_feature.shape[0]` of the real SmolVLA config (the hooks fall back to 7 when it is absent) | `lerobot_hooks` K-sample patch; tests in T0/0.5 | closed 2026-12-22: CHECK T0/0.5 `cc05`, dim 7 = actions dim 7 in all 20 episodes |
| `sample_actions` returns `(batch, horizon, padded dim)`, and SmolVLA's chunk horizon is 50 | T0/0.5 fakes | closed 2026-12-22: CHECK T0/0.5 `cc05`, `chunks (52, 4, 50, 7)`, horizon 50 in all 20 episodes |
| The K rows of one call differ only by their noise sample | disagreement score; T0/0.5 fakes | closed 2026-12-22: CHECK T0/0.5 `cc05`, disagreement min 0.018–0.068 on the two episodes printed, never 0 |
| Language variants reach the policy with their BDDL text, unchanged and without a suffix | T2; `language.py` docstring | source read 2026-12-23 (LIBERO-plus `4976dc3`, LeRobot `e581c1d`); closed 2026-12-23: T2/2.1, 30 of 30 rows in the T1 log (the text in the environment; tokens after truncation are not logged) |
| The logged `features` (mean over the VLM prefix output) include the instruction tokens, so the instruction reaches the policy's tokenizer | the text-delivery check in CLUSTER CHECK T2/2.3 | closed 2026-12-23 (T2/2.3, N=60): the installed `modeling_smolvla.py:665` appends `lang_emb` to the prefix embeddings, and features differ in 60 of 60 pairs against a within-task spread of 0 (10 of 10 tasks) |
| The Language variants of one base task start from the same scene | the within-task spread in the same check, and PLAN 2.3's non-independence note | closed 2026-12-23 for the 60 ids of T2/2.3: first-call features are identical within every base task |
| `lerobot-eval` applies the explicit `--seed` on every call inside the search loop (the test stand-in ignores it) | T3/3.1, reproducibility of the E2 run | supported 2026-12-24 (`t3_full`: all 400 rows carry `--seed=1000`, and 11 of the 109 shared scenarios match in steps, outcome and printed disagreement) and 2026-12-23 (`t3_prove`): ids 438, 1259, 1314 and 1409 ran in both arms at the same batch position, two of them in different rounds, with identical printed disagreement (min, median, max). Id 568 also shared a position but differed; the episode before it had a different length, so the noise probably depends on the policy calls made earlier in the batch (inferred). Shared scenarios can therefore be exact repeats, not independent samples |
| One extra `check_success()` at reset does not change the episode | validity gate | open (U1) |

## Decisions already made by the user (do not re-ask)

| When | Decision |
|---|---|
| 2026-12-22 | Orchestrated build loop with `reviewer` and `feature-builder` subagents, up to 3 builders in parallel (D-01). |
| 2026-12-22 | Worktrees inside the repo under `.worktrees/` (D-02). |
| 2026-12-22 | Keep DESIGN/IMPLEMENTATION/RESULTS; add ENGINEERING, PLAN, DECISIONS, PROGRESS, CLAUDE.md (D-05). |
| 2026-12-22 | Audit fixes go through the builder/reviewer loop as T0 (D-06). |
| 2026-12-22 | No cluster runs since 2026-12-02. |
| 2026-12-24 | U2: E1's alarm is judged by leaving one base task out, with a same-task row beside it, a family-only baseline and within-family AUROC (D-10). |
| 2026-12-24 | T4 approved: 663 scenarios, defective ids 1401 and 1292 left out of E1. |

## Step log

| Task/step | Commit | Reviewer | Cluster check | Notes / DECISIONS |
|---|---|---|---|---|
| T0/0.1 | `09fae83` (rq-t0-audit) | FAIL (behavioural exit-code tests missing; `\|\| true` without reason), then PASS; 39 tests, 7 reviewer mutants caught | none | Textual `\|\| true` ban kept as a cheap guard; behavioural sbatch tests (stub `python`, stub `env.sh`) prove P8. Shell control flow only; SLURM not exercised. |
| T0/0.2 | `3946326` (rq-t0-audit) | PASS; 49 tests, 4 reviewer mutants caught | none | All rows checked by default; each row resolved against its own `episodes.jsonl` dir. Also reports a missing array, an unreadable npz (narrow `UNREADABLE` tuple) and an empty `episodes.jsonl`. `--max-episodes` caps in sorted-path order (first arm only). Raised U5. |
| T0/0.3 | `ed66ef2` (rq-t0-audit) | PASS; 56 tests, 4 of 5 reviewer mutants caught (distinct-name dedupe survived: nit) | none | Missing npz → count + paths, exit 1, before any table; unknown suite → ValueError; complete-run stdout byte-identical to base. Invalid rows still dropped uncounted (I3), deferred to a follow-up in PLAN. |
| T0/0.4 | `dee0358` (rq-t0-audit) | PASS; 78 tests, 4 reviewer mutants caught | PASS 2026-12-22 (`check04`) | New `redqueen/search_checks.py`: multiset match of each round's rows to its batch; `--out` with an arm `episodes.jsonl` refused (duplicates the `search.sbatch` guard on purpose: D-07). No new reliance on id − 1. |
| T0/0.5 | `59f60f1` (rq-t0-audit) | FAIL ×3 on the CLUSTER CHECK block only (code and tests passed every review), PASS on the 4th try with the user's yes after the 2nd and 3rd FAILs; 92 tests | PASS 2026-12-22 (`cc05`; 20 of 20 checked, OK) | 14 tests for the K-sample patch and prefix-feature capture; `install()` with a different K raises; U3 noqa comments only. New Tier L tests import torch (D-08). |
| T0/0.6 | `67fb44e` (rq-t0-audit) | PASS; 113 tests, 10 reviewer mutants caught; `sample_ids.py` byte-identical to base on 9 argument sets | none | Unmatched rows counted on stdout, exit 0 (§4). `analyze_search` heading `touched` → `raw hits`, new `unmatched` column; no consumers, no past number changes meaning. A manifest key missing from the registry now raises. |
| T1/1.2 | `02fcdb9` (rq-t1-hook-check) | FAIL ×1 (two weak tests, two CLUSTER CHECK items; no defect in the comparison), then PASS; 160 tests, 11 reviewer mutants caught | PASS: run A 2026-12-22 (`t1_proving`), run B 2026-12-23 (`t1_n100`) | New `hook_check.sbatch` and `compare_hooks.py`: both arms run one saved id list with one seed. No change to the hooks or `run_eval.py`. D-09. |
| T2/2.2 | `9c4a02e` (rq-t2-language) | FAIL ×1 (verdict tests missed invalid pairs counted as valid; the text-delivery check could pass on noise), then PASS; 233 tests | N=10 PASS 2026-12-23 (`n10_ss1_es1000`); N=60 PASS 2026-12-23 (`n60_ss1_es1000`) | `--original-language`, `language_check.sbatch`, `compare_language.py`, `language_ids.py`; pairing moved to `redqueen/pairing.py`, `compare_hooks.py` output unchanged. BREAKS LOG FORMAT: rows gain `original_language`. Excluded ids 1401 and 1292 are 1-based (registry 1400, 1291). Both nits fixed in `48e8ee4`. |
| T3/3.1 | `433aa0e` (rq-t3-e2-rerun) | FAIL ×1 (tests let the sampler seed be ignored; `check_logs.py` did not check the new fields; no defect in the search), then PASS; 271 tests, 29 of 30 reviewer mutants caught | T3/3.3: `t3_prove` PASS 2026-12-23; `t3_full` PASS 2026-12-24 | `splits.DEFECTIVE`, keyed by suite and task id, applied before the filters; the loop pool must hold both ids or the job stops. `--eval-seed` / `EVAL_SEED` (1000) is separate from the samplers' `--seed`. BREAKS COMPARABILITY with earlier E2; BREAKS LOG FORMAT: search rows gain `eval_seed`, `lerobot_args`. `check_logs.py` does not fail a log that lost both fields on every row, or arms with different seeds: read the printed seeds. Nits left: `check_logs.py` crashes on K=1 (pre-existing); `search.sbatch` header says about 3 h, PLAN 3.7 h. |
| T3/3.2 | `830d260` (rq-t3-e2-rerun) | FAIL ×1 (unused test parameter, no cross-suite test; no defect in the analysis), then PASS; 322 tests, 17 reviewer mutants caught | T3/3.3: `t3_prove` PASS 2026-12-23; `t3_full` PASS 2026-12-24 | `analyze_search.py` adds the family table, invalid reasons, lift ceiling, outside-Language diagnostic and the 3.3 verdict; existing output unchanged. A uniform arm with no valid episode used to crash and is now a pipeline check. Every verdict exits 0. Nit left: a row from another suite would be credited to that suite's family, but `search.py` stops first. |

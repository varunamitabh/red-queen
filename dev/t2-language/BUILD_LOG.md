# T2 build log

## Step 2.2: one job that runs the same Language scenarios with the reworded and the original instruction

Base `7368119`. PLAN 2.2 approved by the user 2026-12-23.

### Micro-plan

Files:

- `redqueen/language.py`: `base_instruction(name)` (cut at `_language_`, then `clean_instruction`; raises if the name
  has no `_language_` or the result is not plain words); `rewrite_libero_tasks(original_language=False)` (raises if
  the flag is on and the registry holds no Language variant).
- `redqueen/pairing.py` (new): what `compare_hooks.py` already has and the T2 analysis needs a second time (row
  loading by `(suite, index)`, `check_ids`, bootstrap interval, rate line, paired lines). `compare_hooks.py` imports
  it; its output must not change.
- `scripts/hpc/run_eval.py`: `--original-language`, refused with `--raw-language`; row field `original_language`.
- `scripts/hpc/search.py`: row field `original_language: False` (every episode row records the setting).
- `scripts/language_ids.py` (new): the draw.
- `scripts/compare_language.py` (new): the analysis and the PLAN 2.3 rule.
- `scripts/hpc/language_check.sbatch` (new): the job.
- `scripts/check_logs.py`: prints `original_language` per `episodes.jsonl`; fails one file that mixes settings;
  a row without the field counts as off.
- `docs/IMPLEMENTATION.md`, `docs/RESULTS.md`; `tests/test_t2_language.py` (new).

At risk: I1 (draw from the loop pool only, through `splits.load_split`), I3 (invalid pairs dropped and counted),
I5 (pair by `(suite, registry index)`), I6 (new field), I7 (job never overwrites), I8 (Wilson and n on rates).
P1 (a flag that changes nothing), P4, P7 (ids), P9, P13 (fakes), P15.

Edge cases: N = 0 / negative / not a multiple of 10; a base task with too few ids; fewer than 10 base tasks; invalid
pair in either arm; no valid pair; a base task with no valid pair; no disagreeing pair; 53 vs 54 valid pairs;
original at exactly 5% (3/60) and just over (4/60); arm missing a row; repeated row; flag missing or wrong in an arm;
protocol differs between arms; existing run directory; old rows without the field.

§7: BREAKS LOG FORMAT (new field `original_language`). No comparability change: the default is unchanged.

Worked examples (ids):

- classification task id 1102 -> registry index 1101 (`--env.task_ids` and the logged `task_index`); name
  `LIVING_ROOM_SCENE2_..._basket_language_1_view_0_0_100_0_0_initstate_0` -> original text
  "put both the alphabet soup and the tomato sauce in the basket".
- PLAN's "1401" and "1292" are 1-based task ids, i.e. registry indices 1400 and 1291. Evidence: PLAN says 1401 is in
  T1; `sample_ids.py --split loop_pool --n 100 --seed 1` (the T1 draw) holds registry index 1400 and not 1401.
  So registry index 1401 (task id 1402) stays eligible.
- draw: N=60 -> 6 per base task; N=10 -> 1 per base task.

Research check (from the names in `task_classification.json`): all 186 loop-pool LIBERO-10 Language variants end in
`_language_<n>_view_0_0_100_0_0_initstate_0` (default view, initstate 0), so the original-text arm repeats 10 base
scenes. That the scene and init states behind those names are identical is not provable from names.

### Done (2026-12-23)

Files: `redqueen/language.py`, `redqueen/pairing.py` (new), `scripts/hpc/run_eval.py`, `scripts/hpc/search.py`,
`scripts/language_ids.py` (new), `scripts/compare_language.py` (new), `scripts/hpc/language_check.sbatch` (new),
`scripts/compare_hooks.py`, `scripts/check_logs.py`, `tests/test_t2_language.py` (new, 71 tests),
`docs/IMPLEMENTATION.md`, `docs/RESULTS.md`, `README.md` (layout line).

Failing test first: 71 failed before any code. Key lines: `rewrite_libero_tasks() got an unexpected keyword argument
'original_language'`; check_logs mixed log `assert 0 == 1`; search rows `KeyError: 'original_language'`; run_eval
let `--original-language` through to lerobot-eval; `can't open file .../scripts/language_ids.py`.

Commands (from the worktree root, `PYTHONPATH="$PWD"`):

- import check from `/`: `.../.worktrees/t2-language/redqueen/__init__.py`
- `python -m pytest -q`: 160 passed before the step, 231 passed after
- `py_compile` on changed Python: ok; `bash -n scripts/hpc/language_check.sbatch`: ok; ruff gate (§11.6): all passed
- `compare_hooks.py` output on four fixtures (counts, no disagreement, invalid rows, id mismatch), captured before and
  after the move to `redqueen/pairing.py`: byte-identical

Mutants (scratch copies outside the worktree, `tests/test_t2_language.py`), all caught:

| Mutant | Failed tests |
| --- | --- |
| M1 run_eval never passes the flag to the rewrite | 2 |
| M2 conversion cuts at `_view_` instead of `_language_` | 34 |
| M3 defective ids excluded as registry indices | 2 |
| M4 draw not balanced across base tasks | 3 |
| M5 significance read before the 5% case | 1 |
| M6 verdict judged on touched | 2 |
| M7 equal-instructions stop removed | 3 |
| M8 invalid pairs taken from the original arm only | 3 |
| M9 job passes the flag to both arms | 4 |
| M10 job omits the flag | 3 |
| M11 `<= 5%` made `< 5%` | 2 |
| M12 arms paired by position | 18 |
| M13 row field not recorded | 3 |
| M14 check_logs ignores a mixed log | 2 |

Decisions a later builder should know:

- 1401 and 1292 are 1-based task ids (registry 1400 and 1291); see the worked example above.
- A pair is dropped if the episode of either arm is invalid.
- `check_logs.py` treats a row without `original_language` as off.
- `search.py` rows record `original_language: false`.
- The pairing code now lives in `redqueen/pairing.py`, used by both comparisons.

Not proven at Tier L: that `task.language` reaches the policy's tokenizer; that LIBERO-plus's registry holds no
Language name that `base_instruction` rejects (all 1537 in the classification file convert); that registry position
equals task id - 1 across the suite (checked on the cluster for id 1; also relied on by every earlier run).

### CLUSTER CHECK T2/2.3

Replaced on retry 1; the block to use is at the end of this log.

## Step 2.2, retry 1: the two reviewer BLOCKERS

### Micro-plan

- `tests/test_t2_language.py`: `make_counts(..., invalid=0)` and a verdict test with 60 saved pairs, some invalid.
  Invariant I3. No code change: `compare_language.py` already passes the valid count.
- This log: CLUSTER CHECK command 3 compares first-call `features`, not `chunks`.
- Invariants and patterns at risk: I3, I5, P1, P13. §7: none beyond the step's own.

### What `features` pools

`redqueen/lerobot_hooks.py` takes `embs[0][0].mean(dim=0)` from the prefix call of
`SmolVLMWithExpertModel.forward`: the mean over every position of the VLM's prefix output (batch element 0, the
first of the K copies). No noise sample enters that call. The hook does not say which positions the prefix holds:
LeRobot's `embed_prefix` builds it, and LeRobot is not installed or checked out here. From knowledge of the
upstream SmolVLA source (NOT read on this machine, UNVERIFIED) the prefix is the image embeddings, then the
language token embeddings (padding included), then the state embedding, so the language tokens are part of the
mean. A wrong belief here cannot produce a false pass: if the text were not in the pooled prefix, the features
would not separate by text and the criterion below would fail. The block asks for one `grep` to close it.

### Comparison chosen

Per base task, on the first call of each valid pair, L2 distances:

- `same`: largest between two original-arm episodes (same text, same scene, so render and scene differences only);
- `cross`: smallest between the two arms of one pair;
- `reword`: smallest between two reworded-arm episodes with different texts (same scene, one process).

A task passes if `cross > same` and `reword > same`. `reword` and `same` are both within one arm, so a difference
between the two arms that is not the text (their renders differing slightly) cannot pass it. If both arms gave the
policy the BDDL rewordings, `same` would hold text differences and `cross` only render differences: it fails.

### Done

Changed in this retry: `tests/test_t2_language.py` (2 tests; 73 in the file) and this log. No code, doc or
config file.

Verdict tests (written after the code, so shown against the reviewer's mutant): 73 pass on the code; in a scratch
copy with `plan_rule(n, ...)` replaced by `plan_rule(len(saved), ...)` exactly the two new tests fail:
53 valid of 60 printed "REWORDING COSTS SUCCESS", and 3 of 54 valid printed "TEXT IS NOT THE CAUSE".

Command 3, cut verbatim from this file and fed to `bash` with a stub `env.sh`, on logs written by
`EpisodeRecorder` with fake features (they test the command's logic, not what SmolVLA's features do):

| Fake | N | Result |
| --- | --- | --- |
| text delivered (with and without render noise) | 60 | 10 of 10 |
| text delivered, 2 invalid pairs | 60 | 58 valid pairs, 10 of 10 |
| both arms get the BDDL rewordings | 60 | 0 of 10 |
| text ignored | 60 | 0 of 10 |
| text ignored, the arms offset from each other | 60 | 0 of 10 |
| text ignored, render bit-exact | 60 | 60 pairs with cross 0, 0 of 10 |
| text delivered / ignored / ignored bit-exact | 10 | 0 of 0 judged; cross 0 in 0 / 0 / 10 of 10 pairs |
| original arm misses a row | 60 | exit 1, "FAIL: the task_index values of the original arm ..." |

Checkpoint: import check inside the worktree; `python -m pytest -q -p no:cacheprovider`: 233 passed (82 s with
the laptop's load average near 20); `py_compile` ok; `bash -n` ok; ruff gate passed.

Nit not taken: grouping the draw by `base_instruction(s.name)` would reorder the groups and so change which ids
a seed draws, which is more than a nit.

For PROGRESS "Unverified assumptions": SmolVLA's pooled prefix includes the language token embeddings (closed by
the `grep` in command 3).

### CLUSTER CHECK T2/2.3 (current)

CLUSTER CHECK T2/2.3

PURPOSE: the job runs on the real stack; the different instruction changes what the policy's VLM computes (so the
text reaches the model), with the original arm on the base task's instruction; then the PLAN 2.3 rule on 60 pairs.

BEFORE: the cluster clone must be at the reviewed rq-t2-language commit. Run from the repo root, with `N`, `TAG`,
`SAMPLE_SEED` and `EVAL_SEED` unset in the shell (`--export=ALL` would carry them into the job).

COMMAND 1 (proving run):

```
sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,N=10 scripts/hpc/language_check.sbatch
```

COMMAND 2 (only after 1 passes):

```
sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,N=60 scripts/hpc/language_check.sbatch
```

COMMAND 3 (after each job, from the repo root; set `DIR` to the job's "run dir:" line):

```
source scripts/hpc/env.sh
DIR=$RQ_OUT/language_check/n10_ss1_es1000   # second job: n60_ss1_es1000
cat "$DIR/ids.json"
grep -rn --include=modeling_smolvla.py "embs.append(lang_emb)" "$RQ_SRC/lerobot"
python - "$DIR" <<'PY'
import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np

run = Path(sys.argv[1])
ids = sorted(json.loads((run / "ids.json").read_text()))
rows = {}
for arm in ("reworded", "original"):
    logged = [json.loads(s) for s in (run / arm / "episodes.jsonl").read_text().splitlines()]
    if sorted(r["task_index"] for r in logged) != ids:
        sys.exit(f"FAIL: the task_index values of the {arm} arm are not those of ids.json")
    rows[arm] = {r["task_index"]: r for r in logged}
print(f"task_index: {len(ids)} in ids.json, each once in both arms")

def feature(arm, i):  # mean-pooled VLM prefix of the first policy call
    return np.load(run / arm / rows[arm][i]["file"])["features"][0].astype(np.float64)

def dist(a, b):
    return float(np.linalg.norm(a - b))

tasks = {}
for i in ids:
    if rows["reworded"][i]["valid"] and rows["original"][i]["valid"]:
        tasks.setdefault(rows["original"][i]["instruction"], []).append(i)
pairs = sum(map(len, tasks.values()))
print(f"valid pairs: {pairs}   invalid pairs skipped: {len(ids) - pairs}")
zero = judged = passed = 0
for text, members in sorted(tasks.items()):
    o = {i: feature("original", i) for i in members}
    r = {i: feature("reworded", i) for i in members}
    cross = [dist(o[i], r[i]) for i in members]
    zero += cross.count(0.0)
    couples = list(combinations(members, 2))
    reword = [dist(r[a], r[b]) for a, b in couples
              if rows["reworded"][a]["instruction"] != rows["reworded"][b]["instruction"]]
    if not reword:
        print(f"--- cross {min(cross):.4g} (no two pairs to compare within an arm)  {text}")
        continue
    same = max(dist(o[a], o[b]) for a, b in couples)
    ok = min(cross) > same and min(reword) > same
    judged += 1
    passed += ok
    print(f"{'yes' if ok else 'NO '} same {same:.4g}  cross {min(cross):.4g}  reword {min(reword):.4g}  {text}")
print(f"pairs with cross exactly 0: {zero} of {pairs}")
print(f"tasks with cross > same and reword > same: {passed} of {judged} judged")
PY
```

RUN LENGTH: N=10: 20 episodes, about 15 min with two model loads. N=60: 120 episodes, about 1 h 15 min.

PASS IF, both runs:

- the output ends with "job OK: <dir>"
- "commit:" is the reviewed commit, "uncommitted changes to tracked files: none", and "redqueen imported from:" is
  inside "submit dir:"
- "reworded: clean-language: rewrote X instructions" and "original: clean-language: rewrote Y instructions
  (Language variants get their base instruction)" with Y greater than X
- the "red-queen logging" line has "original_language": false for reworded and true for original
- both log checks: "checked N of N episodes", "original_language in episodes.jsonl: False N" (reworded) and
  "True N" (original), "OK: ..."
- "ids: N saved; reworded N, original N, all match"
- "text check: N of N pairs have different instructions; N of N original rows carry their base task's
  instruction; 10 distinct original instructions"
- in the "pair" entries each "original:" text is the plain LIBERO-10 instruction of the task its "reworded:" text
  rewords; no reworded text carries a file-name suffix or "variations of the given instruction"
- ids.json holds N ids and neither 1400 nor 1291
- the grep prints a line (the language embeddings are part of the prefix that `features` pools)
- command 3 prints "task_index: N in ids.json, each once in both arms" and "pairs with cross exactly 0: 0 of ..."

PASS IF, N=10 also: the verdict is "PIPELINE CHECK, not a verdict", and command 3 ends "0 of 0 judged".
This run has ONE pair per base task, so `same` and `reword` do not exist. A `cross` of 0 would show that the text
did not reach the model. A non-zero `cross` does NOT show that it did: slightly different renders give that too.
So N=10 can fail the delivery check but cannot pass it.

PASS IF, N=60 also: command 3 ends "tasks with cross > same and reword > same: 10 of 10 judged"; each "task:"
line of the job has 6 valid pairs (fewer only by the listed dropped pairs), at least 54 valid pairs, and the
"PLAN 2.3 rule" line is the result.

FAIL IF:

- "FAILED:" or a non-zero job; Y not greater than X; either arm's rows do not record its setting
- an "original:" text belongs to another task than the "reworded:" text above it
- command 3 prints "FAIL:", or any pair has cross exactly 0 (identical prefix: the two arms gave the model the same
  input)
- N=60: "tasks with cross > same and reword > same:" counts 5 or fewer of 10: text delivery is not shown, whatever
  the rows say
- N=60 with fewer than 54 valid pairs: no verdict; find the reason first

NOT PROVEN (neither): N=60 counts 6 to 9 of 10, or judges fewer than 10 tasks, or the grep prints nothing. Paste back
(for the grep, also `grep -rn -A60 --include=modeling_smolvla.py "def embed_prefix" "$RQ_SRC/lerobot"`) and do
not record the PLAN 2.3 rule's result until this is explained. One reason could be that the scenes of one base
task differ more among themselves than a small rewording moves the features (`same` large), which this comparison
cannot tell apart from a delivery failure.

PASTE BACK: the whole slurm-rq-langcheck-<job>.out of each run, and the whole output of command 3 after each.

## Merge support: main (3b74d55) into rq-t2-language (9c4a02e), 2026-12-23

- `docs/RESULTS.md`: conflict resolved, both entries kept (run result first, then the code change). In the code-change entry
  only "(no run yet)" was dropped and the last sentence now points to the entry above.
- `docs/IMPLEMENTATION.md`: test count 231 -> 234.
- `tests/test_t2_language.py`: added `test_a_later_reworded_row_under_another_protocol_stops_it`. Mutant (check_arms never
  checks reworded rows against the reference), in a scratch copy: the new test fails, the 11 older protocol cases pass.
- Import check: inside the worktree. `pytest -q`: 234 passed. ruff gate, py_compile, `bash -n`: clean. No conflict markers.
- Nothing staged or committed; `docs/RESULTS.md` still shows `UU` until the orchestrator adds it.

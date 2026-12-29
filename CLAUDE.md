# Project instructions (Red Queen)

Before starting any feature, fix or experiment change, read and follow [docs/ENGINEERING.md](docs/ENGINEERING.md). Its invariants (§3.3) and known failure patterns (§6) apply to every diff.

Work follows the orchestrator loop in ENGINEERING §11:

1. one step at a time per task, each task in its own worktree under `.worktrees/`; at most 3 subagents at once, two building and one reviewing;
2. each step is built by one `feature-builder` agent, or by two on disjoint files;
3. the `reviewer` agent passes it;
4. the orchestrator commits a checkpoint and updates PROGRESS.md.

The orchestrator never edits code, tests, job scripts or `configs/`, and never reads them directly (ENGINEERING §11.3).

Documents:

- Current state, approved next steps, open questions: [PROGRESS.md](PROGRESS.md).
- What the project measures, and the anti-gaming table: [docs/DESIGN.md](docs/DESIGN.md).
- How the code works today: [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).
- Tasks, steps and checkpoints: [docs/PLAN.md](docs/PLAN.md).
- Decisions: [docs/DECISIONS.md](docs/DECISIONS.md).
- Runs and result-changing code changes: [docs/RESULTS.md](docs/RESULTS.md).

Hard limits:

- `redqueen` is installed editable from this checkout. In a worktree, run Python with `PYTHONPATH="$PWD"` or the tests exercise the wrong code (ENGINEERING §3.1).
- Never rebuild or edit `configs/exam_manifest.json` or its hash.
- Never open `.hf_token` or other credentials.
- Never install packages or download data without the user's yes.
- Only the user runs cluster jobs. Push to `origin` only when the user asks.

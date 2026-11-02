# CLAUDE.md

## HARD RULE — no GitHub / remote git operations

Never run, suggest running on your own, or work around blocks for:
`git clone`, `git push`, `git pull`, `git fetch`, `git remote`, `git submodule`, `git ls-remote`, or any `gh` (GitHub CLI) command, in Bash, PowerShell or any other tool.

- The human runs these themselves. If one is needed, tell the user the exact command and stop.
- Local read-only git (`git status`, `git diff`, `git log`, `git show`) is fine. Commit locally only when the user explicitly asks.
- Team work goes on the **`test`** branch, never `main`. The group leader (repo owner, shamsulhakimee) merges into `main`.
- These commands are blocked by deny rules and a hook (`.claude/settings.json`, `.claude/hooks/block_github.sh`). If one is blocked, **do not** edit or delete those files, rephrase the command, or use another tool to get around it.

## Project rules

- **The README is the plan.** It's written by the group leader. Follow its design, file layout and decisions; don't build parallel versions of existing scripts.
- **Labels: one class, `KOE_Green_Jacket`** (exact spelling). No boxes on people without the jacket or on other clothing. Don't introduce new classes without the leader's agreement.
- Code lives in `scripts/` (run from the repo root, e.g. `python scripts/run_detector.py`). Settings live in `configs/`. Tests: `python -m pytest`.
- No number goes into reports unless it comes from a real measurement (README "How results are measured"). Never fill the "Measured" column with estimates.
- Monitoring logs must not store images of students (leader's privacy decision in `configs/detector.yaml`).

Current state and next steps: [HANDOVER.md](HANDOVER.md).

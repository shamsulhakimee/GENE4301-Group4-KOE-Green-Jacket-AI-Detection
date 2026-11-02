#!/usr/bin/env bash
# PreToolUse hook: blocks Claude from running GitHub / remote-git commands.
# Receives the tool call as JSON on stdin. Exit 2 = block (stderr is shown to Claude).
# Backup for the deny rules in .claude/settings.json - catches variants like
# "git -C dir push" or "cd x; git pull" that simple prefix rules can miss.
input=$(cat)

if printf '%s' "$input" | grep -Eiq '(^|[^[:alnum:]_.-])git([^[:alnum:]"][^"]*)?[[:space:]](clone|push|pull|fetch|remote|ls-remote|submodule)([^[:alnum:]_-]|$)'; then
  echo "BLOCKED by project policy: Claude may not run git clone/push/pull/fetch/remote/submodule. The human runs these themselves (see HANDOVER.md)." >&2
  exit 2
fi
if printf '%s' "$input" | grep -Eq '(^|[^[:alnum:]_./-])gh[[:space:]]+[a-z]'; then
  echo "BLOCKED by project policy: Claude may not run the GitHub CLI (gh). The human runs it themselves (see HANDOVER.md)." >&2
  exit 2
fi
exit 0

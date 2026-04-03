# History Rewrite Sanitization (2026-04-03)

This document is for the **full** sanitization path: remove high-risk files and
rewrite git history so older commits no longer expose the same information.

## What This Rewrite Targets

### Remove from entire history

- `AGENTS.md`
- `auth_example.json`
- `run_convert_xjtu_10.bat`

### Replace across entire history

- real `JSESSIONID=<redacted_session>` values -> `JSESSIONID=<redacted_session>`
- real remote host IP -> `<remote_host>`
- real remote username -> `<remote_user>`
- real `/remote/home/<user>/...` paths -> `/remote/...` placeholders
- known explicit user id values -> `<redacted_user_id>`

## Files Used

- script: `tools/rewrite_history_sanitize.ps1`
- replacement rules: `tools/history_rewrite_replace_rules.txt`

## Run Steps

From a normal local terminal with git write access:

```powershell
pip install git-filter-repo
powershell -ExecutionPolicy Bypass -File .\tools\rewrite_history_sanitize.ps1
```

If you want to rewrite locally first and delay force-push:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\rewrite_history_sanitize.ps1 -SkipForcePush
```

## Important Consequences

- This rewrites commit hashes.
- Every collaborator must resync after force-push.
- Every remote workspace built from the old history must be recloned or hard-reset.
- Old GitHub PR links or commit references may stop matching the new history.

## Remote Workspace Follow-Up

After the force-push, remote workspaces such as the current product workspace
should not continue using the old history. The safest path is:

1. keep important run artifacts outside git
2. back up any local-only files
3. reclone from GitHub, or reset to the new rewritten branch history

## Safety

The script writes a backup bundle before rewriting:

- `_local_archive/history_rewrite_backup/pre_sanitize_<timestamp>.bundle`

Keep that bundle until you confirm the rewritten repository is correct on
GitHub and in all active workspaces.

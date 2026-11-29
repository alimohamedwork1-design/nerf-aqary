# Shared AI task ledger

Create .ai/tasks/<TASK-ID>.md before new implementation. Preserve other tasks. Record:
- Original requirements (redact sensitive data), acceptance criteria, task ID, owner, base and task branch, previous checkpoint SHA.
- Checklist, verified completed items and evidence, unfinished work, decisions, changed files, actual tests and blockers.
- Exact next action.

Before edits inspect relevant git state and instructions. Resume only verified unfinished work. Save reviewed code and ledger together at meaningful checkpoints. Push only when authorized and supported; verify remote branch SHA, not a local commit. Report the published SHA externally, not inside its own commit. If unable to publish, preserve the available diff or PR. Avoid duplicate tasks and overlapping edits; never force-push, incur unauthorized cost, merge or deploy.

Commands: CONTINUE <TASK-ID>, CHECKPOINT, STATUS, AUDIT, SHIP (authorized release only). Mark complete only against verified acceptance criteria. This is a Git-backed handoff protocol, not automatic quota switching or private cloud-session recovery.

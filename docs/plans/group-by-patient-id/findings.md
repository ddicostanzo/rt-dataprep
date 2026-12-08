# Findings: organize --group-by-patient-id

Spec: docs/specs/2026-12-08-group-by-patient-id.md (REVIEWED). Plan: docs/plans/group-by-patient-id/plan.json.
Summary: an opt-in `organize --group-by-patient-id` that groups every DICOM file under SRC by its exact PatientID
header (MIM folder exports mix patients in month and study folders), then runs each patient through the existing
organize pipeline. Blank-ID and unreadable files are counted, not copied; zips skipped; any I/O error or unlistable
folder in the first pass stops the run; split-series, changed-between-reads (D9) and full-read-only failures (D10)
refuse that patient.

Session notes for implementers:
- The pre-commit PHI gate (`~/.claude/hooks/pre-commit.sh`) flags path-like strings ending in `.dcm` in docs and plans
  (DICOM_PATH). Never bypass it; reword prose, and in tests build file names from variables (as existing tests do).
- Test data is synthetic, written at test time with tests/synthetic_dicom.py; PatientIDs use the SYNTHETIC_ prefix.
- Run commands from the task worktree: `uv run --group dev pytest -q --tb=short`, `uv run --group dev ruff check .`,
  `uv run --group dev python -m compileall -q src`.

Each task appends `## <task-id>` with files changed, decisions and gotchas (append only).

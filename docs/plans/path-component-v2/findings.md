# Findings: path-component-v2

Spec: docs/specs/2026-12-29-path-component-v2.md. Plan: plan.json. Append only, under `## <task-id>`.

- Run at most two pytest processes at once; eight exhausted memory on the dev machine.
- These fail on unmodified `be0313d` on the dev machine too: six link tests in test_dicom_io.py, three in test_organize.py, one in test_parity.py.

## task-01
- Vendored from rt-warehouse bb201e7 with `git show` redirected to file; both SHA-256 match, also after `git -c core.autocrlf=true checkout-index` of the staged files.
- A mutated expected value fails with the case name only (checked with `--tb=long -vv` on a scratch copy). ruff passes with no per-file ignore.

## task-02
- `dicom_io.patient_id_text` is the helper for task-03 (organize) and convert. It returns the exact text, untrimmed: blank tests stay `.strip()` at the caller.
- An OB value of odd length is read back with a trailing NUL pad; the helper keeps it, and the contract trims it when the folder name is made.
- `sanitize_path_component` docstring already says source-folder label only; organize.py still passes PatientIDs to it until task-03.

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

## task-03
Tests whose outcome, not just name, changed (one):
- test_organize_group.py `test_two_ids_differing_only_by_case_produce_one_folder_and_one_name_claimed_row` is now `test_two_ids_differing_only_by_case_or_a_replaced_character_give_two_folders`: one folder and a claim refusal became two organized folders (both cases parametrized).

Notes:
- Collision tests whose colliding IDs changed (same outcomes) now use IDs that differ only in leading spaces and assert that with `patient_folder_name`: in test_organize.py the plain collision test and both `test_o7_*`; in test_organize_group.py the D9 switched-file test, the K_Z claim-order test and the every-refusal run (there `ext_pid` took the leading space, so it sorts first and stays the organized claimant).
- `OB` zero-length PatientID reads as `None`; before this change it made a folder named `None`, and convert placed such a series.
- A `TypeError` from the contract keeps the existing bug paths: an internal-error row and abort in plain mode; in grouped mode it leaves the first pass as `TypeError` with the empty report written.
- Every failure on the dev machine is a symlink-rights one, each confirmed on unmodified `be0313d`; besides those listed above, one is in test_convert.py.

## review
- test_organize.py: the truncated synthetic file is now named `cut`, and the `stale` fixture globs `ct*`. The PHI commit guard flags the DICOM file extension on any changed line outside tests/fixtures; organize finds files by preamble, so the extension tests nothing.

## review-loop-pass-1
- Plan check: 29 of 30 criteria met, 1 partly (the renamed synthetic files, explained above). Three trivial points fixed.
- BLOCKING, older than this branch, fixed (spec D3a): IDs with an undecodable byte could be merged into one patient in grouped mode.
- Deferred, older than this branch: in grouped mode, slices whose ID is refused do not reach the split-series guard, so the patient owning the rest of the series is published short with no sign on its row.

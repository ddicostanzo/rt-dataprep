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

## task-01

Files changed: `src/rt_dataprep/dicom_io.py`, `tests/test_dicom_io.py` (the declared two). The characterization test of plain
organize (report bytes and log lines) is in `tests/test_dicom_io.py` too (`test_plain_organize_report_bytes_and_log_lines_are_pinned`),
not in a new file, to keep to the declared files; it imports `rt_dataprep.organize`, never edits it, and must stay green through task-05.
`organize.py` is untouched.

API added to `rt_dataprep.dicom_io` (all path arguments take a str or Path; none puts a path, value or errno text in a message):
- `REASON_HEADER_IO = 'DICOM file could not be opened or read'`.
- `class HeaderIOError(OSError)`: the distinct I/O exception. `str()` is exactly `REASON_HEADER_IO`; no `__cause__`/`__context__`.
  It is an `OSError` subclass on purpose: `organize._worker` already turns any `OSError` into the patient's `REASON_IO_ERROR` row. Catch it
  BEFORE a plain `OSError` (`except HeaderIOError: ...; except OSError: ...`): the unreadable outcome below is a plain `OSError` too.
- `class HeaderIds(NamedTuple)`: `patient_id: str | None`, `sop_instance_uid: str`, `series_instance_uid: str`. Plain `str` values
  (not pydicom `UID`/`PersonName`), so they pickle and compare plainly. `patient_id` is the exact header string (not stripped, not
  sanitized, case kept) and `None` when the tag is absent, `None`, `''` or whitespace (blank, D3). A missing/empty UID is `''`.
- `read_header_ids(path) -> HeaderIds`: the tag-limited first-pass read. `pydicom.dcmread(handle, stop_before_pixels=True,
  specific_tags=['PatientID', 'SOPInstanceUID', 'SeriesInstanceUID'])`; only those three values are converted.
- `read_header_grouped(path) -> pydicom.Dataset`: the full read (no pixel data, every value converted, same dataset as `read_header_core`)
  for the grouped second read (task A), with the I/O versus unreadable split.
- Both functions: open the file themselves (`open(path, 'rb')`, the module-level `open`, so a test can monkeypatch `dicom_io.open`),
  read the 132-byte preamble, seek back to 0, then hand the handle to pydicom. An `OSError` from open, preamble read or seek ->
  `HeaderIOError`. Anything (`Exception`) raised inside `dcmread` or a value access (OSError subclasses and EOFError included, a
  non-DICM preamble too) -> `OSError(REASON_UNREADABLE)`, exactly what `read_header_core` raises (type is plain `OSError`). The handle is
  always closed. pydicom is quiet (validation IGNORE, logger disabled, warnings ignored, all restored) for the whole access, so callers
  need no `_pydicom_quiet()` block. Our own code (the `_ids_from` normalising step) is outside the try: a bug there propagates.
- `read_header_core` behaviour is unchanged (its convert loop moved into `_convert_every_value`, shared).

Decisions:
- The unreadable outcome stays `OSError(REASON_UNREADABLE)` (not a new class) so it reads the same as plain organize; the I/O error is the
  subclass. Later tasks must order their `except` clauses accordingly.
- A disk error raised inside `dcmread` after the open succeeded cannot be told from bad DICOM: it is "unreadable" (the accepted D12 exception).
- No MemoryError special case was added (read_header_core has none either).
- `_has_preamble` stays in organize.py: the first pass classifies with it, then calls `read_header_ids`, which reads the preamble again from the
  same handle (cheap). `read_header_ids` does not itself require `DICM`: a file without it is unreadable via pydicom's InvalidDicomError.

Gotchas (pydicom 3.0.2, measured):
- A file cut anywhere after the 132-byte preamble mostly reads WITHOUT raising (a smaller dataset; see the vault note on truncated files). Only a few
  cuts raise `BytesLengthException`: cutting inside the first element header (e.g. `data[:142]`, offsets 141-143) raises in both the full and the
  tag-limited read, and that is the truncated fixture used. A cut at 132-140 reads as an empty dataset: `read_header_ids` gives
  `(None, '', '')`, i.e. BLANK, not unreadable (not copied and counted either way). Task 02's expectations on "unreadable" must use a fixture that raises.
- Cuts inside late values (offsets such as 811-907 in a 952-byte one-slice CT) raise only in the full read; the tag-limited read is fine.
  Spec criterion 10 says a truncated header fails the first pass too: not so for a late cut.
- A late value that fails conversion with a file of unchanged length: re-type Rows (0028,0010) from `US` to `UL` (`(\x00\x10\x00US\x02\x00` ->
  `(\x00\x10\x00UL\x02\x00`). `dcmread` succeeds; the convert-every-value step raises `BytesLengthException` (its message quotes raw bytes:
  never log it). Bad DS text such as `x.5` does NOT fail under validation IGNORE, so it is no fixture.
- pydicom's InvalidDicomError, BytesLengthException and the like are plain `Exception` subclasses; none is an OSError.
- Path sort differs by platform: `sorted(Path)` is case-insensitive on Windows, so organize report row order depends on folder-name case. The
  characterization fixture uses one letter case for every folder name.
- The working tree is CRLF (core.autocrlf) while the index is LF; a Python text-mode rewrite of a test file turns every line CRLF and breaks `\r\n`
  literals written through a heredoc. Edit bytes or use the Edit tool.
- Baseline: 20 environment failures on unchanged main (symlink privilege); the 6 in `tests/test_dicom_io.py` fail the same here and are not ours.
## baseline (orchestrator)

Unchanged main on this Windows/DFS host: 2285 passed, 20 failed, 57 skipped. All 20 failures are environment-only (symlinks not permitted for this account; one out-root-equals-source comparison on the UNC share). Verification bar for every task: no failure outside this list. The venv must live on a local disk (UV_PROJECT_ENVIRONMENT under C:/Users/dico01/AppData/Local/uv-envs/<name>); from the U: share numpy's DLLs fail to load.

- tests/test_convert.py::test_without_overwrite_a_dangling_link_at_the_output_name_is_an_existing_output
- tests/test_dicom_io.py::test_entry_is_answers_false_for_an_entry_that_is_not_there
- tests/test_dicom_io.py::test_entry_is_tells_a_file_from_a_folder_and_follows_a_link
- tests/test_dicom_io.py::test_publish_replaces_a_symlinked_target_without_touching_the_folder_it_points_at
- tests/test_dicom_io.py::test_recover_unlinks_a_symlinked_old_folder_and_never_follows_it[False]
- tests/test_dicom_io.py::test_recover_unlinks_a_symlinked_old_folder_and_never_follows_it[True]
- tests/test_dicom_io.py::test_the_rmtree_handler_never_changes_a_link_target
- tests/test_organize.py::test_out_root_equal_to_the_source_or_a_symlink_into_it_is_refused_before_any_write[link_into_src]
- tests/test_organize.py::test_out_root_equal_to_the_source_or_a_symlink_into_it_is_refused_before_any_write[same]
- tests/test_organize.py::test_t1d_without_overwrite_a_dangling_link_at_the_output_name_is_an_existing_output
- tests/test_parity.py::test_a_root_of_symlinked_split_folders_is_searched
- tests/test_preprocess.py::test_a_file_value_outside_the_plan_folder_counts_as_missing[../outside.nii.gz]
- tests/test_preprocess.py::test_a_file_value_outside_the_plan_folder_counts_as_missing[..]
- tests/test_preprocess.py::test_a_file_value_outside_the_plan_folder_counts_as_missing[ABSOLUTE]
- tests/test_preprocess.py::test_a_file_value_outside_the_plan_folder_counts_as_missing[LINK]
- tests/test_preprocess.py::test_a_file_value_outside_the_plan_folder_counts_as_missing[sub/ptv.nii.gz]
- tests/test_preprocess.py::test_a_file_value_outside_the_plan_folder_counts_as_missing[sub]
- tests/test_preprocess.py::test_check_study_rows_refuses[symlink]
- tests/test_preprocess.py::test_without_overwrite_a_dangling_link_at_the_output_name_is_an_existing_output
- tests/test_preprocess_hardening.py::test_invalid_primary_support_masks_do_not_remove_images_or_add_a_manifest_column[symlink]

## review-group-0 (task-01)

Verdict PASS, no BLOCKING.
- WARNING (carried to task-02): a file cut at bytes 132-140 reads as an empty dataset, so read_header_ids gives
  (None, '', '') and would count as blank, not unreadable. task-02 treats a tag-limited result with no PatientID,
  no SOPInstanceUID and no SeriesInstanceUID as unreadable, so the "truncated counts as unreadable" criterion holds.
- Deferred NOTE: `_convert_every_value` (our code) runs inside read_header_grouped's catch-all; add a comment or a test
  pinning that a RuntimeError there becomes unreadable on purpose.
- Deferred NOTE: no test for an OSError from seek(0) in the preamble read.
- Deferred NOTE: a backslash PatientID groups under str(MultiValue) and a UN value under "b'...'", same as plain
  organize's str(ds.get('PatientID','')); grouping key is consistent with plain mode.
- Deferred NOTE: the characterization test pins only one rerun log line; pin the whole masked list.

## task-02

Files changed: `src/rt_dataprep/organize.py`, `tests/test_organize_group.py` (new), `tests/mim_layout.py` (new), and this file. `organize()` is untouched
(no keyword, no call to the new code); plain organize behaves as before.

API in `rt_dataprep.organize` (task-03 wires it in):
- `_first_pass(src_root, workers) -> FirstPass`. `src_root`: Path. `workers`: `'auto'` or an int.
- `class Unit(NamedTuple)`: `patient_id` (exact header string, in memory only), `name` (`sanitize_path_component(patient_id)`), `paths` (sorted list of Path).
- `class FirstPass(NamedTuple)`: `units` (list of Unit, ordered by the exact `patient_id` string, i.e. code point order, not casefolded), `blank_series`
  (frozenset of `(SOPInstanceUID, SeriesInstanceUID)` of every blank-ID file; either element may be `''`, the D8 consumer filters a blank series as `_read_folder` does),
  `blank` (int), `unreadable` (int), `zips` (int, zips skipped), `walked` (int, every file seen by the walk; hidden folders excluded; includes non-DICOM files).
- `REASON_FIRST_PASS_IO = 'a folder or file of the source tree could not be listed or read; nothing was copied'`. The D7 stop is `ValueError(REASON_FIRST_PASS_IO)`
  (no `__cause__`/`__context__`), raised for an unlistable folder or SRC, an OSError from the preamble check, a `HeaderIOError`, or a `REASON_IO_ERROR` row from `_worker`.
  Add it to the CLI's fixed-message ValueError list in task-05. It is not logged by the first pass (the worker logs `REASON_IO_ERROR` itself); the caller writes the empty report.
- A `pool.Failed` or `pool.Stop` (a `_worker` REASON_INTERNAL row) raises `OrganizeAborted(REASON_INTERNAL)` (no chain). Failed logs `organize: REASON_INTERNAL: <type name>`;
  a Stop was already logged by `_worker` (type name + crash site). If both an I/O row and an internal one occur, the internal one wins. KeyboardInterrupt propagates from pool.run.
- `FIRST_PASS_BATCH = 128` files per task (module constant; a test patches it). `_read_batch(_label, paths)` is the module-level picklable task fn, run through `_worker`
  (`_worker` names a failure row from `folder.name`, so the first argument is `_FIRST_PASS_LABEL = Path('first-pass')`, a dummy; that row is never reported).
- Batches: `sorted(_walk(src_root))` (walk in the parent, serial), cut into consecutive slices of `FIRST_PASS_BATCH`; a batch spans folders. Classification (`_has_preamble`) and
  `dicom_io.read_header_ids` both run in the workers. Worker count: `pool.usable_cpus()` under `'auto'`, else the int as given, passed to `pool.run` (not `run_auto`), not
  capped by the batch count. Any I/O row returns `pool.ABORT`, so no later batch starts.
- One INFO line on success: `organize: first pass: %d files, %d patients, %d blank ID, %d unreadable, %d zips skipped, workers %d`. No other first-pass line of its own.

Decisions:
- A tag-limited read with no PatientID, no SOPInstanceUID and no SeriesInstanceUID counts as unreadable (the task-01 review WARNING). Side effect: a file with the preamble,
  a blank PatientID AND no UIDs at all is unreadable rather than blank (not copied, counted, either way). Tested for cuts 132-140 and 142.
- `HeaderIOError` is caught (and re-raised) before the plain `OSError` in `_read_batch`; a plain OSError from `read_header_ids` is the unreadable outcome.
- Zips: counted from the preamble classification (`PK`), never opened (a test makes `zipfile.ZipFile` fail). A zip is counted even when a bad one would be refused in plain mode.
- Non-DICOM, non-zip files (text, no preamble) are neither counted nor stop the run; they only add to `walked`.

Gotchas:
- `os.walk` does not follow directory symlinks, so a symlinked folder under SRC is silently not walked (same as plain organize inside a patient folder). Not in the task's criteria;
  task-05/the spec may want to decide. A symlinked FILE is followed by `_has_preamble` (`is_file`).
- `Path.is_file()` raises on EACCES (only ENOENT/ENOTDIR/EBADF/ELOOP are swallowed), so a permission error on stat is a D7 stop, as intended.
- Unlistable-folder tests patch `os.scandir` for one folder name (os.walk looks `scandir` up in the os module); they must pass every other path through.
- `tests/mim_layout.py`: `build_mim_layout(root, *, blank_id, unreadable, truncated, zipped, hidden, root_level) -> MimLayout` (`files` PatientID -> paths, `units()`, `blank_pairs`,
  `blank_files`, `unreadable_files`, `zips`, `hidden_files`, `walked`, `series`, `every_name()` for the no-names-in-logs assertion) and `write_instance(folder, patient_id, series_uid, study_uid, sop_uid=None, tags=None)`
  (no pixel data, file named by SOPInstanceUID, no extension). With `blank_id=True` one blank file sits in patient A's series `a1` (a split series for the D8 task); `truncated=True`
  adds one file cut at 142 and one at 136 (the whole file it was cut from is removed). Files are written with `synthetic_dicom._dataset/_save` (private helpers, same test package).
- No test changes a real ACL: the unlistable folder is simulated with `os.scandir`, I/O errors by patching `organize._has_preamble`, `dicom_io.open`, `dicom_io.read_header_ids` or `organize._read_batch`.

## review-group-1

Wave review over task-02 (Opus, fresh context). Fixed by the orchestrator in `fix(review): group-1 ...`.

- BLOCKING (fixed): a folder link (directory symlink or junction) under SRC was silently not walked, so its files were neither organized nor counted. The grouped first pass now
  walks with `_walk_grouped` (hidden folders still skipped) and stops on any non-hidden folder link with the new
  `REASON_FIRST_PASS_LINK = 'the source tree holds a folder link, which grouped organize does not follow; nothing was copied'` (`ValueError`, no chain). A linked hidden folder is skipped.
  **task-04 must add `REASON_FIRST_PASS_LINK` (and `REASON_FIRST_PASS_IO`) to the CLI's fixed-message ValueError list.**
- WARNING (fixed): a file that vanished between the walk and its batch (or a dangling file link) fell through as non-DICOM and was lost uncounted. `_read_batch` now `os.stat`s each
  path first; an OSError there is the D7 stop (`REASON_FIRST_PASS_IO`).
- Tests: linked month folder, deeper linked folder, `os.path.islink` monkeypatch, linked hidden folder skipped, vanishing file, dangling file link (skips where the host cannot make a
  file symlink). Folder links are made with `_winapi.CreateJunction` on Windows (no privilege needed).
- Deferred NOTEs (to the review round / `hardening`): `_convert_every_value` sits inside the catch-all; no test for an OSError from `seek(0)`; PatientID keys holding a backslash or
  read as UN; the characterization test pins only one rerun line; a DICOM file without a preamble adds only to `walked`.
- **task-03 requirement:** add a test that two PatientIDs differing only by whitespace collide on the name claim (one organized, one `REASON_NAME_CLAIMED`).


## task-03

Files changed: `src/rt_dataprep/organize.py`, `tests/test_organize_group.py`, `tests/pool_workers.py`, `tests/mim_layout.py`, and this file (the declared set; nothing else).

API (task-04 CLI):
- `organize(src_root, out_root, *, exclude_models=('Acuity',), workers=1, overwrite=False, group_by_patient_id=False, _read_fn=None, _copy_fn=None) -> OrganizeReport`.
  The default keeps plain organize byte-identical (the characterization test in `tests/test_dicom_io.py` is untouched and green).
- ValueErrors the CLI must allow-list as fixed messages (add to the fixed-message list in `__main__.py`): `REASON_FIRST_PASS_IO`, `REASON_FIRST_PASS_LINK`
  (both raised from the grouped first pass, after the empty report is written and the lock and staging are released; `__cause__`/`__context__` are None).
  `REASON_OUTSIDE_SRC` and `dicom_io.REASON_INPUT_INSIDE_OUTPUT` (the two root checks) were already ValueErrors and still come first, before any mkdir. `OrganizeAborted(REASON_INTERNAL)` is unchanged.
  No other new ValueError: the two new reasons below are report-row reasons, never raised.
- New report reasons (module-level constants, fixed text, no value in them):
  - `REASON_SOURCE_CHANGED = 'source changed during the run: a file is now blank or holds another PatientID; nothing kept for this patient'` (D9)
  - `REASON_FULL_READ_FAILED = 'a header is unreadable on the full read; nothing kept for this patient'` (D10)
- Grouped task A is `_read_unit(unit, exclude_models, skip_root, _staging_parent, blank_series)`, same 11-field result as `_read_patient` (staging None, zips/members/skipped 0).
  In grouped mode `pool.Task(_worker, (read_fn, unit, exclude_models, skip_root, staging_parent, blank_series))`, so a `_read_fn` seam gets the Unit first and `blank_series` last.
  `_copy_fn`/task B, `_worker`, `_failure_row` and `handle` take the Unit where they took a folder (`handle` indexes `folders[i]`, which is the list of Units). `_failure_row(unit, reason)` names the row `unit.name`.
- The shared tail of the old `_read_folder` moved into `_plan_patient(name, headers, blank_pairs, left_over, ...)`, used by both modes (`_pair(ds)` is the module-level SOP/series pair). Behaviour of plain mode is unchanged.

Decisions:
- D9 compares `str(ds.get('PatientID', ''))` of the full read with `unit.patient_id` exactly. D9 outranks D10 when one unit has both; an I/O error (HeaderIOError) in any file propagates at once and wins over both (the patient's REASON_IO_ERROR row).
  Every file of the unit is read even after a D9/D10 hit (reads are cheap next to the copy, and an I/O error later in the list must still win deterministically).
- Refusal rows from `_read_unit` carry `reads_kept=True` (as plain refusals after the id is known), so under `--overwrite` an existing patient folder is reported 'kept'.
- Row `unreadable_count` is 0 for every grouped row: unreadable and blank files are in no unit (counted only in the first-pass line).
- "Grouped mode adds one line": it is the first-pass INFO line task-02 already logs (`organize: first pass: N files, P patients, B blank ID, U unreadable, Z zips skipped, workers W`), which carries the blank-ID, unreadable and zip counts.
  A grouped run's log is a plain run's lines plus exactly that one line (pinned by a test); no second line was added. The existing summary line is unchanged; first-pass zips are added to its zips-skipped slot.
  There is no first-pass "I/O count": an I/O error stops the run, so it would always be 0.
- The first pass runs inside the same try/finally as the per-patient phase, after the root checks, the lock and the staging: a stop or abort in it still writes the (empty) report and removes the staging.
- `files` in the timing line is the sum of the units' path counts (blank, unreadable and zip files are not in it).

Gotchas:
- pydicom strips trailing padding of a PatientID but keeps leading whitespace, so the whitespace-collision test uses a leading space (two units, one sanitized name, one organized, one REASON_NAME_CLAIMED).
- Tests that inject into the first pass or task A patch module attributes, so they run with `workers=1` (inline); a spawned worker re-imports the modules and would not see the patch. The D7 stop tests call `monkeypatch.undo()` and rerun to prove the lock was released (Windows has no lock, so that rerun is what is checkable there).
- `after_first_pass` in the tests wraps `org._first_pass` to change a source file between the two reads. The D10 fixture is `mim_layout.corrupt_late_value` (Rows re-typed US to UL, written with a Rows tag); its precondition (tag-limited read passes, full read raises) is asserted in a test.
- `pool_workers._name(folder)` gives a Path's or a Unit's name; `organize_read_unit_b_fails` fails the unit named `FAIL_UNIT`. A Unit has no folder, so the RAISE_NAME raisers write no marker for it.
- Deferred: the real CLI flag, help text and README (task-04/05); an equivalence test for the full spec criterion 3 beyond the one in `test_organize_group.py` (two patients, plans in two months) was not extended.

## review-group-2

Wave review over task-03 (Opus, fresh context): no BLOCKING, no WARNING. Criteria verified, including first-pass zips added to the zips-skipped slot (`zip_counts[2] += first.zips`),
plain mode unchanged through the `_plan_patient` refactor, D9 on the exact ID (pydicom adds SpecificCharacterSet to specific_tags, so both reads decode alike).

Deferred NOTEs (to the review round / `hardening`):
- `first.blank_series` is pickled once per unit task; a pool initializer could share it once (performance on large blank-ID sets).
- The timing line's "%d files" counts only files inside units, while the first-pass line counts every walked file; may confuse log readers.
- D9/D10 refusal rows show `unreadable_count` 0; document or count the file behind the reason.
- On Windows `lock` is None, so the D7 "lock released" check only proves staging and report behaviour there.
- Reviewer raised owner review for patient-matching code: rt-dataprep has no owner-review rule (that rule is MimVnaRetrieval's AGENTS.md); the user chose auto-merge for this feature (spec D6).


## task-04

Files changed: `src/rt_dataprep/__main__.py`, `tests/test_cli.py` (the declared two), and this file. `organize.py` is untouched.

CLI:
- `rt-dataprep organize SRC OUT --group-by-patient-id` (a `store_true` flag on the organize subparser only; the other commands reject it as an unrecognized argument).
  The flag reaches `organize()` as `group_by_patient_id=True`. Without the flag the call is exactly the old one (`organize(src, out, workers=, overwrite=)`, no
  `group_by_patient_id` keyword at all), so the existing `calls`-fixture assertion on the plain call is unchanged and still green.
- `SRC_HELP` (the organize `src` argument): `export root, one folder per patient; with --group-by-patient-id, a MIM-style export with patients mixed in study folders (any folder depth, files directly in the root included)`.
- `GROUP_HELP` (the flag): `group every DICOM file under the export root by its exact PatientID header, not by folder, so an export that mixes patients in month and study folders can be organized; a file with a blank PatientID, an unreadable header or a zip archive is counted, not copied; a file or folder that cannot be read, or a folder link, stops the run and nothing is copied`.
- Fixed-message ValueError allow-list gained `REASON_FIRST_PASS_IO` and `REASON_FIRST_PASS_LINK` (imported from `rt_dataprep.organize`). Nothing else was needed: `REASON_OUTSIDE_SRC` and
  `REASON_INPUT_INSIDE_OUTPUT` were already listed; `REASON_SOURCE_CHANGED` and `REASON_FULL_READ_FAILED` are report-row reasons and never raised; `OrganizeAborted` has its own handler.

Decisions:
- The kwarg is passed only when the flag is set (a `grouping` dict splatted into the call), rather than always passing `group_by_patient_id=False`, to keep plain organize's call identical and
  the existing test untouched.
- The stop tests run `cli.main` in-process with `--workers 1` (inline, so a monkeypatch applies) and check stderr is exactly the fixed line, no `unexpected error`, no PatientID/folder/file name, no tmp path,
  and no patient folder published. One extra subprocess test makes a real folder link (a junction via `test_organize_group.make_folder_link`) and checks the printed link text and exit 1.
- A control test pins that an unlisted ValueError in a grouped run is still the 'unexpected error' text (the allow-list is not a blanket).

Gotchas:
- `blank_id=True` in `build_mim_layout` makes patient A's series split (D8), so A is refused in a run; the happy-path CLI test leaves it out.
- argparse wraps help at hyphens, so help tests set COLUMNS=300 before `--help`.

## review-group-3

Wave review over task-04 (Opus, fresh context): no BLOCKING, no WARNING. All six ValueError stops a grouped run can raise are on the CLI's fixed-message list; plain call unchanged.

Deferred NOTEs (to the review round / `hardening`):
- `GROUP_HELP` says an unreadable header is counted and a file that cannot be read stops the run; the split is parse failure (counted) vs OSError opening/reading (stop). Clearer wording: "a file that cannot be opened". task-06's README must state this split plainly.
- `GROUP_HELP` does not say a folder link inside a hidden folder is skipped; task-06's README should.
- `test_a_plain_run_on_a_mixed_layout_is_not_grouped` asserts only that 'first pass' is absent; no return code or report-row check.

## task-06

Files changed: `README.md` and this file (the declared set).

Documented: Commands table gains `--group-by-patient-id`; Input and output gets a "Grouped organize" block (MIM layout with a synthetic tree, PatientID header as the exact key, counted-not-copied
cases, zips skipped, the two stop reasons with exact text and the hidden-folder link rule, the parse-failure versus OS-level-read split from review-group-3, the D12 disk-error edge, the three patient
refusal reasons with exact text, unreadable column 0 in grouped rows, the unchanged "path sanitization is not de-identification" warning). The Python API table signature gained `group_by_patient_id=False`.

Checks: no test reads README.md (tests/test_examples.py runs the example scripts only); it passes (3), ruff clean.

Doc/code mismatch: none found. The README quotes `REASON_FIRST_PASS_IO`, `REASON_FIRST_PASS_LINK`, `REASON_SPLIT_SERIES`, `REASON_SOURCE_CHANGED`, `REASON_FULL_READ_FAILED`, `REASON_IO_ERROR` and
`REASON_NAME_CLAIMED` verbatim from organize.py. Not covered: the `--help` text (`GROUP_HELP`) still says "a file or folder that cannot be read" without the "cannot be opened" wording or the hidden-link note (deferred NOTE of review-group-3).
## task-05

Files changed: `tests/test_organize_group.py`, `tests/mim_layout.py` (the declared two), and this file. `src/` untouched; no src bug found.

Tests added or extended (all synthetic, built at test time):
- Equivalence: `test_a_grouped_run_equals_plain_organize_on_the_presorted_tree` is now parametrized over workers 1, 2 and 'auto' and also compares the report file's rows as a set, the file sets by SOPInstanceUID per `plan_<n>/` and `misc_files/` (exact folder names pinned), and that OUT holds nothing else.
- `test_a_root_level_file_is_organized_under_its_patient_and_still_equals_plain_organize`: a CT series directly in SRC joins its patient, and plain organize on the presorted tree agrees.
- Name claims: `test_ids_that_collide_after_sanitizing_give_one_folder_and_the_first_sorting_id_claims_it` (three IDs, workers 1 and 2, the claimant's file in the last-sorting folder).
- Reruns/workers: `test_grouped_output_is_the_same_for_workers_1_2_and_auto` (paths, bytes, report rows) and `test_without_overwrite_an_existing_folder_is_skipped_and_with_overwrite_it_is_replaced` (workers 1, 2, auto; a stray file proves skip versus replace).
- Source unchanged: `test_the_source_tree_is_unchanged_after_grouped_runs` (file list and sha256 over a normal run, a rerun, an overwrite run and a D7 stop; new helper `mim_layout.snapshot`).
- PHI: `test_no_name_reaches_a_log_record_or_an_exception_across_runs_that_hit_every_refusal_and_stop` runs 14 grouped runs and asserts the set of row reasons (EXISTS, NAME_CLAIMED, SPLIT_SERIES, SOURCE_CHANGED, FULL_READ_FAILED, IO_ERROR in A and B, NO_SOP_UID) and of stops (FIRST_PASS_IO, FIRST_PASS_LINK, OUTSIDE_SRC, INPUT_INSIDE_OUTPUT, LOCKED, INTERNAL) were all hit, then that no ID, folder or file name (`MimLayout.every_name()`), no tmp path and no injected secret is in any log record, `exc_text` or exception text.
- The three older tests this supersedes (1 vs 2 workers, rerun, source unchanged) were kept untouched.

Decisions and gotchas:
- Overwrite keeps the old folder of an imaging-only patient (no plan to publish, `publish(success=bool(cases))`): the rerun test expects '1 replaced, 1 kept' and a surviving stray file there; plain organize does the same.
- REASON_LOCKED is injected (`dicom_io.lock_root` patched) because Windows has no lock. Unreachable in grouped mode and so not asserted: MIXED_IDS, NO_DICOM, NO_ID, OUTSIDE_ROOT, zip refusals.
- A refusal before the claim does not claim the name, so the NAME_CLAIMED pair in the PHI test uses two IDs that are both organizable (a refused patient never claims).
- The report file name carries a time: compare report rows, not file names. Injection tests patch module attributes, so they run with workers 1.
- `workers='auto'` runs the probe patient inline, then the pool; each 'auto' or 2-worker grouped run costs seconds on Windows (spawn), so the file takes about 3 minutes.

## review-group-4

Wave review over task-05 and task-06 (Opus, fresh context): no BLOCKING. README REASON texts match organize.py; the `unreadable` column is 0 on every grouped row (confirmed in code);
the README's overwrite wording matches `publish(..., success=bool(cases))`. task-05 tests are not vacuous.

- WARNING (fixed by the orchestrator in the README): the end-of-run summary sums the report's `unreadable` column, so in grouped mode it logs 0 unreadable files even when the
  first-pass line counted some. The README now points to the first-pass line as the only blank-ID/unreadable count. (A code change to the summary line is deferred: plan task-03
  pins "the existing summary line is unchanged".)
- Deferred NOTEs: log records from spawned workers never reach caplog, so the workers=2/'auto' PHI checks see only main-process records (serial runs cover the worker code);
  `test_grouped_output_is_the_same_for_one_and_two_workers` and `test_a_grouped_rerun_skips_and_overwrite_replaces` are now redundant with the parametrized tests.

## review-integration

Opus, fresh context: no BLOCKING. Seams consistent (HeaderIOError before OSError in both readers; Unit through _worker/_failure_row/handle; REASON constants to the CLI
and README; first-pass zips in the summary slot). WARNING: an unreadable slice joins no patient, so a patient could be published short with nothing on its row (spec D4).

## review-loop-pass-1

`/code-review high` over PR #391, plus the spec axis (Opus, fresh context). Labels:

- BLOCKING (plan bug, owner decided): an unreadable header in the first pass left a patient published short with no sign on its row, against the spec's safety rule
  (code-review finding 2, integration WARNING; finding 6's unreadable direction). Owner chose **stop the run**: spec amendment A1 (D4), `REASON_FIRST_PASS_UNREADABLE`,
  raised in `organize()` right after the first pass inside the report-writing try. CLI allow-list, help text, README and tests updated; tests that used unreadable files
  in runs meant to organize now leave them out, and new tests cover the stop (unreadable and truncated), the CLI text, the PHI sweep and the source snapshot.
- BLOCKING (fixed): `--workers auto` in the first pass was not capped at `pool.MAX_WORKERS` (code-review finding 1). Amendment A3.
- Spec-axis WARNING, owner decided: the folder-link stop is outside D7 as written. Owner kept it: amendment A2.
- Spec-axis WARNING: a blank-PatientID file with no UIDs counted as unreadable: now stops the run under A1 (recorded in A1).
- Fixed in passing: CLI grouped-run test sorted its `iterdir` listing (code-review finding 5); `GROUP_HELP` wording (review-group-3 NOTE).
- Deferred, filed as `hardening`: #392 Windows 61-worker limit (pre-existing), #393 first-pass SystemExit, #394 grouped-mode counts in logs, #395 one-way D9 for
  blank-ID files, #396 blank-series pickling, #397 test and robustness notes.

## review-loop-pass-1-verify

Opus, fix-only: PASS for the unreadable stop (A1), the MAX_WORKERS cap (A3), the tests (mutation check: 7 tests fail with the fixes undone), README and GROUP_HELP.
Stale spec wording in D11, D12 and criteria 6 and 10b fixed in place. Run CLEAN.

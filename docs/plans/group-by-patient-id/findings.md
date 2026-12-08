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

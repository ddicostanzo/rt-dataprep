# Plan review: path-component-v2 (2026-12-29)

Fresh-context reviewer; scope, developer-experience and engineering lenses. Design skipped: no UI.

| # | Task | Finding | Severity | Edit made |
|---|---|---|---|---|
| 1 | 02, 03 | convert's own blank-ID test would treat a malformed blank ID as real and place it with the wrong patient | BLOCKING | convert.py and test_series.py added; new criterion; spec D3 and criterion 5 |
| 2 | 03 | test_convert.py, test_series.py and pool_workers.py also hold old names; one injected failure would silently stop firing | BLOCKING | files and test approach extended; new criterion |
| 3 | 03 | A real file can reach `PATIENT_ID_EMPTY` (VR OB, only NULs) | WARNING | spec D6 and criterion 6; task criterion |
| 4 | 03 | Counts in the refusal row were not specified | WARNING | counts stated in spec and task criterion |
| 5 | 04 | README patient paths outside the example trees | WARNING | criterion widened |
| 6 | 03 | Collision criteria could be read as contradictory | WARNING | the one reversed test named; the others switch IDs |
| 7 | 03 | findings.md not in the file list | NOTE | added |

Re-review: all seven edits resolve their findings; no BLOCKING. Two WARNINGs, both applied as task-03 criteria:

- Negative assertions and planted folders that keep the old name would pass without checking anything.
- A copy failure keyed on a folder name could stop firing when its ID gains leading spaces.

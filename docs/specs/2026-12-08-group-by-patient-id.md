# organize --group-by-patient-id: accept exports that are not one folder per patient

**Date:** 2026-12-08 · **Branch:** `feat/group-by-patient-id` · **Status:** REVIEWED (stress-test rounds 1-3 applied; advisor step skipped: no advisor tool in this session)
**Companion:** rt-pipeline `docs/specs/2026-12-08-import-mim.md` (branch `feat/mim-export-provenance`), which turns this
mode on for MIM-sourced exports.

## Background

The owner wants research cohorts from MimVnaRetrieval (MIM Assistant pulls imaging from the VNA and copies chosen
series into a MIM location) to flow into rt-pipeline's prep half. On 2026-12-08 the owner verified that MIM Assistant's
`POST /transfer` can COPY into a MIM **folder** location (an "Alternate Patient List", API type `FOLDER`) once MIM's
service account can write the folder. What lands there is MIM's archive layout:

```
root folder > one month folder named <YYYY-MM>__Studies > one folder per study > one DICOM file per instance, named by its SOPInstanceUID
```

A month folder holds every patient whose study falls in that month. `organize` treats each top-level folder as one
patient and refuses a folder with more than one PatientID (`REASON_MIXED_IDS`), so a MIM folder export is refused as a
whole. Considered and rejected earlier in the session: a regroup step inside MimVnaRetrieval (C#, couples the repos)
and a regroup step inside rt-pipeline (bash; duplicates header reading rt-dataprep already does).

## Problem

A researcher (the owner, a physicist) with a MIM folder export cannot run `organize` on it. They would have to sort
thousands of files into per-patient folders by hand or by an ad-hoc script, which is where a file gets filed under the
wrong patient.

## Constraints

- **Safety class.** Research software; outputs feed ML training sets, not treatment. The silent failure that matters
  is a file filed under the wrong patient, or a patient published short (missing slices) with no signal. Never guess an
  owner: a file is placed only under the PatientID in its own header, and anything that could hide a patient's file
  stops the run.
- **PHI.** No new place where PHI lands. Output folders and `organize_report.csv` carry the sanitized PatientID exactly
  as today. Log lines and exception messages carry counts and fixed `REASON_` constants only, never a PatientID,
  folder name, file name or path (profile compliance rule `phi`). Source trees are only read (profile `data-safety`).
- **Compatibility.** Default off. Without the flag, organize's behavior, report and log lines are unchanged.
- No FHIR surface. No audit requirement beyond the existing report.

## Decisions (owner, 2026-12-08)

- D1 Shape: an opt-in flag on `organize`, `--group-by-patient-id` (Python API keyword `group_by_patient_id=False`),
  not a separate command and not auto-detection. Auto-detection would remove the mixed-ID safety refusal silently.
- D2 Unit of work: one PatientID (the exact, non-blank header string) instead of one top-level folder. Every DICOM file
  under SRC, at any depth **including files directly in SRC**, joins the unit of its PatientID. A unit is (sanitized
  name, sorted path list); units are processed in order of the exact PatientID string, which fixes report row order and
  which of two colliding names claims first.
- D3 Blank PatientID (missing, `None` or whitespace): the file is **not copied**; it is counted.
- D4 Unreadable header (DICOM preamble, the header read fails with a pydicom-origin error): **amended 2026-12-08 (PR
  review)**: the first pass still counts it in the first-pass log line, then the run **stops** before any patient is
  copied with `REASON_FIRST_PASS_UNREADABLE` (empty report written, lock and staging cleaned). Was: not copied, counted,
  run goes on. Reason: such a file names no patient, so it could be a missing slice of any of them, and count-only broke
  the safety rule above (a patient published short with no sign on its row).
- D5 Zip archives under SRC are **not opened** in grouped mode; each is counted in the existing zips-skipped count.
- D6 Merge: standard /dev auto-merge after one clean review round (owner's choice, reconfirmed after review flagged the
  MimVnaRetrieval selection-code rule).
- D7 (review S1) A file that cannot be read at all in the first pass (OSError on the preamble check or the header read:
  permission denied, vanished, I/O error), like an unlistable folder, **stops the run** before any patient is copied,
  with a fixed reason. A file that reads but is not valid DICOM stays D4.
- D8 (review S2) The split-series guard (#71) is kept: the first pass keeps the (SOPInstanceUID, SeriesInstanceUID)
  pairs of blank-ID files; a unit holding a series that also has blank-ID slices not already present in the unit (the
  same "already present" rule as today, organize.py `_read_folder`) is refused `REASON_SPLIT_SERIES`. **Extended (#404)**:
  files whose PatientID the path contract refuses count like blank-ID files here; they stay in their own refused unit.
- D9 (review C1) Second read: task A re-reads the unit's headers in full. If any file now has a blank PatientID or a
  different PatientID than in the first pass, the unit is **refused** with a new fixed reason (source changed during
  the run); the run goes on.
- D10 (review round 2, N1) A file whose tag-limited first read succeeded but whose full header read in task A fails
  (pydicom-origin, e.g. a corrupt late tag) refuses its unit with its own fixed reason ("a header is unreadable on the
  full read"), distinct from D9's. Nothing is dropped silently.
- D11 (review round 2, N3) First-pass worker count: under `'auto'` (the CLI default) the first pass uses
  `min(usable_cpus(), MAX_WORKERS)` processes (A3; it holds only small tag reads, so `run_auto`'s memory probe is not needed); an explicit
  `--workers N` is used as given. The per-patient phase keeps `run_auto` as today.
- D12 (review round 2, N2) I/O versus unreadable, in grouped mode: an OSError raised while listing a folder, opening a
  file, or reading its preamble is **I/O** (D7 in the first pass; `REASON_IO_ERROR` row in task A/B). Any exception
  raised inside `dcmread` or a tag value access (including OSError subclasses or EOFError pydicom raises on truncated
  data) is **pydicom-origin**: D4 in the first pass, D10 in task A. Because `read_header_core` maps every failure to
  `OSError(REASON_UNREADABLE)`, grouped mode opens the file itself before handing it to pydicom (or `dicom_io` gains a
  distinct I/O exception) so the two can be told apart; plain organize's behaviour is unchanged. A disk error raised
  inside `dcmread` after the file opened cannot be told from bad DICOM, so it counts as unreadable (D4) and, since
  amendment A1, stops the run with the unreadable-header reason.

## Approach

Chosen: a grouping first pass in front of the existing per-patient pipeline.

1. Root checks first (OUT inside SRC; SRC inside OUT under `--overwrite`), then lock and staging as today.
2. First pass: walk SRC (hidden folders skipped, as `_walk`; an unlistable folder stops the run, D7). Classify each
   file by preamble. Read `PatientID`, `SOPInstanceUID` and `SeriesInstanceUID` of each DICOM file with a
   tag-limited read (`specific_tags`, not the full `read_header_core`), with pydicom quiet for the whole access.
   Work is spread over the pool in batches of files (MIM has few, very large month folders, so per-folder batches
   would not parallelise). Worker count per D11. An I/O error (D12) in the first pass, including the
   `REASON_IO_ERROR` row `_worker` makes from an OSError, becomes the D7 stop; a `pool.Failed`/`Stop` in the first
   pass aborts with the report (empty) written, lock and staging cleaned up.
3. Build units (D2), the blank-series set (D8) and the counts (blank, unreadable, zips skipped).
4. Hand each unit to task A in place of a folder. Task A, task B, `_failure_row`, `_worker`, `handle` and the test
   seams take a unit (name + paths) in grouped mode; refusals are named from the unit's sanitized PatientID, never a
   folder name. Grouping (`_group`), claim/skip/recover/publish and the report are unchanged.
5. Summary: the existing summary line is unchanged; grouped mode adds one more line with the blank-ID, unreadable and
   (first-pass) I/O counts. First-pass zips are added to the zips-skipped slot.
6. CLI: `--group-by-patient-id` on `organize`; the new stop reasons are ValueError reasons on the CLI's fixed-message
   list (`__main__.py`), so the CLI prints the fixed reason, not "unexpected error". The `src` help text and README say
   what the flag accepts.

Rejected: a separate `regroup` command (every file copied twice); auto-detect (silent loss of a refusal); keeping the
first-pass datasets for task A (memory and pickling cost for large trees).

## Acceptance criteria

1. Without `--group-by-patient-id` the existing test suite passes unchanged; `organize_report.csv` is byte-identical
   and log lines match except for timing values, for the existing fixtures.
2. `rt-dataprep organize --group-by-patient-id SRC OUT` and `organize(src, out, group_by_patient_id=True)` exist; the
   flag appears in `organize --help`.
3. Equivalence: for a synthetic MIM-layout tree (two month folders; study folders mixing two synthetic patients; one
   patient spread over both months; one patient with RTPLAN/RTSTRUCT/RTDOSE + CT and one imaging-only; no blank-ID,
   unreadable or duplicate files), grouped organize produces the same `<patient>/plan_<n>/` and `misc_files/` file
   sets (by SOPInstanceUID) and the same report rows (compared as a set) as plain organize on the same files
   pre-sorted into one folder per patient, named by PatientID.
4. A DICOM file directly in SRC (not in a sub-folder) is organized under its patient.
5. A file with a missing or blank PatientID is not copied anywhere under OUT; the grouped summary line reports its
   count.
6. A file with the DICOM preamble whose header read fails (pydicom-origin) is not copied; the first-pass line reports
   its count and the run stops with `REASON_FIRST_PASS_UNREADABLE` (A1).
7. A zip under SRC is not opened; nothing from it appears under OUT; it is counted in the zips-skipped count.
8. A file that raises OSError in the first pass, or a folder that cannot be listed, stops the run before any patient
   is copied: no patient folder is published, the CLI prints the fixed reason and exits non-zero, the lock and staging
   are cleaned up.
9. A series with some blank-ID slices and the rest under one patient: that patient is refused `REASON_SPLIT_SERIES`.
10. A file changed between the two reads (blank or another PatientID on the second read): that patient is refused
    with the D9 reason; other patients are organized (test via the `_read_fn` seam or by changing a file between
    passes). A file whose first read succeeds but whose full header read fails (synthetic file with a corrupt late
    tag whose value fails conversion, so only the full read's convert-every-value step fails; a truncated header would
    fail the first pass too — confirm the fixture against pydicom when writing the test): that patient is refused with
    the D10 reason, not the D9 one.
10a. A truncated file whose bytes after the preamble end inside the header counts as unreadable (D4/D12), not as an
    I/O stop; an OSError injected at file open or preamble read (test seam) is an I/O stop (D7) in the first pass and
    a `REASON_IO_ERROR` row in task A.
10b. Under `--workers auto` the first pass runs on `min(usable_cpus(), MAX_WORKERS)` processes (A3; test via the pool seam).
11. Two distinct PatientIDs whose sanitized names collide (case-insensitively) produce one organized folder and one
    `REASON_NAME_CLAIMED` refusal, never a merged folder; the PatientID that sorts first claims the name.
12. Reruns: without `--overwrite` an existing patient folder is skipped (`REASON_EXISTS`); with `--overwrite` it is
    replaced, as for plain organize. Output is identical for `--workers 1`, `--workers 2` and `--workers auto`.
13. The OUT-inside-SRC refusal (`REASON_OUTSIDE_SRC`) and the SRC-inside-OUT refusal under `--overwrite` apply in
    grouped mode.
14. No synthetic PatientID, folder name or file name appears in any captured log record or exception message, asserted
    over grouped runs that together hit criteria 5–13.
15. The source tree is unchanged after a grouped run (file list and content hashes compared before and after).

## Failure handling

| Case | Result |
| --- | --- |
| Blank PatientID | not copied, counted (first-pass line) |
| Unreadable header in the first pass (amended D4) | counted in the first-pass line, then the run stops before copying, `REASON_FIRST_PASS_UNREADABLE`, report written, lock/staging cleaned |
| Folder link under SRC (not inside a hidden folder) | run stops before copying, `REASON_FIRST_PASS_LINK` (amendment A2) |
| Zip | not opened, counted as skipped |
| Unlistable folder, or OSError on a file in the first pass | run stops before copying, fixed reason, report written, lock/staging cleaned |
| Split series (blank-ID slices of a patient's series) | that patient refused `REASON_SPLIT_SERIES` |
| File changed between the two reads | that patient refused (D9 reason), run goes on |
| Header unreadable only on the full read | that patient refused (D10 reason), run goes on |
| Name collision after sanitizing | later patient refused `REASON_NAME_CLAIMED` |
| OSError reading or copying one patient in task A/B | that patient's `REASON_IO_ERROR` row, run goes on (existing) |
| Unexpected error | `OrganizeAborted` with the report written (existing) |

## Guardrails (vault)

- [[pydicom-validates-lazily-on-first-tag-access]]: the first pass keeps pydicom quiet for the whole access, not only
  `dcmread`.
- [[tell-a-pydicom-missing-tag-from-our-own-bug]]: only pydicom-origin read errors count as "unreadable" (D4); OSError
  stops the run (D7); our own bugs reach the abort path.
- [[pydicom-empty-values-read-back-as-none-or-stripped]]: a blank PatientID may read back as `None` or `''`; both are
  "blank" (D3).
- [[overwrite-swap-must-check-input-inside-output]]: the root checks run before the first pass.
- [[third-party-loader-errors-and-warnings-embed-phi-paths]]: no third-party message text reaches a log line.

## Delivery

Merged to `main` before the rt-pipeline companion, which calls the flag. Validated on the owner's phantom export
(a QA phantom series in a MIM test folder) before any patient cohort.

## Amendments (owner, 2026-12-08, after the PR review round)

- A1: D4 amended as above: an unreadable header stops the grouped run. Criteria that said an unreadable file is counted
  and the run goes on now read: it is counted in the first-pass line and the run stops with `REASON_FIRST_PASS_UNREADABLE`.
  This also covers a file cut off in the first pass and finished later (the reverse of D9), and a file with a blank
  PatientID and no UIDs (counted as unreadable).
- A2: a folder link (symlink or junction) under SRC stops the run with `REASON_FIRST_PASS_LINK`, a D7-class stop; a
  link inside a hidden folder is skipped with that folder. Added by the review-group-1 fix (a link the walk does not
  enter would drop that folder's patients uncounted).
- A3: under `--workers auto` the first pass runs `min(usable_cpus(), pool.MAX_WORKERS)` processes (D11 capped like
  every other worker count).

## Deferred

- Grouping key beyond PatientID (IssuerOfPatientID): out of scope; matches today's per-folder rule.
- Copying blank-ID or unreadable files to an `_unassigned/` folder.

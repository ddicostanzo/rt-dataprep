# organize: patient folders named by the shared path-component contract, version 2

**Date:** 2026-12-29 · **Branch:** `feat/path-component-v2` · **Status:** REVIEWED (owner approved all decisions on 2026-12-29)
**Tracking issue:** rt-warehouse #20. **Contract:** rt-warehouse `bb201e7`, `packages/contracts/README.md`, "Path components".

## Background

DICOM_Transporter and rt-dataprep each turn a PatientID into a folder name with their own copy of one rule, and the copies
have drifted, so one patient can get two names. rt-warehouse now owns one rule (version 2, 73 vectors) and each tool
vendors it unchanged. This change is the rt-dataprep half. DICOM_Transporter is separate work.

## Problem

`dicom_io.sanitize_path_component` maps different IDs to one name: `SYNTHETIC/1` and `SYNTHETIC_1`, or two IDs that share
their first 64 characters. Within one run the second patient is then refused; in a later run it is skipped as existing, or
replaces the first under `--overwrite`. It also sends an ID with nothing usable to a folder
named `UNKNOWN`. A PatientID holding `\` is worse: pydicom returns a `MultiValue`, and `str()` of it is Python list text,
so the folder name is built from brackets and quotes.

## Constraints

- **Safety class.** Research software; outputs feed ML training sets, not treatment. The silent failures that matter are
  two patients in one folder, and one patient under two names (in both train and test).
- **PHI.** No new place where PHI lands. The folder name is PHI even with a hash suffix. Logs and exceptions carry counts,
  fixed reasons and class names only. Source trees are only read.
- **Compatibility.** Output folder names change (see "Effect on existing outputs"). No new dependency. No FHIR surface.

## Decisions

"Agent default" marks a call proposed while the owner was away; the owner approved them all on 2026-12-29.

- **D1** (issue #20) `path_component.py` is copied byte for byte to `src/rt_dataprep/path_component.py`, and the vectors to
  `tests/vectors/path_component.json`. The source commit is recorded in the conformance test, which also pins the SHA-256
  of both files, so a local edit fails. The repository has no `.gitattributes` and Git for Windows checks text out as CRLF,
  so a new `.gitattributes` marks exactly these two files `-text`.
- **D2** (issue #20) `patient_folder_name` names every patient folder, in plain and grouped mode.
- **D3** (contract, "Input contract") A PatientID is converted to text in one helper in `dicom_io`: `None` is no PatientID
  (blank); a `MultiValue` is rejoined with `\`; `bytes` (a malformed VR) is decoded as ASCII with `surrogateescape`, so a
  plain ID keeps its true text and anything else is refused by the contract as `PATIENT_ID_INVALID`; any other value is
  `str()`. The `bytes` rule is an agent default. Every place in organize that groups, compares or names by PatientID, and
  convert's blank-ID test, uses the helper. If convert kept its own test, a malformed blank ID that organize now copies to
  `misc_files` would count as a real ID there and be placed in a plan of the folder's patient.
- **D3a** (added in review, kept by the owner on 2026-12-29; part of the contract since version 3, rt-warehouse `13220f9`) An ID holding U+FFFD is refused as `PATIENT_ID_INVALID`.
  pydicom puts that character in place of most bytes that are invalid in the declared character set, so two different IDs can
  become one text, and grouped mode then filed both patients as one with no warning. Version 2 of the contract named such an
  ID, so this was a local rule in `patient_id_text` until version 3 was vendored.
- **D3b** (#404) `patient_id_text` adds U+FFFD, so the contract refuses the ID, in the two cases where pydicom loses the
  difference between two IDs with no mark. (1) VR `SQ`: a value that is not a sequence reads as an empty one. (2) An escape
  character left in the text: after an ISO 2022 escape, invalid bytes are decoded with the first character set. For ISO 2022
  IR 58 the escape also stays in a valid ID, and the text does not show which it was, so every ID with an IR 58 escape is
  refused.
- **D4** (agent default) An ID the contract refuses makes a `refused` row whose reason is exactly the contract's code
  (`PATIENT_ID_EMPTY` or `PATIENT_ID_INVALID`). Nothing is written for that patient and the run goes on. The row's
  `patient` cell is the source folder label in plain mode, as for other refusals without a usable ID, and empty in grouped
  mode, where there is no safe label. `PatientIdRefused` is caught where the name is made: escaping, it would stop the run.
  In grouped mode the unit is refused before its full read, so its code wins over any later reason. An empty name never
  reaches a path join, the name claim or the replaced/kept count.
- **D5** (agent default) Rows named from a **source folder** keep `sanitize_path_component`: no single PatientID could be
  read, or, in plain mode, the patient failed with an I/O or internal error. That text is a report label; no folder is
  created from it. The contract covers patient IDs only, and issue #20 asks for no other behavior change.
- **D6** (agent default) What counts as a blank PatientID is unchanged: missing, empty or only whitespace, tabs included.
  The contract alone would give a tab-only ID a folder; here it stays "no PatientID", which is the stricter outcome. NUL is not
  whitespace here: an ID of only NULs, possible only with a malformed VR, is refused as `PATIENT_ID_EMPTY`.
- **D7** (owner, 2026-12-29) Existing outputs are regenerated into new, empty organized, converted and
  preprocessed roots, followed by a new manifest and split. No migration code.
- **D8** (owner, 2026-12-29) IDs that differ only in case or in a replaced character become separate patients with no
  warning. The README says so.

## Effect on existing outputs

- An ID gains `-` plus 8 hex digits when it has an uppercase letter or a replaced character, is longer than 64 characters,
  starts with `.` or `-`, ends with `.`, is a reserved Windows name, or already looks suffixed. Lowercase or digit-only IDs
  made of safe characters keep their name.
- Organizing, converting or preprocessing into an old root, even with `--overwrite`, would leave a patient there under both names. A manifest would list the patient twice,
  and a split could put one copy in train and the other in test.
- `split` orders patients by a hash of the folder name, so **the same seed gives a different train/val/test assignment**
  after regeneration. `--external` compares folder names, so checking a new manifest against an old one finds no overlap
  for a renamed patient and gives no warning. Every root in a comparison must be regenerated with the same rule version.

- IDs that differ only in case or in a replaced character were refused as a name collision, which also flagged one person
  entered under two spellings. They are now two patients with no warning, as the contract intends. Such spellings must be
  reconciled before organizing, or one person can be in both train and test.

## Approaches rejected

- Migrate in place: the old name has lost characters, so it needs the headers reread, and reports, manifests, splits and
  converted trees rewritten.
- Refuse when the old-rule name exists in the output root: `syn/1` has the old name `syn_1`, which is also the correct
  new name of the ID `syn_1`, so valid runs would be refused depending on order.
- Import the rule from rt-warehouse: couples the repositories; the contract says to vendor.

## Acceptance criteria

1. The vendored module and vectors are byte-identical to rt-warehouse `bb201e7`.
2. All 73 vectors pass through the vendored copy with exact matches, the versions agree, and a failure names the case
   only, never its input.
3. In plain and grouped mode the output folder and the report's `patient` cell equal `patient_folder_name(id)`
   (rows covered by D5 excepted).
4. In grouped mode, two IDs that differ only in case, or only in a replaced character, are organized into two folders.
   Two that differ only in padding still collide: within one run the later one is refused with `REASON_NAME_CLAIMED`, never merged.
5. A PatientID stored as `A\B` gives the folder of the text `A\B` in both modes. A missing or `None` PatientID is
   blank in both modes, never the text `None`, and convert never places its series. A `bytes` ID of plain ASCII gives the folder of that text.
6. A refused ID gives one `refused` row with the contract's code, no folder of any name, and later
   patients are organized, in both modes with one and two workers. With `overwrite=True` it is never counted as `kept`.
   Both codes are tested with real files: a non-ASCII `bytes` ID and a NUL-only `bytes` ID. The row's plan and misc counts
   are 0; unreadable is the folder's real count in plain mode and 0 in grouped mode.
7. A blank PatientID, and a refusal row named from a source folder, behave as before.
8. No log line or exception holds an ID, a folder name or a path, refused IDs included.
9. The check that the target resolves inside the output root still runs and still stops the run; its
   test patches the function that now makes the name.
10. The README states the new rule, the refusal codes, the new-root instruction the effect on splits and `--external`,
    and the end of the spelling-collision warning. Its 0.5.0 advice, grouped collision text and example trees match the rule.
11. No existing test is deleted, skipped or loosened. Expected names are updated to exact new names. Tests that relied on
    two IDs colliding through sanitizing keep their collision coverage with IDs that still collide, and state their
    precondition with `patient_folder_name`. The case-only collision test is reversed on purpose (criterion 4); the
    case-insensitive claim check keeps a test through a stubbed name function.

## Failure handling

- `PatientIdRefused`: a per-patient row (D4). `TypeError` from the contract is our bug and is not turned into a refusal.
- A 32-bit suffix can still collide in theory; within one run the existing case-insensitive claim check
  refuses the later patient; across runs it is skipped or replaced, as any collision is today.

## Delivery

One PR to rt-dataprep `main`. The repository has no changelog, so the PR body and README carry the behavior change. A
version bump is a separate PR, as CONTRIBUTING requires. Real-patient runs are the owner's.

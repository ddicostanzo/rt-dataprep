# Real-cohort checks for #283, #293, #303, #342 (2026-12-04)

Branch `task/cohort-checks`. One script, `scripts/cohort_checks.py`, reads a converted tree and prints **aggregate numbers
only**. It runs on OSC. Every OSC command is shown verbatim to the owner and approved first (see the global CLAUDE.md, OSC).

## Guardrails
- **PHI.** Output is counts, fractions, quantiles and angle histograms, nothing else.
  - Never: a folder name, patient ID, UID, date, path, or a per-plan line.
  - Per-plan errors are counted by exception type. Third-party reads run silenced (`dicom_io.quiet_call`/`_pydicom_quiet` or
    `warnings`/logging off), so no warning or traceback carries a path.
  - The script catches every exception per plan and exits 0. A crash would print a traceback with a path.
  - The job's **stderr is never read back**, only stdout.
  - A test checks that **stdout and stderr** hold no folder name or UID, using a tree that includes one corrupt file.
- **Commit gate.** At most 5 staged files per commit.
- **Read-only.** The script writes nothing but stdout.

## T0: Pick the cohort (owner-approved OSC commands, count-only)
- [ ] Count only, never list names. Per candidate root under `/fs/ess/PDE0122/`, count `plan.parquet`, `beam_mu.nii.gz`,
  `fluence_mu.nii.gz`, `dwell.parquet` and `dose.nii.gz` files with `find … -name X | wc -l`.
- [ ] Read the root's version (the `--version` the run used, if logged, or the tree's dated folder name). The tree may predate
  #354's BEAM-dose rules. Note it.
- [ ] Size T2's time limit from the plan count.

## T1: scripts/cohort_checks.py
`python scripts/cohort_checks.py CONVERTED_ROOT` prints four sections. A plan whose files don't match the expected schema
(columns missing, shapes off) is counted as skipped, by reason, and never crashes the run.

- [ ] **#342 collimator.** Uses `plan.parquet`, at each beam's first control point.
  - A histogram of `collimator_angle` in 10° bins.
  - The count and share of beams within ±10° of 90 or 270.
- [ ] **#283 dose inside beam_mu.** For each plan with both `dose.nii.gz` and `beam_mu.nii.gz`:
  - Compute the fraction of voxels with dose ≥ 50 % of the plan max where `beam_mu > 0`.
  - Print n, the minimum, the 5th, 50th and 95th percentiles, and the count below 0.95.
- [ ] **#293 fluence.** For each slice k of `fluence_mu.nii.gz`, in `plan.parquet` beam order:
  - `ratio_k = sum(fluence[k]) * 1 mm² / Σ_cp (mu_cp * open_area_cp)`.
  - The open area comes independently from `plan.parquet`'s `leaf_position_boundaries`, `mlc_positions` and `jaw_*` columns,
    which v0.4.0 already writes. Each pair's open length is clipped to the jaws; the jaws alone count when there's no MLC.
  - Control-point MU weights are split half to each neighbor, as in the README's `beam_mu` rule.
  - Print the ratio quantiles and the count outside 0.99–1.01.
- [ ] **#303 dwell.** `REASON_DWELL` is a log line, not a report row. The tree shows its effect, though: an HDR/PDR plan with
  no `dwell.parquet`.
  - Count the brachy plans by `BrachyTreatmentType`, taken from the RTPLAN row's `dicom` keys in `series.json`. If T0 shows
    that key is absent, count `dwell.parquet` files only and say so.
  - Count the plans that have `dwell.parquet`, the PDR ones, and the ones whose channel times sum to 0.
- [ ] **Tests** (`tests/test_cohort_checks.py`), on a tree converted by the existing `test_convert` helpers:
  - **Photon plan, dose inside the field.** The dose is confined to the field, not `dose_spec`'s full-grid fill, so the
    fraction is 1.0 and the ratio is 1 ± 1e-6.
  - **Second plan, dose shifted out of the field.** Its fraction is low, which proves the check can fail.
  - **One corrupt `beam_mu.nii.gz`.** It is counted as skipped, and the script exits 0.
  - **No identifiers.** Neither stdout nor stderr contains a folder name or UID.

## T2: Run on OSC (owner-approved)
- [ ] Update the OSC checkout: `git pull` on the cluster copy. The exact command is shown for approval.
- [ ] One **blocking** `srun -A PDE0122 -c 1 --mem=8G -t <from T0>` that runs the script with stderr sent to `/dev/null`.
  Its stdout comes straight back, so a single approval covers both the run and the read.

## T3: Report (owner decides)
- [ ] Show the numbers to the owner in the session first.
- [ ] Owner decisions:
  - **Pass thresholds.** Proposed: dose fraction ≥ 0.95 in every plan; fluence ratio within 0.99–1.01; #342 done if under
    5 % of beams are near 90/270.
  - **Posting.** The repo is public, so posting aggregate numbers on the issues is publication. Ask with the exact text.
  - **Closing.** #283 and #303 are `safety-pin`. #293 (the TPS visual comparison) and #303 (TG-43) keep deferred parts, so they
    stay open with those parts.

## Deferred
- #303's TG-43 point-dose comparison needs the source model's TG-43 data.
- #293's visual comparison against the TPS needs TPS exports; the owner does it by hand.

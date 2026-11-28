# Spec: reshape centered on the isocenter, dwells, a target ROI or the dose (#372)

## Problem

`--reshape` crops or pads symmetrically about the image-matrix center (`crop_or_pad`, torchio's ceil/floor split).
Published dose-prediction work centers its grid on the target, the dose-weighted centroid (OpenKBP) or the dwell
positions (Moore 2024, brachy). So rt-pipeline's dose profiles reshape to a large grid with `--allow-crop` and recrop
downstream around the isocenter or dwell indices. A tight image-centered cube can lose the applicator or the target
(rt-pipeline `docs/research/rt-preprocessing-defaults.md`: "one setting is missing and lossy: crop centering").

## Behavior

- `PreprocessSteps.reshape_center: str = 'image'`, one of `image`, `isocenter`, `dwells`, `roi`, `dose`.
  `PreprocessSteps.reshape_roi: tuple = ()`, ROI names tried in order.
  CLI: `--reshape-center {image,isocenter,dwells,roi,dose}` (default `image`) and `--reshape-roi NAME [NAME ...]`.
- Two new constants. `REASON_RESHAPE_CENTER` (a `ValueError` raised by `preprocess()` before any output is written,
  and listed among `__main__`'s known refusals): an unknown mode, a center other than `image` without `reshape`, `roi`
  with no names, or names with a mode other than `roi`. `REASON_NO_CENTER` (a `CaseRefused`, one plan, report only):
  see "No usable center" below.
- CLI: `--reshape-center` uses argparse `choices` (an unknown mode is exit 2). `--reshape-center` other than `image`
  without `--reshape`, `--reshape-roi` without `--reshape-center roi`, and `--reshape-center roi` without
  `--reshape-roi` are `parser.error` (exit 2), as the existing "requires its step flag" checks are.
  `--reshape-roi` is `nargs='+'`, so examples and tests put `CONVERTED OUT` before it.
- `image` is today's behavior, byte for byte.
- **The center**, a physical point (x, y, z) in mm, computed per plan folder from its native inputs, before the CT is processed:
  All plan-table coordinates are already in the CT's physical frame (convert indexes them on the CT,
  `plan_table.py:181`, `ion_plan_table.py:166`, `dwell_table.py:168`). The center is computed after `check_rows` and
  before the row loop of `preprocess_plan`; every source it reads is a row of the same folder.
  - `isocenter`: the unweighted mean of the distinct `(isocenter_x, isocenter_y, isocenter_z)` rows of the folder's
    `plan.parquet` and/or `ion_plan.parquet` (pooled when both exist).
  - `dwells`: the unweighted mean of the `(position_x, position_y, position_z)` rows of `dwell.parquet` with
    `dwell_weight > 0` (active dwells only), each row once.
  - `roi`: for each name in `reshape_roi` in order, an exact `roi_name` match on a mask row wins, else the first
    case-insensitive match in series.json order; the first name that matches decides. The center is the physical
    mean of that mask's nonzero voxels.
  - `dose`: sum(dose · position) / sum(dose) over every voxel of the folder's one dose file.
- **Placement**: the center is mapped onto the grid entering reshape (the CT after every earlier step) with
  `TransformPhysicalPointToContinuousIndex` and rounded per axis with `floor(x + 0.5)` to voxel `c`. The reshape then
  takes, per axis, the `new_shape` voxels from `c - N // 2` to `c - N // 2 + N - 1`, padding with the existing pad
  value wherever that range runs past the image. So voxel `c` lands at output index `N // 2`.
- `image` does not use this formula: it keeps calling today's `crop_or_pad` unchanged, so its output stays
  byte-identical (the new formula would break ties differently from torchio's ceil/floor split).
- The three `crop_or_pad` callers: `process_ct` (planning CT: the centered placement when the mode is not `image`),
  `image_fov_mask` (takes the same center as an argument, so the CT's FOV mask is placed like the CT), and the study
  path through `preprocess_series` (always the image center).
- Everything that follows the CT grid follows it as now: dose, masks, beams and registered series are resampled onto
  the final CT; plan tables' `isocenter_i/j/k` / `position_i/j/k` index the final CT; `check_crop` / `--allow-crop` /
  `retained` judge against the shifted grid.
- The output name stays `reshape_` for every mode: one run uses one mode, so a different mode goes to a different
  output root. The README says so.
- **No usable center → the plan is refused** with `REASON_NO_CENTER`: the table the mode needs is absent,
  corrupt or not its schema (a file-system error reading it fails the patient with `REASON_IO_ERROR`, as for every
  other input; #376); the mask or dose it needs is absent (an unreadable mask or dose keeps today's
  `REASON_FILE_UNREADABLE` from `read_image`); it has no rows; `dwells` has no active dwell (`dwell_weight > 0`); no name
  matches; the matched mask is empty; the dose sums to zero; the center is not finite; or the reshape range
  (`c - N // 2` … `c - N // 2 + N - 1`) misses the image on some axis, so no CT voxel would be kept. The center is
  computed before `out_dir.mkdir()` (next to `too_small`), so a refusal writes nothing.
- **Study folders** (`study_<n>/`, no plan) always use the image center, whatever the mode.
- No new provenance: the existing plan-table indices show where the isocenter and dwells land; recording the
  roi/dose center is deferred.

## Acceptance

1. `image` (default) output is identical to main's for the existing reshape tests (no test changes there).
2. `isocenter`: a synthetic plan whose isocenter lies off the image center: the output CT's voxel `N // 2` per axis
   is the voxel nearest the isocenter, and the output plan.parquet's `isocenter_i/j/k` are within 0.5 of `N // 2`.
   Two distinct isocenters → their mean; a repeated isocenter (many control points) counts once.
   A folder with both plan.parquet and ion_plan.parquet pools their isocenters.
3. `dwells`: same check with dwell.parquet's positions (mean of the active rows); a zero-weight dwell far from the
   others does not move the center.
4. `roi`: with names `('ptv_missing', 'PTV')` and a mask named `ptv`, the center is that mask's voxel centroid; with
   masks `PTV` and `ptv` both present, `PTV` wins; with no matching name the plan is refused with the reason, and the
   report row says so.
5. `dose`: a dose with all its weight in one off-center block centers on that block.
6. With `isocenter`, an off-center dose hot block and a mask block placed at the isocenter land at output index
   `N // 2` (the voxel nearest the isocenter) in the output dose and mask.
7. A center near the edge pads: the output keeps `new_shape`, and padded CT voxels carry the existing pad value.
8. No usable center → the plan is refused with `REASON_NO_CENTER` and no output folder: `isocenter` on a plan folder
   with no plan table; `dwells` with no dwell.parquet; `dwells` whose every dwell has weight 0; `dose` with an all-zero
   dose; an isocenter so far off the CT that the reshape range misses it.
8b. Fixtures that can fail: every mode's fixture puts its center at a different offset on each axis, on a CT with
   anisotropic spacing and a non-zero origin (so an x/z swap from numpy's (z, y, x) order, or a missed origin, moves
   the result), and each mode's test also asserts that its output differs from the `image` run.
9. A study folder in a run with `--reshape-center isocenter` is image-centered (same as `image`).
10. Validation: `reshape_center='roi'` with no names, a non-image center without `reshape`, and `--reshape-roi` without
    `roi` each refuse before output; the CLI help lists the modes.
11. With `--series-fov-mask` and an off-center isocenter that makes the reshape run past one edge of the CT, the CT's
    FOV mask is 1 exactly on the output voxels that come from the CT (`c - N // 2 + n` inside `[0, size)`) and 0 on the
    padded ones.
11b. A center exactly halfway between two voxels rounds up (`floor(x + 0.5)`).
12. README: the reshape row, the PreprocessSteps field table, the errors table and the CLI table gain the new options,
    with one line per mode on where its center comes from.

## Deferred

- Weighted means (meterset-weighted isocenters, time-weighted dwells; dwell time semantics are #303).
- Recording the roi/dose center (a `reshape_center_*` column or run config, #5).
- Matching ROIs by type or regex; the union of several matches.
- A dose-threshold variant of the dose centroid.
- Falling back to the image center instead of refusing.
- Centering study folders.
- The `dwells` filter trusts the sign of `dwell_weight`, unverified on real exports (#303; comment there when the PR opens).
- An oblique CT direction is untested.
- Negative dose voxels in `dose` mode.

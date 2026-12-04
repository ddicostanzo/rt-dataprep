# Output-root lock: cluster-wide, one lock for convert and preprocess (#369, 2026-12-03)

Branch `fix/369-root-lock`. Lint with `uv run ruff check .` and test with `uv run pytest -q --tb=short`.

## Facts this plan rests on
- **Two-node test on OSC Ascend (2026-12-03).** The holder ran on the login node and the probes used `LOCK_EX|LOCK_NB` on `/fs/ess` (GPFS):

  | Probe from | flock | lockf |
  |---|---|---|
  | Second process, same node | refused (EAGAIN) | refused (EAGAIN) |
  | Compute node via `srun` | **granted** | refused (EAGAIN) |

  `/fs/scratch` is GPFS too, but wasn't probed. `/users/*` is nfs4 with `local_lock=none`, where the server arbitrates locks. Vault: `Patterns/hpc/gpfs-flock-is-node-local-use-lockf`.
- **POSIX record locks (`lockf`) behave differently:**
  - They're per process: a process never conflicts with its own lock.
  - Closing any fd on the file in the holding process releases the lock.
  - The file must be open for writing.
  - A contended lock raises EAGAIN or EACCES.
- **Nothing in the parent closes the lock fd early.** Every root scan in `src/` (`organize`, `convert`, `preprocess`) skips dot-names, so none of them opens the lock file during a run.

## Guardrails
- **PHI:** fixed REASON_ texts only. Test ids use the `SYNTHETIC` prefix.
- **Commit gate:**
  - At most 5 staged files per commit. Split by task.
  - No added line may hold a dotted name whose last part starts with `_`. Tests use the repo's `getattr(module, '_name')` idiom.
- **Red/green:** each new test must fail with its change reverted (except the `open`-refused test, which pins today's behavior against a regression). Check this by restoring the file from a copy, not with `git checkout`/`stash`. For T2: hold one stage's lock name and run the other stage.
- **Subprocess holder:**
  - One shared test helper starts `python -c` that opens the file with `'a'`, takes `lockf` `LOCK_EX`, prints `locked`, flushes, and sleeps.
  - The test reads that line before running the code under test. Always terminate and wait for the holder in a `finally`.
  - In the `test_cli` test, kill the holder before the "again" run.

## T1 — lock_root takes lockf
- [ ] `dicom_io.lock_root` opens `out_root/name` with mode `'a'` and takes `fcntl.lockf(handle, LOCK_EX | LOCK_NB)`.
  - An `OSError` with errno EAGAIN or EACCES **from the `lockf` call only** means "held": `ValueError(reason)`.
  - Any other `OSError`, and any `OSError` from `open()` (a `PermissionError` included, e.g. a lock file made by another user), returns `None`, as today (the caller warns and runs unlocked).
  - The docstrings of `lock_root` and of organize's lock helper say lockf/POSIX lock.
- [ ] Tests:
  - Lock holders in tests (`test_organize_zip.hold`, the two `test_cli` lock tests) hold `lockf` from a **subprocess**, since a process doesn't conflict with itself.
  - The unsupported-file-system test patches `fcntl.lockf`.
  - New: when `lockf` raises `PermissionError(EACCES)`, the result is `ValueError(REASON_LOCKED)`, not an unlocked run.
  - New: when `open` of the lock file raises `PermissionError`, the run goes ahead unlocked with `WARN_NO_LOCK`.
  - `test_the_lock_is_released_and_the_file_stays_after_a_run` (organize) probes the release from a subprocess, not by running organize again in the same process.

## T2 — convert and preprocess share one lock
- [ ] `convert.LOCK_NAME = '.stage.lock'` and `convert.REASON_LOCKED = 'another convert or preprocess run holds the output root lock'`. `preprocess.LOCK_NAME` and `preprocess.REASON_LOCKED` are those same objects (`conv.LOCK_NAME` and `conv.REASON_LOCKED`). organize keeps `.organize.lock`.
- [ ] Test: while preprocess's lock is held, convert on the same root is refused with that reason, and the reverse too. Extend the parametrized `test_cli` test.

## T3 — tests deferred from #368's review
- [ ] **Lock released after an abort.** After `ConvertAborted` (and after `PreprocessAborted`) in the test process, a subprocess takes the lock on the root with `lockf` `LOCK_NB`. The probe has to run in a subprocess: an in-process re-lock passes even when the lock wasn't released.
- [ ] **Failed second-folder copy.** With `shutil.copyfile` failing only for a `series_*` source (the destination is `_atomic`'s temp name; the report writer must not be affected) into a series' second folder (an `OSError` in `_place_series`), the patient's row is `refused` / `REASON_IO_ERROR`, and the root holds no partial or old folder.

## T4 — README
- [ ] Lines 141-144 and 611:
  - convert and preprocess share `.stage.lock`; organize uses `.organize.lock`.
  - The locks are POSIX record locks. On OSC `/fs/ess` (GPFS) they hold across nodes, as tested; `flock` did not.
  - On an NFS mount with `local_lock=posix` or `all`, or Lustre with `localflock`, a lock covers one node only, so start one job per output root there.

## Deferred
- Probing `/fs/scratch` directly. It's the same file-system type as `/fs/ess`.
- A still-running job of the old version holds `flock` on `.convert.lock` or `.preprocess.lock`, which a new-version run doesn't see. Let old jobs finish before upgrading.
- Leftover `.convert.lock` and `.preprocess.lock` files in existing roots. They're harmless empty files; delete them by hand if wanted.

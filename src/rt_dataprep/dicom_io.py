"""DICOM header reading and path sanitising. Nothing here puts a path, tag value or UID in a message, warning or log."""
import contextlib
import csv
import errno
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import NamedTuple

import pydicom
import SimpleITK as sitk
from pydicom.multival import MultiValue

REASON_UNREADABLE = 'DICOM header is unreadable'
REASON_HEADER_IO = 'DICOM file could not be opened or read'
REASON_INPUT_INSIDE_OUTPUT = 'with --overwrite, the input root must not be the output root or inside it'
ALLOCATION_FAILURE = re.compile(
    r'\b(?:failed to allocate\b[^\n]*\bmemory|cannot allocate memory|out of memory|'
    r'std::bad_alloc|bad allocation|memory allocation (?:has )?failed)\b', re.IGNORECASE)


def allocation_failure(exc):
    """Typed allocation errors, or recognized ITK/C++ RuntimeError wording. Never return or emit the original text."""
    if isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno == errno.ENOMEM):
        return True
    return isinstance(exc, RuntimeError) and ALLOCATION_FAILURE.search(str(exc)) is not None


READ_CHUNK = 1 << 20  # bytes per read of the failure re-read: a large file needs no extra memory


def read_failure(path):
    """After a SimpleITK failure: read `path` with plain Python to the end. A clean read or a vanished file returns (the caller refuses it); ENOMEM is MemoryError; any other OSError propagates."""
    failure = None
    try:
        with open(path, 'rb') as handle:
            while handle.read(READ_CHUNK):
                pass
    except OSError as exc:
        failure = exc
    if failure is None or failure.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EISDIR):  # gone, or no longer a file, since the listing
        return
    if allocation_failure(failure):  # raised here, after the except block: nothing chained
        raise MemoryError()
    raise failure


_ABSENT = (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)  # what Python 3.13's is_file/is_dir read as "not there"
_KINDS = {'file': stat.S_ISREG, 'dir': stat.S_ISDIR}


def entry_is(path, kind):
    """Python 3.13's path.is_file()/is_dir() ('file'/'dir') on every version: False for an absent entry, any other OSError (EACCES...) raised; 3.14 hides it."""
    is_kind = _KINDS[kind]
    try:
        return is_kind(path.stat().st_mode)
    except OSError as exc:
        if exc.errno in _ABSENT or getattr(exc, 'winerror', None) in (21, 123, 1921):
            return False
        raise
    except ValueError:  # an embedded NUL in the name
        return False


@contextlib.contextmanager
def _pydicom_quiet():
    """No validation, no warnings, no pydicom log records, for one read; all back as they were. Their text quotes values."""
    settings = pydicom.config.settings
    mode = settings.reading_validation_mode
    logger = logging.getLogger('pydicom')
    disabled = logger.disabled
    settings.reading_validation_mode = pydicom.config.IGNORE
    logger.disabled = True
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            yield
    finally:
        settings.reading_validation_mode = mode
        logger.disabled = disabled


class CaseRefused(Exception):
    """A case is refused for one fixed reason. str() is exactly the reason: no path, UID, date or tag value."""


@contextlib.contextmanager
def _fds_quiet():
    """fd 1 and 2 point at a temp file (discarded) for one block, then back. C++ writers (ITK, GDCM) bypass sys.stderr."""
    sys.stdout.flush()
    sys.stderr.flush()
    sink = tempfile.TemporaryFile()  # before the dups: a failure here leaks no fd
    saved = []  # filled one dup at a time: the finally closes whichever were made
    try:
        saved.append(os.dup(1))
        saved.append(os.dup(2))
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        yield
    finally:
        with contextlib.ExitStack() as restore:  # every step runs even when one raises (#85); callbacks run last-in first
            restore.callback(sink.close)
            for fd in saved:
                restore.callback(os.close, fd)
            if len(saved) == 2:  # both dups made: fd 1 and 2 may have been redirected
                restore.callback(os.dup2, saved[1], 2)
                restore.callback(os.dup2, saved[0], 1)
            sys.stdout.flush()  # buffered text must land in the sink, not in the restored fd
            sys.stderr.flush()


def quiet_call(fn, reason):
    """
    fn() with every output channel shut, for any third-party call that may name a path (pydicom, SimpleITK, DicomRTTool).

    Silenced and discarded, all restored afterwards: pydicom validation and log, Python warnings, every logger
    (logging.disable, global, so DicomRTTool's worker threads too), ITK warning display, fd 1 and 2, sys.stdout/stderr.

    Contract for the closure: it holds third-party access, value extraction and deliberate raises only. No arithmetic or
    logic of ours: a bug there would read as a per-case refusal, so it belongs outside, where a bug aborts the run (#40).
    Every Exception from fn becomes CaseRefused(reason), raised after the except block so nothing of the original is chained.
    Running out of memory is the machine's, not the case's: it becomes a bare MemoryError() instead (#47).
    Any other BaseException keeps its kind and loses its message, raised bare after the except block: SystemExit keeps an
    int or None code (else 1); a builtin kind whose constructor needs arguments, and any kind from another module (its
    constructor would run outside the quiet block), becomes KeyboardInterrupt().

    Not thread-safe: it swaps process-wide state (fd 1 and 2, logging.disable, warning filters), so parallel callers (#2)
    must be process-based or serialize it.
    """
    failed = out_of_memory = False
    interrupt = result = None
    prior_disable = logging.root.manager.disable
    shown = sitk.ProcessObject.GetGlobalWarningDisplay()
    with open(os.devnull, 'w') as sink:
        try:
            logging.disable(logging.CRITICAL)
            sitk.ProcessObject.SetGlobalWarningDisplay(False)
            with (_fds_quiet(), contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink),
                  warnings.catch_warnings(record=True), _pydicom_quiet()):
                warnings.simplefilter('always')
                try:
                    result = fn()
                except Exception as exc:  # no message, no traceback kept
                    failed = True
                    try:
                        out_of_memory = allocation_failure(exc)
                    except Exception:  # an exception whose str() fails is a refusal like any other
                        out_of_memory = False
                except BaseException as exc:  # interrupt or exit: keep the kind (and an exit code), drop the message
                    interrupt = type(exc), exc.code if isinstance(exc, SystemExit) else None
        finally:
            sitk.ProcessObject.SetGlobalWarningDisplay(shown)
            logging.disable(prior_disable)
    if interrupt:
        kind, code = interrupt
        if issubclass(kind, SystemExit):
            if code is None:
                raise SystemExit()
            raise SystemExit(code if isinstance(code, int) else 1)
        try:
            bare = kind() if getattr(kind, '__module__') == 'builtins' else KeyboardInterrupt()  # noqa: B009 (a third-party __init__ may write)
        except Exception:  # BaseExceptionGroup, a class with required arguments
            bare = KeyboardInterrupt()
        raise bare
    if out_of_memory:
        raise MemoryError()
    if failed:
        raise CaseRefused(reason)
    return result


def _convert_every_value(ds):
    """pydicom converts (and validates) a tag's value on first access: touch every element so the values are cached."""
    for element in ds.iterall():
        _ = element.value  # the access is the point: it converts and caches


def read_header_core(path):
    """
    The Dataset at `path` without pixel data; any failure raises OSError(REASON_UNREADABLE) with no path or value in it.

    pydicom converts (and validates) a tag's value on first access, not at dcmread, so every element is converted here:
    the caller holds the quiet block, and later reads of the returned dataset hit cached values and stay silent.
    """
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        _convert_every_value(ds)
        return ds
    except Exception:  # InvalidDicomError, truncated file, missing file: all one fixed reason
        pass
    # Raised here, after the except block: inside it, __context__ would carry the original (path-bearing) exception.
    raise OSError(REASON_UNREADABLE)


class HeaderIOError(OSError):
    """
    A file could not be opened or its preamble read (read_header_ids, read_header_grouped). str() is exactly REASON_HEADER_IO: no
    path, errno text or value. It is an OSError (a worker maps any OSError to its fixed I/O reason), so catch it before a plain
    OSError: that one, OSError(REASON_UNREADABLE), is the unreadable outcome (a failure inside pydicom).
    """


class HeaderIds(NamedTuple):
    """patient_id: the exact header string, None when the header has no PatientID or it is blank; the UIDs are '' when absent."""
    patient_id: str | None
    sop_instance_uid: str
    series_instance_uid: str


_ID_KEYWORDS = ['PatientID', 'SOPInstanceUID', 'SeriesInstanceUID']
_PREAMBLE_BYTES = 132  # 128 preamble + DICM


def _open_header(path):
    """The file at `path`, open for binary reading with its preamble read and the position back at 0; HeaderIOError for an OSError doing any of that."""
    failed, handle = False, None
    try:
        handle = open(path, 'rb')
        handle.read(_PREAMBLE_BYTES)  # an I/O error here is the file's, not the header's: dcmread would hide it as bad DICOM
        handle.seek(0)
    except OSError:
        failed = True
    if failed:  # raised here, after the except block: nothing of the original (it names the path) is chained
        _close(handle)
        raise HeaderIOError(REASON_HEADER_IO)
    return handle


def _close(handle):
    if handle is not None:
        with contextlib.suppress(OSError):  # a read-only handle: nothing to lose, and the answer is already known
            handle.close()


def _read_dataset(path, read):
    """
    read(handle) with the file at `path` open, pydicom quiet for the whole of it (dcmread, value conversion included).
    HeaderIOError for an OSError at open or in the preamble; OSError(REASON_UNREADABLE) for anything raised inside `read`
    (pydicom's own errors, OSError subclasses and EOFError included): `read` holds third-party access only, nothing of ours.
    """
    handle = _open_header(path)
    failed, result = False, None
    try:
        with _pydicom_quiet():
            result = read(handle)
    except Exception:  # no `as`, nothing kept: pydicom's text quotes values and paths
        failed = True
    finally:
        _close(handle)
    if failed:
        raise OSError(REASON_UNREADABLE)
    return result


def patient_id_text(value):
    """
    The PatientID text of a pydicom tag value, '' for None: a MultiValue gets back the backslash that split it; bytes (a malformed VR) are
    ASCII, any other byte a surrogate. A value that two different raw IDs can share holds U+FFFD. path_component refuses both marks.
    """
    if isinstance(value, bytes):
        return value.decode('ascii', 'surrogateescape')  # path_component refuses a surrogate: never a guessed name
    if isinstance(value, pydicom.Sequence):  # VR SQ: a value that is not a sequence reads as an empty one, whatever it held
        return '\ufffd'
    text = '\\'.join(str(part) for part in value) if isinstance(value, MultiValue) else '' if value is None else str(value)
    # An escape left in the text: pydicom fell back to the first character set with no mark, or it is ISO 2022 IR 58, where it always stays
    # shortcut: a valid IR 58 ID is refused too, the text cannot tell them apart; decode the raw bytes strictly if such exports turn up
    return text + '\ufffd' if '\x1b' in text else text


def _ids_from(values):
    """HeaderIds from the three raw tag values (None for an absent one): a blank PatientID (None, '' or whitespace) is None."""
    patient = patient_id_text(values[0])
    sop, series = ('' if value is None else str(value) for value in values[1:])
    return HeaderIds(patient if patient.strip() else None, sop, series)


def read_header_ids(path):
    """
    HeaderIds of the DICOM file at `path`, reading and converting only PatientID, SOPInstanceUID and SeriesInstanceUID
    (pydicom specific_tags; no other element is converted, so a bad value elsewhere does not matter here).

    HeaderIOError: the file cannot be opened or its preamble read. OSError(REASON_UNREADABLE): not DICOM, or pydicom raised
    anything while reading. An error of ours (the normalising step) is not caught. Pydicom is quiet for the whole access.
    """
    def read(handle):
        ds = pydicom.dcmread(handle, stop_before_pixels=True, specific_tags=_ID_KEYWORDS)
        return [ds.get(keyword) for keyword in _ID_KEYWORDS]  # the value conversion happens here
    return _ids_from(_read_dataset(path, read))


def read_header_grouped(path):
    """
    The Dataset at `path` without pixel data, every value converted, as read_header_core, but with the I/O error told apart:
    HeaderIOError for an OSError at open or in the preamble read, OSError(REASON_UNREADABLE) for anything raised inside
    pydicom (dcmread or a value conversion). Pydicom is quiet for the whole access, so no caller needs a quiet block.
    """
    def read(handle):
        ds = pydicom.dcmread(handle, stop_before_pixels=True)
        _convert_every_value(ds)
        return ds
    return _read_dataset(path, read)


# Ported from DICOM_Transport src/common.py. Everything outside this set becomes "_".
_UNSAFE_PATH_CHARS = re.compile(r'[^A-Za-z0-9._-]')
_WINDOWS_RESERVED_NAMES = frozenset(
    ['CON', 'PRN', 'AUX', 'NUL'] + [f'COM{i}' for i in range(1, 10)] + [f'LPT{i}' for i in range(1, 10)]
)


def sanitize_path_component(value, fallback='UNKNOWN'):
    """A report label from a source folder name, not a patient folder (path_component names those): no separator, no traversal, <= 64 chars."""
    if value is None:
        return fallback
    # A separator becomes "_" like any other unsafe character: keeping only the text after the last one gave the ids
    # "SITE1/7" and "SITE2/7" one folder (#355).
    text = _UNSAFE_PATH_CHARS.sub('_', str(value).strip())
    text = text.strip('.')  # "." and ".." carry traversal meaning even with no separator left
    if not text or set(text) <= {'_'}:
        return fallback
    if text.upper() in _WINDOWS_RESERVED_NAMES or text.split('.')[0].upper() in _WINDOWS_RESERVED_NAMES:
        text = f'_{text}'
    return text[:64]


def no_duplicate_keys(pairs):
    """json's object_pairs_hook: the dict of `pairs`, a bare ValueError (no content in it) when a key repeats; the caller maps it to its fixed reason."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError
    return dict(pairs)


def write_report(out_root, name, header, rows):
    """
    `rows` under `header` at out_root/<stem>_<UTC time><suffix of name>, one file per run so a rerun loses nothing (#50), then
    copied to out_root/`name`, the latest run's report. A '.jsonl' name gets one JSON object per row (cells may be lists; a row that is a dict is written as is, so a line may
    carry optional keys the others lack), any other name CSV.
    """
    out_root = Path(out_root)
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())  # shortcut: two runs in one second share a file; add a counter if that happens
    dated = out_root / f'{Path(name).stem}_{stamp}{Path(name).suffix}'
    jsonl = dated.suffix == '.jsonl'
    with open(dated, 'w', newline='\n' if jsonl else '', encoding='utf-8') as handle:
        if jsonl:  # ensure_ascii keeps U+2028 and U+0085 out of the file, so no reader splits a line there
            handle.writelines(json.dumps(row if isinstance(row, dict) else dict(zip(header, row, strict=True))) + '\n' for row in rows)
        else:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
    latest = out_root / f'.{os.getpid()}.tmp.{name}'
    try:
        shutil.copyfile(dated, latest)
        os.replace(latest, out_root / name)  # atomic: a second Ctrl-C mid-copy cannot truncate the latest report (#65)
    finally:
        with contextlib.suppress(OSError):  # gone after a replace; a failed copy leaves no hidden temp (#81)
            latest.unlink()


def lock_root(out_root, name, reason):
    """
    The open lock file out_root/`name`, holding a POSIX record lock (lockf LOCK_EX) while it stays open (unlock closes it), or None
    where there is no lock (Windows, or a file system that refuses it: the caller warns and runs unlocked). ValueError(reason) when
    another run holds it. lockf, not flock: on GPFS flock is node-local, a record lock holds across nodes (#369). The lock is per
    process, and closing any other fd on the file in this process releases it.
    """
    if sys.platform == 'win32':
        return None
    import fcntl  # POSIX only
    try:
        handle = open(Path(out_root) / name, 'a')  # lockf needs the file open for writing
    except OSError:  # a lock file another user made, say: warn and run unlocked
        return None
    try:
        fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        unlock(handle)
        if error.errno in (errno.EAGAIN, errno.EACCES):
            raise ValueError(reason) from None
        return None
    return handle


def unlock(handle):
    if handle is not None:
        handle.close()


def rename_dir(src, dst):
    """The one place the swap renames a folder, so a test can fail a single step."""
    Path(src).rename(dst)


def _clear_readonly(func, path, exc):
    """rmtree onexc: clear a read-only bit (Windows) and retry the failed call once; a second failure propagates to remove_tree."""
    if func not in (os.unlink, os.rmdir):  # os.open/os.scandir/os.lstat take more than a path: report the original
        raise exc
    if not os.path.islink(path):  # chmod follows links: never touch a file outside the tree
        os.chmod(path, stat.S_IWRITE)
    func(path)


def remove_tree(path):
    """
    Delete the tree at `path`; a symlink (dangling or not) is unlinked, never followed. Read-only files are cleared first.
    Any OSError, a missing path included, is swallowed: a leftover is retried by the next recover.
    """
    try:
        if os.path.islink(path):
            os.unlink(path)
        else:
            shutil.rmtree(path, onexc=_clear_readonly)
    except OSError:
        pass


def recover(out_root, name):
    """
    Settle what an interrupted --overwrite swap left for `name` under out_root: `.<name>.old` goes back to `<name>` when
    that is missing, else it is deleted (the swap had finished); a leftover `.<name>.partial` is deleted. Only those three
    direct children are touched. A failed restore raises OSError. Logs nothing.
    """
    out_root = Path(out_root)
    target, old, partial = out_root / name, out_root / f'.{name}.old', out_root / f'.{name}.partial'
    if os.path.lexists(old):
        if os.path.lexists(target):
            remove_tree(old)  # a leftover is retried by the next recover
        else:
            rename_dir(old, target)
    remove_tree(partial)


def publish(out_root, name, *, overwrite, success):
    """
    Move the finished `.<name>.partial` into place as `<name>`; returns 'new', 'replaced' or 'kept'.

    No target: the partial becomes the target ('new'), whatever `overwrite` and `success` say. A target with overwrite=False
    is misuse: ValueError, nothing touched. A target with overwrite=True: when `success` (the build had a successful case)
    the target moves to `.<name>.old`, the partial moves in, `.<name>.old` is deleted ('replaced'); otherwise the target
    stays and the partial is deleted ('kept'). If the partial cannot move in, the target is moved back and that OSError
    is raised; if the move back fails too, `.<name>.old` stays for recover and the same OSError is raised. Logs nothing.
    Call recover(out_root, name) before building the partial: publish assumes no `.<name>.old` is left over.
    """
    out_root = Path(out_root)
    target, old, partial = out_root / name, out_root / f'.{name}.old', out_root / f'.{name}.partial'
    if not os.path.lexists(target):
        rename_dir(partial, target)
        return 'new'
    if not overwrite:
        raise ValueError('output folder exists and overwrite is off')
    if not success:
        remove_tree(partial)
        return 'kept'
    rename_dir(target, old)  # a failure here moved nothing
    failure = None
    try:
        rename_dir(partial, target)
    except OSError as exc:
        failure = exc
    if failure is not None:  # raised after the except block, as elsewhere in this module
        try:
            rename_dir(old, target)
        except OSError:
            pass  # .<name>.old stays; recover restores it on the next run
        raise failure
    remove_tree(old)  # the new output is complete: a leftover is removed by the next recover
    return 'replaced'

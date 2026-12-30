"""Path-component contract v3: turn a DICOM PatientID into one safe folder name.

``patient_folder_name`` is the owner's rule of 2026-12-15, shared by the tools that write one folder per
patient. This file imports only the Python standard library and nothing from the other contract files, so a
tool can vendor it alone, unchanged, and from a different commit than ``run_record.py``/``item_results.py``.
The shared vectors are ``vectors/path_component.json``; where the prose and the vectors differ, the vectors
win.

The rule, in this order (``id`` is the PatientID as a ``str``):

1. Trim leading and trailing space and NUL (DICOM value padding), nothing else. If nothing is left, refuse
   with ``PATIENT_ID_EMPTY``. There is no ``UNKNOWN`` folder. If the trimmed id contains U+FFFD, refuse with
   ``PATIENT_ID_INVALID``.
2. Replace each code point outside ``[A-Za-z0-9._-]`` with one ``_``. Runs are not collapsed.
3. Rewrite degenerate names. (a) A leading ``.`` or ``-`` becomes ``_`` (one character); then a trailing ``.``
   becomes ``_`` (one character). (b) If the stem (the part before the first ``.``) is a Windows reserved
   device name, compared case-insensitively, prefix ``_``.
4. The name is altered when step 3 changed anything, when it is longer than 64 characters, when the trimmed id
   has an ASCII uppercase letter, or when it ends in ``-`` and 8 characters from ``0123456789abcdef``.
5. If altered, keep the first 55 characters and append ``-`` and the first 8 hex digits of the SHA-256 of the
   trimmed id (UTF-8), so the result is at most 64 characters. If not altered, the result is the trimmed id.

Version 2 (owner, 2026-12-28, #103) added the leading ``-`` to step 3a, so no name reads as a command-line
option; version 1 kept it. Version 3 (owner, 2026-12-29, #105) added the U+FFFD refusal to step 1: a decoder
writes U+FFFD in place of bytes it cannot decode, so two different ids can become the same text.

A ``None`` id is refused as ``PATIENT_ID_EMPTY``; a lone surrogate (no UTF-8 encoding) is refused as
``PATIENT_ID_INVALID``; any other type is a ``TypeError``. The input is PHI, so no message, ``repr``,
``args``, note or exception chain carries it or any part of it: the messages are fixed sentences, and the
refusal is raised outside every ``except`` block of this module.
"""

from __future__ import annotations

import hashlib
import re

PATH_COMPONENT_VERSION: int = 3
MAX_PATH_COMPONENT: int = 64

_TRIM = " \x00"  # O1: space and NUL only.
_SUFFIX_DIGITS = 8
_SUFFIX_LENGTH = 1 + _SUFFIX_DIGITS
_KEEP = MAX_PATH_COMPONENT - _SUFFIX_LENGTH  # 55

# Step 2: each code point outside the safe set is one match, so each becomes one "_".
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]", re.ASCII)
# Step 4: the step-3 result ends in "-" and 8 lowercase hex digits (\Z, so a trailing LF cannot hide).
_SUFFIX_LOOKALIKE = re.compile(r"-[0-9a-f]{8}\Z", re.ASCII)
_UPPERCASE = re.compile(r"[A-Z]", re.ASCII)
_RESERVED_STEMS = frozenset(
    ["con", "prn", "aux", "nul", *(f"com{n}" for n in range(10)), *(f"lpt{n}" for n in range(10))]
)

_MESSAGES = {
    "PATIENT_ID_EMPTY": "patient id is empty after trimming spaces and NULs",
    "PATIENT_ID_INVALID": "patient id is not valid Unicode text",
}


class PatientIdRefused(ValueError):
    """The id cannot become a folder name; ``.code`` is ``PATIENT_ID_EMPTY`` or ``PATIENT_ID_INVALID``.

    The message is the fixed sentence for the code. Nothing from the input is kept.
    """

    def __init__(self, code: str) -> None:
        message = _MESSAGES.get(code)
        if message is None:
            # Not formatted with the argument: a caller bug must not turn into an echo of its value.
            raise ValueError("unknown refusal code")
        super().__init__(message)
        self.code = code

    def __repr__(self) -> str:
        return f"PatientIdRefused({self.code!r})"

    def __reduce__(self) -> tuple[type[PatientIdRefused], tuple[str]]:
        return (PatientIdRefused, (self.code,))


def patient_folder_name(patient_id: str | None) -> str:
    """Return the folder name for ``patient_id`` or raise ``PatientIdRefused``.

    ``None`` is refused as ``PATIENT_ID_EMPTY``. Any other non-``str`` raises ``TypeError``. A ``str``
    subclass is a ``str``. The function has no state and no input-length cap: its work is linear and its
    result is at most ``MAX_PATH_COMPONENT`` characters.
    """
    if patient_id is None:
        raise PatientIdRefused("PATIENT_ID_EMPTY")
    if not isinstance(patient_id, str):
        raise TypeError("patient id must be a str or None")

    # Step 1. Called through ``str``, not the argument: a subclass may override ``strip``, and the result is a
    # plain ``str``, so every later step uses ``str``'s own methods whatever the caller passed.
    trimmed = str.strip(patient_id, _TRIM)
    if not trimmed:
        raise PatientIdRefused("PATIENT_ID_EMPTY")
    if "\ufffd" in trimmed:
        raise PatientIdRefused("PATIENT_ID_INVALID")

    # Step 2.
    name = _UNSAFE.sub("_", trimmed)

    # Step 3a: exactly one character at each end, the start first.
    if name.startswith((".", "-")):
        name = "_" + name[1:]
    if name.endswith("."):
        name = name[:-1] + "_"
    # Step 3b.
    if name.split(".", 1)[0].lower() in _RESERVED_STEMS:
        name = "_" + name

    # Step 4.
    altered = (
        name != trimmed
        or len(name) > MAX_PATH_COMPONENT
        or _UPPERCASE.search(trimmed) is not None
        or _SUFFIX_LOOKALIKE.search(name) is not None
    )
    if not altered:
        return trimmed

    # Step 5. A lone surrogate always alters the name (step 2), so the encode failure is met only here. It is
    # caught, a flag is set, and the refusal is raised after the block: raised inside it, the refusal would
    # carry the UnicodeEncodeError, whose ``object`` holds the whole id, as its ``__context__``.
    encoded = b""
    invalid = False
    try:
        encoded = trimmed.encode("utf-8")
    except UnicodeEncodeError:
        invalid = True
    if invalid:
        raise PatientIdRefused("PATIENT_ID_INVALID")
    return name[:_KEEP] + "-" + hashlib.sha256(encoded).hexdigest()[:_SUFFIX_DIGITS]

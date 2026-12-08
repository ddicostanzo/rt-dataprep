"""
A synthetic MIM-layout export tree for the grouped organize tests. Every value is synthetic (SYNTHETIC_ ids, generated UIDs).

    root > <YYYY-MM>__Studies > one folder per study > one DICOM file per instance, named by its SOPInstanceUID (no extension)

Study folders mix two patients, and one patient is spread over both month folders, as MIM's archive does. Optional extras
(each adds files and is described by the returned MimLayout): blank-ID files, a file whose header cannot be parsed, files
cut inside the header, a zip, a hidden folder, files directly in the root.
"""
import hashlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pydicom
import synthetic_dicom as sd
from pydicom.uid import generate_uid

from rt_dataprep.dicom_io import sanitize_path_component

PATIENT_A, PATIENT_B = 'SYNTHETIC_MIM_A', 'SYNTHETIC_MIM_B'
PATIENT_ZIPPED, PATIENT_HIDDEN = 'SYNTHETIC_MIM_ZIPPED', 'SYNTHETIC_MIM_HIDDEN'
MONTHS = ('2024-01__Studies', '2024-02__Studies')
# Has the preamble but pydicom cannot parse it (same bytes as tests/test_organize.py TRUNCATED): a header that fails to read.
BAD_HEADER = (bytes(128) + b'DICM' + b'\x08\x11\x40\x11SQ\x00\x00\xff\xff\xff\xff' + b'\xfe\xff\x00\xe0\xff\xff\xff\xff'
              + b'\x08\x00\x16\x00UI\x40\x00ab')
CUT_INSIDE_FIRST_ELEMENT = 142  # a file cut here makes pydicom raise (BytesLengthException): unreadable
CUT_RIGHT_AFTER_PREAMBLE = 136  # a file cut in 132-140 reads as an empty dataset: no ids at all


def write_instance(folder, patient_id, series_uid, study_uid, sop_uid=None, tags=None):
    """One DICOM file (no pixel data) named by its SOPInstanceUID in `folder`; (path, sop_uid). tags: see synthetic_dicom._apply_tags."""
    sop_uid = sop_uid or generate_uid()
    folder.mkdir(parents=True, exist_ok=True)
    ds = sd._dataset(folder / sop_uid, pydicom.uid.CTImageStorage, 'CT', sop_uid=sop_uid, series_uid=series_uid,
                     study_uid=study_uid, patient_id=patient_id, tags=tags)
    return sd._save(ds), sop_uid


@dataclass
class MimLayout:
    root: Path
    files: dict = field(default_factory=dict)  # PatientID -> paths that belong to its unit
    blank_pairs: set = field(default_factory=set)  # (SOPInstanceUID, SeriesInstanceUID) of every blank-ID file
    blank_files: list = field(default_factory=list)
    unreadable_files: list = field(default_factory=list)  # bad header, cut at 142, cut at 136
    zips: list = field(default_factory=list)
    hidden_files: list = field(default_factory=list)  # in a hidden folder: never walked
    walked: int = 0  # files the walk sees: everything except the hidden folder's
    series: dict = field(default_factory=dict)  # name -> SeriesInstanceUID of the series built here

    def units(self):
        """The first pass's expected units: (exact id, sanitized name, sorted paths), ordered by the exact id."""
        return [(pid, sanitize_path_component(pid), sorted(paths)) for pid, paths in sorted(self.files.items())]

    def every_name(self):
        """Every id, folder name and file name of the tree: none may reach a log line or an exception message."""
        names = {PATIENT_A, PATIENT_B, PATIENT_ZIPPED, PATIENT_HIDDEN, *MONTHS}
        names |= {p.name for p in self.root.rglob('*')}
        return {n for n in names if n}


def build_mim_layout(root, *, blank_id=False, unreadable=False, truncated=False, zipped=False, hidden=False, root_level=False):
    root = Path(root)
    layout = MimLayout(root)
    study1, study2, study3 = generate_uid(), generate_uid(), generate_uid()
    series = {name: generate_uid() for name in ('a1', 'b1', 'a2', 'a3', 'b3', 'blank')}
    layout.series = series

    def add(pid, month, study, series_name):  # the study folder is named by its StudyInstanceUID
        path, _ = write_instance(root / MONTHS[month] / study, pid, series[series_name], study)
        layout.files.setdefault(pid, []).append(path)
        layout.walked += 1
        return path

    # month 1, study 1 mixes both patients; study 2 is one patient only
    add(PATIENT_A, 0, study1, 'a1'), add(PATIENT_A, 0, study1, 'a1')
    add(PATIENT_B, 0, study1, 'b1'), add(PATIENT_B, 0, study1, 'b1')
    add(PATIENT_A, 0, study2, 'a2')
    # month 2: patient A again (two months), mixed with patient B once more
    add(PATIENT_A, 1, study3, 'a3'), add(PATIENT_A, 1, study3, 'a3')
    add(PATIENT_B, 1, study3, 'b3')
    (root / MONTHS[0] / 'notes.txt').write_text('free text, no preamble')  # not DICOM, not a zip: ignored
    layout.walked += 1

    study_dir = root / MONTHS[0] / study1
    if blank_id:  # missing, empty and whitespace PatientID; the last one sits in patient A's series a1 (a split series)
        for tags, series_name in (({'PatientID': None}, 'blank'), ({'PatientID': ''}, 'blank'), ({'PatientID': '   '}, 'a1')):
            path, sop = write_instance(study_dir, PATIENT_A, series[series_name], study1, tags=tags)
            layout.blank_files.append(path)
            layout.blank_pairs.add((sop, series[series_name]))
            layout.walked += 1
    if unreadable:
        path = study_dir / generate_uid()
        path.write_bytes(BAD_HEADER)
        layout.unreadable_files.append(path)
        layout.walked += 1
    if truncated:
        whole, _ = write_instance(study_dir, PATIENT_B, series['b1'], study1)
        data = whole.read_bytes()
        whole.unlink()
        for cut in (CUT_INSIDE_FIRST_ELEMENT, CUT_RIGHT_AFTER_PREAMBLE):
            path = study_dir / generate_uid()
            path.write_bytes(data[:cut])
            layout.unreadable_files.append(path)
            layout.walked += 1
    if zipped:  # a real DICOM of a patient nobody else has, inside a zip: it must never be opened
        inner, _ = write_instance(root / 'scratch', PATIENT_ZIPPED, generate_uid(), generate_uid())
        archive = root / MONTHS[1] / study3 / 'archive.zip'
        with zipfile.ZipFile(archive, 'w') as zf:
            zf.write(inner, 'inner')
        (root / 'scratch' / inner.name).unlink()
        (root / 'scratch').rmdir()
        layout.zips.append(archive)
        layout.walked += 1
    if hidden:
        path, _ = write_instance(root / MONTHS[0] / '.hidden', PATIENT_HIDDEN, generate_uid(), generate_uid())
        layout.hidden_files.append(path)
    if root_level:  # directly in SRC: it joins patient B, and a non-DICOM file sits beside it
        path, _ = write_instance(root, PATIENT_B, series['b3'], study3)
        layout.files[PATIENT_B].append(path)
        (root / 'readme.txt').write_text('free text, no preamble')
        layout.walked += 2
    return layout


def rewrite_instance(path, **tags):
    """Rewrite the file at `path` (named by its SOPInstanceUID) as the same instance (same SOP, series, study, PatientID) with `tags` changed; None deletes a tag."""
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    pid = tags.pop('PatientID') if 'PatientID' in tags else ds.PatientID
    write_instance(Path(path).parent, pid, ds.SeriesInstanceUID, ds.StudyInstanceUID, sop_uid=ds.SOPInstanceUID, tags=tags)
    return Path(path)


def corrupt_late_value(path):
    """
    Re-type Rows (0028,0010) from US to UL in place (same length): pydicom still reads the file, the tag-limited first-pass read never converts
    that value, but the full read's convert-every-value step raises. The file must have been written with a Rows tag.
    """
    path = Path(path)
    data, old = path.read_bytes(), b'\x28\x00\x10\x00US\x02\x00'
    assert data.count(old) == 1
    path.write_bytes(data.replace(old, old.replace(b'US', b'UL')))


def snapshot(root):
    """{path relative to root: sha256 of its content, or None for a folder} for everything under root: the file list and the content hashes."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None for p in sorted(root.rglob('*'))}

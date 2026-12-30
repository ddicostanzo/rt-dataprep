"""organize, grouped first pass (spec D2-D5, D7, D8, D11, D12): units by exact PatientID from a MIM-layout tree. Every tree is synthetic."""
import csv
import inspect
import logging
import os
import re
import shutil
import zipfile
from pathlib import Path

import mim_layout as ml
import numpy as np
import pydicom
import pytest
import synthetic_dicom as sd
from pydicom.uid import generate_uid

from rt_dataprep import dicom_io, pool
from rt_dataprep import organize as org
from rt_dataprep.path_component import patient_folder_name

LEAK = 'SYNTHETIC_secret_message'  # what an injected error carries: it must never reach a log line or an exception
A, B = patient_folder_name(ml.PATIENT_A), patient_folder_name(ml.PATIENT_B)  # the layout's output folders


def first_pass(root, workers=1):
    return org._first_pass(Path(root), workers)


def as_tuples(units):
    return [(u.patient_id, u.name, u.paths) for u in units]


def no_names_in_logs(caplog, layout):
    """No PatientID, folder name or file name (and no injected secret) in any record's message or traceback text."""
    text = '\n'.join(f'{r.getMessage()}\n{r.exc_text or ""}' for r in caplog.records)
    assert LEAK not in text
    assert [name for name in layout.every_name() if name in text] == []


def record_pool(monkeypatch, run_with=1):
    """Record (workers, tasks) of every pool.run call; run them with `run_with` processes (inline by default)."""
    calls, real = [], pool.run
    monkeypatch.setattr(pool, 'run', lambda workers, tasks, handle: (calls.append((workers, tasks)), real(run_with, tasks, handle))[1])
    return calls


# ---------------------------------------------------------------- units (D2)

def test_every_dicom_file_joins_the_unit_of_its_exact_patient_id(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', root_level=True)
    result = first_pass(layout.root)
    assert as_tuples(result.units) == layout.units()
    assert [u.patient_id for u in result.units] == [ml.PATIENT_A, ml.PATIENT_B]
    a, b = layout.files[ml.PATIENT_A], layout.files[ml.PATIENT_B]
    assert {p.parent.parent.name for p in a} == set(ml.MONTHS)  # one patient spread over two months
    assert layout.root / next(p for p in b if p.parent == layout.root).name in result.units[1].paths  # a file directly in SRC
    assert len({p.parent for p in a} & {p.parent for p in b}) == 2  # study folders mix the two patients
    assert (result.blank, result.unreadable, result.zips, result.walked) == (0, 0, 0, layout.walked)


def test_hidden_folders_are_skipped_as_in_walk(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', hidden=True)
    result = first_pass(layout.root)
    assert [u.patient_id for u in result.units] == [ml.PATIENT_A, ml.PATIENT_B]
    assert layout.hidden_files and not set(layout.hidden_files) & {p for u in result.units for p in u.paths}
    assert result.walked == layout.walked


def test_units_are_ordered_by_the_exact_id_and_keep_its_case(tmp_path):
    root, series, study = tmp_path / 'src', generate_uid(), generate_uid()
    ids = ['SYNTHETIC_apple', 'SYNTHETIC_Zed', 'SYNTHETIC_Case', 'SYNTHETIC_case']
    for pid in ids:
        ml.write_instance(root / 'month' / pid, pid, series, study)
    result = first_pass(root)
    assert [u.patient_id for u in result.units] == sorted(ids) == ['SYNTHETIC_Case', 'SYNTHETIC_Zed', 'SYNTHETIC_apple', 'SYNTHETIC_case']  # not casefolded
    assert [u.name for u in result.units] == [patient_folder_name(pid) for pid in sorted(ids)]


def test_a_unit_name_is_the_folder_name_and_the_id_itself_is_not(tmp_path):
    root = tmp_path / 'src'
    ml.write_instance(root, 'SYNTHETIC_a b/c', generate_uid(), generate_uid())
    (unit,) = first_pass(root).units
    assert (unit.patient_id, unit.name, unit.refusal) == ('SYNTHETIC_a b/c', 'SYNTHETIC_a_b_c-f30c87ee', '')


def test_a_unit_paths_are_sorted(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', root_level=True)
    for unit in first_pass(layout.root).units:
        assert unit.paths == sorted(unit.paths)


def test_an_empty_tree_has_no_units(tmp_path):
    (tmp_path / 'src' / 'month').mkdir(parents=True)
    result = first_pass(tmp_path / 'src')
    assert (result.units, result.blank_series, result.blank, result.unreadable, result.zips, result.walked) == ([], frozenset(), 0, 0, 0, 0)


# ---------------------------------------------------------------- blank, unreadable, zips (D3, D4, D5, D8)

def test_blank_id_files_are_in_no_unit_and_are_counted(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True)
    result = first_pass(layout.root)
    assert result.blank == 3 and result.unreadable == 0
    assert as_tuples(result.units) == layout.units()
    assert not set(layout.blank_files) & {p for u in result.units for p in u.paths}


def test_the_series_and_sop_pairs_of_blank_id_files_are_kept(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True)
    result = first_pass(layout.root)
    assert result.blank_series == layout.blank_pairs and len(result.blank_series) == 3
    assert any(series == layout.series['a1'] for _, series in result.blank_series)  # a series that also has a patient's files


def test_files_with_an_unparseable_header_are_in_no_unit_and_are_counted(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', unreadable=True)
    result = first_pass(layout.root)
    assert (result.unreadable, result.blank) == (1, 0)
    assert as_tuples(result.units) == layout.units() and result.blank_series == frozenset()


def test_a_file_cut_inside_the_header_counts_as_unreadable_not_as_a_stop_or_blank(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', truncated=True)  # one cut at 142 (pydicom raises), one at 136 (it reads an empty dataset)
    assert sorted(len(p.read_bytes()) for p in layout.unreadable_files) == [ml.CUT_RIGHT_AFTER_PREAMBLE, ml.CUT_INSIDE_FIRST_ELEMENT]
    result = first_pass(layout.root)
    assert (result.unreadable, result.blank, result.blank_series) == (2, 0, frozenset())
    assert as_tuples(result.units) == layout.units()


@pytest.mark.parametrize('cut', range(132, 141))
def test_a_cut_anywhere_in_132_to_140_is_unreadable(tmp_path, cut):
    whole, _ = ml.write_instance(tmp_path / 'src', ml.PATIENT_A, generate_uid(), generate_uid())
    whole.write_bytes(whole.read_bytes()[:cut])
    result = first_pass(tmp_path / 'src')
    assert (result.units, result.unreadable, result.blank) == ([], 1, 0)


def test_a_blank_file_with_uids_is_blank_but_one_with_no_ids_at_all_is_unreadable(tmp_path):
    root = tmp_path / 'src'
    ml.write_instance(root, ml.PATIENT_A, generate_uid(), generate_uid(), tags={'PatientID': None})
    ml.write_instance(root, ml.PATIENT_A, generate_uid(), generate_uid(), tags={'PatientID': None, 'SOPInstanceUID': None, 'SeriesInstanceUID': None})
    result = first_pass(root)
    assert (result.blank, result.unreadable, len(result.blank_series)) == (1, 1, 1)


def test_zips_are_counted_never_opened_and_nothing_from_them_is_a_unit(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src', zipped=True)
    assert zipfile.is_zipfile(layout.zips[0])

    def refuse(*args, **kwargs):
        raise AssertionError('a zip was opened')
    monkeypatch.setattr(zipfile, 'ZipFile', refuse)
    result = first_pass(layout.root)
    assert (result.zips, result.unreadable, result.blank) == (1, 0, 0)
    assert [u.patient_id for u in result.units] == [ml.PATIENT_A, ml.PATIENT_B]


# ---------------------------------------------------------------- the D7 stop (D12)

def stops(root, workers=1):
    with pytest.raises(ValueError) as stop:
        first_pass(root, workers)
    assert str(stop.value) == org.REASON_FIRST_PASS_IO
    assert stop.value.__cause__ is None and stop.value.__context__ is None  # nothing of the original (it names a path) is chained
    return stop


def test_a_folder_that_cannot_be_listed_stops_the_first_pass(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True)
    real, locked = os.scandir, ml.MONTHS[1]

    def scandir(path='.'):
        if not isinstance(path, int) and Path(path).name == locked:
            raise PermissionError(13, LEAK)  # what an unlistable folder raises (no ACL is changed)
        return real(path)
    monkeypatch.setattr(os, 'scandir', scandir)
    caplog.set_level(logging.DEBUG)
    stops(layout.root)
    no_names_in_logs(caplog, layout)


def test_an_unlistable_source_root_stops_the_first_pass(tmp_path):
    stops(tmp_path / 'there is no such folder')


def test_an_oserror_checking_the_preamble_of_a_file_stops_the_first_pass(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    real = org._has_preamble

    def has_preamble(path):
        if path == layout.files[ml.PATIENT_B][1]:
            raise PermissionError(13, LEAK)
        return real(path)
    monkeypatch.setattr(org, '_has_preamble', has_preamble)
    caplog.set_level(logging.DEBUG)
    stops(layout.root)
    no_names_in_logs(caplog, layout)


def test_an_oserror_opening_a_header_stops_the_first_pass(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    victim, real = layout.files[ml.PATIENT_A][0], open

    def opener(path, *args, **kwargs):  # dicom_io's own module-level open; the preamble check in organize opened the file fine
        if Path(path) == victim:
            raise PermissionError(13, LEAK)
        return real(path, *args, **kwargs)
    monkeypatch.setattr(dicom_io, 'open', opener, raising=False)
    caplog.set_level(logging.DEBUG)
    stops(layout.root)
    no_names_in_logs(caplog, layout)


def test_an_injected_header_io_error_is_the_stop_not_an_unreadable_file(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')

    def read_ids(path):
        raise dicom_io.HeaderIOError(dicom_io.REASON_HEADER_IO)
    monkeypatch.setattr(dicom_io, 'read_header_ids', read_ids)
    stops(layout.root)


def test_an_io_error_row_from_the_worker_is_the_stop_and_later_batches_do_not_run(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    monkeypatch.setattr(org, 'FIRST_PASS_BATCH', 2)
    batches = []

    def read_batch(label, paths):
        batches.append(len(paths))
        raise OSError(13, LEAK)  # _worker turns it into the REASON_IO_ERROR row
    monkeypatch.setattr(org, '_read_batch', read_batch)
    caplog.set_level(logging.DEBUG)
    stops(layout.root)
    assert batches == [2]  # the stop ends submission: the other batches never ran
    assert any(r.getMessage() == f'organize: {org.REASON_IO_ERROR}' for r in caplog.records)  # the worker's fixed line
    no_names_in_logs(caplog, layout)


def test_a_failing_file_in_a_later_batch_still_stops_after_earlier_batches_read(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    monkeypatch.setattr(org, 'FIRST_PASS_BATCH', 2)
    last = sorted(p for ps in layout.files.values() for p in ps)[-1]
    real = org._has_preamble

    def has_preamble(path):
        if path == last:
            raise OSError(13, LEAK)
        return real(path)
    monkeypatch.setattr(org, '_has_preamble', has_preamble)
    stops(layout.root)


# ---------------------------------------------------------------- pool.Failed and Stop

def test_a_failed_pool_task_raises_and_logs_only_the_type_name(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')

    def broken_worker(*args):
        raise RuntimeError(LEAK)  # escapes the worker wrapper: the pool delivers pool.Failed('RuntimeError')
    monkeypatch.setattr(org, '_worker', broken_worker)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(org.OrganizeAborted) as aborted:
        first_pass(layout.root)
    assert str(aborted.value) == org.REASON_INTERNAL and aborted.value.__cause__ is None and aborted.value.__context__ is None
    assert any('RuntimeError' in r.getMessage() for r in caplog.records)
    no_names_in_logs(caplog, layout)


def test_a_stop_from_the_worker_raises_and_logs_only_the_type_name(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')

    def read_batch(label, paths):
        raise ValueError(LEAK)  # _worker turns any non-OSError into pool.Stop((None, REASON_INTERNAL row))
    monkeypatch.setattr(org, '_read_batch', read_batch)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(org.OrganizeAborted) as aborted:
        first_pass(layout.root)
    assert str(aborted.value) == org.REASON_INTERNAL
    assert any('ValueError' in r.getMessage() for r in caplog.records)
    no_names_in_logs(caplog, layout)


def test_a_worker_row_that_is_not_an_io_error_is_not_the_d7_stop(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')

    def read_batch(label, paths):
        raise KeyError(LEAK)
    monkeypatch.setattr(org, '_read_batch', read_batch)
    with pytest.raises(org.OrganizeAborted):
        first_pass(layout.root)


# ---------------------------------------------------------------- batches and workers (D11)

def test_auto_uses_usable_cpus_processes(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    monkeypatch.setattr(pool, 'usable_cpus', lambda: 3)
    monkeypatch.setattr(pool, 'size_workers', lambda *args: pytest.fail('auto sizing from memory is not used'))
    monkeypatch.setattr(pool, 'run_auto', lambda *args: pytest.fail('run_auto is not used'))
    calls = record_pool(monkeypatch)
    assert as_tuples(first_pass(layout.root, 'auto').units) == layout.units()
    assert [workers for workers, _ in calls] == [3]


def test_auto_is_capped_at_max_workers_like_every_other_worker_count(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    monkeypatch.setattr(pool, 'usable_cpus', lambda: pool.MAX_WORKERS * 2)  # a large HPC node
    calls = record_pool(monkeypatch)
    first_pass(layout.root, 'auto')
    assert [workers for workers, _ in calls] == [pool.MAX_WORKERS]


@pytest.mark.parametrize('workers', [1, 2, 5])
def test_an_explicit_worker_count_is_used_as_given(tmp_path, monkeypatch, workers):
    layout = ml.build_mim_layout(tmp_path / 'src')
    monkeypatch.setattr(pool, 'usable_cpus', lambda: 7)
    calls = record_pool(monkeypatch)
    first_pass(layout.root, workers)
    assert [w for w, _ in calls] == [workers]


def test_work_is_split_in_file_batches_not_per_folder(tmp_path, monkeypatch):
    root, series, study = tmp_path / 'src', generate_uid(), generate_uid()
    for _ in range(7):  # one folder, seven files: a per-folder split would give one task
        ml.write_instance(root / 'only month', ml.PATIENT_A, series, study)
    monkeypatch.setattr(org, 'FIRST_PASS_BATCH', 3)
    calls = record_pool(monkeypatch)
    result = first_pass(root, 2)
    ((_, tasks),) = calls
    assert [len(task.args[2]) for task in tasks] == [3, 3, 1]
    assert len(result.units[0].paths) == 7


def test_a_batch_may_span_folders_and_every_file_is_in_exactly_one_batch(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src', root_level=True)
    monkeypatch.setattr(org, 'FIRST_PASS_BATCH', 4)
    calls = record_pool(monkeypatch)
    first_pass(layout.root, 2)
    ((_, tasks),) = calls
    batched = [p for task in tasks for p in task.args[2]]
    assert len(batched) == len(set(batched)) == layout.walked
    assert len(tasks) == -(-layout.walked // 4) and len({p.parent for p in tasks[0].args[2]}) > 1


def test_the_default_batch_size_is_a_positive_constant():
    assert isinstance(org.FIRST_PASS_BATCH, int) and org.FIRST_PASS_BATCH > 0


def test_two_real_worker_processes_give_the_result_of_one(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, unreadable=True, truncated=True, zipped=True, hidden=True, root_level=True)
    one = first_pass(layout.root, 1)
    two = first_pass(layout.root, 2)
    assert two == one
    assert (one.blank, one.unreadable, one.zips) == (3, 3, 1) and one.walked == layout.walked
    assert as_tuples(one.units) == layout.units()


def test_a_small_batch_size_gives_the_same_result(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, unreadable=True, truncated=True, zipped=True, root_level=True)
    whole = first_pass(layout.root)
    monkeypatch.setattr(org, 'FIRST_PASS_BATCH', 1)
    assert first_pass(layout.root) == whole


# ---------------------------------------------------------------- logging and the source tree

def test_log_lines_carry_counts_only(tmp_path, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, unreadable=True, truncated=True, zipped=True, hidden=True, root_level=True)
    caplog.set_level(logging.DEBUG)
    first_pass(layout.root)
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [f'organize: first pass: {layout.walked} files, 2 patients, 3 blank ID, 3 unreadable, 1 zips skipped, workers 1']
    no_names_in_logs(caplog, layout)


def test_the_first_pass_never_changes_the_source_tree(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, unreadable=True, truncated=True, zipped=True, hidden=True, root_level=True)

    def state():
        return {p.relative_to(layout.root).as_posix(): p.read_bytes() for p in sorted(layout.root.rglob('*')) if p.is_file()}
    before = state()
    first_pass(layout.root, 2)
    assert state() == before


# ---------------------------------------------------------------- folder links and vanished files (wave review group 1)

def make_folder_link(link, target):
    """A folder link at `link` pointing at `target`: a junction where Windows allows one without privilege, else a symlink."""
    try:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
        return
    except (ImportError, AttributeError, OSError):
        pass
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip('this host can create neither a junction nor a folder symlink')


def stops_on_link(root):
    with pytest.raises(ValueError) as stop:
        first_pass(root)
    assert str(stop.value) == org.REASON_FIRST_PASS_LINK
    assert stop.value.__cause__ is None and stop.value.__context__ is None


def test_a_linked_month_folder_under_src_stops_the_first_pass_instead_of_being_lost(tmp_path, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    elsewhere = ml.build_mim_layout(tmp_path / 'elsewhere')
    make_folder_link(layout.root / 'linked__Studies', elsewhere.root / ml.MONTHS[0])
    caplog.set_level(logging.DEBUG)
    stops_on_link(layout.root)
    no_names_in_logs(caplog, layout)


def test_a_linked_folder_deeper_down_stops_the_first_pass(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src')
    elsewhere = ml.build_mim_layout(tmp_path / 'elsewhere')
    study = next(p for p in (layout.root / ml.MONTHS[0]).iterdir() if p.is_dir())
    make_folder_link(study / 'linked', next(p for p in (elsewhere.root / ml.MONTHS[0]).iterdir() if p.is_dir()))
    stops_on_link(layout.root)


def test_a_folder_reported_as_a_link_stops_the_first_pass(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    real = os.path.islink
    monkeypatch.setattr(os.path, 'islink', lambda p: Path(p).name == ml.MONTHS[1] or real(p))
    stops_on_link(layout.root)


def test_a_linked_hidden_folder_is_skipped_like_any_hidden_folder(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src')
    elsewhere = ml.build_mim_layout(tmp_path / 'elsewhere')
    make_folder_link(layout.root / '.linked', elsewhere.root / ml.MONTHS[0])
    assert as_tuples(first_pass(layout.root).units) == layout.units()


def test_a_file_that_vanishes_after_the_walk_stops_the_first_pass(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    victim, real = layout.files[ml.PATIENT_A][1], org._walk_grouped

    def walk(folder):
        paths = list(real(folder))
        victim.unlink()  # deleted between the walk and the read
        return paths
    monkeypatch.setattr(org, '_walk_grouped', walk)
    caplog.set_level(logging.DEBUG)
    stops(layout.root)
    no_names_in_logs(caplog, layout)


def test_a_dangling_file_link_stops_the_first_pass(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src')
    try:
        os.symlink(tmp_path / 'nowhere.bin', layout.root / ml.MONTHS[0] / 'dangling.bin')
    except (OSError, NotImplementedError):
        pytest.skip('symlinks cannot be created on this host')
    stops(layout.root)


# ================================================================ organize(group_by_patient_id=True) (task 03)

def grouped(src, out, **kwargs):
    return org.organize(src, out, group_by_patient_id=True, **kwargs)


def row_tuples(report):
    return [(r.patient, r.plans, r.misc, r.unreadable, r.outcome, r.reason) for r in report.rows]


def under(folder):
    """Sorted file names (the SOPInstanceUID, for a MIM-layout file) of every file under folder."""
    return sorted(p.name for p in Path(folder).rglob('*') if p.is_file())


def out_listing(out):
    """Every entry of the output root but the lock and the report copies: patient folders, hidden partials, staging."""
    return sorted(p.name for p in Path(out).iterdir() if not p.name.startswith('organize_report') and p.name != org.LOCK_NAME)


def report_cells(out):
    with open(Path(out) / org.REPORT_NAME, newline='') as handle:
        return list(csv.reader(handle))


EMPTY_REPORT = [['patient', 'plan_count', 'misc_count', 'unreadable_count', 'outcome', 'reason']]


def after_first_pass(monkeypatch, action):
    """Run action(result) right after the first pass returns: the source changes between the two reads."""
    real = org._first_pass

    def first_pass_then(*args):
        result = real(*args)
        action(result)
        return result
    monkeypatch.setattr(org, '_first_pass', first_pass_then)


def summary_lines(caplog):
    return [m for m in (r.getMessage() for r in caplog.records) if 'patient folders' in m]


def planning_study(folder, pid, tag, date='20240105'):
    """CT + RTSTRUCT + RTPLAN + RTDOSE of one patient in one study; `tag` keeps file names apart inside one folder."""
    folder.mkdir(parents=True, exist_ok=True)
    ct = sd.write_ct_series(folder, np.zeros((3, 4, 4)), patient_id=pid, series_date=date, series_time='100000', prefix=f'ct{tag}')
    study = dict(patient_id=pid, study_uid=ct['study_uid'])
    struct = sd.write_rtstruct(folder / f'struct{tag}', ct, **study)
    plan = sd.write_rtplan(folder / f'plan{tag}', struct, np.zeros((2, 3)), plan_date=date, plan_time='110000', **study)
    sd.write_rtdose(folder / f'dose{tag}', np.ones((1, 2, 2)), plan_sop_uid=plan, **study)


MONTH_ONE, MONTH_TWO = ml.MONTHS


def build_mixed(root):
    """A MIM-shaped tree with plans: study folders mix two patients, one patient spans two months, the other is imaging-only."""
    planning_study(root / MONTH_ONE / 'study1', ml.PATIENT_A, 'a1')
    sd.write_ct_series(root / MONTH_ONE / 'study1', np.zeros((3, 4, 4)), patient_id=ml.PATIENT_B, prefix='ctb1')
    planning_study(root / MONTH_TWO / 'study2', ml.PATIENT_A, 'a2', date='20240301')
    sd.write_ct_series(root / MONTH_TWO / 'study2', np.zeros((2, 4, 4)), patient_id=ml.PATIENT_B, prefix='ctb2')


def presort(src, dest):
    """The same files in one folder per PatientID, named by it (what plain organize accepts)."""
    for path in sorted(p for p in Path(src).rglob('*') if p.is_file()):
        pid = pydicom.dcmread(path, stop_before_pixels=True).PatientID
        target = Path(dest) / pid / path.relative_to(src).as_posix().replace('/', '__')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def placed(out):
    """{(folder relative to out, SOPInstanceUID)} of every file the run published."""
    return {(p.parent.relative_to(out).as_posix(), pydicom.dcmread(p, stop_before_pixels=True).SOPInstanceUID)
            for p in Path(out).rglob('*') if p.is_file() and not p.name.startswith('organize_report') and p.name != org.LOCK_NAME}


# ---------------------------------------------------------------- the flag, units end to end (criteria 1-3)

def test_grouping_is_off_by_default():
    parameter = inspect.signature(org.organize).parameters['group_by_patient_id']
    assert parameter.default is False and parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_a_grouped_run_organizes_every_patient_from_the_mixed_tree(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', root_level=True)
    report = grouped(layout.root, tmp_path / 'out')
    a, b = layout.files[ml.PATIENT_A], layout.files[ml.PATIENT_B]
    assert row_tuples(report) == [(A, 0, len(a), 0, org.OUTCOME_ORGANIZED, ''), (B, 0, len(b), 0, org.OUTCOME_ORGANIZED, '')]
    assert under(tmp_path / 'out' / A) == sorted(p.name for p in a)
    assert under(tmp_path / 'out' / B) == sorted(p.name for p in b)  # the file directly in SRC included
    assert out_listing(tmp_path / 'out') == [A, B]


def report_rows(out):
    """The report file's data rows as a set of cell tuples (what the report says, whatever the row order)."""
    header, *rows = report_cells(out)
    assert header == EMPTY_REPORT[0]
    return {tuple(row) for row in rows}


def sop_sets(out):
    """{folder relative to out: {SOPInstanceUID}}: the plan_<n>/ and misc_files/ file sets of every patient."""
    sets = {}
    for folder, sop in placed(out):
        sets.setdefault(folder, set()).add(sop)
    return sets


@pytest.mark.parametrize('workers', [1, 2, 'auto'])
def test_a_grouped_run_equals_plain_organize_on_the_presorted_tree(tmp_path, workers):
    build_mixed(tmp_path / 'src')
    presort(tmp_path / 'src', tmp_path / 'sorted')
    one = grouped(tmp_path / 'src', tmp_path / 'out_grouped', workers=workers)
    plain = org.organize(tmp_path / 'sorted', tmp_path / 'out_plain')
    assert set(row_tuples(one)) == set(row_tuples(plain)) and len(one.rows) == len(plain.rows) == 2
    assert [r.plans for r in one.rows] == [2, 0]  # patient A has two plans, B only imaging
    assert report_rows(tmp_path / 'out_grouped') == report_rows(tmp_path / 'out_plain') and len(report_rows(tmp_path / 'out_plain')) == 2  # the report files, as sets
    grouped_sets, plain_sets = sop_sets(tmp_path / 'out_grouped'), sop_sets(tmp_path / 'out_plain')
    assert grouped_sets == plain_sets  # the same file set (by SOPInstanceUID) in every plan_<n>/ and misc_files/
    assert set(grouped_sets) == {f'{A}/plan_1', f'{A}/plan_2', f'{B}/misc_files'}
    assert placed(tmp_path / 'out_grouped') == placed(tmp_path / 'out_plain')
    assert out_listing(tmp_path / 'out_grouped') == out_listing(tmp_path / 'out_plain') == [A, B]  # nothing else is left in OUT


def test_a_root_level_file_is_organized_under_its_patient_and_still_equals_plain_organize(tmp_path):
    build_mixed(tmp_path / 'src')
    root_series = sd.write_ct_series(tmp_path / 'src', np.zeros((2, 4, 4)), patient_id=ml.PATIENT_B, prefix='ctroot')  # directly in SRC, no folder at all
    root_files = [p for p in (tmp_path / 'src').iterdir() if p.is_file()]
    assert root_series and len(root_files) == 2
    root_sops = {pydicom.dcmread(p, stop_before_pixels=True).SOPInstanceUID for p in root_files}
    presort(tmp_path / 'src', tmp_path / 'sorted')
    one = grouped(tmp_path / 'src', tmp_path / 'out_grouped')
    plain = org.organize(tmp_path / 'sorted', tmp_path / 'out_plain')
    assert [(r.patient, r.outcome) for r in one.rows] == [(A, org.OUTCOME_ORGANIZED), (B, org.OUTCOME_ORGANIZED)]
    held = {sop for sop in sop_sets(tmp_path / 'out_grouped')[f'{B}/misc_files']}
    assert root_sops <= held  # each root-level file sits under its own patient
    assert not root_sops & {sop for folder, sop in placed(tmp_path / 'out_grouped') if folder.startswith(A)}
    assert set(row_tuples(one)) == set(row_tuples(plain)) and sop_sets(tmp_path / 'out_grouped') == sop_sets(tmp_path / 'out_plain')


def output_of(out):
    """What a run left: every file's path and hash under OUT, and the report's rows (the report file's own name carries a time)."""
    return {path: digest for path, digest in ml.snapshot(out).items() if not Path(path).name.startswith('organize_report')}, report_rows(out)


def test_grouped_output_is_the_same_for_one_and_two_workers(tmp_path):
    build_mixed(tmp_path / 'src')
    one = grouped(tmp_path / 'src', tmp_path / 'out1')
    two = grouped(tmp_path / 'src', tmp_path / 'out2', workers=2)
    assert one.rows == two.rows
    assert placed(tmp_path / 'out1') == placed(tmp_path / 'out2') and placed(tmp_path / 'out1')


def test_grouped_output_is_the_same_for_workers_1_2_and_auto(tmp_path):
    build_mixed(tmp_path / 'src')
    runs = {workers: grouped(tmp_path / 'src', tmp_path / f'out_{workers}', workers=workers) for workers in (1, 2, 'auto')}
    assert runs[1].rows == runs[2].rows == runs['auto'].rows and len(runs[1].rows) == 2
    reference, rows = output_of(tmp_path / 'out_1')
    assert any(digest for digest in reference.values()) and rows
    assert output_of(tmp_path / 'out_2') == output_of(tmp_path / 'out_auto') == (reference, rows)  # same paths, same bytes, same report rows


def test_a_grouped_rerun_skips_and_overwrite_replaces(tmp_path):
    build_mixed(tmp_path / 'src')
    grouped(tmp_path / 'src', tmp_path / 'out')
    again = grouped(tmp_path / 'src', tmp_path / 'out')
    assert [(r.outcome, r.reason) for r in again.rows] == [(org.OUTCOME_SKIPPED, org.REASON_EXISTS)] * 2
    replaced = grouped(tmp_path / 'src', tmp_path / 'out', overwrite=True)
    assert [r.outcome for r in replaced.rows] == [org.OUTCOME_ORGANIZED] * 2


@pytest.mark.parametrize('workers', [1, 2, 'auto'])
def test_without_overwrite_an_existing_folder_is_skipped_and_with_overwrite_it_is_replaced(tmp_path, caplog, workers):
    build_mixed(tmp_path / 'src')
    out = tmp_path / 'out'
    grouped(tmp_path / 'src', out, workers=workers)
    first = output_of(out)
    stray = [out / A / 'stray_note', out / B / 'misc_files' / 'stray_note']  # a stray file shows whether a folder was left alone or replaced
    for path in stray:
        path.write_text('left by a person')
    marked = output_of(out)
    assert marked != first
    caplog.set_level(logging.INFO)
    again = grouped(tmp_path / 'src', out, workers=workers)
    assert [(r.patient, r.outcome, r.reason) for r in again.rows] == [(A, org.OUTCOME_SKIPPED, org.REASON_EXISTS), (B, org.OUTCOME_SKIPPED, org.REASON_EXISTS)]
    assert output_of(out)[0] == marked[0] and all(path.exists() for path in stray)  # skipped: not a byte touched
    assert report_rows(out) == {(A, '0', '0', '0', org.OUTCOME_SKIPPED, org.REASON_EXISTS), (B, '0', '0', '0', org.OUTCOME_SKIPPED, org.REASON_EXISTS)}
    caplog.clear()
    replaced = grouped(tmp_path / 'src', out, workers=workers, overwrite=True)
    assert [(r.patient, r.outcome, r.reason) for r in replaced.rows] == [(A, org.OUTCOME_ORGANIZED, ''), (B, org.OUTCOME_ORGANIZED, '')]
    assert not stray[0].exists()  # patient A has plans: its old folder is replaced
    assert stray[1].exists()  # patient B is imaging-only: with no plan to publish the old folder is kept (as plain organize does), hence '1 replaced, 1 kept'
    stray[1].unlink()
    assert output_of(out) == first  # the replaced folder equals the first run's, and nothing else changed
    assert summary_lines(caplog)[0].endswith('; 1 replaced, 1 kept')
    assert out_listing(out) == [A, B]  # no .old or .partial left behind


def test_the_source_tree_is_unchanged_after_a_grouped_run(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, zipped=True, root_level=True)  # unreadable files stop the run: covered below

    def state():
        return {p.relative_to(layout.root).as_posix(): p.read_bytes() for p in sorted(layout.root.rglob('*')) if p.is_file()}
    before = state()
    grouped(layout.root, tmp_path / 'out', workers=2)
    assert state() == before


def test_the_source_tree_is_unchanged_after_grouped_runs(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, zipped=True, hidden=True, root_level=True)
    late, _ = ml.write_instance(layout.root / 'late', ml.PATIENT_B, generate_uid(), generate_uid(), tags={'Rows': 4})
    ml.corrupt_late_value(late)
    extra_series, extra_study = generate_uid(), generate_uid()
    for _ in range(3):  # in place of the unreadable files that now stop the run (amended D4): keeps the tree as large
        ml.write_instance(layout.root / ml.MONTHS[1] / 'extra study', ml.PATIENT_A, extra_series, extra_study)
    before = ml.snapshot(layout.root)
    assert len([digest for digest in before.values() if digest]) >= 20
    grouped(layout.root, tmp_path / 'out', workers=2)  # organized and refused patients; blank, zipped and hidden files around them
    assert ml.snapshot(layout.root) == before
    grouped(layout.root, tmp_path / 'out')  # a rerun: every patient skipped
    grouped(layout.root, tmp_path / 'out', overwrite=True, workers='auto')  # a rerun that replaces
    assert ml.snapshot(layout.root) == before
    real = os.scandir
    with monkeypatch.context() as patch:  # a run stopped by the D7 stop
        patch.setattr(os, 'scandir', lambda path='.': (_ for _ in ()).throw(PermissionError(13, LEAK)) if not isinstance(path, int) and Path(path).name == ml.MONTHS[1] else real(path))
        with pytest.raises(ValueError):
            grouped(layout.root, tmp_path / 'out_stopped')
    assert ml.snapshot(layout.root) == before
    bad = ml.build_mim_layout(tmp_path / 'bad', unreadable=True, truncated=True)  # a run stopped by an unreadable header (amended D4)
    bad_before = ml.snapshot(bad.root)
    with pytest.raises(ValueError, match=re.escape(org.REASON_FIRST_PASS_UNREADABLE)):
        grouped(bad.root, tmp_path / 'out_unreadable', workers=2)
    assert ml.snapshot(bad.root) == bad_before


# ---------------------------------------------------------------- blank, unreadable, zip and root-level files end to end

def test_blank_zip_and_hidden_files_put_nothing_under_out_and_are_counted(tmp_path, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, zipped=True, hidden=True, root_level=True)
    caplog.set_level(logging.DEBUG)
    report = grouped(layout.root, tmp_path / 'out')
    out = tmp_path / 'out'
    never = {p.name for p in [*layout.blank_files, *layout.zips, *layout.hidden_files]}
    assert never.isdisjoint(under(out))  # no blank-ID, zipped or hidden file is copied
    assert patient_folder_name(ml.PATIENT_ZIPPED) not in out_listing(out) and patient_folder_name(ml.PATIENT_HIDDEN) not in out_listing(out)
    b = layout.files[ml.PATIENT_B]
    assert row_tuples(report) == [(A, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_SPLIT_SERIES),
                                  (B, 0, len(b), 0, org.OUTCOME_ORGANIZED, '')]
    assert under(out / B) == sorted(p.name for p in b)  # the root-level file is B's
    lines = [r.getMessage() for r in caplog.records]
    assert f'organize: first pass: {layout.walked} files, 2 patients, 3 blank ID, 0 unreadable, 1 zips skipped, workers 1' in lines
    no_names_in_logs(caplog, layout)


@pytest.mark.parametrize('kind', ['unreadable', 'truncated'])
def test_an_unreadable_header_stops_the_grouped_run_before_anything_is_copied(tmp_path, caplog, kind):
    # Amended D4: a file whose header does not parse names no patient, so it could be a missing slice of any of them.
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, zipped=True, root_level=True, **{kind: True})
    caplog.set_level(logging.DEBUG)
    out = tmp_path / 'out'
    with pytest.raises(ValueError) as stop:
        grouped(layout.root, out, workers=2)
    assert str(stop.value) == org.REASON_FIRST_PASS_UNREADABLE
    assert stop.value.__cause__ is None and stop.value.__context__ is None
    assert report_cells(out) == EMPTY_REPORT and out_listing(out) == []  # the empty report, no patient folder, no staging
    unreadable = len(layout.unreadable_files)
    assert unreadable > 0
    lines = [r.getMessage() for r in caplog.records]
    assert [line for line in lines if line.startswith('organize: first pass:')] == [
        f'organize: first pass: {layout.walked} files, 2 patients, 3 blank ID, {unreadable} unreadable, 1 zips skipped, workers 2']
    no_names_in_logs(caplog, layout)
    assert [name for name in layout.every_name() if name in str(stop.value)] == []
    for path in layout.unreadable_files:  # once the export is complete, the same tree organizes
        path.unlink()
    assert {r.outcome for r in grouped(layout.root, out).rows} <= {org.OUTCOME_ORGANIZED, org.OUTCOME_REFUSED}


def test_the_summary_line_is_unchanged_and_the_first_pass_zips_are_in_the_zips_skipped_slot(tmp_path, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src', zipped=True)
    caplog.set_level(logging.INFO)
    grouped(layout.root, tmp_path / 'out')
    a, b = len(layout.files[ml.PATIENT_A]), len(layout.files[ml.PATIENT_B])
    assert summary_lines(caplog) == [f'organize: 2 patient folders, 2 organized, 0 plan folders, {a + b} misc files, 0 unreadable files, '
                                     '0 zips, 0 zip members, 1 zips skipped; 0 replaced, 0 kept']


def test_a_grouped_run_adds_exactly_one_line_to_a_plain_runs_lines(tmp_path, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, zipped=True)
    caplog.set_level(logging.INFO)
    grouped(layout.root, tmp_path / 'out')
    lines = [r.getMessage() for r in caplog.records]
    extra = [line for line in lines if line.startswith('organize: first pass:')]
    assert extra == [f'organize: first pass: {layout.walked} files, 2 patients, 3 blank ID, 0 unreadable, 1 zips skipped, workers 1']
    others = [line for line in lines if line not in extra]
    assert [re.sub(r'\d', '#', line) for line in others] == [
        'organize: # of # patients done', 'organize: # of # patients done',
        'organize: # patient folders, # organized, # plan folders, # misc files, # unreadable files, # zips, # zip members, # zips skipped; # replaced, # kept',
        'organize: #.# s total, #.# s reading (summed over patients), #.# s copying (summed over patients), # files, workers #']


def test_plain_mode_logs_no_first_pass_line(tmp_path, caplog):
    root = tmp_path / 'src'
    planning_study(root / ml.PATIENT_A, ml.PATIENT_A, 'a')
    caplog.set_level(logging.INFO)
    org.organize(root, tmp_path / 'out')
    assert not [r for r in caplog.records if 'first pass' in r.getMessage()]


# ---------------------------------------------------------------- D8: the split-series guard

def test_a_series_with_blank_id_slices_refuses_its_patient_and_names_the_row_from_the_id(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True)
    report = grouped(layout.root, tmp_path / 'out')
    assert row_tuples(report)[0] == (A, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_SPLIT_SERIES)
    assert row_tuples(report)[1][0] == B and report.rows[1].outcome == org.OUTCOME_ORGANIZED  # the run goes on
    assert not (tmp_path / 'out' / A).exists()


def test_a_blank_id_slice_already_present_with_an_id_takes_nothing_away(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src')
    original = pydicom.dcmread(layout.files[ml.PATIENT_A][0], stop_before_pixels=True)
    ml.write_instance(layout.root / 'copies', ml.PATIENT_A, original.SeriesInstanceUID, original.StudyInstanceUID, sop_uid=original.SOPInstanceUID,
                      tags={'PatientID': None})  # the same slice again, without its PatientID
    report = grouped(layout.root, tmp_path / 'out')
    assert [r.outcome for r in report.rows] == [org.OUTCOME_ORGANIZED] * 2
    assert original.SOPInstanceUID in under(tmp_path / 'out' / A)


def test_blank_id_files_of_a_series_the_patient_does_not_hold_do_not_refuse_it(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src')
    ml.write_instance(layout.root / 'elsewhere', ml.PATIENT_A, generate_uid(), generate_uid(), tags={'PatientID': ''})  # a series of its own
    ml.write_instance(layout.root / 'elsewhere', ml.PATIENT_A, '', generate_uid(), tags={'PatientID': None, 'SeriesInstanceUID': None})  # no series at all
    report = grouped(layout.root, tmp_path / 'out')
    assert [r.outcome for r in report.rows] == [org.OUTCOME_ORGANIZED] * 2


REFUSED = pydicom.DataElement('PatientID', 'OB', b'SYNTHETIC_\xff1')  # a real file holds it; the path contract refuses it


def with_refused_id(path):
    ds = pydicom.dcmread(path)
    ds['PatientID'] = REFUSED
    ds.save_as(path)


@pytest.mark.parametrize('workers', [1, 2])
def test_a_series_with_slices_of_a_refused_id_refuses_its_patient_too(tmp_path, workers):
    layout = ml.build_mim_layout(tmp_path / 'src')
    with_refused_id(layout.files[ml.PATIENT_A][0])  # one of the two slices of series a1
    assert first_pass(layout.root).blank == 0  # it is in a (refused) unit, not a blank-ID file
    report = grouped(layout.root, tmp_path / 'out', workers=workers)
    assert {(r.patient, r.outcome, r.reason) for r in report.rows} == {
        (A, org.OUTCOME_REFUSED, org.REASON_SPLIT_SERIES), (B, org.OUTCOME_ORGANIZED, ''), ('', org.OUTCOME_REFUSED, 'PATIENT_ID_INVALID')}
    assert not (tmp_path / 'out' / A).exists()


def test_a_refused_id_copy_of_a_slice_or_a_series_of_its_own_takes_nothing_away(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src')
    original = pydicom.dcmread(layout.files[ml.PATIENT_A][0], stop_before_pixels=True)
    copy, _ = ml.write_instance(layout.root / 'copies', ml.PATIENT_A, original.SeriesInstanceUID, original.StudyInstanceUID, sop_uid=original.SOPInstanceUID)
    other, _ = ml.write_instance(layout.root / 'elsewhere', ml.PATIENT_A, generate_uid(), generate_uid())
    with_refused_id(copy), with_refused_id(other)
    report = grouped(layout.root, tmp_path / 'out')
    assert {(r.patient, r.outcome) for r in report.rows} == {(A, org.OUTCOME_ORGANIZED), (B, org.OUTCOME_ORGANIZED), ('', org.OUTCOME_REFUSED)}


# ---------------------------------------------------------------- D9: changed between the two reads

CHANGES = {'blank': None, 'empty': '', 'whitespace': '   ', 'another id': ml.PATIENT_B}


@pytest.mark.parametrize('new_id', CHANGES.values(), ids=CHANGES.keys())
def test_a_file_changed_between_the_reads_refuses_its_patient_and_the_run_goes_on(tmp_path, monkeypatch, caplog, new_id):
    layout = ml.build_mim_layout(tmp_path / 'src')
    victim = layout.files[ml.PATIENT_A][1]
    after_first_pass(monkeypatch, lambda _: ml.rewrite_instance(victim, PatientID=new_id))
    caplog.set_level(logging.DEBUG)
    report = grouped(layout.root, tmp_path / 'out')
    assert row_tuples(report) == [(A, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_SOURCE_CHANGED),
                                  (B, 0, len(layout.files[ml.PATIENT_B]), 0, org.OUTCOME_ORGANIZED, '')]
    assert out_listing(tmp_path / 'out') == [B]
    no_names_in_logs(caplog, layout)


def test_the_changed_reason_is_a_fixed_text_apart_from_the_other_refusals():
    texts = [org.REASON_SOURCE_CHANGED, org.REASON_FULL_READ_FAILED, org.REASON_IO_ERROR, org.REASON_SPLIT_SERIES, org.REASON_NO_SOP_UID]
    assert len(set(texts)) == 5 and all(isinstance(t, str) and t and 'SYNTHETIC' not in t for t in texts)


def test_two_ids_that_sanitize_alike_with_one_file_switched_between_them_refuse_with_the_changed_reason(tmp_path, monkeypatch):
    spaced, underscored = ' SYNTHETIC_X_Y', 'SYNTHETIC_X_Y'  # they differ only in padding: one folder name
    name = patient_folder_name(underscored)
    assert patient_folder_name(spaced) == name
    root, study = tmp_path / 'src', generate_uid()
    spaced_files = [ml.write_instance(root / 'm' / 's', spaced, generate_uid(), study)[0] for _ in range(2)]
    ml.write_instance(root / 'm' / 's', underscored, generate_uid(), study)
    after_first_pass(monkeypatch, lambda _: ml.rewrite_instance(spaced_files[0], PatientID=underscored))  # the folder names stay equal
    report = grouped(root, tmp_path / 'out')
    assert row_tuples(report) == [(name, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_SOURCE_CHANGED),
                                  (name, 0, 1, 0, org.OUTCOME_ORGANIZED, '')]


def test_trailing_padding_is_stripped_by_pydicom_so_it_is_not_a_change(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    victim = layout.files[ml.PATIENT_A][0]
    after_first_pass(monkeypatch, lambda _: ml.rewrite_instance(victim, PatientID=ml.PATIENT_A + ' '))  # trailing padding: pydicom strips it, so it is the same id
    report = grouped(layout.root, tmp_path / 'out')
    assert [r.outcome for r in report.rows] == [org.OUTCOME_ORGANIZED] * 2


# ---------------------------------------------------------------- D10: unreadable only on the full read

def late_failure_layout(tmp_path):
    """The default layout plus one more file of patient A whose Rows value fails conversion: only the full read notices."""
    layout = ml.build_mim_layout(tmp_path / 'src')
    path, _ = ml.write_instance(layout.root / 'late', ml.PATIENT_A, generate_uid(), generate_uid(), tags={'Rows': 4})
    ml.corrupt_late_value(path)
    return layout, path


def test_the_late_failure_fixture_passes_the_tag_limited_read_and_fails_the_full_one(tmp_path):
    _, path = late_failure_layout(tmp_path)
    assert dicom_io.read_header_ids(path).patient_id == ml.PATIENT_A  # the first pass accepts it
    with pytest.raises(OSError) as full:
        dicom_io.read_header_grouped(path)
    assert str(full.value) == dicom_io.REASON_UNREADABLE and not isinstance(full.value, dicom_io.HeaderIOError)


def test_a_header_that_fails_only_on_the_full_read_refuses_its_patient_with_its_own_reason(tmp_path, caplog):
    layout, path = late_failure_layout(tmp_path)
    caplog.set_level(logging.DEBUG)
    report = grouped(layout.root, tmp_path / 'out')
    assert row_tuples(report) == [(A, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_FULL_READ_FAILED),
                                  (B, 0, len(layout.files[ml.PATIENT_B]), 0, org.OUTCOME_ORGANIZED, '')]
    assert org.REASON_FULL_READ_FAILED != org.REASON_SOURCE_CHANGED
    assert 'first pass: ' in '\n'.join(r.getMessage() for r in caplog.records) and ', 0 unreadable,' in '\n'.join(r.getMessage() for r in caplog.records)
    assert out_listing(tmp_path / 'out') == [B]
    no_names_in_logs(caplog, layout)


def test_a_file_that_no_longer_reads_as_dicom_refuses_with_the_full_read_reason(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    victim = layout.files[ml.PATIENT_A][0]
    after_first_pass(monkeypatch, lambda _: victim.write_bytes(b'free text, no preamble'))
    report = grouped(layout.root, tmp_path / 'out')
    assert (report.rows[0].patient, report.rows[0].outcome, report.rows[0].reason) == (A, org.OUTCOME_REFUSED, org.REASON_FULL_READ_FAILED)
    assert report.rows[1].outcome == org.OUTCOME_ORGANIZED


def test_a_file_cut_inside_its_header_between_the_reads_refuses_with_the_full_read_reason(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    victim = layout.files[ml.PATIENT_A][0]
    after_first_pass(monkeypatch, lambda _: victim.write_bytes(victim.read_bytes()[:ml.CUT_INSIDE_FIRST_ELEMENT]))
    report = grouped(layout.root, tmp_path / 'out')
    assert report.rows[0].reason == org.REASON_FULL_READ_FAILED and report.rows[1].outcome == org.OUTCOME_ORGANIZED


def test_a_changed_file_outranks_an_unreadable_one_and_both_refuse_the_patient(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    changed, broken = layout.files[ml.PATIENT_A][:2]

    def change(_):
        ml.rewrite_instance(changed, PatientID=None)
        broken.write_bytes(b'free text, no preamble')
    after_first_pass(monkeypatch, change)
    report = grouped(layout.root, tmp_path / 'out')
    assert report.rows[0].outcome == org.OUTCOME_REFUSED and report.rows[0].reason == org.REASON_SOURCE_CHANGED


# ---------------------------------------------------------------- I/O errors in task A and B

class FailingPreamble:
    """A file object whose preamble read raises: stands in for an I/O error after the open succeeded."""

    def __init__(self, handle):
        self.handle = handle

    def read(self, *args):
        raise PermissionError(13, LEAK)

    def seek(self, *args):
        return self.handle.seek(*args)

    def close(self):
        self.handle.close()


def io_injections(victim):
    real = open

    def at_open(path, *args, **kwargs):
        if Path(path) == victim:
            raise PermissionError(13, LEAK)
        return real(path, *args, **kwargs)

    def at_preamble(path, *args, **kwargs):
        handle = real(path, *args, **kwargs)
        return FailingPreamble(handle) if Path(path) == victim else handle
    return {'open': at_open, 'preamble read': at_preamble}


@pytest.mark.parametrize('where', ['open', 'preamble read'])
def test_an_oserror_at_open_or_preamble_read_in_task_a_is_that_patients_io_row_not_the_full_read_reason(tmp_path, monkeypatch, caplog, where):
    layout = ml.build_mim_layout(tmp_path / 'src')
    injected = io_injections(layout.files[ml.PATIENT_A][1])[where]
    after_first_pass(monkeypatch, lambda _: monkeypatch.setattr(dicom_io, 'open', injected, raising=False))  # the first pass read it fine
    caplog.set_level(logging.DEBUG)
    report = grouped(layout.root, tmp_path / 'out')
    assert row_tuples(report) == [(A, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_IO_ERROR),
                                  (B, 0, len(layout.files[ml.PATIENT_B]), 0, org.OUTCOME_ORGANIZED, '')]
    assert org.REASON_IO_ERROR != org.REASON_FULL_READ_FAILED and out_listing(tmp_path / 'out') == [B]
    no_names_in_logs(caplog, layout)


def test_an_oserror_copying_in_task_b_is_that_patients_io_row_named_from_the_id(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    real = org._copy_all

    def copy_all(paths, folder, staging=None):
        if A in folder.parent.name:  # the partial folder of patient A (named .<name>.partial)
            raise PermissionError(13, LEAK)
        return real(paths, folder, staging)
    monkeypatch.setattr(org, '_copy_all', copy_all)
    caplog.set_level(logging.DEBUG)
    report = grouped(layout.root, tmp_path / 'out')
    assert row_tuples(report)[0] == (A, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_IO_ERROR)
    assert report.rows[1].outcome == org.OUTCOME_ORGANIZED and out_listing(tmp_path / 'out') == [B]
    no_names_in_logs(caplog, layout)


def test_a_blank_sop_instance_uid_still_refuses_with_no_sop_uid(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src')
    ml.write_instance(layout.root / 'nosop', ml.PATIENT_A, generate_uid(), generate_uid(), tags={'SOPInstanceUID': ''})
    report = grouped(layout.root, tmp_path / 'out')
    assert row_tuples(report)[0] == (A, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_NO_SOP_UID)
    assert report.rows[1].outcome == org.OUTCOME_ORGANIZED


# ---------------------------------------------------------------- task A reads only the unit's paths

def test_task_a_reads_only_the_units_paths_with_no_walk_and_no_zip_staging(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src', zipped=True)

    def forbidden(*args, **kwargs):
        raise AssertionError('task A walked or staged')
    monkeypatch.setattr(org, '_walk', forbidden)
    monkeypatch.setattr(org, '_stage_zips', forbidden)
    monkeypatch.setattr(zipfile, 'ZipFile', forbidden)
    unit = org.Unit(ml.PATIENT_A, ml.PATIENT_A, sorted(layout.files[ml.PATIENT_A]))
    staging = tmp_path / 'staging'
    staging.mkdir()
    name, refusal, cases, misc, unreadable, walked, _, kept_staging, zips, members, skipped = org._read_unit(unit, ('Acuity',), None, staging, frozenset())
    assert (name, refusal, cases, unreadable, walked, kept_staging, zips, members, skipped) == (ml.PATIENT_A, None, [], 0, len(unit.paths), None, 0, 0, 0)
    assert sorted(misc) == unit.paths  # CT only: no plan, so every file is left over
    assert list(staging.iterdir()) == []


def test_task_a_names_its_refusals_from_the_unit_never_from_a_folder(tmp_path):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True)
    unit = org.Unit(ml.PATIENT_A, 'SYNTHETIC_unit_name', sorted(layout.files[ml.PATIENT_A]))  # the files sit in folders of other names
    blank = frozenset(layout.blank_pairs)
    name, refusal, *_ = org._read_unit(unit, ('Acuity',), None, tmp_path, blank)
    assert name == 'SYNTHETIC_unit_name' and refusal[0].patient == 'SYNTHETIC_unit_name' and refusal[0].reason == org.REASON_SPLIT_SERIES


def test_failure_rows_and_the_worker_take_a_unit(tmp_path):
    unit = org.Unit('SYNTHETIC_a b', 'SYNTHETIC_a_b', [tmp_path / 'missing'])
    assert org._failure_row(unit, org.REASON_IO_ERROR) == org.PatientRow('SYNTHETIC_a_b', 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_IO_ERROR)

    def raises(unit, *args):
        raise OSError(13, LEAK)
    assert org._worker(raises, unit) == (None, org.PatientRow('SYNTHETIC_a_b', 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_IO_ERROR))

    def bug(unit, *args):
        raise KeyError(LEAK)
    stop = org._worker(bug, unit)
    assert isinstance(stop, pool.Stop) and stop.value == (None, org.PatientRow('SYNTHETIC_a_b', 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_INTERNAL))


def test_a_folder_still_names_a_plain_failure_row_from_its_sanitized_name(tmp_path):
    assert org._failure_row(tmp_path / 'SYNTHETIC a', org.REASON_IO_ERROR).patient == 'SYNTHETIC_a'


@pytest.mark.parametrize('workers', [1, 2])
def test_the_per_patient_seams_take_a_unit(tmp_path, workers, caplog):
    import pool_workers
    layout = ml.build_mim_layout(tmp_path / 'src')
    caplog.set_level(logging.DEBUG)
    report = grouped(layout.root, tmp_path / 'out', workers=workers, _read_fn=pool_workers.organize_read_unit_b_fails, _copy_fn=pool_workers.organize_copy)
    assert row_tuples(report) == [(A, 0, 0, 0, org.OUTCOME_ORGANIZED, ''), (B, 0, 0, 0, org.OUTCOME_REFUSED, org.REASON_IO_ERROR)]
    assert 'SYNTHETIC_unreadable' not in '\n'.join(r.getMessage() for r in caplog.records)
    no_names_in_logs(caplog, layout)


# ---------------------------------------------------------------- name claims

@pytest.mark.parametrize('ids', [('SYNTHETIC_Case', 'SYNTHETIC_case'), ('SYNTHETIC_k/z', 'SYNTHETIC_k_z')], ids=['case', 'replaced character'])
def test_two_ids_differing_only_by_case_or_a_replaced_character_give_two_folders(tmp_path, ids):
    root, study = tmp_path / 'src', generate_uid()
    for n, pid in enumerate(ids):
        ml.write_instance(root / 'm' / f'SYNTHETIC_{n}', pid, generate_uid(), study)
    report = grouped(root, tmp_path / 'out')
    names = [patient_folder_name(pid) for pid in ids]
    assert len({name.casefold() for name in names}) == 2  # distinct even on a case-insensitive file system
    assert [(r.patient, r.outcome, r.reason) for r in report.rows] == [(name, org.OUTCOME_ORGANIZED, '') for name in names]
    assert out_listing(tmp_path / 'out') == sorted(names)


def test_two_ids_differing_only_by_whitespace_collide_on_the_name_claim(tmp_path):
    padded, plain = ' SYNTHETIC_pad', 'SYNTHETIC_pad'
    root, study = tmp_path / 'src', generate_uid()
    for pid in (padded, plain):
        ml.write_instance(root / 'm' / generate_uid(), pid, generate_uid(), study)
    name = patient_folder_name(plain)
    assert patient_folder_name(padded) == name
    first = org._first_pass(root, 1)
    assert [u.patient_id for u in first.units] == [padded, plain] and {u.name for u in first.units} == {name}  # two units, one folder name
    report = grouped(root, tmp_path / 'out')
    assert [(r.patient, r.outcome, r.reason) for r in report.rows] == [(name, org.OUTCOME_ORGANIZED, ''),
                                                                      (name, org.OUTCOME_REFUSED, org.REASON_NAME_CLAIMED)]
    assert out_listing(tmp_path / 'out') == [name]
    assert len(under(tmp_path / 'out' / name)) == 1  # never a merged folder


@pytest.mark.parametrize('workers', [1, 2])
def test_ids_that_collide_after_sanitizing_give_one_folder_and_the_first_sorting_id_claims_it(tmp_path, workers):
    ids = ['  SYNTHETIC_k_z', ' SYNTHETIC_k_z', 'SYNTHETIC_k_z']  # they differ only in padding; the exact strings sort in this order
    name = patient_folder_name(ids[-1])
    assert ids == sorted(ids) and {patient_folder_name(pid) for pid in ids} == {name}
    root, study, files = tmp_path / 'src', generate_uid(), {}
    for folder, pid in zip(('SYNTHETIC_m3', 'SYNTHETIC_m2', 'SYNTHETIC_m1'), ids, strict=True):  # the claimant's file sits in the LAST folder: the claim follows the ID, not the path order
        files[pid] = [ml.write_instance(root / folder, pid, generate_uid(), study)[0]]
    files[ids[0]].append(ml.write_instance(root / 'SYNTHETIC_m3', ids[0], generate_uid(), study)[0])  # the claimant holds two files
    report = grouped(root, tmp_path / 'out', workers=workers)
    assert [(r.outcome, r.reason) for r in report.rows] == [(org.OUTCOME_ORGANIZED, ''), (org.OUTCOME_REFUSED, org.REASON_NAME_CLAIMED), (org.OUTCOME_REFUSED, org.REASON_NAME_CLAIMED)]
    assert [r.patient for r in report.rows] == [name] * 3
    assert len(out_listing(tmp_path / 'out')) == 1  # one folder, never a merged one
    held = {p.name for p in (tmp_path / 'out').rglob('*') if p.is_file() and not p.name.startswith('organize_report') and p.name != org.LOCK_NAME}
    assert held == {p.name for p in files[ids[0]]} and len(held) == 2  # only the claimant's two files


# ---------------------------------------------------------------- root checks come before the first pass (criterion 13)

def forbid_first_pass(monkeypatch):
    def first_pass(*args):
        raise AssertionError('the first pass ran before the root check')
    monkeypatch.setattr(org, '_first_pass', first_pass)


def test_an_output_inside_the_source_is_refused_before_the_first_pass(tmp_path, monkeypatch):
    layout = ml.build_mim_layout(tmp_path / 'src')
    forbid_first_pass(monkeypatch)
    with pytest.raises(ValueError) as refused:
        grouped(layout.root, layout.root / 'out')
    assert str(refused.value) == org.REASON_OUTSIDE_SRC and not (layout.root / 'out').exists()


def test_a_source_inside_the_output_is_refused_under_overwrite_before_the_first_pass(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    layout = ml.build_mim_layout(out / 'src')
    forbid_first_pass(monkeypatch)
    with pytest.raises(ValueError) as refused:
        grouped(layout.root, out, overwrite=True)
    assert str(refused.value) == dicom_io.REASON_INPUT_INSIDE_OUTPUT
    assert out_listing(out) == ['src']


# ---------------------------------------------------------------- the D7 stop through organize()

def stop_through_organize(monkeypatch, layout, out, reason, caplog, workers=1):
    caplog.set_level(logging.DEBUG)
    with pytest.raises(ValueError) as stop:
        grouped(layout.root, out, workers=workers)
    assert str(stop.value) == reason and stop.value.__cause__ is None and stop.value.__context__ is None
    assert report_cells(out) == EMPTY_REPORT  # the empty report is written
    assert out_listing(out) == []  # no patient folder, no staging, no partial
    no_names_in_logs(caplog, layout)
    monkeypatch.undo()
    assert [r.outcome for r in grouped(layout.root, out).rows] == [org.OUTCOME_ORGANIZED] * 2  # the lock was released


def unlistable(monkeypatch, layout):
    real, locked = os.scandir, ml.MONTHS[1]

    def scandir(path='.'):
        if not isinstance(path, int) and Path(path).name == locked:
            raise PermissionError(13, LEAK)
        return real(path)
    monkeypatch.setattr(os, 'scandir', scandir)


def test_an_unlistable_folder_stops_the_run_with_an_empty_report_and_nothing_published(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    unlistable(monkeypatch, layout)
    stop_through_organize(monkeypatch, layout, tmp_path / 'out', org.REASON_FIRST_PASS_IO, caplog)


def test_an_injected_oserror_in_the_first_pass_stops_the_run(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    real = org._has_preamble

    def has_preamble(path):
        if path == layout.files[ml.PATIENT_B][1]:
            raise PermissionError(13, LEAK)
        return real(path)
    monkeypatch.setattr(org, '_has_preamble', has_preamble)
    stop_through_organize(monkeypatch, layout, tmp_path / 'out', org.REASON_FIRST_PASS_IO, caplog)


def test_a_folder_link_stops_the_run_with_the_link_reason(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    real = os.path.islink
    monkeypatch.setattr(os.path, 'islink', lambda p: Path(p).name == ml.MONTHS[1] or real(p))
    stop_through_organize(monkeypatch, layout, tmp_path / 'out', org.REASON_FIRST_PASS_LINK, caplog)


def test_an_internal_error_in_the_first_pass_aborts_with_the_report_written_and_the_lock_released(tmp_path, monkeypatch, caplog):
    layout = ml.build_mim_layout(tmp_path / 'src')
    monkeypatch.setattr(org, '_read_batch', lambda label, paths: (_ for _ in ()).throw(KeyError(LEAK)))
    caplog.set_level(logging.DEBUG)
    with pytest.raises(org.OrganizeAborted) as aborted:
        grouped(layout.root, tmp_path / 'out')
    assert str(aborted.value) == org.REASON_INTERNAL
    assert report_cells(tmp_path / 'out') == EMPTY_REPORT and out_listing(tmp_path / 'out') == []
    no_names_in_logs(caplog, layout)
    monkeypatch.undo()
    assert [r.outcome for r in grouped(layout.root, tmp_path / 'out').rows] == [org.OUTCOME_ORGANIZED] * 2


def test_an_empty_source_writes_an_empty_report_and_no_summary_stop(tmp_path, caplog):
    (tmp_path / 'src').mkdir()
    caplog.set_level(logging.INFO)
    assert grouped(tmp_path / 'src', tmp_path / 'out').rows == []
    assert report_cells(tmp_path / 'out') == EMPTY_REPORT
    assert summary_lines(caplog) == ['organize: 0 patient folders, 0 organized, 0 plan folders, 0 misc files, 0 unreadable files, 0 zips, 0 zip members, '
                                     '0 zips skipped; 0 replaced, 0 kept']


# ---------------------------------------------------------------- the whole run leaks nothing

@pytest.mark.parametrize('unreadable', [False, True])
def test_a_grouped_run_over_every_kind_of_file_logs_no_name(tmp_path, caplog, unreadable):
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, unreadable=unreadable, truncated=unreadable, zipped=True, hidden=True, root_level=True)
    late, _ = ml.write_instance(layout.root / 'late-value', ml.PATIENT_B, generate_uid(), generate_uid(), tags={'Rows': 4})
    ml.corrupt_late_value(late)
    caplog.set_level(logging.DEBUG)
    if unreadable:  # amended D4: the run stops
        with pytest.raises(ValueError) as stop:
            grouped(layout.root, tmp_path / 'out', workers=2)
        assert [name for name in layout.every_name() if name in f'{stop.value!s} {stop.value!r}'] == []
    else:
        grouped(layout.root, tmp_path / 'out', workers=2)
    no_names_in_logs(caplog, layout)


def test_no_name_reaches_a_log_record_or_an_exception_across_runs_that_hit_every_refusal_and_stop(tmp_path, caplog, monkeypatch):
    # Grouped mode cannot reach REASON_MIXED_IDS, NO_DICOM, NO_ID, OUTSIDE_ROOT or the zip refusals (a unit holds one PatientID, zips are never staged).
    ext_pid, claimed_pid, nosop_pid = ' SYNTHETIC_MIM_C', 'SYNTHETIC_MIM_C', 'SYNTHETIC_MIM_NOSOP'  # padding only: ext_pid sorts first and claims
    ext_name = patient_folder_name(ext_pid)
    assert patient_folder_name(claimed_pid) == ext_name
    layout = ml.build_mim_layout(tmp_path / 'src', blank_id=True, zipped=True, hidden=True, root_level=True)  # unreadable files: a second tree below
    late, _ = ml.write_instance(layout.root / 'SYNTHETIC_late_dir', ml.PATIENT_B, generate_uid(), generate_uid(), tags={'Rows': 4})
    ml.corrupt_late_value(late)  # patient B: refused, the full read fails
    victim, _ = ml.write_instance(layout.root / 'SYNTHETIC_c_dir', ext_pid, generate_uid(), generate_uid())  # patient C: organized, and the target of the injections
    ml.write_instance(layout.root / 'SYNTHETIC_c_dir', claimed_pid, generate_uid(), generate_uid())  # the same folder name as C: NAME_CLAIMED
    ml.write_instance(layout.root / 'SYNTHETIC_nosop_dir', nosop_pid, generate_uid(), generate_uid(), tags={'SOPInstanceUID': ''})  # NO_SOP_UID
    ids = {ml.PATIENT_A, ml.PATIENT_B, ext_pid, claimed_pid, nosop_pid}
    rows, stops_seen = set(), set()
    caplog.set_level(logging.DEBUG)

    def run(out, **kwargs):
        try:
            report = grouped(layout.root, tmp_path / out, **kwargs)
        except (ValueError, org.OrganizeAborted) as stop:
            assert stop.__cause__ is None and stop.__context__ is None  # nothing of an original error is chained
            stops_seen.add(str(stop))
            exception_text.extend([str(stop), repr(stop), *map(str, stop.args)])
            return None
        rows.update(r.reason for r in report.rows)
        return report

    def failing(error):
        def raiser(*args, **kwargs):
            raise error
        return raiser

    exception_text = []
    original = victim.read_bytes()
    real_scandir, real_islink, real_preamble, real_copy = os.scandir, os.path.islink, org._has_preamble, org._copy_all

    run('out', workers=2)  # B, A, the collision, the missing SOPInstanceUID, blank, zipped and hidden files in one run
    run('out')  # a rerun: REASON_EXISTS
    run('out', overwrite=True, workers='auto')
    with monkeypatch.context() as patch:  # D9: a file of patient C turns blank between the reads
        after_first_pass(patch, lambda _: ml.rewrite_instance(victim, PatientID=None))
        run('out_changed')
    victim.write_bytes(original)
    for where, injected in io_injections(victim).items():  # an I/O error in task A
        with monkeypatch.context() as patch:
            after_first_pass(patch, lambda _, patch=patch, injected=injected: patch.setattr(dicom_io, 'open', injected, raising=False))
            run(f'out_io_{where.split()[0]}')
    with monkeypatch.context() as patch:  # an I/O error in task B
        patch.setattr(org, '_copy_all', lambda paths, folder, staging=None: failing(PermissionError(13, LEAK))() if ext_name in folder.parent.name else real_copy(paths, folder, staging))
        copied = run('out_copy')
    assert (ext_name, org.REASON_IO_ERROR) in [(r.patient, r.reason) for r in copied.rows]
    stops = {  # the stops: each patches one seam and writes nothing
        'out_list': (os, 'scandir', lambda path='.': failing(PermissionError(13, LEAK))() if not isinstance(path, int) and Path(path).name == ml.MONTHS[1] else real_scandir(path)),
        'out_preamble': (org, '_has_preamble', lambda path: failing(PermissionError(13, LEAK))() if path == victim else real_preamble(path)),
        'out_link': (os.path, 'islink', lambda p: Path(p).name == ml.MONTHS[1] or real_islink(p)),
        'out_internal': (org, '_read_batch', failing(KeyError(LEAK))),
        'out_locked': (dicom_io, 'lock_root', failing(ValueError(org.REASON_LOCKED))),
    }
    for out, (owner, attribute, replacement) in stops.items():
        with monkeypatch.context() as patch:
            patch.setattr(owner, attribute, replacement)
            run(out)
    inner = ml.build_mim_layout(tmp_path / 'inner' / 'src')  # a second tree, only to hold SRC inside OUT
    for src, out, kwargs in ((layout.root, layout.root / 'out_inside', {}), (inner.root, tmp_path / 'inner', {'overwrite': True})):  # the two root checks
        with pytest.raises(ValueError) as stop:
            grouped(src, out, **kwargs)
        stops_seen.add(str(stop.value))
        exception_text.extend([str(stop.value), repr(stop.value)])
    bad = ml.build_mim_layout(tmp_path / 'bad' / 'src', unreadable=True, truncated=True)  # a second tree: the unreadable-header stop (amended D4)
    try:
        grouped(bad.root, tmp_path / 'bad' / 'out', workers=2)
    except ValueError as stop:
        assert stop.__cause__ is None and stop.__context__ is None
        stops_seen.add(str(stop))
        exception_text.extend([str(stop), repr(stop)])
    names_extra = inner.every_name() | bad.every_name()

    assert {org.REASON_EXISTS, org.REASON_NAME_CLAIMED, org.REASON_SPLIT_SERIES, org.REASON_SOURCE_CHANGED, org.REASON_FULL_READ_FAILED,
            org.REASON_IO_ERROR, org.REASON_NO_SOP_UID} <= rows
    assert {org.REASON_FIRST_PASS_IO, org.REASON_FIRST_PASS_LINK, org.REASON_FIRST_PASS_UNREADABLE, org.REASON_OUTSIDE_SRC, dicom_io.REASON_INPUT_INSIDE_OUTPUT,
            org.REASON_LOCKED, org.REASON_INTERNAL} <= stops_seen
    text = '\n'.join([*(f'{r.getMessage()}\n{r.exc_text or ""}' for r in caplog.records), *exception_text])
    assert caplog.records and LEAK not in text
    names = layout.every_name() | names_extra | ids | {tmp_path.as_posix(), str(tmp_path)}
    assert [name for name in names if name in text] == []

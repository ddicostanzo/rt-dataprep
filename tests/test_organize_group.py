"""organize, grouped first pass (spec D2-D5, D7, D8, D11, D12): units by exact PatientID from a MIM-layout tree. Every tree is synthetic."""
import logging
import os
import zipfile
from pathlib import Path

import mim_layout as ml
import pytest
from pydicom.uid import generate_uid

from rt_dataprep import dicom_io, pool
from rt_dataprep import organize as org

LEAK = 'SYNTHETIC_secret_message'  # what an injected error carries: it must never reach a log line or an exception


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
    assert [u.name for u in result.units] == sorted(ids)


def test_a_unit_name_is_the_sanitized_id_and_the_id_itself_is_not(tmp_path):
    root = tmp_path / 'src'
    ml.write_instance(root, 'SYNTHETIC_a b/c', generate_uid(), generate_uid())
    (unit,) = first_pass(root).units
    assert (unit.patient_id, unit.name) == ('SYNTHETIC_a b/c', 'SYNTHETIC_a_b_c')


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
        if Path(path).name == locked:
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

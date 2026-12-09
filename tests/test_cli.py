"""CLI (task-06, task-03 of F2b): `python -m rt_dataprep convert` and `preprocess`, always run as a subprocess. Every tree is synthetic and built in tmp_path."""
import csv
import dataclasses
import json
import os
import re
import subprocess
import sys

import lock_holder
from marks import posix_only
import pytest
import SimpleITK as sitk
from test_convert import PID, hide_entries, make_plan
from test_preprocess import DOSE_SPLIT, FOUR_STEPS, HALF_OUT, SMALL, box, report_rows, series_cells, write_plan

from rt_dataprep import convert as conv
from rt_dataprep import dicom_io
from rt_dataprep import pool
from rt_dataprep import preprocess as pre
from rt_dataprep import __main__ as cli
from rt_dataprep import split as sp
from rt_dataprep.manifest import MANIFEST_NAME


@pytest.fixture
def org(tmp_path):
    root = tmp_path / 'org'
    make_plan(root / PID / 'plan_1')
    return root


def run_convert(org, out):
    return subprocess.run([sys.executable, '-m', 'rt_dataprep', 'convert', str(org), str(out)], capture_output=True, text=True)


def test_a2_12_convert_runs_end_to_end_and_writes_the_report(tmp_path, org):
    out = tmp_path / 'out'
    result = run_convert(org, out)
    assert result.returncode == 0
    with open(out / conv.REPORT_NAME, newline='') as handle:
        assert [(r['patient'], r['folder'], r['outcome']) for r in csv.DictReader(handle)] == [(PID, 'plan_1', 'converted')]
    assert sorted(p.name for p in (out / PID / 'plan_1').iterdir()) == ['planning_ct.nii.gz', 'series.json']
    assert PID not in result.stdout + result.stderr and str(tmp_path) not in result.stdout + result.stderr


@pytest.mark.parametrize('where', ['same', 'inside'])
def test_out_inside_org_exits_1_with_the_reason_and_no_path(tmp_path, org, where):
    out = org if where == 'same' else org / 'deeper' / 'out'
    result = run_convert(org, out)
    assert result.returncode == 1
    assert result.stderr == f'rt_dataprep: {conv.REASON_OUTSIDE_ORG}\n' and result.stdout == ''
    assert not (org / 'deeper').exists() and not (org / conv.REPORT_NAME).exists()


def test_oserror_exits_1_with_a_path_free_message(tmp_path, org):
    blocker = tmp_path / 'blocker'
    blocker.write_text('a file, not a folder')
    result = run_convert(org, blocker / 'out')  # the output root cannot be made
    assert result.returncode == 1
    assert result.stderr == 'rt_dataprep: file system error on the source or output root\n' and result.stdout == ''


# Runs the entry module as __main__ with build_masks patched to raise; argv comes after -c, so no path is embedded.
CRASH = """
import runpy, sys
from rt_dataprep import masks
def boom(*args, **kwargs):
    raise TypeError('1.2.3.4.5')
masks.build_masks = boom
sys.argv = ['rt_dataprep', 'convert', sys.argv[1], sys.argv[2]]
runpy.run_module('rt_dataprep', run_name='__main__')
"""


def test_an_unexpected_error_exits_1_and_the_last_stderr_line_is_the_fixed_text(tmp_path, org):
    out = tmp_path / 'out'
    result = subprocess.run([sys.executable, '-c', CRASH, str(org), str(out)], capture_output=True, text=True)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert lines[-1] == f'rt_dataprep: {conv.REASON_INTERNAL}' and result.stdout == ''
    assert [line for line in lines if '1.2.3.4.5' in line or str(tmp_path) in line] == []  # log lines stay, minus the secrets
    with open(out / conv.REPORT_NAME, newline='') as handle:
        assert [(r['outcome'], r['reason']) for r in csv.DictReader(handle)] == [(conv.OUTCOME_REFUSED, conv.REASON_INTERNAL)]


# #348: the second patient's build_masks writes a marker and stalls, so a SIGTERM (Slurm's time limit) lands mid-run.
STALL = """
import pathlib, runpy, sys, time
from rt_dataprep import masks
real, calls, marker = masks.build_masks, [], pathlib.Path(sys.argv[3])
def stall(*args, **kwargs):
    calls.append(1)
    if len(calls) == 2:
        marker.touch()
        time.sleep(60)
    return real(*args, **kwargs)
masks.build_masks = stall
sys.argv = ['rt_dataprep', 'convert', sys.argv[1], sys.argv[2], '--workers', '1']
runpy.run_module('rt_dataprep', run_name='__main__')
"""


@posix_only('os.killpg: POSIX process groups')
def test_a_sigterm_mid_run_still_writes_the_report_of_what_was_done(tmp_path, org):
    import signal
    import time
    make_plan(org / 'SYNTHETICPTB' / 'plan_1', patient='SYNTHETICPTB')
    out, marker = tmp_path / 'out', tmp_path / 'stalled'
    proc = subprocess.Popen([sys.executable, '-c', STALL, str(org), str(out), str(marker)], start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 60
        while not marker.exists():
            assert time.monotonic() < deadline and proc.poll() is None, 'the second patient never started'
            time.sleep(0.05)
        os.killpg(proc.pid, signal.SIGTERM)
        proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    assert proc.returncode != 0
    with open(out / conv.REPORT_NAME, newline='') as handle:
        assert [(r['patient'], r['outcome']) for r in csv.DictReader(handle)] == [(PID, conv.OUTCOME_CONVERTED)]
    assert not (out / 'SYNTHETICPTB').exists()


# F2b: the preprocess subcommand. The reshape step pads to 701 x 701 x 433, so these runs shrink new_shape inside the child process
# by wrapping preprocess() before main imports it (as CRASH patches build_masks); argv comes after -c, so no path is embedded.
# %s is extra patch code, run before main.
PRE_RUN = """
import dataclasses, runpy, sys
from rt_dataprep import preprocess
real = preprocess.preprocess
preprocess.preprocess = lambda converted, out, steps, **kw: real(converted, out, dataclasses.replace(steps, new_shape=%r), **kw)
%s
sys.argv = ['rt_dataprep', 'preprocess', *sys.argv[1:]]
runpy.run_module('rt_dataprep', run_name='__main__')
"""
FOUR_FLAGS = ('--initial-resample', '--rescale', '--resample', '--reshape')
PRE_CRASH = "def boom(*args, **kwargs):\n    raise TypeError('1.2.3.4.5')\npreprocess.process_ct = boom"


def run_pre(converted, out, *flags, patch=''):
    code = PRE_RUN % (SMALL.new_shape, patch)
    return subprocess.run([sys.executable, '-c', code, str(converted), str(out), *flags], capture_output=True, text=True)


def mask_pixel_type(out, steps):
    return sitk.ReadImage(str(out / 'SYNTHETICPTA' / 'plan_1' / pre.output_name('ptv.nii.gz', steps))).GetPixelID()


@pytest.fixture
def converted(tmp_path):
    root = tmp_path / 'converted'
    write_plan(root)
    return root


def test_preprocess_four_step_flags_run_end_to_end(tmp_path, converted):
    out = tmp_path / 'out'
    result = run_pre(converted, out, *FOUR_FLAGS)
    assert result.returncode == 0 and result.stdout == ''
    assert [(r['patient'], r['folder'], r['outcome']) for r in report_rows(out)] == [('SYNTHETICPTA', 'plan_1', pre.OUTCOME_PREPROCESSED)]
    names = {p.name for p in (out / 'SYNTHETICPTA' / 'plan_1').iterdir()}
    assert {'reshape_resample_rescale_initialresample_planning_ct.nii.gz', 'reshape_resample_initialresample_dose.nii.gz'} <= names
    assert mask_pixel_type(out, SMALL) == sitk.sitkUInt8
    # the PRE_RUN seam must shrink the output; a broken seam only shows up as a slow 701 x 701 x 433 run
    assert sitk.ReadImage(str(out / 'SYNTHETICPTA' / 'plan_1' / 'reshape_resample_rescale_initialresample_planning_ct.nii.gz')).GetSize() == SMALL.new_shape
    assert str(tmp_path) not in result.stderr


def test_legacy_linear_masks_flag_sets_the_field(tmp_path, converted):
    out = tmp_path / 'out'
    result = run_pre(converted, out, *FOUR_FLAGS, '--legacy-linear-masks')
    assert result.returncode == 0
    assert mask_pixel_type(out, dataclasses.replace(SMALL, legacy_linear_masks=True)) == sitk.sitkFloat32


def test_preprocess_without_a_step_flag_exits_1_with_no_steps(tmp_path, converted):
    out = tmp_path / 'out'
    for flags in ([], ['--legacy-linear-masks'], ['--series-fov-mask'], ['--legacy-linear-masks', '--series-fov-mask']):
        result = subprocess.run([sys.executable, '-m', 'rt_dataprep', 'preprocess', str(converted), str(out), *flags], capture_output=True, text=True)
        assert result.returncode == 1
        assert result.stderr == f'rt_dataprep: {pre.REASON_NO_STEPS}\n' and result.stdout == ''
        assert not out.exists()


@pytest.mark.parametrize('where', ['same', 'inside'])
def test_preprocess_out_inside_the_input_exits_1_with_the_reason(tmp_path, converted, where):
    out = converted if where == 'same' else converted / 'deeper' / 'out'
    result = run_pre(converted, out, *FOUR_FLAGS)
    assert result.returncode == 1
    assert result.stderr == f'rt_dataprep: {pre.REASON_OUTSIDE_INPUT}\n' and result.stdout == ''
    assert not (converted / 'deeper').exists() and not (converted / pre.REPORT_NAME).exists()


def test_preprocess_oserror_exits_1_with_a_path_free_message(tmp_path, converted):
    blocker = tmp_path / 'blocker'
    blocker.write_text('a file, not a folder')
    result = run_pre(converted, blocker / 'out', *FOUR_FLAGS)
    assert result.returncode == 1
    assert result.stderr == 'rt_dataprep: file system error on the source or output root\n' and result.stdout == ''


def test_preprocess_unexpected_error_exits_1_with_its_own_fixed_text(tmp_path, converted):
    out = tmp_path / 'out'
    result = run_pre(converted, out, *FOUR_FLAGS, patch=PRE_CRASH)
    assert result.returncode == 1 and result.stdout == ''
    lines = result.stderr.splitlines()
    assert lines[-1] == f'rt_dataprep: {pre.REASON_INTERNAL}' and pre.REASON_INTERNAL != conv.REASON_INTERNAL
    assert [line for line in lines if '1.2.3.4.5' in line or str(tmp_path) in line] == []
    assert [(r['outcome'], r['reason']) for r in report_rows(out)] == [(conv.OUTCOME_REFUSED, pre.REASON_INTERNAL)]


def test_preprocess_help_lists_the_six_step_flags_with_their_values_and_prefixes():
    result = subprocess.run([sys.executable, '-m', 'rt_dataprep', 'preprocess', '--help'], capture_output=True, text=True)
    assert result.returncode == 0
    text = ' '.join(result.stdout.split())
    assert 'at least one step flag' in text and '--legacy-rnt' not in text
    entries = re.split(r'\n  (?=-)', result.stdout)  # one help entry per option, whatever options its text names
    for flag, value, prefix, size in [('--initial-resample', '1 mm', 'initialresample_', '--new-spacing'), ('--rescale', '(HU + 1024) / 4096', 'rescale_', ''),
                                      ('--ahe', 'CLAHE', 'ahe_', ''), ('--resample', '1.25 mm', 'resample_', '--final-spacing'),
                                      ('--reshape', '701 x 701 x 433', 'reshape_', '--new-shape'), ('--hu-window', 'HU', 'huwindow_', '')]:
        entry = ' '.join(next(e for e in entries if e.startswith(flag + ' ')).split())
        assert value in entry and prefix in entry and size in entry.replace('- ', '-'), flag  # argparse may wrap at the hyphen


def test_preprocess_ahe_alone_equalizes_the_ct_and_copies_dose_and_masks(tmp_path, converted):
    out = tmp_path / 'out'
    result = run_pre(converted, out, '--ahe')
    assert result.returncode == 0 and result.stdout == '' and str(tmp_path) not in result.stderr
    src, dst = converted / 'SYNTHETICPTA' / 'plan_1', out / 'SYNTHETICPTA' / 'plan_1'
    assert [(r['outcome']) for r in report_rows(out)] == [pre.OUTCOME_PREPROCESSED]
    assert (dst / f'ahe_{conv.CT_NAME}').is_file() and not (dst / conv.CT_NAME).exists()
    for name in (conv.DOSE_NAME, 'ptv.nii.gz'):  # geometry-free run: dose and masks are copied as they are
        assert (dst / name).read_bytes() == (src / name).read_bytes()


def test_preprocess_ahe_with_the_four_step_flags_writes_the_full_ct_name(tmp_path, converted):
    out = tmp_path / 'out'
    result = run_pre(converted, out, '--ahe', *FOUR_FLAGS)
    assert result.returncode == 0 and result.stdout == ''
    names = {p.name for p in (out / 'SYNTHETICPTA' / 'plan_1').iterdir()}
    assert f'reshape_resample_ahe_rescale_initialresample_{conv.CT_NAME}' in names
    assert f'reshape_resample_rescale_initialresample_{conv.CT_NAME}' not in names


@pytest.mark.parametrize('flags, want', [
    (['--ahe'], pre.PreprocessSteps(ahe=True)),
    (['--ahe', '--series-fov-mask'], pre.PreprocessSteps(ahe=True, series_fov_mask=True)),
    ([*FOUR_FLAGS, '--ahe'], dataclasses.replace(FOUR_STEPS, ahe=True)),
    (list(FOUR_FLAGS), FOUR_STEPS),
])
def test_ahe_flag_reaches_preprocess_steps(flags, want, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    cli.main(['preprocess', 'a', 'b', *flags])
    assert seen == [('a', 'b', want)]
    assert seen[0][2].ahe is ('--ahe' in flags)


@pytest.mark.parametrize('window', [('-1024', '1500'), ('-500', '100')])  # the second one cuts the fixture's top (200 HU)
def test_ac5b_hu_window_with_a_negative_low_clips_the_ct_and_writes_the_huwindow_name(tmp_path, converted, window):
    out = tmp_path / 'out'
    result = run_pre(converted, out, '--hu-window', *window)
    assert result.returncode == 0 and result.stdout == ''
    done = out / 'SYNTHETICPTA' / 'plan_1' / f'huwindow_{conv.CT_NAME}'
    values = sitk.GetArrayFromImage(sitk.ReadImage(str(done)))
    source = sitk.GetArrayFromImage(sitk.ReadImage(str(converted / 'SYNTHETICPTA' / 'plan_1' / conv.CT_NAME))).astype('float32')
    low, high = map(float, window)
    assert done.is_file() and values.dtype.name == 'float32' and (values == source.clip(low, high)).all()


def test_ac5_a_reversed_hu_window_is_a_known_refusal_with_exit_1_and_no_output(tmp_path, converted):
    out = tmp_path / 'out'
    result = run_pre(converted, out, '--hu-window', '200', '100')
    assert result.returncode == 1 and result.stdout == '' and result.stderr == f'rt_dataprep: {pre.REASON_HU_WINDOW}\n'
    assert not out.exists()


@pytest.mark.parametrize('argv, want', [(['--hu-window', '-100', '200'], (-100.0, 200.0)), (['--rescale', '--hu-window', '-1024', '3071'], (-1024.0, 3071.0)), (['--rescale'], None)])
def test_hu_window_flag_reaches_preprocess_steps_as_a_hashable_tuple_of_floats(argv, want, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    cli.main(['preprocess', 'a', 'b', *argv])
    got = seen[0][2].hu_window
    assert got == want and type(got) is type(want) and hash(seen[0][2]) is not None
    assert got is None or all(type(v) is float for v in got)


@pytest.mark.parametrize('argv', [['--hu-window', '1'], ['--hu-window', '1', '2', '3'], ['--hu-window', 'a', 'b']])
def test_hu_window_needs_two_numbers_exit_2(argv, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    with pytest.raises(SystemExit) as exc:
        cli.main(['preprocess', 'a', 'b', *argv])
    assert exc.value.code == 2 and seen == [] and 'usage:' in capsys.readouterr().err


# --resample sets final_resample (1.25 mm), --initial-resample sets initial_resample (1 mm).
STEP_FIELDS = {'--initial-resample': 'initial_resample', '--rescale': 'rescale', '--ahe': 'ahe', '--resample': 'final_resample', '--reshape': 'reshape'}


@pytest.mark.parametrize('flags', [[flag] for flag in STEP_FIELDS] + [list(STEP_FIELDS)])
def test_each_step_flag_sets_exactly_its_field(flags, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    cli.main(['preprocess', 'a', 'b', *flags])
    assert seen == [('a', 'b', pre.PreprocessSteps(**{STEP_FIELDS[flag]: True for flag in flags}))]


GRID_OPTIONS = {'--new-shape': ('--reshape', 'new_shape', (4, 5, 6)), '--new-spacing': ('--initial-resample', 'new_spacing', (0.5, 0.75, 2.0)),
                '--final-spacing': ('--resample', 'final_spacing', (1.5, 2.5, 3.5))}


def steps_from(argv, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    cli.main(['preprocess', 'a', 'b', *argv])
    return seen[0][2]


def test_allow_crop_flag_sets_the_field_and_is_off_without_it(monkeypatch):
    assert steps_from(['--reshape'], monkeypatch).allow_crop is False
    assert steps_from(['--reshape', '--allow-crop'], monkeypatch) == pre.PreprocessSteps(reshape=True, allow_crop=True)


@pytest.mark.parametrize('option', GRID_OPTIONS)
def test_each_grid_option_sets_its_field_in_x_y_z_order(option, monkeypatch):
    step, field, value = GRID_OPTIONS[option]
    got = steps_from([step, option, *map(str, value)], monkeypatch)
    assert getattr(got, field) == value and all(type(v) is type(w) for v, w in zip(getattr(got, field), value, strict=True))
    assert got == dataclasses.replace(steps_from([step], monkeypatch), **{field: value})


def test_the_grid_defaults_are_unchanged_without_the_options(monkeypatch):
    got = steps_from(list(FOUR_FLAGS), monkeypatch)
    assert (got.new_shape, got.new_spacing, got.final_spacing) == ((701, 701, 433), (1, 1, 1), (1.25, 1.25, 1.25))


@pytest.mark.parametrize('argv', [
    ['--reshape', '--new-spacing', '1', '1', '1'], ['--initial-resample', '--new-shape', '1', '1', '1'], ['--reshape', '--final-spacing', '1', '1', '1'],
    ['--resample', '--new-shape', '1', '1', '1'], ['--rescale', '--new-spacing', '1', '1', '1'], ['--final-spacing', '1', '1', '1'],
    ['--rescale', '--allow-crop'], ['--ahe', '--allow-crop'], ['--allow-crop'],
    ['--reshape', '--new-shape', '0', '1', '1'], ['--reshape', '--new-shape', '1', '-2', '1'], ['--reshape', '--new-shape', '1.5', '1', '1'],
    ['--reshape', '--new-shape', 'a', '1', '1'], ['--reshape', '--new-shape', '1', '1'], ['--reshape', '--new-shape', '1', '1', '1', '1'],
    ['--initial-resample', '--new-spacing', '0', '1', '1'], ['--initial-resample', '--new-spacing', '1', '-1', '1'],
    ['--initial-resample', '--new-spacing', '1', '1', 'nan'], ['--initial-resample', '--new-spacing', 'inf', '1', '1'],
    ['--initial-resample', '--new-spacing', '1', '1'], ['--resample', '--final-spacing', '1', '1', '0'], ['--resample', '--final-spacing', '1', 'inf', '1'],
    ['--resample', '--final-spacing', 'nan', '1', '1'], ['--resample', '--final-spacing', '1', '1', '-0.5'],
    ['--initial-resample', '--new-spacing', '1e-4', '1', '1'], ['--resample', '--final-spacing', '1', '0.09', '1'],
])
def test_grid_option_and_allow_crop_usage_errors_exit_2_before_any_work(argv, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    with pytest.raises(SystemExit) as exc:
        cli.main(['preprocess', 'a', 'b', *argv])
    assert exc.value.code == 2 and seen == []
    assert 'usage:' in capsys.readouterr().err


@pytest.mark.parametrize('flag, field, value', [('--dose-retained-gy', 'dose_retained_gy', 0.5), ('--dose-retained-fraction', 'dose_retained_fraction', 0.05)])
def test_dose_retained_flags_require_allow_crop_and_exit_2_with_empty_stdout(flag, field, value, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    with pytest.raises(SystemExit) as exc:
        cli.main(['preprocess', 'a', 'b', '--reshape', flag, str(value)])
    captured = capsys.readouterr()
    assert exc.value.code == 2 and seen == [] and captured.out == ''
    assert f'{flag} requires --allow-crop' in captured.err


@pytest.mark.parametrize('flag, field, value', [('--dose-retained-gy', 'dose_retained_gy', 0.5), ('--dose-retained-fraction', 'dose_retained_fraction', 0.05)])
def test_dose_retained_flags_reach_the_steps_only_when_given(flag, field, value, monkeypatch):
    got = steps_from(['--reshape', '--allow-crop', flag, str(value)], monkeypatch)
    assert got == pre.PreprocessSteps(reshape=True, allow_crop=True, **{field: value})
    assert type(getattr(got, field)) is float
    assert steps_from(['--reshape', '--allow-crop'], monkeypatch) == pre.PreprocessSteps(reshape=True, allow_crop=True)


def test_both_dose_retained_flags_reach_the_steps_together(monkeypatch):
    got = steps_from(['--reshape', '--allow-crop', '--dose-retained-gy', '2', '--dose-retained-fraction', '0.25'], monkeypatch)
    assert (got.dose_retained_gy, got.dose_retained_fraction) == (2.0, 0.25)


@pytest.mark.parametrize('flag, bad', [('--dose-retained-gy', 'nan'), ('--dose-retained-fraction', '1.5')])
def test_invalid_dose_retained_values_exit_1_with_the_fixed_text_and_write_nothing(tmp_path, flag, bad):
    converted, out = tmp_path / 'converted', tmp_path / 'out'
    write_plan(converted)
    result = subprocess.run([sys.executable, '-m', 'rt_dataprep', 'preprocess', str(converted), str(out),
                             '--reshape', '--allow-crop', flag, bad], capture_output=True, text=True)
    assert result.returncode == 1 and not out.exists()
    assert result.stderr == f'rt_dataprep: {pre.REASON_DOSE_RETAINED_LIMIT}\n' and not result.stdout


def test_allow_crop_with_new_shape_writes_a_cut_dose_end_to_end(tmp_path):
    write_plan(tmp_path / 'converted', dose=DOSE_SPLIT, masks={'ptv': HALF_OUT, 'bladder': box((5, 5, 5), (8, 8, 8))})
    out = tmp_path / 'out'
    cli.main(['preprocess', str(tmp_path / 'converted'), str(out), '--reshape', '--new-shape', '6', '6', '6', '--allow-crop'])
    (row,) = report_rows(out)
    assert (row['outcome'], row['reason']) == (pre.OUTCOME_PREPROCESSED, '') and int(row['cropped']) >= 1
    steps = pre.PreprocessSteps(reshape=True)
    assert float(series_cells(out)[pre.output_name('dose.nii.gz', steps)]) < 1


def test_legacy_rnt_is_an_argparse_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(['preprocess', 'a', 'b', '--legacy-rnt'])
    assert exc.value.code == 2 and 'unrecognized arguments: --legacy-rnt' in capsys.readouterr().err


# convert itself raises outside the patient loop, so the CLI's own handler reports it; argv comes after -c.
BUG = """
import runpy, sys
from rt_dataprep import convert
def bug(*args, **kwargs):
    raise %s('SYNTHETIC_ID in ' + sys.argv[1])
convert.convert = bug
sys.argv = ['rt_dataprep', 'convert', sys.argv[1], sys.argv[2]]
runpy.run_module('rt_dataprep', run_name='__main__')
"""


@pytest.mark.parametrize('kind', ['ValueError', 'TypeError'])
def test_an_unexpected_exception_prints_its_type_and_site_never_its_message(tmp_path, org, kind):
    result = subprocess.run([sys.executable, '-c', BUG % kind, str(org), str(tmp_path / 'out')], capture_output=True, text=True)
    assert result.returncode == 1 and result.stdout == ''
    assert re.fullmatch(r'rt_dataprep: unexpected error \(' + kind + r' at [\w.]+:\d+\)\n', result.stderr)
    assert 'SYNTHETIC_ID' not in result.stderr and str(tmp_path) not in result.stderr


# F3: the manifest and split subcommands, called as cli.main([...]); capfd reads the file descriptors.
NAMES = [f'SYNTHETIC_P{i}' for i in range(5)]


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / 'converted'
    for name in NAMES:
        write_plan(root, patient=name)
    return root


def split_args(root, *extra, test_size='0.2', val_size='0.2', seed='0'):
    return ['split', str(root), '--test-size', test_size, '--val-size', val_size, '--seed', seed, *extra]


def refusal(capsys_result, reason):
    assert capsys_result.out == '' and capsys_result.err.splitlines()[-1] == f'rt_dataprep: {reason}'


def test_manifest_then_split_run_end_to_end_and_print_counts_only(tree, capfd, caplog):
    caplog.set_level('INFO')
    cli.main(['manifest', str(tree)])
    first = capfd.readouterr()
    # the counts line is logged once and not also printed (it appeared twice in job logs)
    assert first.out == '' and [r.getMessage() for r in caplog.records].count('manifest: 5 written, 0 refused') == 1
    cli.main(split_args(tree))
    second = capfd.readouterr()
    assert second.out == 'train: 3 patients, 3 cases\nval: 1 patients, 1 cases\ntest: 1 patients, 1 cases\n'
    assert MANIFEST_NAME == 'manifest.jsonl'
    assert sorted(json.loads(line)['patient'] for line in (tree / MANIFEST_NAME).read_text(encoding='utf-8').splitlines()) == NAMES
    splits = json.loads((tree / sp.SPLITS_NAME).read_text())
    assert sorted(p for name in sp.SPLIT_NAMES for p in splits[name]) == NAMES
    for out in (first, second):
        assert 'SYNTHETIC' not in out.out + out.err and str(tree) not in out.out + out.err and '/plan_' not in out.out + out.err


def test_seed_test_size_and_val_size_are_required(tree, capfd):
    for missing in ('--seed', '--test-size', '--val-size'):
        argv = split_args(tree)
        del argv[argv.index(missing):argv.index(missing) + 2]
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2
        capfd.readouterr()
    assert not (tree / sp.SPLITS_NAME).exists()


def test_overlapping_external_exits_1_with_the_fixed_overlap_text(tree, tmp_path, capfd):
    cli.main(['manifest', str(tree)])
    other = tmp_path / 'other'
    for name in NAMES:
        write_plan(other, patient=name)
    cli.main(['manifest', str(other)])
    capfd.readouterr()
    with pytest.raises(SystemExit) as exc:
        cli.main(split_args(tree, '--external', str(other / MANIFEST_NAME)))
    assert exc.value.code == 1
    out = capfd.readouterr()
    refusal(out, sp.REASON_OVERLAP)
    assert 'SYNTHETIC' not in out.out + out.err and not (tree / sp.SPLITS_NAME).exists()


def test_a_disjoint_external_manifest_splits(tree, tmp_path, capfd):
    other = tmp_path / 'other'
    write_plan(other, patient='SYNTHETIC_OTHER')
    cli.main(['manifest', str(tree)])
    cli.main(['manifest', str(other)])
    capfd.readouterr()
    cli.main(split_args(tree, '--external', str(other / MANIFEST_NAME)))
    assert (tree / sp.SPLITS_NAME).exists()


@pytest.mark.parametrize(('kwargs', 'reason'), [
    ({'test_size': '1'}, sp.REASON_SIZE), ({'val_size': '-0.1'}, sp.REASON_SIZE),
    ({'test_size': '0.5', 'val_size': '0.5'}, sp.REASON_NO_TRAIN)])
def test_split_refusals_exit_1_with_their_fixed_text(tree, capfd, kwargs, reason):
    cli.main(['manifest', str(tree)])
    capfd.readouterr()
    with pytest.raises(SystemExit) as exc:
        cli.main(split_args(tree, **kwargs))
    assert exc.value.code == 1
    out = capfd.readouterr()
    refusal(out, reason)
    assert 'SYNTHETIC' not in out.out + out.err and not (tree / sp.SPLITS_NAME).exists()


def test_a_different_existing_splits_file_is_refused(tree, capfd):
    cli.main(['manifest', str(tree)])
    cli.main(split_args(tree))
    capfd.readouterr()
    cli.main(split_args(tree))  # the same arguments rewrite the same bytes: fine
    capfd.readouterr()
    with pytest.raises(SystemExit) as exc:
        cli.main(split_args(tree, seed='1'))
    assert exc.value.code == 1
    result = capfd.readouterr()
    refusal(result, sp.REASON_EXISTS)
    assert 'SYNTHETIC_' not in result.out + result.err


def test_split_on_a_root_with_only_a_v0_1_manifest_csv_prints_the_hint(tmp_path, capfd):  # #250
    (tmp_path / 'manifest.csv').write_text('case_dir,patient\n', encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        cli.main(split_args(tmp_path))
    assert exc.value.code == 1
    refusal(capfd.readouterr(), sp.REASON_LEGACY)


def test_a_manifest_line_without_the_patient_prints_the_refusal(tree, capfd):
    (tree / 'manifest.jsonl').write_text('{"case_dir": "SYNTHETIC_P0/plan_1"}\n')
    with pytest.raises(SystemExit) as exc:
        cli.main(split_args(tree, seed='-1'))
    assert exc.value.code == 1
    result = capfd.readouterr()
    refusal(result, sp.REASON_COLUMNS)
    assert 'SYNTHETIC_' not in result.out + result.err


def test_split_without_a_manifest_exits_1_with_the_path_free_message(tree, capfd):
    with pytest.raises(SystemExit) as exc:
        cli.main(split_args(tree))
    assert exc.value.code == 1
    out = capfd.readouterr()
    assert out.out == '' and out.err.splitlines()[-1] == 'rt_dataprep: file system error on the source or output root'
    assert str(tree) not in out.err


# --workers on organize and convert: the names __main__ imports are patched to record their kwargs.
@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, 'organize', lambda *args, **kwargs: seen.append(('organize', args, kwargs)))
    monkeypatch.setattr(cli, 'convert', lambda *args, **kwargs: seen.append(('convert', args, kwargs)))
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(('preprocess', args[:2], kwargs)))
    return seen


@pytest.mark.parametrize('flags, want', [
    (list(FOUR_FLAGS), FOUR_STEPS),
    ([*FOUR_FLAGS, '--series-fov-mask'], dataclasses.replace(FOUR_STEPS, series_fov_mask=True)),
    ([*FOUR_FLAGS, '--legacy-linear-masks', '--series-fov-mask'],
     dataclasses.replace(FOUR_STEPS, legacy_linear_masks=True, series_fov_mask=True)),
])
def test_series_fov_mask_flag_reaches_preprocess_steps(flags, want, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    cli.main(['preprocess', 'a', 'b', *flags])
    assert seen == [('a', 'b', want)]
    assert seen[0][2].series_fov_mask is ('--series-fov-mask' in flags)


@pytest.mark.parametrize('command', ['organize', 'convert', 'preprocess'])
@pytest.mark.parametrize('flag, workers', [([], 'auto'), (['--workers', 'auto'], 'auto'), (['--workers', '1'], 1), (['--workers', '3'], 3)])
def test_workers_reaches_each_stage_and_defaults_to_auto(command, flag, workers, calls):
    cli.main([command, 'a', 'b', *flag])
    assert calls == [(command, ('a', 'b'), {'workers': workers, 'overwrite': False})]


@pytest.mark.parametrize('command', ['organize', 'convert', 'preprocess'])
def test_workers_accepts_the_cap(command, calls):
    cli.main([command, 'a', 'b', '--workers', '64'])
    assert calls == [(command, ('a', 'b'), {'workers': 64, 'overwrite': False})]


@pytest.mark.parametrize('command', ['organize', 'convert', 'preprocess'])
@pytest.mark.parametrize('value', ['0', '-1', 'x', 'abc', 'Auto', 'auto ', '1.5', '1_0', '+3', '٣', ' 3', '65', '1000000'])
def test_workers_below_one_or_not_an_integer_is_a_usage_error(command, value, calls, capfd):
    with pytest.raises(SystemExit) as exc:
        cli.main([command, 'a', 'b', '--workers', value])
    assert exc.value.code == 2 and calls == []
    assert '--workers' in capfd.readouterr().err


@pytest.mark.parametrize('argv', [['manifest', 'a'], ['split', 'a', '--test-size', '0', '--val-size', '0', '--seed', '0']])
def test_no_other_subcommand_takes_workers(argv, calls, capfd):
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, '--workers', '2'])
    assert exc.value.code == 2 and calls == []
    capfd.readouterr()


@pytest.mark.parametrize('command', ['organize', 'convert', 'preprocess'])
def test_workers_help_says_patient_processes_memory_and_same_output(command, capfd):
    with pytest.raises(SystemExit):
        cli.main([command, '--help'])
    text = ' '.join(capfd.readouterr().out.split())
    assert ' '.join(cli.WORKERS_HELP.split()) in text
    assert 'each in its own process' in text and 'about 7 GB RAM each at 701x701x433' in text and 'output is the same for any value' in text
    assert 'thread' not in text
    assert "default 'auto'" in text and 'first processed patient' in text and '0.8 of available memory' in text and 'an integer sets it' in text


@pytest.mark.parametrize('command, aborted, reason', [('organize', cli.OrganizeAborted, cli.ORGANIZE_REASON_INTERNAL),
                                                       ('convert', cli.ConvertAborted, cli.REASON_INTERNAL)])
def test_an_aborted_stage_exits_1_with_its_fixed_text(command, aborted, reason, monkeypatch, capfd):
    def stop(*args, **kwargs):
        raise aborted('SYNTHETIC_secret_message')  # the printed text is the fixed one, never str(exc)
    monkeypatch.setattr(cli, command, stop)
    with pytest.raises(SystemExit) as exc:
        cli.main([command, 'a', 'b'])
    assert exc.value.code == 1
    assert capfd.readouterr().err == f'rt_dataprep: {reason}\n'


def test_workers_2_worker_info_line_reaches_stderr(tmp_path, org):
    misc = org / PID / 'misc_files'
    misc.mkdir()
    (misc / 'SYNTHETIC_junk.dcm').write_bytes(b'not a dicom file')  # makes the patient worker log its count of unreadable files
    result = subprocess.run([sys.executable, '-m', 'rt_dataprep', 'convert', str(org), str(tmp_path / 'out'), '--workers', '2'],
                            capture_output=True, text=True)
    assert result.returncode == 0
    assert 'convert: 1 malformed or vanished files in misc_files' in result.stderr.splitlines()
    assert 'workers 2' in result.stderr and PID not in result.stderr and str(tmp_path) not in result.stderr


# --overwrite on organize, convert and preprocess: passed through as a keyword; split and manifest reject it.
@pytest.mark.parametrize('command', ['organize', 'convert', 'preprocess'])
@pytest.mark.parametrize('flag, want', [([], False), (['--overwrite'], True)])
def test_overwrite_reaches_each_stage_and_defaults_to_false(command, flag, want, calls, monkeypatch):
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: calls.append(('preprocess', args[:2], kwargs)))
    cli.main([command, 'a', 'b', *flag])
    assert len(calls) == 1 and calls[0][0] == command and calls[0][1] == ('a', 'b') and calls[0][2]['overwrite'] is want


@pytest.mark.parametrize('argv', [['manifest', 'a'], ['split', 'a', '--test-size', '0', '--val-size', '0', '--seed', '0']])
def test_manifest_and_split_reject_overwrite(argv, calls, capfd):
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, '--overwrite'])
    assert exc.value.code == 2 and calls == []
    assert 'unrecognized arguments: --overwrite' in capfd.readouterr().err


@pytest.mark.parametrize('command', ['organize', 'convert', 'preprocess'])
def test_overwrite_help_lists_the_flag(command, capfd):
    with pytest.raises(SystemExit):
        cli.main([command, '--help'])
    text = ' '.join(capfd.readouterr().out.split())
    assert '--overwrite' in text and 'replace a patient\'s existing output folder once its new output holds at least one successful case' in text


@pytest.mark.parametrize('command', [['organize'], ['convert'], ['preprocess', '--rescale']])
def test_overwrite_refuses_an_input_root_inside_the_output_root(tmp_path, command):
    # a replaced patient folder could hold the input itself, as `convert /data/P/organized /data --overwrite` would
    out = tmp_path / 'out'
    inner = out / 'SYNTHETICPT' / 'input'
    inner.mkdir(parents=True)
    result = subprocess.run([sys.executable, '-m', 'rt_dataprep', command[0], str(inner), str(out), *command[1:], '--overwrite'],
                            capture_output=True, text=True)
    assert result.returncode == 1 and result.stdout == ''
    assert result.stderr == f'rt_dataprep: {dicom_io.REASON_INPUT_INSIDE_OUTPUT}\n'
    assert sorted(p.name for p in out.rglob('*')) == ['SYNTHETICPT', 'input']


# ---------------------------------------------------------------- A8: a source root whose entries cannot be searched



def assert_root_refused(tmp_path, org, capsys):
    out = tmp_path / 'out'
    with pytest.raises(SystemExit) as exc:
        cli.main(['convert', str(org), str(out)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == 'rt_dataprep: file system error on the source or output root\n' and captured.out == ''
    assert not out.exists()


def test_a8_a_source_root_whose_entries_cannot_be_searched_exits_1_without_an_output_root_twin(tmp_path, org, monkeypatch, capsys):
    hide_entries(monkeypatch, org, deny=True)
    assert_root_refused(tmp_path, org, capsys)


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='mode bits do not stop root')
def test_a8_a_source_root_with_mode_0o444_exits_1_without_an_output_root(tmp_path, org, monkeypatch, capsys):
    hide_entries(monkeypatch, org)  # what 3.14 does with the EACCES; 3.13 raises it already
    org.chmod(0o444)
    try:
        assert_root_refused(tmp_path, org, capsys)
    finally:
        org.chmod(0o755)


def test_cli_cap_is_the_pools():
    assert cli.MAX_WORKERS is pool.MAX_WORKERS


@posix_only('Windows takes no output-root lock')
def test_a_second_organize_run_on_a_locked_root_exits_1_with_the_fixed_reason(tmp_path):
    from rt_dataprep import organize as org  # noqa: PLC0415
    src, out = tmp_path / 'src', tmp_path / 'out'
    src.mkdir()
    out.mkdir()
    with lock_holder.holding(out / org.LOCK_NAME):
        result = subprocess.run([sys.executable, '-m', 'rt_dataprep', 'organize', str(src), str(out)], capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stderr == f'rt_dataprep: {org.REASON_LOCKED}\n' and result.stdout == ''
    assert not (out / org.REPORT_NAME).exists()


@pytest.mark.skipif(sys.platform == 'win32', reason='no flock')
@pytest.mark.parametrize('command, flags, holder', [
    ('convert', [], 'convert'), ('preprocess', ['--rescale'], 'preprocess'),
    ('convert', [], 'preprocess'), ('preprocess', ['--rescale'], 'convert'),  # #369: the two stages share one lock
])
def test_a_second_convert_or_preprocess_run_on_a_locked_root_exits_1_with_the_fixed_reason(tmp_path, command, flags, holder):
    # #359: a second run's recover() would delete the partial folders the first run is writing
    import importlib  # noqa: PLC0415
    stage, other = (importlib.import_module(f'rt_dataprep.{name}') for name in (command, holder))
    src, out = tmp_path / 'src', tmp_path / 'out'
    src.mkdir()
    out.mkdir()
    process = lock_holder.start(out / other.LOCK_NAME)
    try:
        result = subprocess.run([sys.executable, '-m', 'rt_dataprep', command, str(src), str(out), *flags], capture_output=True, text=True)
    finally:
        lock_holder.stop(process)  # killed before the "again" run: the lock went with its holder
    assert result.returncode == 1
    assert result.stderr == f'rt_dataprep: {stage.REASON_LOCKED}\n' and result.stdout == ''
    assert not (out / stage.REPORT_NAME).exists()
    again = subprocess.run([sys.executable, '-m', 'rt_dataprep', command, str(src), str(out), *flags], capture_output=True, text=True)
    assert again.returncode == 0 and (out / stage.REPORT_NAME).exists()


@pytest.mark.parametrize('command', ['manifest', 'split'])
def test_manifest_and_split_help_name_manifest_jsonl(command, capfd):
    with pytest.raises(SystemExit):
        cli.main([command, '--help'])
    text = capfd.readouterr().out
    assert 'manifest.jsonl' in text and 'manifest.csv' not in text


# ---------------------------------------------------------------- --version, a missing input root, the per-patient progress line


def test_version_prints_the_installed_version(capsys):
    from importlib.metadata import version
    with pytest.raises(SystemExit) as exc:
        cli.main(['--version'])
    assert exc.value.code == 0 and capsys.readouterr().out == f'rt_dataprep {version("rt-dataprep")}\n'


def test_a_command_runs_when_the_package_metadata_is_missing(calls, monkeypatch):  # #351: PYTHONPATH=src, not installed
    from importlib.metadata import PackageNotFoundError
    def missing(name):
        raise PackageNotFoundError(name)
    monkeypatch.setattr(cli, 'version', missing)
    cli.main(['organize', 'a', 'b'])
    assert calls == [('organize', ('a', 'b'), {'workers': 'auto', 'overwrite': False})]


def test_organize_outside_root_refusal_prints_its_reason(monkeypatch, capsys):  # #370
    from rt_dataprep import organize as org
    def refuse(*args, **kwargs):
        raise ValueError(org.REASON_OUTSIDE_ROOT)
    monkeypatch.setattr(cli, 'organize', refuse)
    with pytest.raises(SystemExit) as exc:
        cli.main(['organize', 'a', 'b'])
    assert exc.value.code == 1 and capsys.readouterr().err == f'rt_dataprep: {org.REASON_OUTSIDE_ROOT}\n'


@pytest.mark.parametrize('argv', [['organize', '{}', 'out'], ['convert', '{}', 'out'], ['preprocess', '{}', 'out', '--rescale'],
                                  ['manifest', '{}'], ['split', '{}', '--test-size', '0.2', '--val-size', '0.2', '--seed', '0']])
def test_a_missing_input_root_exits_1_with_its_own_path_free_text(argv, tmp_path, capsys):
    missing = tmp_path / 'SYNTHETIC_typo'
    with pytest.raises(SystemExit) as exc:
        cli.main([a.format(missing) if a == '{}' else str(tmp_path / a) if a == 'out' else a for a in argv])
    captured = capsys.readouterr()
    assert exc.value.code == 1 and captured.err == f'rt_dataprep: {cli.REASON_NO_INPUT}\n' and captured.out == ''


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='needs a folder this user cannot search')
def test_an_unsearchable_input_parent_exits_1_with_one_fixed_line_and_no_path(tmp_path, capsys):
    locked = tmp_path / 'SYNTHETIC_locked'
    (locked / 'SYNTHETIC_patient').mkdir(parents=True)
    locked.chmod(0)
    try:
        with pytest.raises(SystemExit) as exc:
            cli.main(['convert', str(locked / 'SYNTHETIC_patient'), str(tmp_path / 'out')])
    finally:
        locked.chmod(0o700)
    captured = capsys.readouterr()
    assert exc.value.code == 1 and captured.out == '' and 'SYNTHETIC_' not in captured.err
    assert captured.err in (f'rt_dataprep: {cli.REASON_NO_INPUT}\n', 'rt_dataprep: file system error on the source or output root\n')


def progress(caplog):
    return [m for m in caplog.messages if 'patients done' in m]


def counted(stage, n):
    return [f'{stage}: {k} of {n} patients done' for k in range(1, n + 1)]


@pytest.mark.parametrize('workers', [1, 2])
def test_every_stage_counts_every_patient_folder(tmp_path, caplog, workers):
    """One progress line per patient folder, M = every folder, for each stage and pool size (#352)."""
    import pool_workers  # noqa: PLC0415
    from rt_dataprep import organize as org  # noqa: PLC0415
    src, org_root, conv_root = tmp_path / 'src', tmp_path / 'org', tmp_path / 'conv'
    for name in ('SYNTHETIC_a', 'SYNTHETIC_b', 'SYNTHETIC_c'):
        (src / name).mkdir(parents=True)
        (org_root / name).mkdir(parents=True)
    write_plan(conv_root, patient='SYNTHETICPTA')
    write_plan(conv_root, patient='SYNTHETICPTB')
    with caplog.at_level('INFO'):
        org.organize(src, tmp_path / 'out', workers=workers, _read_fn=pool_workers.organize_read, _copy_fn=pool_workers.organize_copy)
        conv.convert(org_root, tmp_path / 'converted', workers=workers)
        pre.preprocess(conv_root, tmp_path / 'pre', SMALL, workers=workers)
    assert progress(caplog) == counted('organize', 3) + counted('convert', 3) + counted('preprocess', 2)


@pytest.mark.skipif(sys.platform in ('win32', 'darwin'), reason='needs a case-sensitive file system')
def test_a_folder_refused_for_a_claimed_name_is_counted_in_convert_and_preprocess(tmp_path, caplog):
    org_root, conv_root = tmp_path / 'org', tmp_path / 'conv'
    for name in ('SYNTHETIC_a', 'SYNTHETIC_A'):
        (org_root / name).mkdir(parents=True)
    write_plan(conv_root, patient='SYNTHETICPTA')
    write_plan(conv_root, patient='syntheticpta')
    with caplog.at_level('INFO'):
        conv.convert(org_root, tmp_path / 'converted', overwrite=True)
        pre.preprocess(conv_root, tmp_path / 'pre', SMALL, overwrite=True)
    # the refused repeat is done before any dispatch: the one dispatched patient's line already reads M of M
    assert progress(caplog) == ['convert: 2 of 2 patients done', 'preprocess: 2 of 2 patients done']


@pytest.mark.parametrize('workers', [1, 2])
def test_organize_counts_a_patient_whose_read_or_recover_fails(tmp_path, caplog, monkeypatch, workers):
    """organize's two failure paths that set a row without finish() still log a progress line (#352)."""
    import pool_workers  # noqa: PLC0415
    from rt_dataprep import organize as org  # noqa: PLC0415
    src = tmp_path / 'src'
    for name in ('a', 'b', 'c'):
        (src / name).mkdir(parents=True)
    real = dicom_io.recover

    def recover(out_root, name):
        if name == 'c':
            raise OSError('SYNTHETIC_recover')
        return real(out_root, name)
    monkeypatch.setattr(dicom_io, 'recover', recover)
    with caplog.at_level('INFO'):
        report = org.organize(src, tmp_path / 'out', workers=workers, _read_fn=pool_workers.organize_read_b_fails, _copy_fn=pool_workers.organize_copy)
    assert [r.reason for r in report.rows][1:] == [org.REASON_IO_ERROR, org.REASON_IO_ERROR]  # b: the read fails; c: the recover
    assert progress(caplog) == counted('organize', 3)


# ---- centered reshape (#372) task-01: --reshape-center and --reshape-roi ----

@pytest.mark.parametrize('argv, fields', [
    (['--reshape', '--reshape-center', 'isocenter'], dict(reshape_center='isocenter')),
    (['--reshape', '--reshape-center', 'dwells'], dict(reshape_center='dwells')),
    (['--reshape', '--reshape-center', 'dose'], dict(reshape_center='dose')),
    (['--reshape', '--reshape-center', 'image'], dict(reshape_center='image')),
    (['--reshape', '--reshape-center', 'roi', '--reshape-roi', 'PTV', 'ptv_2'], dict(reshape_center='roi', reshape_roi=('PTV', 'ptv_2'))),
])
def test_reshape_center_and_roi_set_their_fields_with_the_roi_names_as_a_tuple_in_order(argv, fields, monkeypatch):
    assert steps_from(argv, monkeypatch) == pre.PreprocessSteps(reshape=True, **fields)
    assert steps_from(['--reshape'], monkeypatch).reshape_center == 'image'


@pytest.mark.parametrize('argv', [
    ['--reshape', '--reshape-center', 'middle'],
    ['--reshape-center', 'isocenter'], ['--rescale', '--reshape-center', 'dwells'], ['--rescale', '--reshape-center', 'roi', '--reshape-roi', 'PTV'],
    ['--reshape', '--reshape-roi', 'PTV'], ['--reshape', '--reshape-center', 'isocenter', '--reshape-roi', 'PTV'], ['--reshape', '--reshape-center', 'image', '--reshape-roi', 'PTV'],
    ['--reshape', '--reshape-center', 'roi'],
])
def test_reshape_center_usage_errors_exit_2_before_any_work(argv, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, 'preprocess', lambda *args, **kwargs: seen.append(args))
    with pytest.raises(SystemExit) as exc:
        cli.main(['preprocess', 'a', 'b', *argv])
    assert exc.value.code == 2 and seen == [] and 'usage:' in capsys.readouterr().err


def test_a_reshape_center_refusal_from_preprocess_is_a_known_exit_1_with_its_fixed_text(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise ValueError(pre.REASON_RESHAPE_CENTER)
    monkeypatch.setattr(cli, 'preprocess', refuse)
    with pytest.raises(SystemExit) as exc:
        cli.main(['preprocess', 'a', 'b', '--reshape'])
    assert exc.value.code == 1 and capsys.readouterr().err == f'rt_dataprep: {pre.REASON_RESHAPE_CENTER}\n'


def test_preprocess_help_lists_the_reshape_center_modes():
    result = subprocess.run([sys.executable, '-m', 'rt_dataprep', 'preprocess', '--help'], capture_output=True, text=True)
    text = ' '.join(result.stdout.split())
    entry = ' '.join(next(e for e in re.split(r'\n  (?=-)', result.stdout) if e.startswith('--reshape-center ')).split())
    assert result.returncode == 0 and '--reshape-roi NAME' in text
    assert all(mode in entry for mode in ('image', 'isocenter', 'dwells', 'roi', 'dose')) and '{image,isocenter,dwells,roi,dose}' in entry


def test_an_isocenter_run_on_a_plan_without_a_plan_table_reports_it_refused_with_no_center(tmp_path, converted):
    out = tmp_path / 'out'
    result = run_pre(converted, out, '--reshape', '--reshape-center', 'isocenter')
    assert result.returncode == 0 and str(tmp_path) not in result.stderr
    assert [(r['outcome'], r['reason']) for r in report_rows(out)] == [(conv.OUTCOME_REFUSED, pre.REASON_NO_CENTER)]
    assert not (out / 'SYNTHETICPTA' / 'plan_1').exists()


def test_a_roi_run_centers_the_output_on_the_named_mask(tmp_path):
    from test_preprocess import BLOCK, CENTERED_SHAPE, MARKER, centered_plan
    root, out = tmp_path / 'converted', tmp_path / 'out'
    centered_plan(tmp_path, root, masks={'PTV': BLOCK})
    result = subprocess.run([sys.executable, '-c', PRE_RUN % (CENTERED_SHAPE, ''), str(root), str(out), '--reshape', '--allow-crop', '--reshape-center', 'roi', '--reshape-roi', 'ptv_missing', 'PTV'], capture_output=True, text=True)
    assert result.returncode == 0 and str(tmp_path) not in result.stderr
    assert [(r['outcome'], r['reason']) for r in report_rows(out)] == [(pre.OUTCOME_PREPROCESSED, '')]
    array = sitk.GetArrayFromImage(sitk.ReadImage(str(out / 'SYNTHETICPTA' / 'plan_1' / pre.output_name(conv.CT_NAME, pre.PreprocessSteps(reshape=True), ct=True, image=True))))
    assert array[4, 3, 3] == MARKER and (array == MARKER).sum() == 1  # N // 2 reversed to (z, y, x)


def test_the_cli_does_not_import_dicomrttool_until_masks_are_built():
    """DicomRTTool (pandas, scipy) costs ~0.4 s; --help, manifest and split never use it (#349)."""
    code = 'import sys; from rt_dataprep import __main__; print("DicomRTTool" in sys.modules)'
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout == 'False\n'


# ---------------------------------------------------------------- organize --group-by-patient-id (task-04)

GROUP_FLAG = '--group-by-patient-id'


def grouped_cli(src, out, *extra):
    return subprocess.run([sys.executable, '-m', 'rt_dataprep', 'organize', str(src), str(out), GROUP_FLAG, *extra], capture_output=True, text=True)


def organize_help(capfd, monkeypatch):
    monkeypatch.setenv('COLUMNS', '300')  # one line per help entry: no wrapping inside a flag name
    with pytest.raises(SystemExit) as exc:
        cli.main(['organize', '--help'])
    assert exc.value.code == 0
    return ' '.join(capfd.readouterr().out.split())


def test_organize_help_lists_the_group_by_patient_id_flag_and_names_its_input(capfd, monkeypatch):
    text = organize_help(capfd, monkeypatch)
    assert GROUP_FLAG in text and 'MIM' in text and 'mixed' in text and 'study folders' in text and 'PatientID' in text
    assert 'export root, one folder per patient;' in text  # the plain input is named first, the flag's input after it
    assert 'with --group-by-patient-id' in text


def test_the_flag_help_says_what_is_counted_and_what_stops_the_run(capfd, monkeypatch):
    text = organize_help(capfd, monkeypatch)
    assert 'not copied' in text and 'folder link' in text and 'nothing is copied' in text


def test_the_group_flag_reaches_organize_as_a_keyword(calls):
    cli.main(['organize', 'a', 'b', GROUP_FLAG, '--workers', '2', '--overwrite'])
    assert calls == [('organize', ('a', 'b'), {'workers': 2, 'overwrite': True, 'group_by_patient_id': True})]


def test_a_plain_organize_call_is_unchanged_by_the_flag(calls):
    cli.main(['organize', 'a', 'b', '--overwrite'])
    assert calls == [('organize', ('a', 'b'), {'workers': 'auto', 'overwrite': True})]  # no group_by_patient_id keyword at all


def test_the_group_flag_is_refused_by_the_other_commands(capsys):
    for argv in (['convert', 'a', 'b'], ['preprocess', 'a', 'b', '--rescale'], ['manifest', 'a']):
        with pytest.raises(SystemExit) as exc:
            cli.main([*argv, GROUP_FLAG])
        assert exc.value.code == 2
    assert 'unrecognized arguments' in capsys.readouterr().err


def test_a_grouped_run_on_a_mim_layout_organizes_each_patient_and_prints_no_name(tmp_path):
    import mim_layout as ml  # noqa: PLC0415
    layout = ml.build_mim_layout(tmp_path / 'src', zipped=True, hidden=True, root_level=True)  # an unreadable file would stop the run (amended D4)
    out = tmp_path / 'out'
    result = grouped_cli(layout.root, out)
    assert result.returncode == 0 and result.stdout == ''
    with open(out / 'organize_report.csv', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert [(r['patient'], r['outcome']) for r in rows] == [(name, 'organized') for _, name, _ in layout.units()]
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == sorted(name for _, name, _ in layout.units())  # iterdir order is the filesystem's
    assert 'first pass' in result.stderr  # grouped mode logs its one extra line, with counts only
    assert [n for n in layout.every_name() if n in result.stderr] == [] and str(tmp_path) not in result.stderr


def test_a_plain_run_on_a_mixed_layout_is_not_grouped(tmp_path):
    import mim_layout as ml  # noqa: PLC0415
    layout = ml.build_mim_layout(tmp_path / 'src')
    result = subprocess.run([sys.executable, '-m', 'rt_dataprep', 'organize', str(layout.root), str(tmp_path / 'out')], capture_output=True, text=True)
    assert 'first pass' not in result.stderr  # the grouped line appears only with the flag


@pytest.mark.parametrize('reason', ['REASON_FIRST_PASS_IO', 'REASON_FIRST_PASS_LINK', 'REASON_FIRST_PASS_UNREADABLE'])
def test_each_grouped_stop_reason_is_on_the_fixed_message_list(reason, monkeypatch, capsys):
    from rt_dataprep import organize as org  # noqa: PLC0415
    text = getattr(org, reason)

    def stop(*args, **kwargs):
        raise ValueError(text)
    monkeypatch.setattr(cli, 'organize', stop)
    with pytest.raises(SystemExit) as exc:
        cli.main(['organize', 'a', 'b', GROUP_FLAG])
    captured = capsys.readouterr()
    assert exc.value.code == 1 and captured.out == '' and captured.err == f'rt_dataprep: {text}\n'
    assert 'unexpected error' not in captured.err


def stop_through_the_cli(layout, out, capfd, reason):
    with pytest.raises(SystemExit) as exc:
        cli.main(['organize', str(layout.root), str(out), GROUP_FLAG, '--workers', '1'])  # one worker: runs inline, so a patch applies
    captured = capfd.readouterr()
    assert exc.value.code == 1 and captured.out == ''
    assert captured.err.splitlines()[-1] == f'rt_dataprep: {reason}' and 'unexpected error' not in captured.err
    assert [n for n in layout.every_name() if n in captured.err] == [] and str(out.parent) not in captured.err
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == []  # nothing was copied


def test_an_io_error_in_the_first_pass_prints_the_fixed_text_and_exits_1(tmp_path, monkeypatch, capfd):
    import mim_layout as ml  # noqa: PLC0415
    from rt_dataprep import organize as org  # noqa: PLC0415
    layout = ml.build_mim_layout(tmp_path / 'src')
    real, victim = org._has_preamble, layout.files[ml.PATIENT_B][1]

    def has_preamble(path):
        if path == victim:
            raise PermissionError(13, 'SYNTHETIC_secret_message')
        return real(path)
    monkeypatch.setattr(org, '_has_preamble', has_preamble)
    stop_through_the_cli(layout, tmp_path / 'out', capfd, org.REASON_FIRST_PASS_IO)


def test_an_unlistable_folder_prints_the_first_pass_io_text(tmp_path, monkeypatch, capfd):
    import mim_layout as ml  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    from rt_dataprep import organize as org  # noqa: PLC0415
    layout = ml.build_mim_layout(tmp_path / 'src')
    real = os.scandir

    def scandir(path='.'):
        if not isinstance(path, int) and Path(path).name == ml.MONTHS[1]:
            raise PermissionError(13, 'SYNTHETIC_secret_message')
        return real(path)
    monkeypatch.setattr(os, 'scandir', scandir)
    stop_through_the_cli(layout, tmp_path / 'out', capfd, org.REASON_FIRST_PASS_IO)


def test_a_folder_link_prints_the_first_pass_link_text_and_exits_1(tmp_path, monkeypatch, capfd):
    import mim_layout as ml  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    from rt_dataprep import organize as org  # noqa: PLC0415
    layout = ml.build_mim_layout(tmp_path / 'src')
    real = os.path.islink
    monkeypatch.setattr(os.path, 'islink', lambda p: Path(p).name == ml.MONTHS[1] or real(p))
    stop_through_the_cli(layout, tmp_path / 'out', capfd, org.REASON_FIRST_PASS_LINK)


def test_an_unreadable_header_prints_the_first_pass_unreadable_text_and_exits_1(tmp_path, capfd):
    import mim_layout as ml  # noqa: PLC0415
    from rt_dataprep import organize as org  # noqa: PLC0415
    layout = ml.build_mim_layout(tmp_path / 'src', unreadable=True)
    stop_through_the_cli(layout, tmp_path / 'out', capfd, org.REASON_FIRST_PASS_UNREADABLE)


def test_a_real_folder_link_stops_a_subprocess_run_with_the_link_text(tmp_path):
    import mim_layout as ml  # noqa: PLC0415
    from test_organize_group import make_folder_link  # noqa: PLC0415
    from rt_dataprep import organize as org  # noqa: PLC0415
    layout = ml.build_mim_layout(tmp_path / 'src')
    elsewhere = ml.build_mim_layout(tmp_path / 'elsewhere')
    make_folder_link(layout.root / 'linked__Studies', elsewhere.root / ml.MONTHS[0])
    result = grouped_cli(layout.root, tmp_path / 'out')
    assert result.returncode == 1 and result.stdout == ''
    assert result.stderr.splitlines()[-1] == f'rt_dataprep: {org.REASON_FIRST_PASS_LINK}' and 'unexpected error' not in result.stderr
    assert [n for n in layout.every_name() if n in result.stderr] == []


def test_an_unlisted_value_error_in_a_grouped_run_is_still_unexpected(monkeypatch, capsys):
    def stop(*args, **kwargs):
        raise ValueError('SYNTHETIC_secret_message')
    monkeypatch.setattr(cli, 'organize', stop)
    with pytest.raises(SystemExit) as exc:
        cli.main(['organize', 'a', 'b', GROUP_FLAG])
    err = capsys.readouterr().err
    assert exc.value.code == 1 and err.startswith('rt_dataprep: unexpected error (ValueError at ') and 'SYNTHETIC_secret_message' not in err

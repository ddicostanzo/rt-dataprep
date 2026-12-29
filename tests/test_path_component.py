"""
Conformance of the vendored path-component contract: src/rt_dataprep/path_component.py and tests/vectors/path_component.json are
byte copies of ddicostanzo/rt-warehouse commit bb201e7 (packages/contracts). Change them only by vendoring a newer commit and
updating the hashes here. A failing vector is named by its case name, never by its input. All data is synthetic.
"""
import hashlib
import json
from pathlib import Path

import pytest

from rt_dataprep import path_component
from rt_dataprep.dicom_io import no_duplicate_keys
from rt_dataprep.path_component import PATH_COMPONENT_VERSION, PatientIdRefused, patient_folder_name

VECTORS = Path(__file__).parent / 'vectors' / 'path_component.json'


@pytest.mark.parametrize('path, digest', [
    (Path(path_component.__file__), '72beb3914bac4dd7c37fa15d0a65a8450361f996d3d6e0d88d22299707c82fac'),
    (VECTORS, '107e55128f43c4a1ff1563c426717c661c2c372cdfbccdeb246cbb87d373afe5'),
], ids=['module', 'vectors'])
def test_the_vendored_file_is_byte_identical_to_the_source_commit(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def _parse(text):
    return json.loads(text, object_pairs_hook=no_duplicate_keys)


def _document():
    return _parse(VECTORS.read_bytes().decode('ascii'))


def _outcome(patient_id):
    """('name', folder) or ('refused', code); any other error by class name, so no traceback shows the input."""
    try:
        return 'name', patient_folder_name(patient_id)
    except PatientIdRefused as exc:
        return 'refused', exc.code
    except Exception as exc:
        return 'error', type(exc).__name__


def test_the_vector_file_is_refused_with_a_duplicate_key():
    with pytest.raises(ValueError):
        _parse('{"cases": [{"name": "x", "name": "y"}]}')


def test_the_module_and_the_vectors_have_one_version():
    version = _document()['path_component_version']
    assert PATH_COMPONENT_VERSION == version


def test_every_vector_matches_exactly():
    failed, ran = [], 0
    for case in _document()['cases']:
        expected = ('refused', case['refused']) if 'refused' in case else ('name', case['expected'])
        if _outcome(case['input']) != expected:
            failed.append(case['name'])
        ran += 1
    assert failed == []
    assert ran == 73

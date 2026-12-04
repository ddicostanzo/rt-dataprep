"""Shared skip marks for tests that need a POSIX or case-sensitive file system."""
import sys

import pytest

CASE_SENSITIVE = pytest.mark.skipif(sys.platform in ('win32', 'darwin'), reason='needs a case-sensitive file system')


def posix_only(reason):
    return pytest.mark.skipif(sys.platform == 'win32', reason=reason)

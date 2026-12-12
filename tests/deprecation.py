"""The deprecation wrappers warn when cardiac-coordinates is installed and are silent with the
fallback (``ldrb.utils.FALLBACK``): their replacements are in cardiac-coordinates."""

import contextlib
import warnings

import pytest

from ldrb import utils


@contextlib.contextmanager
def deprecated(match: str | None = None):
    """``pytest.warns(DeprecationWarning, match=match)`` with cardiac-coordinates; with the
    fallback, no DeprecationWarning (an error)."""
    if utils.FALLBACK:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            yield
    else:
        with pytest.warns(DeprecationWarning, match=match):
            yield

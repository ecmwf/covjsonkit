"""Which backend inserts the separators in the installed package.

By default these tests only check that the backend indicator is consistent with the extension.  CI sets
``COVJSONKIT_REQUIRE_NATIVE=1`` in the job that builds the Rust extension, where a missing or unusable
extension (``optional=True`` hides a failed Rust build) must fail the run, and ``COVJSONKIT_REQUIRE_NATIVE=0``
in the job without a Rust toolchain, where the pure-Python backend is what must be in use.
"""

import importlib
import os

import pytest

from covjsonkit import stream

REQUIRE = os.environ.get("COVJSONKIT_REQUIRE_NATIVE", "").strip().lower()
REQUIRE_NATIVE = REQUIRE in {"1", "true", "yes", "on"}
REQUIRE_PYTHON = REQUIRE in {"0", "false", "no", "off"}
FORCED_PYTHON = os.environ.get("COVJSONKIT_PURE_PYTHON", "").strip().lower() in {"1", "true", "yes", "on"}
# CI sets this where the tests must run against an installed package, never the source tree.
REQUIRE_INSTALLED = os.environ.get("COVJSONKIT_REQUIRE_INSTALLED", "").strip().lower() in {"1", "true", "yes", "on"}


def _import_rs():
    try:
        return importlib.import_module("covjsonkit._rs")
    except ImportError:
        return None


def test_backend_indicator_is_known():
    assert stream.SEPARATOR_BACKEND in {"rust", "python"}


@pytest.mark.skipif(not REQUIRE_NATIVE, reason="COVJSONKIT_REQUIRE_NATIVE=1 is not set")
def test_native_extension_is_required():
    assert not FORCED_PYTHON, "COVJSONKIT_PURE_PYTHON is set together with COVJSONKIT_REQUIRE_NATIVE=1"
    rs = _import_rs()
    assert rs is not None, "covjsonkit._rs cannot be imported: the Rust extension was not built or installed"
    assert stream.SEPARATOR_BACKEND == "rust"
    assert stream._insert_separators is rs.insert_separators
    # a compiled module, not a Python stand-in
    assert os.path.splitext(rs.__file__)[1] in {".so", ".pyd", ".dylib"}, rs.__file__


@pytest.mark.skipif(not REQUIRE_PYTHON, reason="COVJSONKIT_REQUIRE_NATIVE=0 is not set")
def test_pure_python_backend_is_required():
    assert _import_rs() is None, "covjsonkit._rs is present although the job expects the pure-Python install"
    assert stream.SEPARATOR_BACKEND == "python"


@pytest.mark.skipif(not REQUIRE_INSTALLED, reason="COVJSONKIT_REQUIRE_INSTALLED=1 is not set")
def test_package_is_imported_from_the_installation():
    parts = os.path.normpath(os.path.abspath(stream.__file__)).split(os.sep)
    assert {"site-packages", "dist-packages"} & set(parts), f"covjsonkit imported from {stream.__file__}"


def test_backend_matches_the_extension():
    if FORCED_PYTHON:
        assert stream.SEPARATOR_BACKEND == "python"
    else:
        assert stream.SEPARATOR_BACKEND == ("rust" if _import_rs() is not None else "python")

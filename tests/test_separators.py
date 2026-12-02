"""Separator insertion of the float fast paths: the Rust extension against ``bytes.replace``.

``insert_separators(buf, bracket_suffix=None)`` must equal ``buf.replace(b",", b", ")`` (then
``.replace(b"]", bracket_suffix)``) for every byte string, and ``float_list_bytes`` / ``composite_tuples``
must give the same bytes whichever backend inserts the separators.  Every test runs once per backend
(``rust`` is skipped when ``covjsonkit._rs`` is not built); the test id and the ``separator_backend``
property of the test report which backend ran.
"""

import json
import os
import subprocess
import sys
import threading

import numpy as np
import orjson
import pytest

from covjsonkit import stream

try:
    from covjsonkit import _rs
except ImportError:  # extension not built
    _rs = None

BACKENDS = ["rust", "python"]


@pytest.fixture(params=BACKENDS)
def backend(request, monkeypatch, record_property):
    """Make ``covjsonkit.stream`` use the requested backend for the duration of the test."""
    name = request.param
    if name == "rust":
        if _rs is None:
            pytest.skip("covjsonkit._rs is not built")
        impl = _rs.insert_separators
    else:
        impl = stream._py_insert_separators
    monkeypatch.setattr(stream, "_insert_separators", impl)
    monkeypatch.setattr(stream, "SEPARATOR_BACKEND", name)
    record_property("separator_backend", name)
    return name


def reference_separators(buf: bytes, suffix=None) -> bytes:
    out = buf.replace(b",", b", ")
    return out if suffix is None else out.replace(b"]", suffix)


def reference_float(x: float) -> bytes:
    """One value as the encoder prints it: ``repr`` for ``0 < |x| < 1e-4``, orjson's text otherwise."""
    x = float(x)
    if x != 0 and abs(x) < 1e-4:
        return repr(x).encode("ascii")
    return orjson.dumps(x)  # NaN and the infinities are ``null``


def reference_list(values) -> bytes:
    return b", ".join(reference_float(v) for v in values)


def reference_tuples(lat, lon, level) -> bytes:
    suffix = b", " + json.dumps(level).encode("utf-8") + b"]"
    return b", ".join(b"[" + reference_float(a) + b", " + reference_float(o) + suffix for a, o in zip(lat, lon))


def fast_path(arr) -> bool:
    return not stream._needs_repr(np.asarray(arr, dtype=np.float64)).any()


def random_floats(rng, n, fast_only=True) -> np.ndarray:
    """``n`` float64 from random bit patterns (NaN, infinities, subnormals and huge values included)."""
    arr = rng.integers(0, 2**64, size=n, dtype=np.uint64).view(np.float64)
    if fast_only:
        bad = stream._needs_repr(arr)
        arr[bad] = rng.choice([-1.0, 1.0], size=int(bad.sum())) * rng.uniform(1, 10, size=int(bad.sum()))
        assert fast_path(arr)
    return arr


SUFFIXES = [None, b"", b"X", b", 500]", b", ]", b"]]", b', "a,]b"]', b",,,", b"[, ]"]

EDGE_BUFFERS = [
    b"",
    b"a",
    b"abc",
    b",",
    b",,",
    b",,,,,,,,,",
    b"]",
    b"]]",
    b"],[",
    b"[1,2],[3,4]",
    b"1,2,3",
    b",1",
    b"1,",
    b" , ",
    b", ",
    b"\x00,\xff]\x80",
    b"1.5,2.5,3.5" * 5000,
    b"," * 70000,
    b"]" * 70000,
    b"[1.25,2.5]," * 20000,
    b"x" * 200000,
]


@pytest.mark.parametrize("suffix", SUFFIXES, ids=repr)
def test_edge_buffers(backend, suffix):
    for buf in EDGE_BUFFERS:
        assert stream._insert_separators(buf, suffix) == reference_separators(buf, suffix)


def test_suffix_omitted_means_none(backend):
    assert stream._insert_separators(b"[1,2]") == b"[1, 2]"
    assert stream._insert_separators(b"[1,2]", None) == b"[1, 2]"
    assert stream._insert_separators(b"[1,2]", b"") == b"[1, 2"


def test_inserted_suffix_is_not_reprocessed(backend):
    assert stream._insert_separators(b"a]b,c", b",]") == b"a,]b, c"
    assert stream._insert_separators(b"]", b"],]") == b"],]"
    assert stream._insert_separators(b"1,2]", b", 5]") == b"1, 2, 5]"


@pytest.mark.parametrize("suffix", SUFFIXES, ids=repr)
def test_every_short_length(backend, suffix):
    """All lengths around the 8- and 64-byte steps of the scan, on inputs dense in separators."""
    rng = np.random.default_rng(7)
    for n in range(0, 200):
        for alphabet in (b",]", b",]ab1.", b"0123456789.-e"):
            buf = bytes(rng.choice(list(alphabet), size=n).tolist())
            assert stream._insert_separators(buf, suffix) == reference_separators(buf, suffix), (n, buf)


@pytest.mark.parametrize("suffix", SUFFIXES, ids=repr)
def test_random_bytes(backend, suffix):
    rng = np.random.default_rng(11)
    for n in (1, 7, 8, 9, 63, 64, 65, 100, 1000, 4096, 65535, 65536, 65537, 300000):
        buf = rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()
        assert stream._insert_separators(buf, suffix) == reference_separators(buf, suffix)
        # dense in the two separators
        dense = bytes(rng.choice(list(b",]x"), size=n).tolist())
        assert stream._insert_separators(dense, suffix) == reference_separators(dense, suffix)


def test_returns_bytes(backend):
    assert type(stream._insert_separators(b"1,2")) is bytes
    assert type(stream._insert_separators(b"")) is bytes


def test_threads(backend):
    """Concurrent calls on large inputs (the Rust version runs the copy without the GIL)."""
    rng = np.random.default_rng(3)
    bufs = [bytes(rng.choice(list(b",]0123456789."), size=400000).tolist()) for _ in range(4)]
    results = [None] * len(bufs)

    def work(k):
        for _ in range(5):
            results[k] = stream._insert_separators(bufs[k], b", 7]")

    threads = [threading.Thread(target=work, args=(k,)) for k in range(len(bufs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for buf, out in zip(bufs, results):
        assert out == reference_separators(buf, b", 7]")


# real orjson output ---------------------------------------------------------------------------------------


def test_orjson_output_fast_arrays(backend):
    """Random float64 arrays (fast path only): orjson's text with separators inserted."""
    rng = np.random.default_rng(2024)
    for n in (1, 2, 3, 5, 8, 9, 100, 1000, 12345):
        for _ in range(5):
            arr = random_floats(rng, n)
            raw = orjson.dumps(arr, option=orjson.OPT_SERIALIZE_NUMPY)[1:-1]
            assert stream._insert_separators(raw) == reference_separators(raw)
            assert stream.float_list_bytes(arr) == reference_list(arr)


def test_orjson_output_realistic_arrays(backend):
    rng = np.random.default_rng(5)
    for arr in (
        np.round(rng.uniform(-90, 90, 50000), 3),
        rng.normal(250, 30, 50000),
        np.arange(0, 322000, dtype=np.float64) * 0.001,
        rng.uniform(1e-4, 1e6, 1000),
        np.zeros(1000),
    ):
        assert fast_path(arr)
        assert stream.float_list_bytes(arr) == reference_list(arr)


def test_float_list_bytes_empty(backend):
    assert stream.float_list_bytes(np.array([], dtype=np.float64)) == b""


def test_float_list_bytes_dtypes(backend):
    assert stream.float_list_bytes([1, 2, 3]) == b"1.0, 2.0, 3.0"
    assert stream.float_list_bytes(np.array([1, 2, 3], dtype=np.int32)) == b"1.0, 2.0, 3.0"
    assert stream.float_list_bytes(np.array([1.5, 2.5], dtype=np.float32)) == b"1.5, 2.5"


def test_mixed_arrays_use_the_fallback_unchanged(backend):
    """Arrays with a value in ``0 < |x| < 1e-4`` take the ``format_floats`` path, whatever the backend."""
    rng = np.random.default_rng(99)
    for n in (2, 3, 10, 1000):
        for _ in range(5):
            arr = random_floats(rng, n)
            arr[rng.integers(0, n)] = rng.choice([1e-5, -1e-5, 5e-324, 2.2e-308, 9.99e-5, -1.5e-7])
            assert not fast_path(arr)
            expected = reference_list(arr)
            assert stream.float_list_bytes(arr) == expected
            assert stream.float_list_bytes(arr) == b", ".join(stream.format_floats(arr))
    assert stream.float_list_bytes(np.array([1e-5, 1.0, np.nan])) == b"1e-05, 1.0, null"
    assert stream.float_list_bytes(np.array([2e-5, -3e-5, np.inf, -np.inf])) == b"2e-05, -3e-05, null, null"


def test_singletons_from_random_bit_patterns(backend):
    rng = np.random.default_rng(31337)
    bits = rng.integers(0, 2**64, size=3000, dtype=np.uint64)
    for x in bits.view(np.float64):
        arr = np.array([x])
        assert stream.float_list_bytes(arr) == reference_float(x)
    # the same singletons as composite coordinates
    vals = bits.view(np.float64)
    for a, o in zip(vals[:1500], vals[1500:]):
        assert stream.composite_tuples([a], [o], 500) == reference_tuples([a], [o], 500)


def _threshold_values():
    tiny = np.finfo(np.float64).tiny
    maxf = np.finfo(np.float64).max
    vals = [0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -5e-324, tiny, -tiny, maxf, -maxf, 1.0, -1.0]
    for edge in (1e-4, -1e-4, 0.0, -0.0, tiny, -tiny, 5e-324, -5e-324):
        vals += [edge, np.nextafter(edge, np.inf), np.nextafter(edge, -np.inf)]
    vals += [np.nextafter(maxf, 0), np.nextafter(-maxf, 0), 9.999999999999999e-05, 0.0001, 0.00010000000000000002]
    return vals


THRESHOLD_VALUES = _threshold_values()


@pytest.mark.parametrize("x", THRESHOLD_VALUES, ids=repr)
def test_threshold_neighbours(backend, x):
    expected = reference_float(x)
    assert stream.float_list_bytes(np.array([x])) == expected
    assert stream.float_list_bytes(np.array([1.5, x, 2.5])) == b"1.5, " + expected + b", 2.5"
    assert stream.composite_tuples([x], [x], 500) == b"[" + expected + b", " + expected + b", 500]"


def test_threshold_array_all_together(backend):
    arr = np.array(THRESHOLD_VALUES)
    assert stream.float_list_bytes(arr) == reference_list(arr)
    safe = arr[~stream._needs_repr(arr)]
    assert fast_path(safe)
    assert stream.float_list_bytes(safe) == reference_list(safe)


# composite tuples -----------------------------------------------------------------------------------------

LEVELS = [500, 0, -1, 0.5, 1e-5, "sfc", "a,b", "a]b", "], [", None, 850.0]


@pytest.mark.parametrize("level", LEVELS, ids=repr)
def test_composite_tuples_fast_path(backend, level):
    rng = np.random.default_rng(len(repr(level)))
    for n in (1, 2, 3, 7, 100, 5000):
        lat = random_floats(rng, n)
        lon = random_floats(rng, n)
        assert stream.composite_tuples(lat, lon, level) == reference_tuples(lat, lon, level)
    lat = np.round(rng.uniform(-90, 90, 40000), 4)
    lon = np.round(rng.uniform(0, 360, 40000), 4)
    assert fast_path(lat) and fast_path(lon)
    assert stream.composite_tuples(lat, lon, level) == reference_tuples(lat, lon, level)


@pytest.mark.parametrize("level", [500, "a,]b"], ids=repr)
def test_composite_tuples_fallback_unchanged(backend, level):
    rng = np.random.default_rng(8)
    for n in (2, 10, 1000):
        lat = random_floats(rng, n)
        lon = random_floats(rng, n)
        lon[rng.integers(0, n)] = 3e-6
        assert not fast_path(lon)
        out = stream.composite_tuples(lat, lon, level)
        assert out == reference_tuples(lat, lon, level)
        suffix = b", " + json.dumps(level).encode("utf-8") + b"]"
        assert out == b", ".join(
            [b"[" + a + b", " + o + suffix for a, o in zip(stream.format_floats(lat), stream.format_floats(lon))]
        )


def test_composite_tuples_empty(backend):
    assert stream.composite_tuples([], [], 500) == b""


# backend selection ----------------------------------------------------------------------------------------


def _backend_in_subprocess(tmp_path, **env):
    """The backend a fresh interpreter picks, importing the same ``covjsonkit`` as this session.

    The subprocess runs in an empty directory, so the caller's working directory (for example a source
    checkout without the built extension) is never put on its ``sys.path``; ``PYTHONPATH`` points it at
    the directory this session imported ``covjsonkit`` from, wherever that is.
    """
    full = dict(os.environ)
    full.pop("COVJSONKIT_PURE_PYTHON", None)
    root = os.path.dirname(os.path.dirname(os.path.abspath(stream.__file__)))
    full["PYTHONPATH"] = os.pathsep.join([root] + ([full["PYTHONPATH"]] if full.get("PYTHONPATH") else []))
    full.update(env)
    code = "import covjsonkit.stream as s; print(s.SEPARATOR_BACKEND)"
    out = subprocess.run(
        [sys.executable, "-c", code], env=full, cwd=tmp_path, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def test_backend_indicator_values():
    assert stream.SEPARATOR_BACKEND in {"rust", "python"}


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_env_var_forces_python(value, tmp_path):
    assert _backend_in_subprocess(tmp_path, COVJSONKIT_PURE_PYTHON=value) == "python"


def test_default_backend_uses_extension_when_built(tmp_path):
    assert _backend_in_subprocess(tmp_path) == ("rust" if _rs is not None else "python")


def test_env_var_unset_or_zero_does_not_force_python(tmp_path):
    expected = "rust" if _rs is not None else "python"
    assert _backend_in_subprocess(tmp_path, COVJSONKIT_PURE_PYTHON="0") == expected
    assert _backend_in_subprocess(tmp_path, COVJSONKIT_PURE_PYTHON="") == expected


def test_running_backend_matches_environment():
    """In-process indicator agrees with the environment this test session started with."""
    forced = os.environ.get("COVJSONKIT_PURE_PYTHON", "").strip().lower() in {"1", "true", "yes", "on"}
    if forced:
        assert stream.SEPARATOR_BACKEND == "python"
    else:
        assert stream.SEPARATOR_BACKEND == ("rust" if _rs is not None else "python")

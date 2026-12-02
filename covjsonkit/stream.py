"""Streaming CoverageJSON encoder over a block stream.

``CovjsonStreamEncoder`` consumes the block IR produced by polytope-mars (``polytope_mars.blocks``) and
returns the CoverageJSON document in pieces: ``begin(header)`` -> collection opening,
``encode_iter(block)`` -> the fragments of one block, ``end()`` -> collection closing.  Concatenating the
pieces gives exactly the bytes the legacy path produced with
``json.dumps(encoder.from_polytope*(tree)).encode()``, except that missing values (NaN) are written as
``null``.

``encode_iter`` yields one fragment per slice of the block's arrays, each at most
``max_fragment_bytes`` (constructor argument, default :data:`DEFAULT_MAX_FRAGMENT_BYTES` = 1 MiB), so
neither the encoder nor its consumer ever holds the text of a whole block: a whole-world O2560
coordinates block is ~800 MB of JSON but is handed over 1 MiB at a time.  The fragments of a block must
be consumed completely and in order before the next block is encoded (the encoder's state advances as
they are produced).  ``encode(block)`` is the buffered equivalent, ``b"".join(encode_iter(block))``, kept
for callers that want one ``bytes`` per block.  The structural fragments (a coverage's metadata and ``t``
axis, the collection's ``referencing`` and ``parameters``) are written whole: they are a few hundred
bytes, and only point-feature collections, which are small by construction, are buffered to ``end()``.

Blocks are read structurally (attributes only), so this module imports neither polytope-feature nor
polytope-mars:

* header: ``feature_type``, ``domain_type``, ``time_axis``, ``parameters`` (each with ``id``,
  ``shortname``, ``name``, ``unit``, ``description``), ``referencing_coordinates``, ``extra``;
* group (``block.group``): ``index``, ``t``, ``params``, ``levels``, ``n_points``, ``mars_metadata``;
* coordinates block: ``lat``, ``lon`` (float arrays); values block: ``param``, ``level``, ``values``
  (float array, NaN = missing); group end: only ``group``.

A group's points may arrive in one block or in several consecutive ones: blocks are placed by arrival
order, so a producer that splits a field writes the same bytes as one that does not.

MultiPoint coverages are written as the blocks arrive (memory independent of the coverage size, apart
from the coordinates of the current coverage when it has several levels).  PointSeries,
VerticalProfile and Trajectory collections are small and their legacy layout is point-major across field
groups, so their groups are buffered and written by ``end()``.

MultiPointSeries (``header.domain_type == "MultiPointSeries"``, area features; experimental): one
coverage per *coverage* rather than per group.  Each extraction group is still one (run, step, member);
the groups of one coverage arrive consecutively and carry three more attributes:

* ``coverage_key``: hashable, equal for every group of one coverage (the plan's reference datetime and
  member, never derived from serialised metadata);
* ``t``: the coverage's complete ordered list of valid times (so a step without a group is known);
* ``step_index``: the position of the group's valid time in ``t``.

Step indices increase within a coverage and a step with no data simply has no group; a repeated
``(coverage_key, step_index)``, a decreasing index or a coverage key that comes back after another one
is an error.  The coverage's domain (``t`` and the composite of the first group's points and levels) is
written when its first group arrives; each (parameter, step) block of values is written, as float64, to
that parameter's *spill* (laid out ``[n_t, n_composite]``, NaN-filled up front) at offset
``step_index * n_composite * 8`` bytes.  A spill is a temporary file, or, when the values of the whole
coverage fit ``spill_memory_limit`` (constructor argument or config entry, default
:data:`DEFAULT_SPILL_MEMORY_LIMIT` = 32 MiB, ``0`` = always a file), a NaN-prefilled float64 array held in
memory until the coverage closes; both give the same bytes.  The values of the whole coverage are
``n_params * n_t * n_composite * 8`` bytes with ``n_params`` the header's parameter count (an upper bound
on the parameters that appear).  That is decided once, when the coverage opens, so all its parameters take
the same kind of spill and the memory held never exceeds the limit (a parameter beyond the header's count
would break that bound, so it alone gets a file).  The ranges (axis names ``["t", "composite"]``, shape
``[n_t, n_composite]``, NaN -> ``null``) are streamed from the spills, in header parameter order,
when the coverage closes: at the group end of its last planned step, otherwise when the next coverage
starts or in :meth:`CovjsonStreamEncoder.end_iter` (``end()`` joins that, so a producer that must bound
memory for a coverage missing its last step calls ``end_iter``).  The spill files live in one temporary
directory per encoder (``config["spill_dir"]`` selects the parent; it holds only the spills that did not
fit in memory), removed when the encoder finishes, on :meth:`CovjsonStreamEncoder.close`, and, whatever
happens to the producer or the consumer, when the encoder is garbage collected (or the interpreter
exits).  Later groups of a coverage must repeat the
first group's levels and points (checked by count and checksum); their ``mars_metadata`` is not used.

The serialised composite (the point list text) of a slice of points is cached, so a later coverage with a
bitwise-identical slice (same float64 bytes, so ``-0.0`` and ``0.0`` differ, and same level) reuses it
instead of formatting it again.  The cache is bounded (:data:`_COMPOSITE_CACHE_BYTES` counting each entry
with its Python overhead, and :data:`_COMPOSITE_CACHE_ENTRIES` entries; least recently used entries leave
first) and dropped when the encoder finishes.
"""

from __future__ import annotations

import collections
import json
import math
import numbers
import os
import tempfile
import zlib
from typing import Iterator

import numpy as np
import orjson

try:  # optional native helper (see rust/): one pass instead of two ``bytes.replace`` scans
    if os.environ.get("COVJSONKIT_PURE_PYTHON", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise ImportError("COVJSONKIT_PURE_PYTHON is set")
    from covjsonkit._rs import insert_separators as _rs_insert_separators
except ImportError:
    _rs_insert_separators = None

#: Which implementation inserts the separators in the float fast paths: ``"rust"`` (the ``covjsonkit._rs``
#: extension) or ``"python"`` (``bytes.replace``; also forced by the environment variable
#: ``COVJSONKIT_PURE_PYTHON=1``).  The output is byte-identical.
SEPARATOR_BACKEND = "python" if _rs_insert_separators is None else "rust"


def _py_insert_separators(buf: bytes, bracket_suffix: bytes | None = None) -> bytes:
    """Pure-Python ``insert_separators``: ``,`` -> ``, `` and, with a suffix, ``]`` -> ``bracket_suffix``."""
    buf = buf.replace(b",", b", ")
    return buf if bracket_suffix is None else buf.replace(b"]", bracket_suffix)


_insert_separators = _py_insert_separators if _rs_insert_separators is None else _rs_insert_separators

#: byte layout of the spill files (one float64 per value; NaN = null or absent)
_SPILL_DTYPE = np.dtype("<f8")

__all__ = [
    "CovjsonStreamEncoder",
    "DEFAULT_MAX_FRAGMENT_BYTES",
    "DEFAULT_SPILL_MEMORY_LIMIT",
    "SEPARATOR_BACKEND",
    "pointseries_coverages",
]

#: Default upper bound on the size of one fragment of :meth:`CovjsonStreamEncoder.encode_iter`.
DEFAULT_MAX_FRAGMENT_BYTES = 1024 * 1024

#: Default ``spill_memory_limit``: a coverage whose values for all its parameters (``n_params x n_t x
#: n_composite x 8`` bytes, decided once when it opens) fit within this many bytes is held in memory instead
#: of spill files (``0`` disables).
DEFAULT_SPILL_MEMORY_LIMIT = 32 * 1024 * 1024

#: Upper bound on the memory held by the composite cache of one encoder, counting each entry's payload (text
#: and coordinate copies) plus :data:`_COMPOSITE_ENTRY_OVERHEAD`.
_COMPOSITE_CACHE_BYTES = 64 * 1024 * 1024

#: Upper bound on the number of entries of the composite cache (whatever their size).
_COMPOSITE_CACHE_ENTRIES = 4096

#: Bytes charged per cache entry on top of its payload for the Python objects around it: the key tuple and
#: its level text, the entry tuple, two ndarray headers, the bytes header and the OrderedDict slot.  Measured
#: (tracemalloc, 140k singleton entries: ~535 bytes each, of which ~35 payload) and rounded up.
_COMPOSITE_ENTRY_OVERHEAD = 768

#: Longest text one float64 can take (``-1.2345678901234567e-308``), used to size array slices.
_FLOAT_CHARS = 24


_CRS = {"type": "GeographicCRS", "id": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}


def _dumps(obj) -> bytes:
    """``json.dumps`` bytes (default separators, ASCII escapes) for small structural fragments."""
    return json.dumps(obj).encode("utf-8")


def _needs_repr(arr: np.ndarray) -> np.ndarray:
    """Mask of the values orjson prints differently from ``json.dumps`` (0 < |x| < 1e-4)."""
    with np.errstate(invalid="ignore"):
        return (np.abs(arr) < 1e-4) & (arr != 0)


def _int_setting(name: str, value) -> int:
    """``value`` as an ``int``; floats, strings, booleans and the like are errors, not truncated or coerced."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer number of bytes, got {value!r}")
    return int(value)


def _fragment_limit(value) -> int:
    """``value`` as a positive fragment size in bytes."""
    limit = _int_setting("max_fragment_bytes", value)
    if limit <= 0:
        raise ValueError(f"max_fragment_bytes must be positive, got {limit}")
    return limit


def _spill_limit(value) -> int:
    """``value`` as a non-negative spill memory limit in bytes (0: always spill to files)."""
    limit = _int_setting("spill_memory_limit", value)
    if limit < 0:
        raise ValueError(f"spill_memory_limit must not be negative, got {limit}")
    return limit


def _fragment_slices(n: int, item_bytes: int, max_fragment_bytes: int) -> Iterator[tuple]:
    """Per fragment, the ``(start, stop)`` point range to serialise into it.

    ``item_bytes`` is an upper bound on the text of one point (its floats at their longest plus
    separators), so a fragment stays within ``max_fragment_bytes``.  A fragment always holds at least one
    point: with a limit smaller than one point's text, the fragment is one point long and exceeds it.
    """
    per_fragment = max(1, max_fragment_bytes // max(1, item_bytes))
    for start in range(0, n, per_fragment):
        yield start, min(start + per_fragment, n)


def format_floats(values) -> list:
    """Each value as ``json.dumps`` writes a Python float, with NaN/inf as ``null``.

    orjson and CPython both print the shortest round-trip representation; they differ only in the
    exponent form of numbers below 1e-4 (orjson ``1e-5``/``0.00002`` vs Python ``1e-05``/``2e-05``),
    which are re-printed with ``repr``.
    """
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    parts = orjson.dumps(arr, option=orjson.OPT_SERIALIZE_NUMPY)[1:-1].split(b",")
    for i in np.flatnonzero(_needs_repr(arr)):
        parts[i] = repr(arr[i].item()).encode("ascii")
    return parts


def float_list_bytes(values) -> bytes:
    """``a, b, c`` (no brackets), as ``json.dumps`` separates list items."""
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if not _needs_repr(arr).any():
        # fast path without one Python object per value
        return _insert_separators(orjson.dumps(arr, option=orjson.OPT_SERIALIZE_NUMPY)[1:-1])
    return b", ".join(format_floats(arr))


def composite_tuples(lat, lon, level) -> bytes:
    """``[lat, lon, level], ...`` (no outer brackets) as ``json.dumps`` writes the composite values."""
    lat = np.ascontiguousarray(lat, dtype=np.float64)
    lon = np.ascontiguousarray(lon, dtype=np.float64)
    if lat.size == 0:
        return b""
    suffix = b", " + _dumps(level) + b"]"
    if not (_needs_repr(lat).any() or _needs_repr(lon).any()):
        pairs = orjson.dumps(np.column_stack((lat, lon)), option=orjson.OPT_SERIALIZE_NUMPY)[1:-1]
        return _insert_separators(pairs, suffix)
    return b", ".join([b"[" + a + b", " + o + suffix for a, o in zip(format_floats(lat), format_floats(lon))])


def _py_values(values) -> list:
    """Floats for ``json.dumps``; NaN -> None."""
    return [None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else v for v in values]


def _parameter(p) -> dict:
    return {
        "type": "Parameter",
        "description": {"en": p.description},
        "unit": {"symbol": p.unit},
        "observedProperty": {"id": p.shortname, "label": {"en": p.name}},
    }


def _range(name, values: list) -> dict:
    return {"type": "NdArray", "dataType": "float", "shape": [len(values)], "axisNames": [name], "values": values}


def _series(groups) -> list:
    """Consecutive buffered groups with equal metadata and levels form one coverage series."""
    series = []
    for g in groups:
        if series and series[-1][0]["meta"] == g["meta"] and series[-1][0]["levels"] == g["levels"]:
            series[-1].append(g)
        else:
            series.append([g])
    return series


def pointseries_coverages(groups, header, shortname) -> list:
    """Legacy PointSeries layout (TimeSeries / Position encoders): one coverage per (point, series, level).

    A series is a run of field groups (time instants) sharing their coverage metadata; its ``t`` axis is
    the groups' ``t`` values in order.  Coverages are point-major (``for point: for series``) unless
    ``header.extra["pointseries_order"] == "series_major"``.  Position coverages from ``from_polytope``
    write the first level on their levelist axis whatever their level (preserved quirk).
    """
    position_quirk = header.feature_type == "position" and header.time_axis == "date"
    order = (header.extra or {}).get("pointseries_order", "point_major")
    all_series = _series(groups)

    def coverage(series, i, level):
        first = series[0]
        levels = first["levels"]
        if position_quirk and levels:
            levelist = [levels[0]]
        else:
            levelist = [0 if level is None else level]
        t = [v for g in series for v in g["t"]]
        ranges = {}
        for p in header.parameters:
            if not any(p.id in g["values_params"] for g in series):
                continue
            vals = []
            for g in series:
                arr = g["values"].get((p.id, level))
                vals.append(arr[i].item() if arr is not None else None)
            ranges[shortname[p.id]] = _range(shortname[p.id], _py_values(vals))
        return {
            "mars:metadata": first["meta"],
            "type": "Coverage",
            "domain": {
                "type": "Domain",
                "axes": {
                    "latitude": {"values": [first["lat"][i].item()]},
                    "longitude": {"values": [first["lon"][i].item()]},
                    "levelist": {"values": levelist},
                    "t": {"values": t},
                },
            },
            "ranges": ranges,
        }

    out = []
    if order == "series_major":
        for series in all_series:
            for i in range(len(series[0]["lat"])):
                for level in series[0]["levels"] or (None,):
                    out.append(coverage(series, i, level))
        return out
    n_points = len(all_series[0][0]["lat"]) if all_series else 0
    for i in range(n_points):
        for series in all_series:
            for level in series[0]["levels"] or (None,):
                out.append(coverage(series, i, level))
    return out


def verticalprofile_coverages(groups, header, shortname) -> list:
    """Legacy VerticalProfile layout: one coverage per (point, group), all levels on the levelist axis."""
    out = []
    n_points = len(groups[0]["lat"]) if groups else 0
    for i in range(n_points):
        for g in groups:
            levels = list(g["levels"]) if g["levels"] else [0]
            keys = list(g["levels"]) if g["levels"] else [None]
            ranges = {}
            for p in header.parameters:
                if p.id not in g["values_params"]:
                    continue
                vals = [g["values"][(p.id, k)][i].item() for k in keys]
                ranges[shortname[p.id]] = {
                    "type": "NdArray",
                    "dataType": "float",
                    "shape": [len(vals)],
                    "axisNames": ["levelist"],
                    "values": _py_values(vals),
                }
            out.append(
                {
                    "mars:metadata": g["meta"],
                    "type": "Coverage",
                    "domain": {
                        "type": "Domain",
                        "axes": {
                            "latitude": {"values": [g["lat"][i].item()]},
                            "longitude": {"values": [g["lon"][i].item()]},
                            "levelist": {"values": levels},
                            "t": {"values": list(g["t"])},
                        },
                    },
                    "ranges": ranges,
                }
            )
    return out


def trajectory_coverages(groups, header, shortname, coordinates) -> list:
    """Legacy Trajectory layout: one coverage per series; composite ``[t, lat, lon, level]``."""
    out = []
    for series in _series(groups):
        composite = []
        values = {p.id: [] for p in header.parameters}
        for g in series:
            t = g["t"][0] if g["t"] else 0
            keys = list(g["levels"]) if g["levels"] else [None]
            for k in keys:
                level = 0 if k is None else k
                composite.extend([t, la.item(), lo.item(), level] for la, lo in zip(g["lat"], g["lon"]))
                for p in header.parameters:
                    arr = g["values"].get((p.id, k))
                    values[p.id].extend(arr.tolist() if arr is not None else [None] * len(g["lat"]))
        ranges = {
            shortname[p.id]: _range(shortname[p.id], _py_values(values[p.id]))
            for p in header.parameters
            if any(p.id in g["values_params"] for g in series)
        }
        out.append(
            {
                "mars:metadata": series[0]["meta"],
                "type": "Coverage",
                "domain": {
                    "type": "Domain",
                    "axes": {"composite": {"dataType": "tuple", "coordinates": coordinates, "values": composite}},
                },
                "ranges": ranges,
            }
        )
    return out


class _OpenCoverage:
    """State of the MultiPoint coverage being written."""

    __slots__ = ("group", "n_tuples", "coords", "composite_closed", "param", "n_values")

    def __init__(self, group):
        self.group = group
        self.n_tuples = 0
        #: (lat, lon) arrays of every band, kept only when the coverage has more than one level
        self.coords: list = []
        self.composite_closed = False
        self.param = None
        self.n_values = 0


class _MemorySpill:
    """In-memory stand-in of a spill file: the ``[n_t, n_composite]`` values as a NaN-prefilled array."""

    __slots__ = ("arr", "closed")

    def __init__(self, n_values: int):
        self.arr = np.full(n_values, np.nan, _SPILL_DTYPE)
        self.closed = False

    def close(self) -> None:
        self.arr = None
        self.closed = True


class _CompositeCache:
    """Bounded memory of serialised composites, keyed by the exact bytes of their coordinates.

    An entry holds copies of the float64 ``lat``/``lon`` slices it was built from and is used only when the
    new slices are bit-for-bit equal (compared as integers, so ``-0.0`` != ``0.0`` and NaN payloads count).
    Least recently used entries are dropped to stay within ``max_bytes`` (payload plus
    :data:`_COMPOSITE_ENTRY_OVERHEAD` per entry) and ``max_entries``, whichever is reached first.
    """

    def __init__(self, max_bytes: int, max_entries: int = _COMPOSITE_CACHE_ENTRIES):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.nbytes = 0
        self._entries: collections.OrderedDict = collections.OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _size(lat: np.ndarray, lon: np.ndarray, body: bytes) -> int:
        return len(body) + lat.nbytes + lon.nbytes + _COMPOSITE_ENTRY_OVERHEAD

    def get(self, key, lat: np.ndarray, lon: np.ndarray):
        entry = self._entries.get(key)
        if entry is None:
            return None
        clat, clon, body = entry
        if np.array_equal(clat.view(np.int64), lat.view(np.int64)) and np.array_equal(
            clon.view(np.int64), lon.view(np.int64)
        ):
            self._entries.move_to_end(key)
            return body
        return None

    def put(self, key, lat: np.ndarray, lon: np.ndarray, body: bytes) -> None:
        size = self._size(lat, lon, body)
        if size > self.max_bytes // 4 or self.max_entries < 1:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self.nbytes -= self._size(old[0], old[1], old[2])
        while self._entries and (self.nbytes + size > self.max_bytes or len(self._entries) >= self.max_entries):
            _, (a, b, body_) = self._entries.popitem(last=False)
            self.nbytes -= self._size(a, b, body_)
        self._entries[key] = (lat.copy(), lon.copy(), body)
        self.nbytes += size

    def clear(self) -> None:
        self._entries.clear()
        self.nbytes = 0


def _drop_spill(f) -> None:
    """Close a spill and delete its file (the file may already be gone when the directory was removed)."""
    f.close()
    if isinstance(f, _MemorySpill):
        return
    try:
        os.unlink(f.name)
    except FileNotFoundError:
        pass


class _SeriesCoverage:
    """State of the MultiPointSeries coverage being written."""

    __slots__ = (
        "key",
        "t",
        "levels",
        "n_points",
        "n_composite",
        "n_tuples",
        "coords",
        "composite_closed",
        "spills",
        "in_memory",
        "last_step",
        "crc",
        "group",
        "step",
        "cursors",
        "group_crc",
        "group_points",
        "is_first_group",
    )

    def __init__(self, key, t, levels, n_points):
        self.key = key
        self.t = t
        self.levels = levels
        self.n_points = n_points
        self.n_composite = n_points * max(1, len(levels))
        self.n_tuples = 0
        #: (lat, lon) arrays of every block of the first group, kept only when there are several levels
        self.coords: list = []
        self.composite_closed = False
        #: parameter id -> open spill file, in order of first values block
        self.spills: dict = {}
        #: whether the spills of the coverage are arrays rather than files (decided when it opens)
        self.in_memory = False
        self.last_step = -1
        #: [crc32(lat), crc32(lon)] of the first group's points
        self.crc = [0, 0]
        self.group = None
        self.step = -1
        #: parameter id -> next value index (in the ``[n_t, n_composite]`` layout) of the current group
        self.cursors: dict = {}
        self.group_crc = [0, 0]
        self.group_points = 0
        self.is_first_group = True


class CovjsonStreamEncoder:
    """CoverageJSON encoder for the polytope-mars block stream (one instance per request)."""

    content_type = "application/prs.coverage+json"
    file_extension = "covjson"

    def __init__(
        self,
        config=None,
        max_fragment_bytes: int = DEFAULT_MAX_FRAGMENT_BYTES,
        spill_memory_limit: int = DEFAULT_SPILL_MEMORY_LIMIT,
    ):
        self.config = dict(config or {})
        #: upper bound on one fragment of :meth:`encode_iter` (``config["max_fragment_bytes"]`` wins)
        configured_fragment = self.config.get("max_fragment_bytes")
        self.max_fragment_bytes = _fragment_limit(
            max_fragment_bytes if configured_fragment is None else configured_fragment
        )
        #: a coverage whose values (all parameters) take up to this many bytes is spilled to memory rather
        #: than to files; 0 disables (``config["spill_memory_limit"]`` wins, also when it is 0)
        configured = self.config.get("spill_memory_limit")
        self.spill_memory_limit = _spill_limit(spill_memory_limit if configured is None else configured)
        self._composites = _CompositeCache(_COMPOSITE_CACHE_BYTES, _COMPOSITE_CACHE_ENTRIES)
        self._header = None
        self.n_coverages = 0
        self._streaming = True
        self._buffered: list = []
        self._current: _OpenCoverage | None = None
        self._series_mode = False
        self._series: _SeriesCoverage | None = None
        #: keys of the MultiPointSeries coverages already written (a key must not come back)
        self._closed_keys: set = set()
        self._spill_parent = self.config.get("spill_dir")
        self._spill_dir: tempfile.TemporaryDirectory | None = None
        self._n_spills = 0
        #: every spill file this encoder has open, whatever coverage state still refers to it, so that
        #: :meth:`close` can release them all without relying on garbage collection (in-memory spills too)
        self._spill_handles: list = []

    @property
    def header(self):
        if self._header is None:
            raise RuntimeError("CovjsonStreamEncoder.begin() must be called first")
        return self._header

    def _open(self) -> _OpenCoverage:
        if self._current is None:
            raise RuntimeError("values block before the coordinates of its group")
        return self._current

    # -- protocol ----------------------------------------------------------------------------------------

    def begin(self, header) -> bytes:
        self._header = header
        self.n_coverages = 0
        self._shortname = {p.id: p.shortname for p in header.parameters}
        self._coordinates = list(header.referencing_coordinates)
        #: ids of the parameters some coverage has a range for; the collection's ``parameters`` lists
        #: these, so a reader can take it as the list of what the result holds
        self._present: set = set()
        self._series_mode = header.domain_type == "MultiPointSeries"
        self._n_params = len(header.parameters)
        self._streaming = header.domain_type in ("MultiPoint", "MultiPointSeries") or (
            header.domain_type == "Trajectory" and header.time_axis == "hdate"
        )
        self._with_t = header.domain_type == "MultiPoint"
        self._buffered = []
        self._current = None
        self.close()
        self._series = None
        self._closed_keys = set()
        domain = "MultiPoint" if header.domain_type in ("shapefile",) else header.domain_type
        return b'{"type": "CoverageCollection", "domainType": ' + _dumps(domain) + b', "coverages": ['

    def encode(self, block) -> bytes:
        """The whole block as one ``bytes`` (``b"".join(self.encode_iter(block))``)."""
        return b"".join(self.encode_iter(block))

    def encode_iter(self, block) -> Iterator[bytes]:
        """The block as fragments of at most ``max_fragment_bytes``, each from a slice of its arrays.

        The fragments of a block must be consumed completely, in order, before the next block is
        encoded: the encoder's state (separators, open ranges) advances as they are produced.
        """
        if self._series_mode:
            if hasattr(block, "lat"):
                return self._series_coords(block)
            if hasattr(block, "values") and hasattr(block, "param"):
                return self._series_values(block)
            return self._series_group_end(block)
        if hasattr(block, "lat"):
            return self._coords(block)
        if hasattr(block, "values") and hasattr(block, "param"):
            return self._values(block)
        return self._group_end(block)

    def end(self) -> bytes:
        """The collection's closing (the whole of it as one ``bytes``; see :meth:`end_iter`)."""
        return b"".join(self.end_iter())

    def end_iter(self) -> Iterator[bytes]:
        """The collection's closing as fragments: buffered coverages, the last open MultiPointSeries
        coverage's ranges (streamed from the spill files, at most ``max_fragment_bytes`` per fragment)
        and the collection's ``referencing`` and ``parameters``.  The spill files are removed afterwards,
        also when the consumer stops early.
        """
        try:
            if self._series is not None:
                yield from self._series_close()
            yield self._end_tail()
        finally:
            self.close()

    def _end_tail(self) -> bytes:
        out = []
        if not self._streaming:
            covs = self._buffered_coverages()
            for i, cov in enumerate(covs):
                out.append((b", " if self.n_coverages or i else b"") + _dumps(cov))
            self.n_coverages += len(covs)
            self._buffered = []
        parameters = {p.shortname: _parameter(p) for p in self.header.parameters if p.id in self._present}
        referencing = [{"coordinates": self._coordinates, "system": dict(_CRS)}]
        out.append(b'], "referencing": ' + _dumps(referencing) + b', "parameters": ' + _dumps(parameters) + b"}")
        return b"".join(out)

    def close(self) -> None:
        """Drop the MultiPointSeries spills and the composite cache now (idempotent; also run when the
        encoder finishes).

        Called by :meth:`end_iter`; a producer that fails before ``end`` can call it, and the temporary
        directory is removed anyway when the encoder is garbage collected.
        """
        for f in self._spill_handles:
            _drop_spill(f)
        self._spill_handles = []
        self._composites.clear()
        if self._series is not None:
            self._series.spills = {}
        if self._spill_dir is not None:
            self._spill_dir.cleanup()
            self._spill_dir = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- MultiPoint: stream -------------------------------------------------------------------------------

    def _coords(self, block) -> Iterator[bytes]:
        g = block.group
        if not self._streaming:
            cur = self._buffer_group(g)
            cur["lat"].append(np.asarray(block.lat, dtype=np.float64))
            cur["lon"].append(np.asarray(block.lon, dtype=np.float64))
            return
        if self._current is None or self._current.group is not g:
            yield self._open_coverage(g)
        cur = self._open()
        levels = list(g.levels) if g.levels else [0]
        yield from self._tuples(cur, block.lat, block.lon, levels[0])
        if len(levels) > 1:
            cur.coords.append((np.array(block.lat, dtype=np.float64), np.array(block.lon, dtype=np.float64)))

    def _tuples(self, cur: _OpenCoverage, lat, lon, level) -> Iterator[bytes]:
        """The composite tuples of one block of points at one level, sliced into fragments.

        The ``(n, 3)`` tuples are built per slice, so the text of a whole block never exists at once.
        """
        lat = np.asarray(lat)
        lon = np.asarray(lon)
        level_text = _dumps(level)
        item = 2 * _FLOAT_CHARS + 8 + len(level_text)  # "[lat, lon, level], "
        for a, b in _fragment_slices(lat.size, item, self.max_fragment_bytes):
            body = self._composite(lat[a:b], lon[a:b], level_text, level)
            if not body:
                continue
            sep = b", " if cur.n_tuples else b""
            cur.n_tuples += b - a
            yield sep + body

    def _composite(self, lat: np.ndarray, lon: np.ndarray, level_text: bytes, level) -> bytes:
        """``composite_tuples(lat, lon, level)``, reused when these exact coordinates were serialised before."""
        lat = np.ascontiguousarray(lat, dtype=np.float64)
        lon = np.ascontiguousarray(lon, dtype=np.float64)
        key = (lat.size, level_text, zlib.crc32(lon, zlib.crc32(lat)))
        body = self._composites.get(key, lat, lon)
        if body is None:
            body = composite_tuples(lat, lon, level)
            self._composites.put(key, lat, lon, body)
        return body

    def _open_coverage(self, g) -> bytes:
        self._current = _OpenCoverage(g)
        head = (b", " if self.n_coverages else b"") + b'{"mars:metadata": ' + _dumps(g.mars_metadata)
        head += b', "type": "Coverage", "domain": {"type": "Domain", "axes": {'
        if self._with_t:
            head += b'"t": {"values": ' + _dumps(list(g.t)) + b"}, "
        head += b'"composite": {"dataType": "tuple", "coordinates": ' + _dumps(self._coordinates) + b', "values": ['
        self.n_coverages += 1
        return head

    def _close_composite(self) -> Iterator[bytes]:
        cur = self._open()
        if cur.composite_closed:
            return
        cur.composite_closed = True
        levels = list(cur.group.levels)
        for level in levels[1:]:
            for lat, lon in cur.coords:
                yield from self._tuples(cur, lat, lon, level)
        cur.coords = []
        yield b']}}}, "ranges": {'

    def _values(self, block) -> Iterator[bytes]:
        g = block.group
        self._present.add(block.param)
        if not self._streaming:
            cur = self._buffer_group(g)
            cur["values"].setdefault((block.param, block.level), []).append(np.asarray(block.values, dtype=np.float64))
            return
        cur = self._open()
        yield from self._close_composite()
        if cur.param != block.param:
            name = self._shortname.get(block.param, block.param)
            n = g.n_points * max(1, len(g.levels))
            head = b"]}, " if cur.param is not None else b""
            head += _dumps(name) + b': {"type": "NdArray", "dataType": "float", "shape": [' + str(n).encode()
            head += b'], "axisNames": [' + _dumps(str(name)) + b'], "values": ['
            cur.param = block.param
            cur.n_values = 0
            yield head
        values = np.asarray(block.values)
        for a, b in _fragment_slices(values.size, _FLOAT_CHARS + 2, self.max_fragment_bytes):
            body = float_list_bytes(values[a:b])
            if not body:
                continue
            sep = b", " if cur.n_values else b""
            cur.n_values += b - a
            yield sep + body

    def _group_end(self, block) -> Iterator[bytes]:
        if not self._streaming:
            cur = self._buffered[-1] if self._buffered else None
            if cur is not None and cur["group"] is block.group:
                cur["lat"] = np.concatenate(cur["lat"]) if cur["lat"] else np.empty(0)
                cur["lon"] = np.concatenate(cur["lon"]) if cur["lon"] else np.empty(0)
                cur["values"] = {k: np.concatenate(v) for k, v in cur["values"].items()}
                cur["done"] = True
            return
        cur = self._current
        if cur is None or cur.group is not block.group:
            return
        yield from self._close_composite()
        yield b"]}}}" if cur.param is not None else b"}}"
        self._current = None

    # -- MultiPointSeries: stream the domain, spill the values, write the ranges at close -------------------

    def _spill_path(self) -> str:
        if self._spill_dir is None:
            self._spill_dir = tempfile.TemporaryDirectory(prefix="covjsonkit-spill-", dir=self._spill_parent)
        self._n_spills += 1
        return f"{self._spill_dir.name}/p{self._n_spills}.f64"

    @staticmethod
    def _series_param_bytes(cur: _SeriesCoverage) -> int:
        """Bytes of one parameter's values of the coverage (``[n_t, n_composite]`` float64)."""
        return cur.n_composite * len(cur.t) * _SPILL_DTYPE.itemsize

    def _spill_file(self, cur: _SeriesCoverage, param):
        """The parameter's spill of the open coverage, created and NaN-filled on first use.

        A :class:`_MemorySpill` when the coverage was found to fit ``spill_memory_limit`` as a whole when
        it opened, otherwise a file.  A parameter beyond the header's count (a producer bug) would break
        the bound of the memory spills, so it gets a file even in a memory coverage.
        """
        f = cur.spills.get(param)
        if f is None:
            n_values = cur.n_composite * len(cur.t)
            if cur.in_memory and (len(cur.spills) + 1) * self._series_param_bytes(cur) <= self.spill_memory_limit:
                f = _MemorySpill(n_values)
                self._spill_handles.append(f)
                cur.spills[param] = f
                return f
            f = open(self._spill_path(), "w+b")
            self._spill_handles.append(f)
            cur.spills[param] = f
            left = cur.n_composite * len(cur.t)
            fill = np.full(max(1, min(left, self.max_fragment_bytes // _SPILL_DTYPE.itemsize)), np.nan, _SPILL_DTYPE)
            while left > 0:
                n = min(left, fill.size)
                f.write(memoryview(fill)[:n])
                left -= n
        return f

    def _series_attrs(self, g):
        try:
            return g.coverage_key, tuple(g.t), int(g.step_index)
        except AttributeError as exc:
            raise ValueError(f"MultiPointSeries group lacks coverage_key/t/step_index: {exc}") from None

    def _series_coords(self, block) -> Iterator[bytes]:
        g = block.group
        cur = self._series
        if cur is None or cur.group is not g:
            yield from self._series_start_group(g)
            cur = self._series
        lat = np.ascontiguousarray(block.lat, dtype=np.float64)
        lon = np.ascontiguousarray(block.lon, dtype=np.float64)
        cur.group_crc[0] = zlib.crc32(lat, cur.group_crc[0])
        cur.group_crc[1] = zlib.crc32(lon, cur.group_crc[1])
        cur.group_points += lat.size
        if not cur.is_first_group:
            return
        levels = list(g.levels) if g.levels else [0]
        yield from self._tuples(cur, lat, lon, levels[0])
        if len(levels) > 1:
            cur.coords.append((lat.copy(), lon.copy()))

    def _series_start_group(self, g) -> Iterator[bytes]:
        key, t, step = self._series_attrs(g)
        cur = self._series
        if cur is not None and cur.group is not None:
            raise ValueError("MultiPointSeries: coordinates of a new group before the end of the previous one")
        if cur is None or cur.key != key:
            if cur is not None:
                yield from self._series_close()
            if key in self._closed_keys:
                raise ValueError(f"MultiPointSeries: groups of coverage {key!r} are not consecutive")
            yield self._series_open(g, key, t)
            cur = self._series
        else:
            if t != cur.t:
                raise ValueError(f"MultiPointSeries: coverage {key!r} changes its time axis between groups")
            if tuple(g.levels) != cur.levels or g.n_points != cur.n_points:
                raise ValueError(f"MultiPointSeries: coverage {key!r} changes its levels or points between groups")
            cur.is_first_group = False
        if not 0 <= step < len(cur.t):
            raise ValueError(f"MultiPointSeries: step_index {step} outside the {len(cur.t)} times of {key!r}")
        if step == cur.last_step:
            raise ValueError(f"MultiPointSeries: duplicate group for coverage {key!r}, step_index {step}")
        if step < cur.last_step:
            raise ValueError(f"MultiPointSeries: step_index {step} after {cur.last_step} in coverage {key!r}")
        cur.last_step = step
        cur.step = step
        cur.group = g
        cur.cursors = {}
        cur.group_crc = [0, 0]
        cur.group_points = 0

    def _series_open(self, g, key, t) -> bytes:
        self._series = _SeriesCoverage(key, t, tuple(g.levels), g.n_points)
        self._series.in_memory = self._n_params * self._series_param_bytes(self._series) <= self.spill_memory_limit
        head = (b", " if self.n_coverages else b"") + b'{"mars:metadata": ' + _dumps(g.mars_metadata)
        head += b', "type": "Coverage", "domain": {"type": "Domain", "axes": {'
        head += b'"t": {"values": ' + _dumps(list(t)) + b"}, "
        head += b'"composite": {"dataType": "tuple", "coordinates": ' + _dumps(self._coordinates) + b', "values": ['
        self.n_coverages += 1
        return head

    def _series_close_composite(self) -> Iterator[bytes]:
        cur = self._series
        if cur is None or cur.composite_closed:
            return
        cur.composite_closed = True
        for level in cur.levels[1:]:
            for lat, lon in cur.coords:
                yield from self._tuples(cur, lat, lon, level)
        cur.coords = []
        if cur.n_tuples != cur.n_composite:
            raise ValueError(
                f"MultiPointSeries: coverage {cur.key!r} has {cur.n_tuples} points, expected {cur.n_composite}"
            )
        yield b"]}}}"

    def _series_values(self, block) -> Iterator[bytes]:
        g = block.group
        cur = self._series
        if cur is None or cur.group is not g:
            raise RuntimeError("values block before the coordinates of its group")
        self._present.add(block.param)
        # nothing but the end of the composite reaches the document: the values wait in the spill file
        yield from self._series_close_composite()
        values = np.ascontiguousarray(block.values, dtype=_SPILL_DTYPE)
        start = cur.cursors.get(block.param, cur.step * cur.n_composite)
        if start + values.size > (cur.step + 1) * cur.n_composite:
            raise ValueError(f"MultiPointSeries: too many values for {block.param!r} in coverage {cur.key!r}")
        f = self._spill_file(cur, block.param)
        if isinstance(f, _MemorySpill):
            f.arr[start : start + values.size] = values
        else:
            f.seek(start * _SPILL_DTYPE.itemsize)
            f.write(memoryview(values))
        cur.cursors[block.param] = start + values.size

    def _series_group_end(self, block) -> Iterator[bytes]:
        cur = self._series
        if cur is None or cur.group is not block.group:
            return
        yield from self._series_close_composite()
        if cur.is_first_group:
            cur.crc = cur.group_crc
        elif cur.group_crc != cur.crc or cur.group_points != cur.n_points:
            raise ValueError(f"MultiPointSeries: coverage {cur.key!r} changes its points between groups")
        cur.group = None
        if cur.step == len(cur.t) - 1:
            yield from self._series_close()

    def _series_close(self) -> Iterator[bytes]:
        """The open coverage's ranges, streamed from the spill files; then the coverage is finished."""
        cur = self._series
        if cur is None:
            return
        yield from self._series_close_composite()
        self._series = None
        self._closed_keys.add(cur.key)
        try:
            yield b', "ranges": {'
            order = [p.id for p in self.header.parameters if p.id in cur.spills]
            order += [p for p in cur.spills if p not in order]
            n_values = cur.n_composite * len(cur.t)
            chunk_size = max(1, min(n_values, self.max_fragment_bytes // (_FLOAT_CHARS + 2)))
            chunk = None  # read buffer of the file spills, allocated when the first one is read
            for i, param in enumerate(order):
                name = self._shortname.get(param, param)
                head = b", " if i else b""
                head += _dumps(name) + b': {"type": "NdArray", "dataType": "float", "shape": ['
                head += str(len(cur.t)).encode() + b", " + str(cur.n_composite).encode()
                head += b'], "axisNames": ["t", "composite"], "values": ['
                yield head
                f = cur.spills[param]
                done = 0
                if isinstance(f, _MemorySpill):
                    while done < n_values:
                        n = min(chunk_size, n_values - done)
                        yield (b", " if done else b"") + float_list_bytes(f.arr[done : done + n])
                        done += n
                else:
                    if chunk is None:
                        chunk = np.empty(chunk_size, _SPILL_DTYPE)
                    f.flush()
                    f.seek(0)
                    while done < n_values:
                        n = min(chunk.size, n_values - done)
                        if f.readinto(memoryview(chunk)[:n]) != n * chunk.itemsize:
                            raise OSError(f"spill file of {name!r} is truncated")
                        yield (b", " if done else b"") + float_list_bytes(chunk[:n])
                        done += n
                _drop_spill(f)
                yield b"]}"
            yield b"}}"
        finally:
            # every handle of the coverage, including the one being serialised when this failed
            for f in cur.spills.values():
                _drop_spill(f)
            self._spill_handles = [f for f in self._spill_handles if not f.closed]
            cur.spills = {}

    # -- buffered domains ---------------------------------------------------------------------------------

    def _buffer_group(self, g) -> dict:
        if not self._buffered or self._buffered[-1]["group"] is not g:
            self._buffered.append(
                {
                    "group": g,
                    "meta": g.mars_metadata,
                    "levels": tuple(g.levels),
                    "t": tuple(g.t),
                    "values_params": set(g.params),
                    "lat": [],
                    "lon": [],
                    "values": {},
                    "done": False,
                }
            )
        return self._buffered[-1]

    def _buffered_coverages(self) -> list:
        groups = [g for g in self._buffered if g["done"]]
        if not groups:
            return []
        domain = self.header.domain_type
        if domain == "PointSeries":
            return pointseries_coverages(groups, self.header, self._shortname)
        if domain == "VerticalProfile":
            return verticalprofile_coverages(groups, self.header, self._shortname)
        if domain == "Trajectory":
            return trajectory_coverages(groups, self.header, self._shortname, self._coordinates)
        raise ValueError(f"Unsupported domain type {domain!r}")

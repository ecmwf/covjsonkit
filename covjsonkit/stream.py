"""Streaming CoverageJSON encoder over a block stream.

``CovjsonStreamEncoder`` consumes the block IR produced by polytope-mars (``polytope_mars.blocks``) and
returns the CoverageJSON document in pieces: ``begin(header)`` -> collection opening,
``encode_iter(block)`` -> the fragments of one block, ``end()`` -> collection closing.  Concatenating the
pieces in the default legacy mode gives exactly the bytes the legacy path produced with
``json.dumps(encoder.from_polytope*(tree)).encode()``, except that missing values (NaN) are written as
``null``.

``encode_iter`` yields the array text (coordinates, values) of a streamed block as fragments of at most
``max_fragment_bytes`` (constructor argument or config, default :data:`DEFAULT_MAX_FRAGMENT_BYTES` =
8 MiB), each from a slice of the block's arrays and holding at least one point, so the text of a streamed
block never exists at once: a whole-world O2560 coordinates block is ~800 MB of JSON but is handed over
8 MiB at a time.  This is the whole memory guarantee; the rest is not bounded by ``max_fragment_bytes``:

* the structural fragments (the collection's opening, a coverage's opening with its metadata and ``t``
  axis, the header and closing of a range, the closing ``referencing`` and ``parameters``) are written
  whole, whatever the limit; they are typically a few hundred bytes, more with long metadata;
* a streamed coverage with several levels keeps the coordinates of its group until its values start;
* the buffered domains (below) keep every group, with its arrays, until ``end()``, which serialises all
  their coverages at once;
* the arrays of a block are held by the caller, and a limit smaller than one point is exceeded by one
  point per fragment.

The fragments of a block must be consumed completely and in order before the next block is encoded (the
encoder's state advances as they are produced).  ``encode(block)`` is the buffered equivalent,
``b"".join(encode_iter(block))``, kept for callers that want one ``bytes`` per block.

Document layout: ``layout="legacy"`` (the default for existing callers) writes the covjsonkit 0.2.26
layout. ``layout="spec"`` writes longitude-first composites, x/y/(z) axes, scalar ranges and split
spatial/temporal/vertical references. The producer supplies valid ISO UTC times and vertical presence;
the numeric formatting and streamed-array fragment guarantees are identical in both layouts.
Spec point domains additionally read compact ``header.tag_sets`` / ``block.tag_ids`` and request
inventory. MultiPointSeries uses one canonical sorted cell domain per run/member, point-major levels,
and explicit request-to-composite mappings. Position/PointSeries/VerticalProfile expand tags in
request order. The optional ``max_point_buffer_bytes`` safeguard refuses point buffering above a
conservative retained-array/output model. Unset or None means no limit, as in legacy mode. It is not
an RSS or producer whole-tree extraction limit; the high-water estimate is collected in either case.
``point_buffer_estimated_bytes_max`` reports its high-water estimate; ``close()`` releases arrays.

Spec area MPS is selected only by ``header.extra["series_kind"] == "area"``, not by
the shared domain type. ``stream_area`` writes level-major composites and partitions
compact polygon tags in run/member/polygon order. It spills one run/member union
through a globally capped value buffer (``spill_memory_limit``, default zero/disk-only),
never a point buffer or request-wide polygon spool. Producers supply ``coverage_key``,
``series_times`` and ``time_index`` separately from point ``series_key``. Area groups
currently carry one whole horizontal coordinates block, validated against ``n_points``.
Use ``end_iter()`` to finalize large areas in fragments, and own ``close()`` in a
``finally`` block: it releases both area files and buffered point arrays.

Protocol: ``begin(header)`` must be called first, then the blocks, then ``end_iter()`` (or the
joining convenience ``end()``); without finalization the document is not valid JSON. Errors:
``RuntimeError`` when ``end()`` is called
before ``begin()`` and, for the streamed domains, when a values block arrives before the coordinates of
its group; ``ValueError`` (or ``OverflowError``, see :class:`CovjsonStreamEncoder`) for an invalid
``max_fragment_bytes`` (at construction) and, from ``end()``, for an unsupported domain type (once a
completed group was seen).  ``encode_iter`` returns a lazy generator, so errors of a block surface when
its fragments are consumed.

Blocks are read structurally (attributes only), so this module imports neither polytope-feature nor
polytope-mars (their definitions are ``polytope_mars/blocks.py``):

* header: ``feature_type``, ``domain_type``, ``time_axis``, ``parameters`` (each with ``id``,
  ``shortname``, ``name``, ``unit``, ``description``), ``referencing_coordinates``, ``extra``;
  spec producers also provide ``include_z`` (actual vertical presence);
* group (``block.group``): ``index``, ``t``, ``params``, ``levels``, ``n_points``, ``mars_metadata``;
* coordinates block: ``group``, ``lat``, ``lon`` (float arrays); values block: ``group``, ``param``,
  ``level``, ``values`` (float array, NaN = missing); group end: only ``group``.

Semantics of the block contract:

* A block is told apart by its attributes: one with ``lat`` is a coordinates block, one with ``values``
  and ``param`` a values block, anything else ends its group (``group`` is all it needs).
* The blocks of a group are its coordinates (before any of its values), then, per parameter and per level,
  its values, then the group end.  A group's points may arrive in one block or in several consecutive
  ones: blocks are placed by arrival order, so a producer that splits a field writes the same bytes as one
  that does not.
* Group object identity (``is``), not ``group.index``, identifies a group: a block whose ``group`` is a
  different object from the previous block's starts a new group.  In the streamed domains a group is one
  coverage.  The buffered domains turn groups into coverages at ``end()``: consecutive groups with equal
  ``mars_metadata`` and ``levels`` are combined into one series (PointSeries, Trajectory), and one group
  can become several coverages (one per point, and per level for PointSeries).  A group that never
  received its group end is not written by the buffered domains.
* Empty ``group.levels`` means the single level 0 (written as ``0`` on the composite axis); the values
  blocks of such a group carry ``level=None``.
* ``group.n_points`` is the number of horizontal points of the group: the total length of ``lat`` over
  its coordinates blocks, i.e. the points per (parameter, level).  Only the streamed domains use it: they
  write ``[n_points * max(1, len(levels))]`` as the ``shape`` of each range before its values are known,
  and do not check it against the values actually sent (a wrong ``n_points`` gives a wrong ``shape``).
  The buffered domains ignore it and derive their range shapes from the layout of the domain.
* A values block's ``param`` must be the ``id`` of one of the header's ``parameters``: the range is named
  after that parameter's ``shortname``, and the collection's ``parameters`` lists the parameters some
  block carried values of.  An id that is not in the header is written under the id itself and is not
  listed in ``parameters`` (streamed domains), or is dropped (buffered domains).

Domain types: ``MultiPoint`` and ``Trajectory`` with ``time_axis == "hdate"`` are written as the blocks
arrive; their array text is sliced as described above, and a multi-level group keeps its coordinates
until its values start. ``PointSeries``, point ``MultiPointSeries``, ``VerticalProfile`` and the other
``Trajectory`` collections
are expected to be small and their coverages cut across field groups (PointSeries point-major by default
or series-major; Trajectory one coverage per series), so their groups are buffered and all their
coverages are serialised by ``end()``.  For any other ``domain_type`` ``end()``
raises ``ValueError`` as soon as the stream held a *completed* group (one with its group end; an
unfinished group is filtered out, and a stream without completed groups ends as an empty collection); in
particular a header with ``domain_type == "shapefile"`` is announced as ``MultiPoint`` by ``begin()`` but
is not supported.
"""

from __future__ import annotations

import json
import math
from typing import Iterator

import numpy as np
import orjson

__all__ = [
    "CovjsonStreamEncoder",
    "DEFAULT_MAX_FRAGMENT_BYTES",
    "pointseries_coverages",
]

#: Default upper bound on the size of one fragment of :meth:`CovjsonStreamEncoder.encode_iter`.
DEFAULT_MAX_FRAGMENT_BYTES = 8 * 1024 * 1024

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


def _fragment_limit(value) -> int:
    """``value`` as a positive fragment size in bytes."""
    try:
        limit = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"max_fragment_bytes must be an integer number of bytes, got {value!r}") from None
    if limit <= 0:
        raise ValueError(f"max_fragment_bytes must be positive, got {limit}")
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
        return orjson.dumps(arr, option=orjson.OPT_SERIALIZE_NUMPY)[1:-1].replace(b",", b", ")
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
        return pairs.replace(b",", b", ").replace(b"]", suffix)
    return b", ".join([b"[" + a + b", " + o + suffix for a, o in zip(format_floats(lat), format_floats(lon))])


def spec_composite_tuples(lat, lon, level, include_z) -> bytes:
    """Longitude-first tuples, constructed only for the current fragment."""
    if include_z:
        return composite_tuples(lon, lat, level)
    lon = np.ascontiguousarray(lon, dtype=np.float64)
    lat = np.ascontiguousarray(lat, dtype=np.float64)
    if not (_needs_repr(lon).any() or _needs_repr(lat).any()):
        return orjson.dumps(np.column_stack((lon, lat)), option=orjson.OPT_SERIALIZE_NUMPY)[1:-1].replace(b",", b", ")
    return b", ".join(b"[" + x + b", " + y + b"]" for x, y in zip(format_floats(lon), format_floats(lat)))


def spec_referencing(domain, include_z) -> list:
    """Reference entries in each non-streaming encoder's insertion order."""
    spatial = {"coordinates": ["x", "y"], "system": dict(_CRS)}
    temporal = {"coordinates": ["t"], "system": {"type": "TemporalRS", "calendar": "Gregorian"}}
    vertical = {"coordinates": ["z"], "system": {"type": "VerticalCRS"}}
    if domain == "VerticalProfile":
        return [spatial] + ([vertical] if include_z else []) + [temporal]
    return [spatial, temporal] + ([vertical] if include_z else [])


def spec_buffered_coverage(cov, domain, include_z):
    """Apply spec axis/range formatting to the shared buffered assembly."""
    axes = cov["domain"]["axes"]
    if domain == "Trajectory":
        tuples = axes["composite"]["values"]
        axes["composite"]["values"] = [[t, lon, lat] + ([z] if include_z else []) for t, lat, lon, z in tuples]
        range_axis = "composite"
    else:
        renamed = {"x": axes["longitude"], "y": axes["latitude"]}
        if include_z:
            renamed["z"] = axes["levelist"]
        renamed["t"] = axes["t"]
        cov["domain"]["axes"] = renamed
        range_axis = "z" if domain == "VerticalProfile" else "t"
    for rng in cov["ranges"].values():
        scalar = len(rng["values"]) == 1
        rng["shape"] = [] if scalar else [len(rng["values"])]
        rng["axisNames"] = [] if scalar else [range_axis]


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
        if (
            series
            and series[-1][0]["meta"] == g["meta"]
            and series[-1][0]["levels"] == g["levels"]
            and series[-1][0].get("run") == g.get("run")
        ):
            series[-1].append(g)
        else:
            series.append([g])
    return series


def pointseries_coverages(groups, header, shortname, *, layout="legacy") -> list:
    """Legacy PointSeries layout (TimeSeries / Position encoders): one coverage per (point, series, level).

    A series is a run of field groups (time instants) sharing their coverage metadata; its ``t`` axis is
    the groups' ``t`` values in order.  Coverages are point-major (``for point: for series``) unless
    ``header.extra["pointseries_order"] == "series_major"``.  Position coverages from ``from_polytope``
    write the first level on their levelist axis whatever their level (preserved quirk).
    """
    position_quirk = header.feature_type == "position" and header.time_axis == "date" and layout == "legacy"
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


class CovjsonStreamEncoder:
    """CoverageJSON encoder for the polytope-mars block stream (one instance per request).

    Usage: ``begin(header)``, then ``encode_iter(block)`` (or ``encode(block)``) for every block, then
    ``end()``; the document is the concatenation of everything returned, in order.  See the module
    docstring for the block contract and for which domain types are streamed.

    ``config`` is a dict; ``layout`` (if present) overrides the constructor's ``layout`` argument.
    The default layout is ``legacy`` for old callers. Spec producers supply ``header.include_z``
    and ISO UTC valid times in ``group.t``; no forecast-time calculation happens in this writer.
    The fragment limit is ``config["max_fragment_bytes"]`` if that is truthy, else the
    ``max_fragment_bytes`` argument (default :data:`DEFAULT_MAX_FRAGMENT_BYTES`); a falsy config value
    (``None``, ``0``, ``""``, ``False``) is ignored and falls back to the argument, whatever its own
    validity.  The chosen value is converted with ``int()`` and must then be positive: floats are
    truncated (``1.5`` -> 1, but ``0.5`` -> 0 is rejected), integer strings (``"7"``) and ``True`` (as 1)
    are accepted; ``ValueError`` is raised for values ``int()`` cannot convert (``"1.5"``, ``"x"``,
    ``nan``, ``None`` as the argument, other types) and for a result <= 0; ``inf`` raises
    ``OverflowError`` (from ``int()``, not wrapped).  All of these are raised by the constructor.

    ``max_fragment_bytes`` bounds the array text of a streamed block (see the module docstring); it slices
    arrays of points and a fragment holds at least one point, so a limit smaller than one point's text is
    exceeded.  Structural fragments are not subject to it.
    """

    content_type = "application/prs.coverage+json"
    file_extension = "covjson"

    def __init__(self, config=None, max_fragment_bytes: int = DEFAULT_MAX_FRAGMENT_BYTES, layout="legacy"):
        self.config = dict(config or {})
        self.layout = self.config.get("layout", layout)
        if self.layout not in ("legacy", "spec"):
            raise ValueError(f"Unknown CovJSON layout {self.layout!r}; expected 'legacy' or 'spec'")
        #: upper bound on one fragment of :meth:`encode_iter` (``config["max_fragment_bytes"]`` wins)
        self.max_fragment_bytes = _fragment_limit(self.config.get("max_fragment_bytes") or max_fragment_bytes)
        self.max_point_buffer_bytes = self.config.get("max_point_buffer_bytes")
        if self.max_point_buffer_bytes is not None and (
            isinstance(self.max_point_buffer_bytes, bool)
            or not isinstance(self.max_point_buffer_bytes, int)
            or self.max_point_buffer_bytes <= 0
        ):
            raise ValueError("max_point_buffer_bytes must be a positive integer or None")
        self._header = None
        self.n_coverages = 0
        self._streaming = True
        self._buffered: list = []
        self._current: _OpenCoverage | None = None

        from .stream_area import spill_limit

        self.spill_memory_limit = spill_limit(self.config.get("spill_memory_limit", 0))
        self._area_writer = None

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
        """Reset the encoder for a new document of ``header`` and return its opening bytes.

        The opening is the collection's type, ``domainType`` and the start of ``coverages``.  A
        ``domain_type`` of ``"shapefile"`` is written as ``"MultiPoint"`` but is not a supported domain:
        ``end()`` raises ``ValueError`` for it once the stream held a completed group.
        """
        self.close()
        self._header = header
        self.n_coverages = 0
        self.point_buffer_estimated_bytes = 0
        self.point_buffer_estimated_bytes_max = 0
        self._shortname = {p.id: p.shortname for p in header.parameters}
        self._coordinates = list(header.referencing_coordinates)
        self._include_z = getattr(header, "include_z", "z" in self._coordinates)
        if self.layout == "spec":
            self._coordinates = (["t"] if header.domain_type == "Trajectory" else []) + ["x", "y"]
            if self._include_z:
                self._coordinates.append("z")
        #: ids of the parameters some coverage has a range for; the collection's ``parameters`` lists
        #: these, so a reader can take it as the list of what the result holds
        self._present: set = set()
        self._streaming = header.domain_type == "MultiPoint" or (
            header.domain_type == "Trajectory" and header.time_axis == "hdate"
        )
        self._with_t = header.domain_type == "MultiPoint"
        self._buffered = []
        self._current = None
        self._area_writer = None
        if self.layout == "spec" and getattr(header, "extra", {}).get("series_kind") == "area":
            from .stream_area import AreaSeriesWriter

            self._area_writer = AreaSeriesWriter(self)
            self._streaming = True
        domain = "MultiPoint" if header.domain_type in ("shapefile",) else header.domain_type
        return b'{"type": "CoverageCollection", "domainType": ' + _dumps(domain) + b', "coverages": ['

    def encode(self, block) -> bytes:
        """The whole block as one ``bytes`` (``b"".join(self.encode_iter(block))``)."""
        return b"".join(self.encode_iter(block))

    def encode_iter(self, block) -> Iterator[bytes]:
        """The block as fragments, each from a slice of its arrays.

        The array text of a streamed block is sliced into fragments of at most ``max_fragment_bytes``
        (at least one point each); structural fragments are not capped (see the module docstring).  The
        fragments of a block must be consumed completely, in order, before the next block is
        encoded: the encoder's state (separators, open ranges) advances as they are produced.
        """
        if self._area_writer is not None:
            return self._area_writer.encode_iter(block)
        if hasattr(block, "lat"):
            return self._coords(block)
        if hasattr(block, "values") and hasattr(block, "param"):
            return self._values(block)
        return self._group_end(block)

    def end(self) -> bytes:
        """The closing bytes of the document; mandatory, the output is not valid JSON without them.

        Writes the coverages of a buffered domain (``PointSeries``, ``VerticalProfile``, ``Trajectory``
        other than ``hdate``) and closes ``coverages``, then adds the collection's ``referencing`` and
        ``parameters``.  Raises ``RuntimeError`` if ``begin()`` was not called and ``ValueError`` for an
        unsupported domain type once a completed group was buffered.
        """
        if self._area_writer is not None:
            return b"".join(self.end_iter())
        out = []
        if not self._streaming:
            covs = self._buffered_coverages()
            for i, cov in enumerate(covs):
                out.append((b", " if self.n_coverages or i else b"") + _dumps(cov))
            self.n_coverages += len(covs)
            self._buffered = []
            self.point_buffer_estimated_bytes = 0
        parameters = {p.shortname: _parameter(p) for p in self.header.parameters if p.id in self._present}
        referencing = [{"coordinates": self._coordinates, "system": dict(_CRS)}]
        if self.layout == "spec":
            referencing = spec_referencing(self.header.domain_type, self._include_z)
        out.append(b'], "referencing": ' + _dumps(referencing) + b', "parameters": ' + _dumps(parameters) + b"}")
        return b"".join(out)

    def end_iter(self):
        """Fragmented finalization; required for budgeted area series."""
        try:
            if self._area_writer is not None:
                yield from self._area_writer.finish()
                parameters = {p.shortname: _parameter(p) for p in self.header.parameters if p.id in self._present}
                referencing = spec_referencing(self.header.domain_type, self._include_z)
                yield b'], "referencing": ' + _dumps(referencing) + b', "parameters": ' + _dumps(parameters) + b"}"
            else:
                yield self.end()
        finally:
            self.close()

    def close(self):
        """Release temporary storage, including after an abandoned stream."""
        if self._area_writer is not None:
            self._area_writer.close()
        self._buffered = []
        self._current = None
        self.point_buffer_estimated_bytes = 0

    @property
    def spill_bytes(self):
        return self._area_writer.spill_bytes if self._area_writer is not None else 0

    @property
    def spill_bytes_max(self):
        return self._area_writer.spill_bytes_max if self._area_writer is not None else 0

    def memory_reservation(self):
        """Fixed and per-horizontal-point live bytes, in addition to fragments.

        No composite cache. Covers the RAM spill cap, retained coordinates/tag
        ids, polygon mask, validation temporaries and disk serialization copies.
        """
        if self._area_writer is None:
            return 0, 0
        return self.spill_memory_limit, 48

    # -- MultiPoint: stream -------------------------------------------------------------------------------

    def _coords(self, block) -> Iterator[bytes]:
        g = block.group
        if not self._streaming:
            cur = self._buffer_group(g)
            self._reserve_points(block, coordinates=True)
            cur["lat"].append(np.asarray(block.lat, dtype=np.float64))
            cur["lon"].append(np.asarray(block.lon, dtype=np.float64))
            if self.layout == "spec":
                ids = getattr(block, "tag_ids", None)
                cur.setdefault("tag_ids", []).append(
                    np.asarray(ids) if ids is not None else np.full(len(block.lat), -1, dtype=np.int32)
                )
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
        item = 2 * _FLOAT_CHARS + 8 + len(_dumps(level))  # "[lat, lon, level], "
        time_prefix = b""
        if self.layout == "spec" and self.header.domain_type == "Trajectory":
            time_prefix = _dumps(cur.group.t[0]) + b", "
            item += len(time_prefix)
        for a, b in _fragment_slices(lat.size, item, self.max_fragment_bytes):
            if self.layout == "spec":
                body = spec_composite_tuples(lat[a:b], lon[a:b], level, self._include_z)
                if time_prefix:
                    body = body.replace(b"[", b"[" + time_prefix)
            else:
                body = composite_tuples(lat[a:b], lon[a:b], level)
            if not body:
                continue
            sep = b", " if cur.n_tuples else b""
            cur.n_tuples += b - a
            yield sep + body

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
            self._reserve_points(block, coordinates=False)
            cur["values"].setdefault((block.param, block.level), []).append(np.asarray(block.values, dtype=np.float64))
            return
        cur = self._open()
        yield from self._close_composite()
        if cur.param != block.param:
            name = self._shortname.get(block.param, block.param)
            n = g.n_points * max(1, len(g.levels))
            head = b"]}, " if cur.param is not None else b""
            if self.layout == "spec":
                shape, axes = ([], []) if n == 1 else ([n], ["composite"])
                head += _dumps(name) + b': {"type": "NdArray", "dataType": "float", "shape": ' + _dumps(shape)
                head += b', "axisNames": ' + _dumps(axes) + b', "values": ['
            else:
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
                if "tag_ids" in cur:
                    cur["tag_ids"] = np.concatenate(cur["tag_ids"])
                if self.layout == "spec" and self.header.domain_type in (
                    "PointSeries",
                    "VerticalProfile",
                    "MultiPointSeries",
                ):
                    n = len(cur["lat"])
                    if len(cur["lon"]) != n or any(len(array) != n for array in cur["values"].values()):
                        raise ValueError("Point coordinate and value arrays must have equal lengths")
                cur["done"] = True
            return
        cur = self._current
        if cur is None or cur.group is not block.group:
            return
        yield from self._close_composite()
        yield b"]}}}" if cur.param is not None else b"}}"
        self._current = None

    # -- buffered domains ---------------------------------------------------------------------------------

    def _reserve_points(self, block, *, coordinates):
        """Track the array/output model and optional safeguard, not the caller's whole-tree allocation."""
        if self.layout != "spec" or self.header.domain_type not in (
            "PointSeries",
            "VerticalProfile",
            "MultiPointSeries",
        ):
            return
        inventory = getattr(self.header, "request_inventory", ())
        expansion = max(1, math.ceil(len(inventory) / max(1, block.group.n_points)))
        if coordinates:
            # Arrays/tags/index dictionaries and per-request coverage scaffolding.
            coverages = 1 if self.header.domain_type == "MultiPointSeries" else len(block.lat) * expansion
            added = len(block.lat) * 256 + coverages * (1024 + len(_dumps(block.group.mars_metadata)))
            added += len(_dumps(inventory))
        else:
            # float64 retained arrays, output Python float/list slots and JSON text.
            added = len(block.values) * 72 * expansion
        self._charge_point_bytes(added)

    def _charge_point_bytes(self, added):
        self.point_buffer_estimated_bytes += added
        self.point_buffer_estimated_bytes_max = max(
            self.point_buffer_estimated_bytes_max, self.point_buffer_estimated_bytes
        )
        if self.max_point_buffer_bytes is not None and self.point_buffer_estimated_bytes > self.max_point_buffer_bytes:
            self._buffered = []
            raise ValueError(
                "Spec point buffering exceeds max_point_buffer_bytes; request fewer points/times/levels "
                "or raise the configured point buffer limit"
            )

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
            if self.layout == "spec" and self.header.time_axis == "hdate" and self.header.feature_type != "timeseries":
                path = getattr(g, "path", {})
                self._buffered[-1]["run"] = tuple(path.get(k) for k in ("hdate", "date", "time", "number"))
            if self.layout == "spec" and getattr(g, "series_key", ()):
                self._buffered[-1]["run"] = g.series_key
        return self._buffered[-1]

    def _buffered_coverages(self) -> list:
        groups = [g for g in self._buffered if g["done"]]
        if not groups:
            return []
        domain = self.header.domain_type
        if self.layout == "spec" and domain in ("PointSeries", "VerticalProfile", "MultiPointSeries"):
            from .stream_points import multipoint_coverages, points_coverages

            if domain == "MultiPointSeries":
                return list(multipoint_coverages(groups, self.header, self._shortname, self._charge_point_bytes))
            return list(points_coverages(groups, self.header, self._shortname))
        if domain == "PointSeries":
            covs = pointseries_coverages(groups, self.header, self._shortname, layout=self.layout)
        elif domain == "VerticalProfile":
            covs = verticalprofile_coverages(groups, self.header, self._shortname)
        elif domain == "Trajectory":
            covs = trajectory_coverages(groups, self.header, self._shortname, self._coordinates)
        else:
            raise ValueError(f"Unsupported domain type {domain!r}")
        if self.layout == "spec":
            for cov in covs:
                spec_buffered_coverage(cov, domain, self._include_z)
        return covs

"""CovjsonStreamEncoder on synthetic blocks (no polytope needed).

The blocks are local stand-ins with the attributes polytope-mars' block IR exposes; the encoder only
reads attributes.  Expected bytes are ``json.dumps`` of the document the legacy encoders built.
"""

import gc
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from area_mps_reference import mps_from_multipoint

from covjsonkit.stream import (
    DEFAULT_MAX_FRAGMENT_BYTES,
    DEFAULT_SPILL_MEMORY_LIMIT,
    CovjsonStreamEncoder,
    composite_tuples,
    float_list_bytes,
    format_floats,
)


@dataclass(frozen=True)
class Param:
    id: str
    shortname: str
    name: str
    unit: str
    description: str = ""


@dataclass(frozen=True)
class Header:
    feature_type: str
    domain_type: str
    time_axis: str
    parameters: tuple
    #: polytope-mars decides these (``legacy_format.referencing_coordinates``); the encoder writes them
    referencing_coordinates: tuple = ("latitude", "longitude", "levelist")
    mars_metadata: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Group:
    index: int
    path: dict
    t: tuple
    params: tuple
    levels: tuple
    n_points: int
    mars_metadata: dict


@dataclass(frozen=True)
class SeriesGroup(Group):
    """A MultiPointSeries group: the plain group plus the coverage identity, the full ``t`` and its index."""

    coverage_key: Any = None
    step_index: int = 0


@dataclass(frozen=True)
class Coords:
    group: Any
    lat: np.ndarray
    lon: np.ndarray


@dataclass(frozen=True)
class Values:
    group: Any
    param: str
    level: Any
    values: np.ndarray


@dataclass(frozen=True)
class End:
    group: Any


T2 = Param("167", "2t", "2 metre temperature", "K", "Température à 2 m")
U10 = Param("165", "10u", "10 metre U wind component", "m s**-1")
CRS = {"type": "GeographicCRS", "id": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}


def _parameters(params):
    return {
        p.shortname: {
            "type": "Parameter",
            "description": {"en": p.description},
            "unit": {"symbol": p.unit},
            "observedProperty": {"id": p.shortname, "label": {"en": p.name}},
        }
        for p in params
    }


def _nan_to_none(values):
    return [None if v != v else v for v in np.asarray(values, dtype=np.float64).tolist()]


def multipoint_blocks(fields, lat, lon, levels=(), meta=None, t=("2024-01-01T00:00:00Z",), n_blocks=1, index=0):
    """Blocks of one MultiPoint group; ``fields`` = {(param, level): values}.

    ``n_blocks`` splits the group's points over that many consecutive blocks, which a producer that
    cannot fetch a field whole would do and which must not change the bytes.
    """
    params = tuple(dict.fromkeys(p for p, _ in fields))
    bounds = np.array_split(np.arange(len(lat)), n_blocks)
    g = Group(index, {}, t, params, tuple(levels), len(lat), meta or {"class": "od", "number": 0})
    blocks: list[Any] = [Coords(g, lat[idx], lon[idx]) for idx in bounds]
    for p in params:
        for lev in levels or (None,):
            for idx in bounds:
                blocks.append(Values(g, p, lev, fields[(p, lev)][idx]))
    blocks.append(End(g))
    return blocks


def encode(header, blocks) -> bytes:
    enc = CovjsonStreamEncoder({"param_db": "ecmwf"})
    out = [enc.begin(header)]
    out += [enc.encode(b) for b in blocks]
    out.append(enc.end())
    return b"".join(out)


def fragments(header, blocks, max_fragment_bytes) -> list:
    """Every fragment of the document, block by block, with ``encode_iter``."""
    enc = CovjsonStreamEncoder({"param_db": "ecmwf"}, max_fragment_bytes=max_fragment_bytes)
    out = [enc.begin(header)]
    for block in blocks:
        out += list(enc.encode_iter(block))
    out.append(enc.end())
    return out


def legacy_multipoint(header, groups):
    """What BoundingBox.from_polytope + json.dumps produced for the same data.

    The collection's ``parameters`` lists the parameters some coverage has a range for, in header order.
    """
    coords = list(header.referencing_coordinates)
    covs = []
    present = set()
    for fields, lat, lon, levels, meta, t in groups:
        composite = [[float(a), float(o), lev] for lev in (levels or (0,)) for a, o in zip(lat, lon)]
        ranges = {}
        params = tuple(dict.fromkeys(p for p, _ in fields))
        present.update(params)
        short = {p.id: p.shortname for p in header.parameters}
        for p in params:
            vals = [v for lev in (levels or (None,)) for v in _nan_to_none(fields[(p, lev)])]
            ranges[short[p]] = {
                "type": "NdArray",
                "dataType": "float",
                "shape": [len(vals)],
                "axisNames": [short[p]],
                "values": vals,
            }
        covs.append(
            {
                "mars:metadata": meta,
                "type": "Coverage",
                "domain": {
                    "type": "Domain",
                    "axes": {
                        "t": {"values": list(t)},
                        "composite": {"dataType": "tuple", "coordinates": coords, "values": composite},
                    },
                },
                "ranges": ranges,
            }
        )
    doc = {
        "type": "CoverageCollection",
        "domainType": "MultiPoint",
        "coverages": covs,
        "referencing": [{"coordinates": coords, "system": CRS}],
        "parameters": _parameters([p for p in header.parameters if p.id in present]),
    }
    return json.dumps(doc).encode()


def _data(n, seed=0):
    rng = np.random.default_rng(seed)
    lat = np.round(rng.uniform(-90, 90, n), 12)
    lon = np.round(rng.uniform(0, 360, n), 12)
    return lat, lon


BBOX = Header("boundingbox", "MultiPoint", "date", (U10, T2))


def test_multipoint_matches_legacy_json_dumps():
    lat, lon = _data(7)
    fields = {("165", None): np.linspace(1, 7, 7) * 1.1e10 + 0.123, ("167", None): np.arange(7) * 0.5}
    meta = {"class": "od", "Forecast date": "2024-01-01T00:00:00Z", "number": 0, "step": 0}
    out = encode(BBOX, multipoint_blocks(fields, lat, lon, meta=meta))
    expected = legacy_multipoint(BBOX, [(fields, lat, lon, (), meta, ("2024-01-01T00:00:00Z",))])
    assert out == expected
    json.loads(out)


def test_several_blocks_per_group_give_the_same_bytes():
    """Blocks are placed by arrival order, so a group split over several blocks encodes identically."""
    lat, lon = _data(13, 1)
    levels = ("500", "850")
    fields = {(p, lev): np.random.default_rng(2).normal(size=13) * 1e3 for p in ("165", "167") for lev in levels}
    ref = encode(BBOX, multipoint_blocks(fields, lat, lon, levels=levels))
    assert encode(BBOX, multipoint_blocks(fields, lat, lon, levels=levels, n_blocks=3)) == ref
    group = (fields, lat, lon, levels, {"class": "od", "number": 0}, ("2024-01-01T00:00:00Z",))
    expected = legacy_multipoint(BBOX, [group])
    assert ref == expected


def _mixed_fields(n, levels, seed=11):
    """Values covering both float paths: a NaN, a ``1e-5``-style number, ``-0.0`` and plain floats."""
    rng = np.random.default_rng(seed)
    fields = {(p, lev): np.round(rng.normal(size=n) * 1e3, 9) for p in ("165", "167") for lev in levels or (None,)}
    first = fields[("165", levels[0] if levels else None)]
    first[0], first[1], first[2] = np.nan, 1.5e-5, -0.0
    return fields


@pytest.mark.parametrize("max_fragment_bytes", [64, 1024, DEFAULT_MAX_FRAGMENT_BYTES], ids=["64B", "1KiB", "default"])
def test_fragments_join_to_the_single_fragment_bytes(max_fragment_bytes):
    levels = ("500", "850")
    lat, lon = _data(500, 8)
    lon[4] = 3e-5  # forces the per-value path for the composite tuples as well
    fields = _mixed_fields(500, levels)
    blocks = multipoint_blocks(fields, lat, lon, levels=levels, n_blocks=3)
    joined = b"".join(fragments(BBOX, blocks, max_fragment_bytes))
    assert joined == encode(BBOX, blocks)
    group = (fields, lat, lon, levels, {"class": "od", "number": 0}, ("2024-01-01T00:00:00Z",))
    assert joined == legacy_multipoint(BBOX, [group])


@pytest.mark.parametrize("max_fragment_bytes", [1024, DEFAULT_MAX_FRAGMENT_BYTES], ids=["1KiB", "default"])
def test_no_fragment_exceeds_the_limit(max_fragment_bytes):
    lat, lon = _data(5000, 9)
    fields = {("167", None): np.linspace(200.0, 320.0, 5000)}
    frags = fragments(BBOX, multipoint_blocks(fields, lat, lon, n_blocks=2), max_fragment_bytes)
    assert max(len(f) for f in frags) <= max_fragment_bytes
    assert all(f for f in frags)  # no empty fragment is handed out
    assert len(frags) > 5  # the arrays really were sliced


def test_small_magnitude_values_are_formatted_per_value_in_every_slice():
    vals = np.array([1e-5, 2e-5, 0.00002, 9.99e-5, 3.0, np.nan])
    lat, lon = _data(6, 10)
    blocks = multipoint_blocks({("167", None): vals}, lat, lon, n_blocks=2)
    out = b"".join(fragments(BBOX, blocks, 64))
    assert out == encode(BBOX, blocks)
    assert b"1e-05" in out and b"2e-05" in out and b"1e-5" not in out
    assert json.loads(out)["coverages"][0]["ranges"]["2t"]["values"] == [1e-5, 2e-5, 2e-5, 9.99e-5, 3.0, None]


def test_fragment_limit_is_configurable_and_validated():
    assert CovjsonStreamEncoder().max_fragment_bytes == DEFAULT_MAX_FRAGMENT_BYTES
    assert CovjsonStreamEncoder({"max_fragment_bytes": 4096}).max_fragment_bytes == 4096
    assert CovjsonStreamEncoder(max_fragment_bytes=4096).max_fragment_bytes == 4096
    with pytest.raises(ValueError):
        CovjsonStreamEncoder(max_fragment_bytes=-1)
    with pytest.raises(ValueError):
        CovjsonStreamEncoder({"max_fragment_bytes": "many"})


@pytest.mark.parametrize("bad", [0, -1, 1.5, 4096.0, True, "4096", [1]], ids=repr)
def test_invalid_max_fragment_bytes_is_rejected_not_defaulted_or_truncated(bad):
    """0 used to select the default silently, 1.5 was truncated, True was 1."""
    with pytest.raises(ValueError, match="max_fragment_bytes"):
        CovjsonStreamEncoder({"max_fragment_bytes": bad})
    with pytest.raises(ValueError, match="max_fragment_bytes"):
        CovjsonStreamEncoder(max_fragment_bytes=bad)


def test_max_fragment_bytes_accepts_integers_and_none_means_unset():
    assert CovjsonStreamEncoder({"max_fragment_bytes": np.int64(2048)}).max_fragment_bytes == 2048
    assert CovjsonStreamEncoder({"max_fragment_bytes": None}, max_fragment_bytes=512).max_fragment_bytes == 512
    assert CovjsonStreamEncoder({"max_fragment_bytes": 1}, max_fragment_bytes=512).max_fragment_bytes == 1


def test_nan_is_null_and_missing_param_is_omitted():
    lat, lon = _data(4, 3)
    vals = np.array([1.0, np.nan, 3.0, np.nan])
    out = encode(BBOX, multipoint_blocks({("167", None): vals}, lat, lon))
    doc = json.loads(out)
    assert b"NaN" not in out
    ranges = doc["coverages"][0]["ranges"]
    assert list(ranges) == ["2t"]  # 10u not in group.params -> no range
    assert ranges["2t"]["values"] == [1.0, None, 3.0, None]
    assert list(doc["parameters"]) == ["2t"]  # a parameter with no range in any coverage is not listed


def test_several_groups_and_empty_collection():
    lat, lon = _data(3, 4)
    blocks = multipoint_blocks({("167", None): np.ones(3)}, lat, lon, index=0)
    blocks += multipoint_blocks({("167", None): np.zeros(3)}, lat, lon, index=1, t=("2024-01-02T00:00:00Z",))
    doc = json.loads(encode(BBOX, blocks))
    assert [c["domain"]["axes"]["t"]["values"] for c in doc["coverages"]] == [
        ["2024-01-01T00:00:00Z"],
        ["2024-01-02T00:00:00Z"],
    ]
    empty = json.loads(encode(BBOX, []))
    assert empty["coverages"] == [] and list(empty) == ["type", "domainType", "coverages", "referencing", "parameters"]
    assert empty["parameters"] == {}


def test_parameters_lists_what_the_coverages_hold_in_header_order():
    lat, lon = _data(3, 4)
    blocks = multipoint_blocks({("167", None): np.ones(3)}, lat, lon, index=0)
    blocks += multipoint_blocks({("165", None): np.zeros(3)}, lat, lon, index=1, t=("2024-01-02T00:00:00Z",))
    doc = json.loads(encode(BBOX, blocks))
    assert [list(c["ranges"]) for c in doc["coverages"]] == [["2t"], ["10u"]]
    assert list(doc["parameters"]) == ["10u", "2t"]


def test_float_formatting_matches_json_dumps():
    rng = np.random.default_rng(5)
    vals = np.concatenate(
        [
            rng.normal(size=5000) * 10.0 ** rng.integers(-12, 20, 5000),
            [0.0, -0.0, 1.0, 1e16, 1e-4, 9.99e-5, 2e-5, 1e-7, -3e-9, 123456789.123, 5e-324, 1.7976931348623157e308],
        ]
    )
    assert b", ".join(format_floats(vals)) == json.dumps(vals.tolist()).encode()[1:-1]
    assert format_floats(np.array([np.nan, np.inf])) == [b"null", b"null"]


@pytest.mark.parametrize("small", [False, True], ids=["fast-path", "repr-fallback"])
@pytest.mark.parametrize("level", [0, "500", 850])
def test_composite_and_value_bytes_match_json_dumps(small, level):
    lat, lon = _data(2000, 6)
    lon[3] = -0.0
    if small:
        lon[7] = 3e-5  # forces the per-value path
    pairs = [[a, o, level] for a, o in zip(lat.tolist(), lon.tolist())]
    assert composite_tuples(lat, lon, level) == json.dumps(pairs).encode()[1:-1]
    values = np.concatenate([lat * 1e9, [np.nan, 2e-7 if small else 2.0]])
    expected = json.dumps([None if v != v else v for v in values.tolist()]).encode()[1:-1]
    assert float_list_bytes(values) == expected
    assert composite_tuples(np.empty(0), np.empty(0), level) == b""


@pytest.mark.parametrize("coords", [("latitude", "longitude", "levelist"), ("x", "y", "z")])
def test_the_header_decides_the_referencing_coordinates(coords):
    """Which names a collection declares is polytope-mars' rule; the encoder writes what it is given."""
    header = Header("boundingbox", "MultiPoint", "date", (T2,), referencing_coordinates=coords)
    lat, lon = _data(3, 7)
    doc = json.loads(encode(header, multipoint_blocks({("167", None): np.ones(3)}, lat, lon)))
    assert doc["referencing"][0]["coordinates"] == list(coords)
    assert doc["coverages"][0]["domain"]["axes"]["composite"]["coordinates"] == list(coords)


def _point_group(index, t, meta, values, levels=(), lat=(51.5, -33.9), lon=(0.1, 18.4)):
    params = tuple(dict.fromkeys(p for p, _ in values))
    g = Group(index, {}, t, params, tuple(levels), len(lat), meta)
    blocks: list[Any] = [Coords(g, np.array(lat), np.array(lon))]
    for (p, lev), v in values.items():
        blocks.append(Values(g, p, lev, np.asarray(v, dtype=float)))
    return blocks + [End(g)]


def test_pointseries_layout_is_point_major_over_consecutive_groups():
    header = Header("timeseries", "PointSeries", "date", (T2,))
    meta = {"class": "od", "number": 0, "levelist": 0}
    blocks = []
    for i, t in enumerate(["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z", "2024-01-01T02:00:00Z"]):
        blocks += _point_group(i, (t,), meta, {("167", None): [i, 10 + i]})
    doc = json.loads(encode(header, blocks))
    assert len(doc["coverages"]) == 2
    first, second = doc["coverages"]
    assert first["domain"]["axes"]["t"]["values"] == [
        "2024-01-01T00:00:00Z",
        "2024-01-01T01:00:00Z",
        "2024-01-01T02:00:00Z",
    ]
    assert first["ranges"]["2t"]["values"] == [0.0, 1.0, 2.0]
    assert second["ranges"]["2t"]["values"] == [10.0, 11.0, 12.0]
    assert second["domain"]["axes"]["latitude"]["values"] == [-33.9]
    assert doc["referencing"][0]["coordinates"] == ["latitude", "longitude", "levelist"]


def test_buffered_domains_produce_their_coverages_from_end():
    """Point features are buffered: their blocks yield no fragment, ``end()`` writes the coverages."""
    header = Header("timeseries", "PointSeries", "date", (T2,))
    meta = {"class": "od", "number": 0, "levelist": 0}
    blocks = _point_group(0, ("2024-01-01T00:00:00Z",), meta, {("167", None): [1, 2]})
    enc = CovjsonStreamEncoder(max_fragment_bytes=64)
    begin = enc.begin(header)
    assert [f for block in blocks for f in enc.encode_iter(block)] == []
    assert begin + enc.end() == encode(header, blocks)


def test_verticalprofile_layout():
    header = Header("verticalprofile", "VerticalProfile", "date", (T2,))
    blocks = _point_group(
        0, ("2024-01-01T00:00:00Z",), {"number": 0}, {("167", 500): [1, 2], ("167", 850): [3, 4]}, levels=(500, 850)
    )
    doc = json.loads(encode(header, blocks))
    assert [c["ranges"]["2t"]["values"] for c in doc["coverages"]] == [[1.0, 3.0], [2.0, 4.0]]
    assert doc["coverages"][0]["domain"]["axes"]["levelist"]["values"] == [500, 850]
    assert doc["coverages"][0]["ranges"]["2t"]["axisNames"] == ["levelist"]


def test_trajectory_layout():
    header = Header("trajectory", "Trajectory", "date", (T2,), referencing_coordinates=("t", "x", "y", "z"))
    blocks = _point_group(0, (0,), {"number": 0}, {("167", None): [1, 2]})
    doc = json.loads(encode(header, blocks))
    (cov,) = doc["coverages"]
    assert cov["domain"]["axes"]["composite"]["values"] == [[0, 51.5, 0.1, 0], [0, -33.9, 18.4, 0]]
    assert cov["domain"]["axes"]["composite"]["coordinates"] == ["t", "x", "y", "z"]


def test_no_polytope_imports():
    code = (
        "import sys, covjsonkit.stream; "
        "roots = ('polytope_feature', 'polytope_mars', 'covjson_pydantic'); "
        "bad = [m for m in sys.modules if m.split('.')[0] in roots]; "
        "print(bad); sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


# -- MultiPointSeries (area features, experimental) ----------------------------------------------------------

U10_SERIES = Param("165", "10u", "10 metre U wind component", "m s**-1")
V10 = Param("166", "10v", "10 metre V wind component", "m s**-1")
PARAMS3 = (T2, U10_SERIES, V10)
TIMES = ("2024-01-01T00:00:00Z", "2024-01-01T06:00:00Z", "2024-01-01T12:00:00Z")
LEVELS = ("500", "850")
MEMBERS = (0, 1)
RUN = "2024-01-01T00:00:00Z"
N_POINTS = 5
LAT = np.array([10.5, 11.0, 11.5, 12.0, 12.5])
LON = np.array([0.25, 0.5, 0.75, 1.0, 1.25])


def _series_header(params, domain="MultiPointSeries"):
    return Header("boundingbox", domain, "date", tuple(params))


def _frozen_value(p_idx, member, step, lev_idx, point):
    """Deterministic, distinct per (param, member, step, level, point); one NaN, one tiny number."""
    v = p_idx * 1000.0 + member * 100.0 + step * 10.0 + lev_idx + point / 100.0
    if (p_idx, member, step, lev_idx, point) == (0, 1, 1, 1, 3):
        return float("nan")
    if (p_idx, member, step, lev_idx, point) == (0, 0, 2, 0, 0):
        return 1.5e-5
    return v


def _group_blocks(index, params, member, step, valid_t, times, series, drop_param=None):
    """Blocks of one (member, step) group: a MultiPointSeries group, or the MultiPoint one of the base."""
    meta = {"class": "od", "number": member, "step": step}
    cls_kwargs: dict[str, Any] = {}
    if series:
        cls_kwargs = {"coverage_key": (RUN, member), "step_index": step}
    ids = tuple(p.id for p in params if p.id != drop_param)
    g_t = tuple(times) if series else (valid_t,)
    group_cls = SeriesGroup if series else Group
    g = group_cls(index, {}, g_t, ids, LEVELS, N_POINTS, meta, **cls_kwargs)  # type: ignore[call-arg]
    blocks: list[Any] = [Coords(g, LAT, LON)]
    for p_idx, p in enumerate(params):
        if p.id == drop_param:
            continue
        for lev_idx, lev in enumerate(LEVELS):
            vals = np.array([_frozen_value(p_idx, member, step, lev_idx, k) for k in range(N_POINTS)])
            blocks.append(Values(g, p.id, lev, vals))
    blocks.append(End(g))
    return blocks


def area_blocks(params, missing=(), series=True, members=MEMBERS, times=TIMES, drop_param=None):
    """The frozen synthetic area stream: per member, per step (steps in ``missing`` have no group).

    ``series=False`` gives the same groups as the base (MultiPoint) writer takes them: one valid time each.
    ``drop_param`` = (param id, member, step): that group has no values for the parameter.
    """
    blocks: list[Any] = []
    index = 0
    for member in members:
        for step, valid_t in enumerate(times):
            if step in missing:
                continue
            drop = drop_param[0] if drop_param and drop_param[1:] == (member, step) else None
            blocks += _group_blocks(index, params, member, step, valid_t, times, series, drop)
            index += 1
    return blocks


def _old_and_identity(params, missing, **kwargs):
    """The base writer's MultiPoint output for the same groups, and each old coverage's identity."""
    old = json.loads(encode(_series_header(params, "MultiPoint"), area_blocks(params, missing, series=False, **kwargs)))
    identity = [(RUN, c["mars:metadata"]["number"]) for c in old["coverages"]]
    return old, identity


def _expected_series(params, missing, **kwargs):
    old, identity = _old_and_identity(params, missing, **kwargs)
    return mps_from_multipoint(old, lambda key: TIMES, identity, param_order=[p.shortname for p in params])


@pytest.mark.parametrize(
    "missing", [(), (0,), (1,), (0, 1), (2,)], ids=["all", "no-first", "no-middle", "last-only", "no-last"]
)
@pytest.mark.parametrize("n_params", [1, 3])
def test_area_series_equals_the_rearranged_multipoint_output(n_params, missing):
    params = PARAMS3[:n_params]
    out = encode(_series_header(params), area_blocks(params, missing))
    expected = _expected_series(params, missing)
    assert out == json.dumps(expected).encode()  # bytes, not only values
    doc = json.loads(out)
    assert doc["domainType"] == "MultiPointSeries"
    assert len(doc["coverages"]) == len(MEMBERS)
    for cov in doc["coverages"]:
        assert cov["domain"]["axes"]["t"]["values"] == list(TIMES)
        assert len(cov["domain"]["axes"]["composite"]["values"]) == N_POINTS * len(LEVELS)
        for rng in cov["ranges"].values():
            assert rng["axisNames"] == ["t", "composite"]
            assert rng["shape"] == [len(TIMES), N_POINTS * len(LEVELS)]
            assert len(rng["values"]) == len(TIMES) * N_POINTS * len(LEVELS)


def test_absent_steps_are_null_and_present_ones_keep_their_values():
    params = PARAMS3[:1]
    doc = json.loads(encode(_series_header(params), area_blocks(params, missing=(0, 1))))
    n = N_POINTS * len(LEVELS)
    for member, cov in zip(MEMBERS, doc["coverages"]):
        values = cov["ranges"]["2t"]["values"]
        assert values[: 2 * n] == [None] * (2 * n)  # steps 0 and 1 have no group
        step2 = [_frozen_value(0, member, 2, lev, k) for lev in range(len(LEVELS)) for k in range(N_POINTS)]
        assert values[2 * n :] == [None if v != v else v for v in step2]


def test_one_step_is_still_a_series_and_a_parameter_without_data_has_no_range():
    params = PARAMS3
    times = (TIMES[0],)
    blocks = area_blocks(params, times=times, members=(0,), drop_param=("166", 0, 0))
    doc = json.loads(encode(_series_header(params), blocks))
    assert doc["domainType"] == "MultiPointSeries"
    (cov,) = doc["coverages"]
    assert cov["domain"]["axes"]["t"]["values"] == [TIMES[0]]
    assert list(cov["ranges"]) == ["2t", "10u"]
    assert cov["ranges"]["2t"]["shape"] == [1, N_POINTS * len(LEVELS)]
    assert list(doc["parameters"]) == ["2t", "10u"]


def test_a_parameter_missing_from_one_step_is_null_there():
    params = PARAMS3
    blocks = area_blocks(params, members=(0,), drop_param=("165", 0, 1))
    doc = json.loads(encode(_series_header(params), blocks))
    n = N_POINTS * len(LEVELS)
    vals = doc["coverages"][0]["ranges"]["10u"]["values"]
    assert vals[:n] != [None] * n and vals[n : 2 * n] == [None] * n and vals[2 * n :] != [None] * n


def test_ranges_follow_the_header_parameter_order_not_the_arrival_order():
    params = (T2, U10_SERIES)
    blocks = area_blocks(params, times=TIMES[:1], members=(0,))
    coords, end = blocks[0], blocks[-1]
    values = {p.id: [b for b in blocks if getattr(b, "param", None) == p.id] for p in params}
    # the producer emits the parameters the other way round
    doc = json.loads(encode(_series_header(params), [coords, *values["165"], *values["167"], end]))
    assert list(doc["coverages"][0]["ranges"]) == ["2t", "10u"]


@pytest.mark.parametrize("max_fragment_bytes", [64, 1024], ids=["64B", "1KiB"])
def test_series_fragments_join_to_the_same_bytes_and_respect_the_limit(max_fragment_bytes):
    params = PARAMS3
    blocks = area_blocks(params, missing=(1,))
    frags = fragments(_series_header(params), blocks, max_fragment_bytes)
    assert b"".join(frags) == encode(_series_header(params), blocks)
    if max_fragment_bytes >= 1024:  # below that the (whole-written) structural fragments exceed it
        assert max(len(f) for f in frags) <= max_fragment_bytes
    assert all(frags)


def test_a_coverage_is_written_when_its_last_planned_step_ends_and_end_iter_closes_the_rest():
    params = PARAMS3[:1]
    header = _series_header(params)
    for missing, closes_early in (((), True), ((2,), False)):
        blocks = area_blocks(params, missing, members=(0,))
        enc = CovjsonStreamEncoder()
        out = [enc.begin(header)]
        for block in blocks:
            out += list(enc.encode_iter(block))
        assert (b'"ranges"' in b"".join(out)) == closes_early
        tail = list(enc.end_iter())
        assert b"".join(out + tail) == encode(header, blocks)
        assert len(tail) > 1 or closes_early  # the ranges come out in fragments, not as one bytes


def test_the_series_key_and_not_the_metadata_decides_which_groups_form_a_coverage():
    params = PARAMS3[:1]
    doc = json.loads(encode(_series_header(params), area_blocks(params, members=(0,))))
    assert len(doc["coverages"]) == 1  # three groups with three different ``step`` in their metadata
    assert doc["coverages"][0]["mars:metadata"]["step"] == 0  # the first present group's
    # the same member and times in another run (another key) is another coverage
    run1 = _one_group(step=0, index=0) + _one_group(step=1, index=1)
    run2 = _regroup(_one_group(step=0, index=2), coverage_key=("2024-01-02T00:00:00Z", 0))
    assert len(json.loads(encode(_series_header(params), run1 + run2))["coverages"]) == 2


def _group_with(blocks_group, **changes):
    g = blocks_group
    fields = {f: getattr(g, f) for f in g.__dataclass_fields__}
    fields.update(changes)
    return SeriesGroup(**fields)


def _regroup(blocks, **changes):
    g = blocks[0].group
    g2 = _group_with(g, **changes)
    return [type(b)(g2, *[getattr(b, f) for f in b.__dataclass_fields__ if f != "group"]) for b in blocks]


def _one_group(member=0, step=0, times=TIMES, index=0, params=PARAMS3[:1]):
    return _group_blocks(index, params, member, step, times[step], times, True)


def test_a_duplicate_coverage_key_and_step_index_is_an_error():
    header = _series_header(PARAMS3[:1])
    blocks = _one_group(step=1) + _regroup(_one_group(step=1), index=1)
    with pytest.raises(ValueError, match="duplicate"):
        encode(header, blocks)


def test_a_decreasing_step_index_is_an_error():
    header = _series_header(PARAMS3[:1])
    with pytest.raises(ValueError, match="after"):
        encode(header, _one_group(step=1) + _regroup(_one_group(step=0), index=1))


def test_a_coverage_key_that_comes_back_after_another_one_is_an_error():
    header = _series_header(PARAMS3[:1])
    blocks = (
        _one_group(member=0, step=0) + _one_group(member=1, step=0, index=1) + _one_group(member=0, step=1, index=2)
    )
    with pytest.raises(ValueError, match="not consecutive"):
        encode(header, blocks)


def test_inconsistent_series_groups_are_errors():
    header = _series_header(PARAMS3[:1])
    first = _one_group(step=0)
    with pytest.raises(ValueError, match="outside"):
        encode(header, _regroup(_one_group(step=0), step_index=3))
    with pytest.raises(ValueError, match="time axis"):
        encode(header, first + _regroup(_one_group(step=1, index=1), t=TIMES[:2]))
    with pytest.raises(ValueError, match="levels or points"):
        encode(header, first + _regroup(_one_group(step=1, index=1), n_points=4))
    moved = [Coords(b.group, b.lat + 1.0, b.lon) if isinstance(b, Coords) else b for b in _one_group(step=1, index=1)]
    with pytest.raises(ValueError, match="changes its points"):
        encode(header, first + moved)
    no_attrs = [b for b in _group_blocks(0, PARAMS3[:1], 0, 0, TIMES[0], TIMES, False)]
    with pytest.raises(ValueError, match="coverage_key"):
        encode(header, no_attrs)


def test_blocks_of_a_series_group_may_be_split():
    params = PARAMS3[:2]
    ref = encode(_series_header(params), area_blocks(params))
    split: list[Any] = []
    for b in area_blocks(params):
        if isinstance(b, Coords):
            split += [Coords(b.group, b.lat[:2], b.lon[:2]), Coords(b.group, b.lat[2:], b.lon[2:])]
        elif isinstance(b, Values):
            split += [Values(b.group, b.param, b.level, b.values[:3]), Values(b.group, b.param, b.level, b.values[3:])]
        else:
            split.append(b)
    assert encode(_series_header(params), split) == ref


def test_plain_multipoint_is_unchanged_by_the_series_attributes():
    """Only ``domain_type == "MultiPointSeries"`` selects the series layout."""
    params = PARAMS3[:1]
    blocks = area_blocks(params, series=True)
    doc = json.loads(encode(_series_header(params, "MultiPoint"), blocks))
    assert doc["domainType"] == "MultiPoint" and len(doc["coverages"]) == len(MEMBERS) * len(TIMES)


# spill files: layout and cleanup


def _spill_files(tmp_path):
    return sorted(p for p in tmp_path.rglob("*") if p.is_file())


def test_spill_file_layout_nan_prefill_and_cleanup_per_coverage(tmp_path):
    params = PARAMS3[:2]
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0})
    enc.begin(_series_header(params))
    n = N_POINTS * len(LEVELS)
    blocks = area_blocks(params, missing=(0,), members=(0,))
    for b in blocks[: next(i for i, b in enumerate(blocks) if isinstance(b, End)) + 1]:
        list(enc.encode_iter(b))
    for f in enc._series.spills.values():
        f.flush()  # the writer's own buffer; the file is read here while it is still being filled
    files = _spill_files(tmp_path)
    assert len(files) == 2  # one per parameter, no ranges written yet
    for f, p_idx in zip(files, (0, 1)):
        raw = np.fromfile(f, dtype="<f8")
        assert raw.size == len(TIMES) * n and f.stat().st_size == len(TIMES) * n * 8
        assert np.isnan(raw[:n]).all() and np.isnan(raw[2 * n :]).all()  # step 0 absent, step 2 not yet seen
        row = raw[n : 2 * n]  # step 1, level-major
        assert row[0] == _frozen_value(p_idx, 0, 1, 0, 0) and row[N_POINTS + 4] == _frozen_value(p_idx, 0, 1, 1, 4)
    for b in blocks[next(i for i, b in enumerate(blocks) if isinstance(b, End)) + 1 :]:
        list(enc.encode_iter(b))
    assert _spill_files(tmp_path) == []  # the coverage closed with its last step
    enc.end()
    assert list(tmp_path.iterdir()) == []


def test_temp_files_are_removed_after_a_normal_close(tmp_path):
    params = PARAMS3
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0})
    enc.begin(_series_header(params))
    for b in area_blocks(params, missing=(2,)):  # no last step: the coverage closes in end()
        list(enc.encode_iter(b))
    assert len(_spill_files(tmp_path)) == 3
    enc.end()
    assert list(tmp_path.iterdir()) == []
    enc.close()  # idempotent


def test_temp_files_are_removed_when_the_producer_fails(tmp_path):
    params = PARAMS3

    def producer():
        yield from area_blocks(params)[:12]
        raise RuntimeError("fdb went away")

    def run():
        enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0})
        enc.begin(_series_header(params))
        for b in producer():
            list(enc.encode_iter(b))

    with pytest.raises(RuntimeError, match="fdb"):
        run()
    gc.collect()  # the encoder is unreachable; nobody called close() or end()
    assert list(tmp_path.iterdir()) == []


def test_close_removes_the_spill_files_at_once(tmp_path):
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0})
    enc.begin(_series_header(PARAMS3))
    for b in area_blocks(PARAMS3)[:12]:
        list(enc.encode_iter(b))
    assert _spill_files(tmp_path)
    enc.close()
    assert list(tmp_path.iterdir()) == []
    with CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0}) as other:
        other.begin(_series_header(PARAMS3))
        for b in area_blocks(PARAMS3)[:12]:
            list(other.encode_iter(b))
        assert _spill_files(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_temp_files_are_removed_when_the_sink_fails(tmp_path):
    """The consumer raises while a coverage's ranges are being streamed out (a broken connection)."""
    params = PARAMS3

    class Sink:
        def __init__(self, limit):
            self.n, self.limit = 0, limit

        def write(self, data):
            self.n += len(data)
            if self.n > self.limit:
                raise BrokenPipeError("client went away")

    def serve(limit):
        enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0}, max_fragment_bytes=256)
        sink = Sink(limit)
        sink.write(enc.begin(_series_header(params)))
        for b in area_blocks(params):
            for frag in enc.encode_iter(b):
                sink.write(frag)
        for frag in enc.end_iter():
            sink.write(frag)

    total = len(encode(_series_header(params), area_blocks(params)))
    with pytest.raises(BrokenPipeError):
        serve(total // 3)  # fails inside the first coverage's ranges, files still open
    gc.collect()
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(BrokenPipeError):
        serve(total - 50)  # fails inside the last coverage's end_iter
    gc.collect()
    assert list(tmp_path.iterdir()) == []


def test_temp_files_are_removed_when_the_output_generator_is_closed_early(tmp_path):
    """A request generator (as in polytope-mars) closed by its consumer part-way through."""
    params = PARAMS3

    def output():
        enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0}, max_fragment_bytes=256)
        yield enc.begin(_series_header(params))
        for b in area_blocks(params):
            yield from enc.encode_iter(b)
        yield from enc.end_iter()

    gen = output()
    seen = 0
    for frag in gen:
        seen += len(frag)
        if _spill_files(tmp_path) and seen > 3000:
            break
    assert _spill_files(tmp_path)  # cancelled with spill files on disk
    gen.close()
    gc.collect()
    assert list(tmp_path.iterdir()) == []


def test_a_new_begin_discards_the_spill_files_of_an_unfinished_run(tmp_path):
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0})
    enc.begin(_series_header(PARAMS3))
    for b in area_blocks(PARAMS3)[:12]:
        list(enc.encode_iter(b))
    assert _spill_files(tmp_path)
    enc.begin(_series_header(PARAMS3))
    assert list(tmp_path.iterdir()) == []


def test_the_default_spill_directory_is_the_system_temp_dir_and_is_removed():
    enc = CovjsonStreamEncoder({"spill_memory_limit": 0})
    enc.begin(_series_header(PARAMS3[:1]))
    for b in area_blocks(PARAMS3[:1])[:5]:
        list(enc.encode_iter(b))
    spill = enc._spill_dir
    assert spill is not None and os.path.isdir(spill.name) and "covjsonkit-spill-" in spill.name
    path = spill.name
    enc.end()
    assert not os.path.exists(path)


# in-memory spill (spill_memory_limit)

#: bytes of one parameter's values of one area coverage in the frozen stream: [n_t, n_composite] float64
_SERIES_VALUES_BYTES = len(TIMES) * N_POINTS * len(LEVELS) * 8


def _encode_series(params, config=None, max_fragment_bytes=None, **kwargs) -> bytes:
    kw = {} if max_fragment_bytes is None else {"max_fragment_bytes": max_fragment_bytes}
    enc = CovjsonStreamEncoder(config, **kw)
    out = [enc.begin(_series_header(params))]
    for b in area_blocks(params, **kwargs):
        out += list(enc.encode_iter(b))
    out += list(enc.end_iter())
    return b"".join(out)


@pytest.mark.parametrize("max_fragment_bytes", [None, 64, 1024], ids=["default", "64B", "1KiB"])
@pytest.mark.parametrize("missing", [(), (0,), (2,)], ids=["all", "no-first", "no-last"])
def test_in_memory_and_file_spills_give_identical_bytes(tmp_path, max_fragment_bytes, missing):
    params = PARAMS3
    on_disk = _encode_series(
        params, {"spill_dir": str(tmp_path), "spill_memory_limit": 0}, max_fragment_bytes, missing=missing
    )
    in_memory = _encode_series(
        params, {"spill_dir": str(tmp_path), "spill_memory_limit": 1 << 30}, max_fragment_bytes, missing=missing
    )
    assert in_memory == on_disk
    assert json.loads(in_memory)["domainType"] == "MultiPointSeries"
    assert list(tmp_path.iterdir()) == []


def test_spill_memory_limit_is_configurable_and_validated():
    assert CovjsonStreamEncoder().spill_memory_limit == DEFAULT_SPILL_MEMORY_LIMIT == 32 * 1024 * 1024
    assert CovjsonStreamEncoder({"spill_memory_limit": 4096}).spill_memory_limit == 4096
    assert CovjsonStreamEncoder(spill_memory_limit=4096).spill_memory_limit == 4096
    assert CovjsonStreamEncoder({"spill_memory_limit": 0}, spill_memory_limit=4096).spill_memory_limit == 0
    assert CovjsonStreamEncoder({"spill_memory_limit": None}, spill_memory_limit=7).spill_memory_limit == 7
    assert CovjsonStreamEncoder({"spill_memory_limit": np.int64(8)}).spill_memory_limit == 8
    for bad in (-1, 1.5, 1e6, 8.0, True, False, "lots", "4096", [1]):
        with pytest.raises(ValueError, match="spill_memory_limit"):
            CovjsonStreamEncoder(spill_memory_limit=bad)
        with pytest.raises(ValueError, match="spill_memory_limit"):
            CovjsonStreamEncoder({"spill_memory_limit": bad})


@pytest.mark.parametrize(
    "n_params, limit, on_disk",
    [
        (2, 2 * _SERIES_VALUES_BYTES, False),  # the whole coverage fits exactly
        (2, 2 * _SERIES_VALUES_BYTES - 1, True),  # one byte over
        (2, _SERIES_VALUES_BYTES, True),  # one parameter fits the limit, the coverage does not
        (3, 3 * _SERIES_VALUES_BYTES, False),
        (3, 2 * _SERIES_VALUES_BYTES, True),  # under the per-parameter limit... and over the coverage's
        (2, 0, True),
        (2, 10 * _SERIES_VALUES_BYTES, False),
    ],
    ids=["at-the-limit", "just-above", "per-param-fits", "3-params-fit", "3-params-over", "disabled", "far-below"],
)
def test_a_coverage_spills_to_files_unless_all_its_parameters_fit_the_memory_limit(tmp_path, n_params, limit, on_disk):
    params = PARAMS3[:n_params]
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": limit})
    enc.begin(_series_header(params))
    blocks = area_blocks(params, members=(0,))
    end = next(i for i, b in enumerate(blocks) if isinstance(b, End))
    for b in blocks[: end + 1]:
        list(enc.encode_iter(b))
    assert len(enc._series.spills) == n_params
    # every parameter of the coverage has the same kind of spill
    assert {type(f).__name__ == "_MemorySpill" for f in enc._series.spills.values()} == {not on_disk}
    assert len(_spill_files(tmp_path)) == (n_params if on_disk else 0)
    for b in blocks[end + 1 :]:
        list(enc.encode_iter(b))
    enc.end()
    assert list(tmp_path.iterdir()) == []


def test_the_memory_or_file_decision_is_per_coverage_and_a_stray_parameter_gets_a_file(tmp_path):
    """The decision is taken when a coverage opens (the header's parameters); the memory held stays bounded."""
    params = PARAMS3
    limit = 3 * _SERIES_VALUES_BYTES
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": limit})
    enc.begin(_series_header(params[:2]))  # the header lists 2 parameters ...
    blocks = area_blocks(params, members=(0,))  # ... but the producer sends 3
    end = next(i for i, b in enumerate(blocks) if isinstance(b, End))
    for b in blocks[: end + 1]:
        list(enc.encode_iter(b))
    kinds = [type(f).__name__ for f in enc._series.spills.values()]
    assert kinds == ["_MemorySpill"] * 3  # 3 x B still fits the limit
    enc.close()
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 2 * _SERIES_VALUES_BYTES})
    enc.begin(_series_header(params[:2]))
    for b in blocks[: end + 1]:
        list(enc.encode_iter(b))
    kinds = [type(f).__name__ for f in enc._series.spills.values()]
    assert kinds == ["_MemorySpill", "_MemorySpill", "BufferedRandom"]  # the stray one would exceed the bound
    enc.close()


def test_in_memory_spills_are_released_with_the_coverage_and_by_close(tmp_path):
    params = PARAMS3
    enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path)})
    enc.begin(_series_header(params))
    blocks = area_blocks(params, members=(0,), missing=(2,))
    for b in blocks:
        list(enc.encode_iter(b))
    handles = list(enc._series.spills.values())
    assert len(handles) == 3 and all(f.arr is not None for f in handles)
    assert list(tmp_path.iterdir()) == []  # no file, not even a spill directory
    list(enc.end_iter())  # the coverage without its last step closes here
    assert all(f.closed and f.arr is None for f in handles) and enc._spill_handles == []
    # a coverage that never closed is released by close()
    enc.begin(_series_header(params))
    for b in blocks:
        list(enc.encode_iter(b))
    handles = list(enc._series.spills.values())
    enc.close()
    assert all(f.closed and f.arr is None for f in handles)


# composite cache


def _counting_composites(monkeypatch):
    calls = []
    real = composite_tuples

    def counting(lat, lon, level):
        calls.append(level)
        return real(lat, lon, level)

    monkeypatch.setattr("covjsonkit.stream.composite_tuples", counting)
    return calls


def test_a_repeated_composite_is_reused_with_identical_bytes(monkeypatch):
    params = PARAMS3
    blocks = area_blocks(params)  # two members: the second coverage repeats the first one's points
    header = _series_header(params)
    cached_calls = _counting_composites(monkeypatch)
    cached = encode(header, blocks)
    assert cached_calls == list(LEVELS)  # one serialisation per level, not per coverage
    monkeypatch.setattr("covjsonkit.stream._COMPOSITE_CACHE_BYTES", 0)
    uncached_calls = _counting_composites(monkeypatch)
    uncached = encode(header, blocks)
    assert len(uncached_calls) == len(MEMBERS) * len(LEVELS)
    assert cached == uncached
    doc = json.loads(cached)
    assert doc["coverages"][0]["domain"] == doc["coverages"][1]["domain"]


def test_a_repeated_multipoint_composite_is_reused(monkeypatch):
    lat, lon = _data(6, 10)
    fields = {("167", None): np.arange(6, dtype=float)}
    blocks = [b for i in range(4) for b in multipoint_blocks(fields, lat, lon, index=i, meta={"number": i})]
    calls = _counting_composites(monkeypatch)
    cached = encode(BBOX, blocks)
    assert len(calls) == 1
    monkeypatch.setattr("covjsonkit.stream._COMPOSITE_CACHE_BYTES", 0)
    assert encode(BBOX, blocks) == cached


def test_the_composite_cache_serves_only_bitwise_equal_slices(monkeypatch):
    lat, lon = _data(6, 10)
    other = lon.copy()
    other[3] += 1e-9  # one bit pattern differs
    fields = {("167", None): np.arange(6, dtype=float)}
    blocks = multipoint_blocks(fields, lat, lon, index=0) + multipoint_blocks(fields, lat, other, index=1)
    calls = _counting_composites(monkeypatch)
    out = encode(BBOX, blocks)
    assert len(calls) == 2
    doc = json.loads(out)
    assert doc["coverages"][0]["domain"] != doc["coverages"][1]["domain"]


def test_the_composite_cache_is_bounded(monkeypatch):
    limit = 8192  # about 7 entries of one coverage's size, with their per-entry overhead
    monkeypatch.setattr("covjsonkit.stream._COMPOSITE_CACHE_BYTES", limit)
    fields = {("167", None): np.arange(5, dtype=float)}
    base_lat, lon = _data(5, 10)
    blocks = [b for i in range(30) for b in multipoint_blocks(fields, base_lat + i, lon, index=i, meta={"number": i})]
    enc = CovjsonStreamEncoder()
    enc.begin(BBOX)
    seen = []
    out = []
    for b in blocks:
        out += list(enc.encode_iter(b))
        seen.append((len(enc._composites), enc._composites.nbytes))
    assert max(n for _, n in seen) <= limit
    assert 0 < max(n for n, _ in seen) < 10  # entries were evicted, not all kept
    out.append(enc.end())
    assert len(enc._composites) == 0 and enc._composites.nbytes == 0  # released with the encoder's run
    monkeypatch.setattr("covjsonkit.stream._COMPOSITE_CACHE_BYTES", 0)
    assert b"".join([enc.begin(BBOX)] + [c for b in blocks for c in enc.encode_iter(b)] + [enc.end()]) == encode(
        BBOX, blocks
    )
    # an entry larger than a quarter of the cache is not kept at all
    monkeypatch.setattr("covjsonkit.stream._COMPOSITE_CACHE_BYTES", 400)
    small = CovjsonStreamEncoder()
    small.begin(BBOX)
    for b in blocks[:3]:
        list(small.encode_iter(b))
    assert len(small._composites) == 0


def _retained_by_singleton_composites(enc, n):
    """tracemalloc bytes still held after ``n`` distinct one-point slices went through the cache."""
    import tracemalloc

    lon = np.zeros(1)
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for i in range(n):
            enc._composite(np.array([i * 0.001]), lon, b"0", 0)
        gc.collect()
        return tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()


def test_the_composite_cache_accounts_for_its_python_objects_and_bounds_its_entries(monkeypatch):
    """Distinct tiny entries used to be retained without bound: 140k of them held ~75 MB (payload-only bound)."""
    from covjsonkit import stream

    enc = CovjsonStreamEncoder()
    retained = _retained_by_singleton_composites(enc, 30_000)
    cache = enc._composites
    assert 0 < len(cache) <= stream._COMPOSITE_CACHE_ENTRIES  # the entry count bound, hit long before bytes
    assert retained <= cache.nbytes <= stream._COMPOSITE_CACHE_BYTES  # accounted at least what is held
    assert retained < stream._COMPOSITE_CACHE_BYTES // 8
    enc.close()
    assert len(cache) == 0 and cache.nbytes == 0


def test_the_composite_cache_byte_bound_holds_for_many_small_entries(monkeypatch):
    """With the count bound out of the way, the byte bound (payload + overhead) evicts and holds."""
    from covjsonkit import stream

    limit = 1024 * 1024
    monkeypatch.setattr("covjsonkit.stream._COMPOSITE_CACHE_BYTES", limit)
    monkeypatch.setattr("covjsonkit.stream._COMPOSITE_CACHE_ENTRIES", 10**9)
    enc = CovjsonStreamEncoder()
    retained = _retained_by_singleton_composites(enc, 20_000)
    cache = enc._composites
    assert 0 < len(cache) < 2000  # about limit / (overhead + payload) entries
    assert cache.nbytes <= limit
    assert retained <= limit + 64 * 1024  # real memory, with a small slack for allocator bookkeeping
    assert stream._COMPOSITE_ENTRY_OVERHEAD >= 500


def test_negative_and_positive_zero_do_not_share_a_composite_cache_entry():
    zero = np.array([0.0, 1.0])
    negative_zero = np.array([-0.0, 1.0])
    fields = {("167", None): np.array([1.0, 2.0])}
    blocks = multipoint_blocks(fields, zero, zero, index=0) + multipoint_blocks(
        fields, negative_zero, negative_zero, index=1
    )
    doc = json.loads(encode(BBOX, blocks))
    first, second = (c["domain"]["axes"]["composite"]["values"] for c in doc["coverages"])
    assert str(first[0][0]) == "0.0" and str(second[0][0]) == "-0.0"
    assert b"[-0.0, -0.0, 0]" in encode(BBOX, blocks)
    # the cache itself: even a key collision must not return the other zero's bytes
    from covjsonkit.stream import _CompositeCache

    cache = _CompositeCache(1 << 20)
    cache.put("k", zero, zero, composite_tuples(zero, zero, 0))
    assert cache.get("k", negative_zero, negative_zero) is None
    assert cache.get("k", zero.copy(), zero.copy()) == composite_tuples(zero, zero, 0)
    # NaN coordinates with the same bits do hit
    nan = np.array([np.nan, 1.0])
    cache.put("n", nan, nan, composite_tuples(nan, nan, 0))
    assert cache.get("n", nan.copy(), nan.copy()) == composite_tuples(nan, nan, 0)


# oracle: the base writer


BASELINE_STREAM = Path(
    os.environ.get(
        "COVJSONKIT_BASELINE_STREAM",
        "/private/var/folders/qy/bx1nc4t15s5ft57ts9vz3rjr0000gn/T/opencode/"
        "area-mps-baseline/covjsonkit/covjsonkit/stream.py",
    )
)


def _load_baseline_encoder():
    """The streaming base's ``stream.py`` as a standalone module (it imports only numpy and orjson)."""
    spec = importlib.util.spec_from_file_location("baseline_stream_encoder", BASELINE_STREAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CovjsonStreamEncoder


@pytest.mark.skipif(not BASELINE_STREAM.exists(), reason="baseline copy of the streaming base not available")
@pytest.mark.parametrize("n_params", [1, 3])
def test_the_multipoint_output_used_as_the_oracle_is_the_base_writers(n_params):
    """The tests above take their MultiPoint output from this module's writer; the base writer agrees."""
    params = PARAMS3[:n_params]
    header = _series_header(params, "MultiPoint")
    blocks = area_blocks(params, missing=(0,), series=False)
    base = _load_baseline_encoder()({"param_db": "ecmwf"})
    out = [base.begin(header)] + [base.encode(b) for b in blocks] + [base.end()]
    assert b"".join(out) == encode(header, blocks)
    base_doc = json.loads(b"".join(out))
    identity = [(RUN, c["mars:metadata"]["number"]) for c in base_doc["coverages"]]
    expected = mps_from_multipoint(base_doc, lambda key: TIMES, identity, param_order=[p.shortname for p in params])
    assert json.dumps(expected).encode() == encode(_series_header(params), area_blocks(params, missing=(0,)))


@pytest.mark.parametrize("missing", [(), (2,)], ids=["closes-at-last-step", "closes-in-end_iter"])
def test_a_failure_while_serialising_a_range_leaves_no_spill_handle_open(tmp_path, monkeypatch, missing):
    """A failure while a range is read from its spill file closes every handle, without the GC.

    The exception is still held (``excinfo``, with its traceback and frames) when the assertions run and
    the garbage collector is off, so nothing is released by collection.  The failure hits the second
    parameter's file: the first one's range is already out, the third is untouched.
    """
    params = PARAMS3
    calls = []

    def failing(values):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("serialisation failed")
        return float_list_bytes(values)

    monkeypatch.setattr("covjsonkit.stream.float_list_bytes", failing)
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0})
        enc.begin(_series_header(params))
        handles: list = []
        with pytest.raises(RuntimeError, match="serialisation failed") as excinfo:
            for b in area_blocks(params, missing=missing, members=(0,)):
                try:
                    list(enc.encode_iter(b))
                finally:
                    if enc._series is not None:
                        handles += [f for f in enc._series.spills.values() if f not in handles]
            list(enc.end_iter())  # the coverage without its last step closes here
        assert excinfo.value.__traceback__ is not None  # held
        assert len(handles) == 3 and len(calls) == 2
        assert all(f.closed for f in handles)  # closed by the failing close itself ...
        enc.close()  # ... and nothing is left for close() to find either
        assert all(f.closed for f in handles)
        assert list(tmp_path.iterdir()) == []
    finally:
        if gc_was_enabled:
            gc.enable()


def test_close_releases_open_spill_handles_without_the_gc(tmp_path):
    """``close()``, ``end_iter()`` and a new ``begin()`` close the handles of an unfinished coverage."""
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for release in ("close", "end_iter", "begin"):
            enc = CovjsonStreamEncoder({"spill_dir": str(tmp_path), "spill_memory_limit": 0})
            enc.begin(_series_header(PARAMS3))
            for b in area_blocks(PARAMS3, members=(0,))[:12]:
                list(enc.encode_iter(b))
            handles = list(enc._series.spills.values())
            assert len(handles) == 3 and not any(f.closed for f in handles)
            if release == "close":
                enc.close()
            elif release == "end_iter":
                list(enc.end_iter())
            else:
                enc.begin(_series_header(PARAMS3))
            assert all(f.closed for f in handles)
            assert list(tmp_path.iterdir()) == []
    finally:
        if gc_was_enabled:
            gc.enable()

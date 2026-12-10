"""Spec point streams against covjsonkit's non-streaming encoders for the same tree.

Each case builds one polytope-like tree, encodes it with the non-streaming ``position`` (PointSeries) or
``timeseries`` (MultiPointSeries) encoder, rewrites the same data as the block stream polytope-mars
produces (one group per instant, a cell that has no value at an instant left out of its coordinates) and
compares the coverages, serialised, one by one.

In the trees a ``None`` leaf value is an *absent* value: the encoders write ``null`` for it and the stream
leaves the cell out of its group (a date holding only ``None`` has no field at all). A field that exists
but whose values are all NaN (a bitmap field) is a different case: ``np.nan`` leaves; the test below checks it
on the stream side only.
"""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import chain, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

from covjsonkit.api import Covjsonkit
from covjsonkit.stream import CovjsonStreamEncoder

DATES = (np.datetime64("2025-01-01T00:00:00"), np.datetime64("2025-01-02T00:00:00"))
STEPS = (0, 6)
P1, P2 = (48.0, 11.0), (50.0, 12.0)
ALL = [(*P1, [1.0, 2.0]), (*P2, [3.0, 4.0])]
NONE = [(*P1, [None, None]), (*P2, [None, None])]
LATER = [(*P1, [1.0, 2.0]), (*P2, [None, 4.0])]  # P2 first appears at the second instant
DISJOINT = [(*P1, [1.0, None]), (*P2, [None, 4.0])]  # no instant holds both points
ONLY_P1 = [(*P1, [1.0, 2.0])]
ONLY_P2 = [(*P2, [3.0, 4.0])]

PARAMS = (("167", "2t", "2 metre temperature"), ("165", "10u", "10 metre U wind component"))
KINDS = {"position": "PointSeries", "timeseries": "MultiPointSeries"}


def null_point(lat, lon, result):
    lat_node = node("latitude", (lat,))
    leaf = node("longitude", (lon,))
    leaf.result = [None if r is None else np.float64(r) for r in result]
    lat_node.add_child(leaf)
    return lat_node


def scaled(values, k):
    """The values of the k-th parameter: the first parameter's values times 10**k."""
    return [None if v is None else v * 10**k for v in values]


def tree(per_date, n_params=1):
    root = chain(TensorIndexTree(), node("class", ("od",)))
    top = tip(root)
    for date, points in zip(DATES, per_date):
        branch = chain(
            node("date", (date,)),
            node("domain", ("g",)),
            node("expver", ("0001",)),
            node("levtype", ("sfc",)),
            node("param", tuple(p[0] for p in PARAMS[:n_params])),
            node("step", STEPS),
            node("stream", ("oper",)),
            node("type", ("fc",)),
        )
        parent = tip(branch)
        for point in points:
            lat, lon, values = point
            parent.add_child(null_point(lat, lon, [v for k in range(n_params) for v in scaled(values, k)]))
        top.add_child(branch)
    return root


def instant(date, step):
    return str(date.astype("datetime64[s]") + np.timedelta64(step, "h")).replace(".000", "") + "Z"


def metadata(date):
    return {
        "class": "od",
        "Forecast date": f"{date.astype('datetime64[s]')}Z",
        "domain": "g",
        "expver": "0001",
        "levtype": "sfc",
        "stream": "oper",
        "type": "fc",
        "number": 0,
        "levelist": 0,
    }


def blocks(per_date, bitmap=False, n_params=1):
    """The block stream of the trees' data: a cell without a value at an instant is not in its group.

    A date without any value has no field (``params=()``); with ``bitmap`` it has all-NaN fields instead.
    """
    result = []
    for di, (date, points) in enumerate(zip(DATES, per_date)):
        empty_date = all(value is None for *_, values in points for value in values)
        absent = empty_date and not bitmap
        for si, step in enumerate(STEPS):
            cells = [(lat, lon, values[si]) for lat, lon, values in points]
            present = cells if empty_date else [cell for cell in cells if cell[2] is not None]
            group = NS(
                index=di * len(STEPS) + si,
                path={},
                t=(instant(date, step),),
                params=() if absent else tuple(p[0] for p in PARAMS[:n_params]),
                levels=(),
                n_points=len(present),
                mars_metadata=metadata(date),
            )
            result.append(
                NS(
                    group=group,
                    lat=np.array([c[0] for c in present]),
                    lon=np.array([c[1] for c in present]),
                )
            )
            if not absent:
                for k, (param, _, _) in enumerate(PARAMS[:n_params]):
                    result.append(
                        NS(
                            group=group,
                            param=param,
                            level=None,
                            values=np.array([np.nan if c[2] is None else c[2] * 10**k for c in present]),
                        )
                    )
            result.append(NS(group=group))
    return result


def header(kind, n_params=1):
    return NS(
        feature_type=kind,
        domain_type=KINDS[kind],
        time_axis="date",
        include_z=False,
        referencing_coordinates=("x", "y"),
        extra={},
        parameters=tuple(NS(id=i, shortname=n, name=d, description="", unit="K") for i, n, d in PARAMS[:n_params]),
    )


def streamed(kind, per_date, bitmap=False, n_params=1):
    encoder = CovjsonStreamEncoder({"layout": "spec"})
    out = [encoder.begin(header(kind, n_params))]
    for block in blocks(per_date, bitmap, n_params):
        out.extend(encoder.encode_iter(block))
    out.append(encoder.end())
    return json.loads(b"".join(out))


def non_streamed(kind, per_date, n_params=1):
    result = Covjsonkit().encode("CoverageCollection", kind).from_polytope(tree(per_date, n_params))
    return json.loads(json.dumps(result))


def assert_same(kind, per_date, n_params=1):
    expected, actual = non_streamed(kind, per_date, n_params), streamed(kind, per_date, n_params=n_params)
    assert actual["domainType"] == expected["domainType"] == KINDS[kind]
    assert [json.dumps(c) for c in actual["coverages"]] == [json.dumps(c) for c in expected["coverages"]]
    assert actual["parameters"].keys() == expected["parameters"].keys()
    assert actual["referencing"] == expected["referencing"]
    return actual


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("per_date", [[ALL, ALL], [LATER, LATER], [DISJOINT, DISJOINT], [ALL, LATER]])
def test_points_present_at_some_instants_only_match_the_encoder(kind, per_date):
    """B6: a requested point missing from a series' first instant keeps its coverage."""
    doc = assert_same(kind, per_date)
    assert len(doc["coverages"]) == (2 if kind == "timeseries" else 4)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n_params", [1, 2])
@pytest.mark.parametrize(
    "per_date",
    [
        [ONLY_P1, ALL],  # growth: P2 appears only at the later date
        [ALL, ONLY_P1],  # shrink: P2 disappears at the later date
        [ALL, ONLY_P2],  # shrink: P1 disappears at the later date
        [ONLY_P1, ONLY_P2],  # disjoint points per date
        [ONLY_P1, LATER],  # growth, the new point also first appears at a later instant
    ],
    ids=["growth", "shrink-p2", "shrink-p1", "disjoint", "growth-later-instant"],
)
def test_points_that_differ_from_date_to_date_match_the_encoder(kind, per_date, n_params):
    """A point first seen at a later date, or lost at a later date, is encoded as the stream encodes it."""
    assert_same(kind, per_date, n_params=n_params)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("per_date", [[ALL, ALL], [LATER, LATER], [DISJOINT, DISJOINT], [ALL, NONE]])
def test_every_parameter_keeps_its_range_like_the_encoder(kind, per_date):
    """Two populated parameters: each coverage holds a range for both, as the collection lists both."""
    doc = assert_same(kind, per_date, n_params=2)
    assert list(doc["parameters"]) == ["2t", "10u"]
    assert doc["coverages"] and all(list(c["ranges"]) == ["2t", "10u"] for c in doc["coverages"])


@pytest.mark.parametrize("kind", KINDS)
def test_series_without_any_field_is_dropped_like_the_encoder(kind):
    """B7: an instant series without a single field has no coverage (and no empty ``ranges``)."""
    doc = assert_same(kind, [ALL, NONE])
    assert all(c["ranges"] for c in doc["coverages"])
    assert {c["mars:metadata"]["Forecast date"] for c in doc["coverages"]} == {"2025-01-01T00:00:00Z"}


@pytest.mark.parametrize("kind", KINDS)
def test_all_nan_fields_are_kept_as_null_ranges(kind):
    """A field that exists but is all NaN is data (a bitmap field): its nulls are written, not dropped.

    Checked against the stream's contract only; with the encoder fixes of PR #155 the non-streaming encoders
    write the same nulls.
    """
    doc = streamed(kind, [ALL, NONE], bitmap=True)
    second = [c for c in doc["coverages"] if c["mars:metadata"]["Forecast date"] == "2025-01-02T00:00:00Z"]
    assert second and all(v is None for c in second for r in c["ranges"].values() for v in r["values"])
    assert all(r["values"] for c in second for r in c["ranges"].values())

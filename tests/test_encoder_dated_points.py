"""A requested point that first appears at a later date is kept, as the streaming encoder keeps it.

* ``position`` / ``timeseries`` ``from_polytope``: the points can differ from date to date. Every date keeps
  its own points (no point of a later date is dropped), and the output is a MultiPointSeries as soon as more
  than one point was requested over all the dates.
* Reanalysis (class=ce, stream=efcl, hdate) and monthly means (``from_polytope_month``): the hdates or months
  form one series, so a point first seen at a later one is a point of the whole series, with null values at
  the ones it lacks.

``from_polytope_step`` has no such case in the supported compressed-date layout, where the dates are one
axis and every spatial leaf is shared by all of them, so the points cannot differ from date to date.
Separately branched date layouts (one date node per date, each with its own leaves) are not supported by
that walker.
"""

import numpy as np
import pytest
from conftest import (
    chain,
    forecast_tree,
    make_point,
    node,
    reforecast_branch,
    reforecast_tree,
    tip,
)
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree
from test_encoder_labels import tagged

from covjsonkit.api import Covjsonkit

D1 = np.datetime64("2025-01-01T00:00:00")
D2 = np.datetime64("2025-01-02T00:00:00")
A = (48.0, 11.0)
B = (50.0, 12.0)
TAGS = {A: [(0, "a")], B: [(1, "b")]}


def factory(labelled):
    return tagged(make_point, TAGS) if labelled else make_point


def two_date_tree(first, second, labelled):
    """Dates D1 and D2 holding the points ``first`` and ``second`` (``(point, values)`` lists), steps (0, 6)."""
    make = factory(labelled)
    tree = forecast_tree([(*p, v) for p, v in first], step=(0, 6), date=D1, point_factory=make)
    tree.children[0].add_child(
        forecast_tree([(*p, v) for p, v in second], step=(0, 6), date=D2, point_factory=make).children[0].children[0]
    )
    return tree


def encode(kind, tree, **kwargs):
    return Covjsonkit().encode("CoverageCollection", kind).from_polytope(tree, **kwargs)


def series(result):
    """``(Forecast date, composite or (x, y), 2t values, label)`` per coverage."""
    rows = []
    for coverage in result["coverages"]:
        axes = coverage["domain"]["axes"]
        where = axes["composite"]["values"] if "composite" in axes else (axes["x"]["values"][0], axes["y"]["values"][0])
        rows.append(
            (
                coverage["mars:metadata"].get("Forecast date"),
                where,
                coverage["ranges"]["2t"]["values"],
                coverage["mars:metadata"].get("label"),
            )
        )
    return rows


J1, J2 = "2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"
LATER_POINT = ([(A, [1.0, 2.0])], [(A, [5.0, 6.0]), (B, [7.0, 8.0])])


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_position_keeps_a_point_that_first_appears_at_a_later_date(labelled):
    result = encode("position", two_date_tree(*LATER_POINT, labelled))
    assert result["domainType"] == "PointSeries"
    # The n-th requested point of every date, then the next one.
    assert series(result) == [
        (J1, (11.0, 48.0), [1.0, 2.0], "a" if labelled else None),
        (J2, (11.0, 48.0), [5.0, 6.0], "a" if labelled else None),
        (J2, (12.0, 50.0), [7.0, 8.0], "b" if labelled else None),
    ]


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_position_with_fewer_points_at_a_later_date(labelled):
    """A point of the first date missing from the second used to raise IndexError."""
    result = encode("position", two_date_tree([(A, [1.0, 2.0]), (B, [3.0, 4.0])], [(B, [7.0, 8.0])], labelled))
    assert sorted(series(result), key=lambda row: (row[0], row[1])) == [
        (J1, (11.0, 48.0), [1.0, 2.0], "a" if labelled else None),
        (J1, (12.0, 50.0), [3.0, 4.0], "b" if labelled else None),
        (J2, (12.0, 50.0), [7.0, 8.0], "b" if labelled else None),
    ]


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_timeseries_is_multipointseries_when_a_point_first_appears_at_a_later_date(labelled):
    result = encode("timeseries", two_date_tree(*LATER_POINT, labelled))
    assert result["domainType"] == "MultiPointSeries"
    first, second = result["coverages"]
    assert first["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0]]
    assert first["ranges"]["2t"]["values"] == [1.0, 2.0]
    assert second["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0], [12.0, 50.0]]
    # Row-major [t, composite].
    assert second["ranges"]["2t"]["values"] == [5.0, 7.0, 6.0, 8.0]
    if labelled:
        assert first["mars:pointCompositeIndices"] == [0]
        assert first["mars:pointLabels"] == ["a"]
        assert second["mars:pointCompositeIndices"] == [0, 1]
        assert second["mars:pointLabels"] == ["a", "b"]
    else:
        assert "mars:pointCompositeIndices" not in first and "mars:pointCompositeIndices" not in second


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_timeseries_with_one_point_per_date_is_multipointseries(labelled):
    """Two requested points, each present at one date only: still more than one requested point."""
    result = encode("timeseries", two_date_tree([(A, [1.0, 2.0])], [(B, [7.0, 8.0])], labelled))
    assert result["domainType"] == "MultiPointSeries"
    first, second = result["coverages"]
    assert first["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0]]
    assert second["domain"]["axes"]["composite"]["values"] == [[12.0, 50.0]]
    if labelled:
        assert [first["mars:pointLabels"], second["mars:pointLabels"]] == [["a"], ["b"]]


def test_timeseries_with_one_point_at_every_date_stays_pointseries():
    result = encode("timeseries", two_date_tree([(A, [1.0, 2.0])], [(A, [5.0, 6.0])], False))
    assert result["domainType"] == "PointSeries"
    assert [row[2] for row in series(result)] == [[1.0, 2.0], [5.0, 6.0]]


# -- Reanalysis: the hdates are one series --


def reanalysis_tree(first, second, labelled):
    make = factory(labelled)
    return reforecast_tree(
        [
            reforecast_branch(D1, [(*p, v) for p, v in first], point_factory=make),
            reforecast_branch(D2, [(*p, v) for p, v in second], point_factory=make),
        ]
    )


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_reanalysis_series_keeps_a_point_that_first_appears_at_a_later_hdate(labelled):
    result = encode("timeseries", reanalysis_tree([(A, [1.0])], [(A, [2.0]), (B, [3.0])], labelled), date_key="hdate")
    assert result["domainType"] == "MultiPointSeries"
    (coverage,) = result["coverages"]
    axes = coverage["domain"]["axes"]
    assert axes["t"]["values"] == [J1, J2]
    assert axes["composite"]["values"] == [[11.0, 48.0], [12.0, 50.0]]
    # Row-major [t, composite]: B has no value at the first hdate.
    assert coverage["ranges"]["2t"]["values"] == [1.0, None, 2.0, 3.0]
    if labelled:
        assert coverage["mars:pointCompositeIndices"] == [0, 1]
        assert coverage["mars:pointLabels"] == ["a", "b"]


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_reanalysis_series_keeps_a_point_missing_from_a_later_hdate(labelled):
    result = encode("timeseries", reanalysis_tree([(A, [1.0]), (B, [3.0])], [(B, [4.0])], labelled), date_key="hdate")
    (coverage,) = result["coverages"]
    assert coverage["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0], [12.0, 50.0]]
    assert coverage["ranges"]["2t"]["values"] == [1.0, 3.0, None, 4.0]


# -- Monthly means: the months are one series --


def month_tree(first, second, labelled):
    """Months 2020-01 and 2021-01 (separate year nodes) holding the points ``first`` and ``second``."""
    make = factory(labelled)
    tree = chain(TensorIndexTree(), node("class", ("od",)), node("levtype", ("sfc",)), node("param", ("167",)))
    top = tip(tree)
    for year, points in ((2020, first), (2021, second)):
        branch = chain(node("year", (year,)), node("month", (1,)))
        parent = tip(branch)
        for point, values in points:
            parent.add_child(make(*point, values))
        top.add_child(branch)
    return tree


M1, M2 = "2020-01-01T00:00:00Z", "2021-01-01T00:00:00Z"


def encode_month(kind, tree):
    return Covjsonkit().encode("CoverageCollection", kind).from_polytope_month(tree)


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_month_position_keeps_a_point_that_first_appears_at_a_later_month(labelled):
    result = encode_month("position", month_tree([(A, [1.0])], [(A, [2.0]), (B, [3.0])], labelled))
    rows = [
        (c["domain"]["axes"]["x"]["values"], c["domain"]["axes"]["t"]["values"], c["ranges"]["2t"]["values"])
        for c in result["coverages"]
    ]
    assert rows == [([11.0], [M1, M2], [1.0, 2.0]), ([12.0], [M1, M2], [None, 3.0])]
    assert [c["mars:metadata"].get("label") for c in result["coverages"]] == (["a", "b"] if labelled else [None, None])


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_month_timeseries_is_multipointseries_with_a_point_first_seen_later(labelled):
    result = encode_month("timeseries", month_tree([(A, [1.0])], [(A, [2.0]), (B, [3.0])], labelled))
    assert result["domainType"] == "MultiPointSeries"
    (coverage,) = result["coverages"]
    assert coverage["domain"]["axes"]["t"]["values"] == [M1, M2]
    assert coverage["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0], [12.0, 50.0]]
    # Row-major [t, composite]: B has no value in the first month.
    assert coverage["ranges"]["2t"]["values"] == [1.0, None, 2.0, 3.0]
    if labelled:
        assert coverage["mars:pointCompositeIndices"] == [0, 1]
        assert coverage["mars:pointLabels"] == ["a", "b"]


@pytest.mark.parametrize("kind", ["position", "timeseries"])
@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_month_series_keeps_a_point_missing_from_a_later_month(kind, labelled):
    result = encode_month(kind, month_tree([(A, [1.0]), (B, [3.0])], [(B, [4.0])], labelled))
    values = sorted(tuple(c["ranges"]["2t"]["values"]) for c in result["coverages"])
    if kind == "position":
        assert values == [(1.0, None), (3.0, 4.0)]
    else:
        (coverage,) = result["coverages"]
        assert coverage["ranges"]["2t"]["values"] == [1.0, 3.0, None, 4.0]

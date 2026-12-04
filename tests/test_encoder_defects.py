"""Regression tests for defects identified by the streaming golden corpus."""

import json

import numpy as np
import pytest
from conftest import (
    chain,
    forecast_tree,
    month_tree,
    node,
    reforecast_separate_datetime_tree,
)

from covjsonkit.api import Covjsonkit


@pytest.mark.parametrize("feature", ["BoundingBox", "Circle", "Frame", "Polygon", "Position", "PointSeries"])
def test_bitmap_nan_is_json_null(feature):
    tree = forecast_tree([(48.0, 11.0, [np.nan]), (50.0, 12.0, [2.0])])
    result = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    values = [v for cov in result["coverages"] for v in cov["ranges"]["2t"]["values"]]
    assert values == [None, 2.0]
    json.dumps(result, allow_nan=False)


def field_point(lat, lon, values):
    leaf = node("longitude", (lon,))
    leaf.result = values
    return chain(node("latitude", (lat,)), leaf)


@pytest.mark.parametrize("feature", ["BoundingBox", "Circle", "Frame", "Polygon"])
def test_missing_last_date_keeps_previous_date(feature):
    tree = forecast_tree([(48.0, 11.0, [1.0])])
    missing = forecast_tree(
        [(48.0, 11.0, [None])], date=np.datetime64("2025-01-02T00:00:00"), point_factory=field_point
    )
    tree.children[0].add_child(missing.children[0].children[0])
    result = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    assert len(result["coverages"]) == 1
    coverage = result["coverages"][0]
    assert coverage["domain"]["axes"]["t"]["values"] == ["2025-01-01T00:00:00Z"]
    assert coverage["ranges"]["2t"]["values"] == [1.0]


@pytest.mark.parametrize("feature", ["BoundingBox", "Circle", "Frame", "Polygon"])
def test_missing_parameter_range_is_omitted(feature):
    tree = forecast_tree([(48.0, 11.0, [1.0, None])], point_factory=field_point)
    current = tree
    while current.children:
        current = current.children[0]
        if current.axis.name == "param":
            current.values = ("167", "228")
    result = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    assert list(result["coverages"][0]["ranges"]) == ["2t"]
    assert list(result["parameters"]) == ["2t"]


def test_all_bitmap_missing_field_keeps_its_range():
    tree = forecast_tree([(48.0, 11.0, [np.nan])])
    result = Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope(tree)
    assert result["coverages"][0]["ranges"]["2t"]["values"] == [None]


def test_position_without_step_uses_the_datetime():
    tree = forecast_tree([(48.0, 11.0, [1.0])], date=np.datetime64("2020-01-01T12:00:00"))
    current = tree
    while current.children:
        child = current.children[0]
        if child.axis.name == "step":
            current.children = child.children
            break
        current = child
    result = Covjsonkit().encode("CoverageCollection", "Position").from_polytope(tree)
    coverage = result["coverages"][0]
    assert coverage["domain"]["axes"]["t"]["values"] == ["2020-01-01T12:00:00Z"]
    assert coverage["ranges"]["2t"]["values"] == [1.0]


def test_monthly_profile_respects_level_outer_compression():
    from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

    tree = chain(
        TensorIndexTree(),
        node("class", ("d1",)),
        node("param", ("130",)),
        node("levelist", (500, 850)),
        node("year", (2020, 2021)),
        node("month", (1, 2)),
        field_point(48.0, 11.0, [50001.0, 50002.0, 50011.0, 50012.0, 85001.0, 85002.0, 85011.0, 85012.0]),
    )
    result = Covjsonkit().encode("CoverageCollection", "VerticalProfile").from_polytope_month(tree)
    assert [c["ranges"]["t"]["values"] for c in result["coverages"]] == [
        [50001.0, 85001.0],
        [50002.0, 85002.0],
        [50011.0, 85011.0],
        [50012.0, 85012.0],
    ]
    for coverage in result["coverages"]:
        assert coverage["mars:metadata"]["Forecast date"] == coverage["domain"]["axes"]["t"]["values"][0]


def test_monthly_trajectory_has_one_coverage_with_all_instants():
    tree = month_tree([(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], years=(2020, 2021), months=(1, 2))
    result = Covjsonkit().encode("CoverageCollection", "Path").from_polytope_month(tree)
    assert len(result["coverages"]) == 1
    coverage = result["coverages"][0]
    assert coverage["domain"]["axes"]["composite"]["values"] == [
        ["2020-01-01T00:00:00Z", 11.0, 48.0],
        ["2020-02-01T00:00:00Z", 11.0, 48.0],
        ["2021-01-01T00:00:00Z", 11.0, 48.0],
        ["2021-02-01T00:00:00Z", 11.0, 48.0],
    ]
    assert coverage["ranges"]["2t"]["values"] == [1.0, 2.0, 3.0, 4.0]


def test_empty_collection_declares_no_parameters():
    tree = forecast_tree([(48.0, 11.0, [None])], point_factory=field_point)
    result = Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope(tree)
    assert result["coverages"] == []
    assert result["parameters"] == {}


@pytest.mark.parametrize(
    "feature", ["BoundingBox", "Circle", "Frame", "Polygon", "Position", "VerticalProfile", "PointSeries", "Path"]
)
def test_all_missing_reforecast_is_empty_collection(feature):
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [None])],
        (np.datetime64("2025-01-01"),),
        (np.timedelta64(0, "h"),),
        point_factory=field_point,
    )
    result = Covjsonkit().encode("CoverageCollection", feature).from_polytope_reforecast(tree)
    assert result["coverages"] == []
    assert result["parameters"] == {}


def test_reforecast_multipoint_composite_is_level_major():
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [3.0, 4.0])],
        (np.datetime64("2025-01-01"),),
        (np.timedelta64(0, "h"),),
    )
    current = tree
    while current.children:
        if current.axis.name == "param":
            child = current.children[0]
            level = node("levelist", (500, 850))
            current.children.remove(child)
            current.add_child(level)
            level.add_child(child)
            break
        current = current.children[0]
    result = Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope_reforecast(tree)
    coverage = result["coverages"][0]
    assert coverage["domain"]["axes"]["composite"]["values"] == [
        [11.0, 48.0, 500],
        [12.0, 50.0, 500],
        [11.0, 48.0, 850],
        [12.0, 50.0, 850],
    ]
    assert coverage["ranges"]["2t"]["values"] == [1.0, 3.0, 2.0, 4.0]


def test_position_coverages_are_number_then_level():
    tree = forecast_tree([(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])])
    current = tree
    while current.axis.name != "param":
        current = current.children[0]
    child = current.children[0]
    current.children.remove(child)
    current.add_child(chain(node("levelist", (500, 850)), node("number", (0, 1)), child))
    result = Covjsonkit().encode("CoverageCollection", "Position").from_polytope(tree)
    assert [(c["mars:metadata"]["number"], c["mars:metadata"]["levelist"]) for c in result["coverages"]] == [
        (0, 500),
        (0, 850),
        (1, 500),
        (1, 850),
    ]
    assert [c["ranges"]["2t"]["values"] for c in result["coverages"]] == [[1.0], [3.0], [2.0], [4.0]]


@pytest.mark.parametrize("feature", ["PointSeries", "Position", "MultiPointSeries"])
def test_series_omits_absent_instants_and_pads_missing_parameters(feature):
    tree = forecast_tree(
        [(48.0, 11.0, [1.0, None, None, None, None, 4.0])],
        step=(0, 6, 12),
        point_factory=field_point,
    )
    current = tree
    while current.axis.name != "param":
        current = current.children[0]
    current.values = ("167", "228")
    result = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    coverage = result["coverages"][0]
    assert coverage["domain"]["axes"]["t"]["values"] == ["2025-01-01T00:00:00Z", "2025-01-01T12:00:00Z"]
    assert coverage["ranges"]["2t"]["values"] == [1.0, None]
    assert coverage["ranges"]["tp"]["values"] == [None, 4.0]


def test_reforecast_series_aligns_sparse_parameters_by_time():
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [1.0, None, None, 4.0])],
        (np.datetime64("2025-01-01"),),
        (np.timedelta64(0, "h"), np.timedelta64(12, "h")),
        point_factory=field_point,
    )
    current = tree
    while current.axis.name != "param":
        current = current.children[0]
    current.values = ("167", "228")
    result = Covjsonkit().encode("CoverageCollection", "PointSeries").from_polytope_reforecast(tree)
    coverage = result["coverages"][0]
    assert coverage["domain"]["axes"]["t"]["values"] == ["2025-01-01T00:00:00Z", "2025-01-01T12:00:00Z"]
    assert coverage["ranges"]["2t"]["values"] == [1.0, None]
    assert coverage["ranges"]["tp"]["values"] == [None, 4.0]


def test_reforecast_position_is_point_number_level_order():
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])],
        (np.datetime64("2025-01-01"),),
        (np.timedelta64(0, "h"),),
    )
    current = tree
    while current.axis.name != "param":
        current = current.children[0]
    child = current.children[0]
    current.children.remove(child)
    current.add_child(chain(node("levelist", (500, 850)), node("number", (0, 1)), child))
    result = Covjsonkit().encode("CoverageCollection", "Position").from_polytope_reforecast(tree)
    assert [
        (c["domain"]["axes"]["y"]["values"][0], c["mars:metadata"]["number"], c["domain"]["axes"]["z"]["values"][0])
        for c in result["coverages"]
    ] == [(lat, number, level) for lat in (48.0, 50.0) for number in (0, 1) for level in (500, 850)]


@pytest.mark.parametrize(
    "feature",
    [
        "BoundingBox",
        "Circle",
        "Frame",
        "Polygon",
        "Shapefile",
        "PointSeries",
        "Position",
        "VerticalProfile",
        "Path",
        "Grid",
    ],
)
@pytest.mark.parametrize("reforecast", [False, True])
def test_all_missing_merged_datetime_tree_is_empty(feature, reforecast):
    tree = forecast_tree([(48.0, 11.0, [None])], point_factory=field_point)
    encoder = Covjsonkit().encode("CoverageCollection", feature)
    if reforecast:
        tree.children[0].children[0].axis.name = "hdate"
        result = encoder.from_polytope_reforecast(tree)
    else:
        result = encoder.from_polytope(tree)
    assert result["coverages"] == []
    assert result["parameters"] == {}

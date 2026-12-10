"""Decoders tolerate a parameter that some coverages lack.

The encoders omit the range of a parameter that has no data in a coverage (while the collection
still declares the parameter for the coverages that have it). Decoding must read it as ``NaN``,
not fail with ``KeyError``.
"""

import numpy as np
import pytest
from area_helpers import AREA_KINDS, DECODERS, decoded
from conftest import chain, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

from covjsonkit.api import Covjsonkit

DATES = (np.datetime64("2025-01-01T00:00:00"), np.datetime64("2025-01-02T00:00:00"))
POINTS = [(48.0, 11.0), (50.0, 12.0)]


def two_t(date_index, point_index):
    return 1.0 + 10 * date_index + point_index


def total_precipitation(point_index):
    return 100.0 + point_index


def point(lat, lon, values):
    leaf = node("longitude", (lon,))
    leaf.result = [None if value is None else np.float64(value) for value in values]
    return chain(node("latitude", (lat,)), leaf)


def two_date_tree(points=POINTS, levels=None):
    """Two forecast dates, params 2t (167) and tp (228); ``tp`` has no data on the second date."""
    tree = chain(TensorIndexTree(), node("class", ("od",)))
    root = tip(tree)
    for date_index, date in enumerate(DATES):
        axes = [node("date", (date,)), node("domain", ("g",)), node("expver", ("0001",))]
        if levels:
            axes.append(node("levelist", levels))
        axes += [
            node("levtype", ("pl" if levels else "sfc",)),
            node("param", ("167", "228")),
            node("step", (0,)),
            node("stream", ("oper",)),
            node("type", ("fc",)),
        ]
        branch = chain(*axes)
        parent = tip(branch)
        for point_index, (lat, lon) in enumerate(points):
            values = [two_t(date_index, point_index)]
            values.append(total_precipitation(point_index) if date_index == 0 else None)
            parent.add_child(point(lat, lon, values * (len(levels) if levels else 1)))
        root.add_child(branch)
    return tree


def encode(kind, tree=None, method="from_polytope"):
    return getattr(Covjsonkit().encode("CoverageCollection", kind), method)(tree or two_date_tree())


def check_omitted(covjson):
    """The encoder keeps omitting the range, and still declares the parameter."""
    assert set(covjson["parameters"]) == {"2t", "tp"}
    assert {len(c["ranges"]) for c in covjson["coverages"]} == {1, 2}


def flat(datasets, name):
    return [float(value) for ds in datasets for value in np.ravel(ds[name].values)]


def check_nan_where_missing(datasets, n_points):
    """Every ``2t`` is kept; ``tp`` keeps its own values and is NaN (nowhere else) for the second date."""
    two_t_values = flat(datasets, "2t")
    tp_values = flat(datasets, "tp")
    assert len(two_t_values) == len(tp_values)
    assert not any(np.isnan(two_t_values))
    assert {v for v in two_t_values} == {two_t(d, i) for d in range(2) for i in range(n_points)}
    assert {v for v in tp_values if not np.isnan(v)} == {total_precipitation(i) for i in range(n_points)}
    assert any(np.isnan(tp_values))
    # NaN exactly where 2t belongs to the second date (values 10 + ...), finite where it belongs to the first.
    for two_t_value, tp_value in zip(two_t_values, tp_values):
        assert np.isnan(tp_value) == (two_t_value > 10)


def test_bounding_box_missing_range_decodes_as_nan():
    covjson = encode("boundingbox")
    check_omitted(covjson)
    (dataset,) = decoded(covjson)
    # dims: datetimes, number, steps, points
    assert dataset["2t"].values.tolist() == [[[[1.0, 2.0]]], [[[11.0, 12.0]]]]
    tp = dataset["tp"].values
    assert tp[0].tolist() == [[[100.0, 101.0]]]
    assert np.isnan(tp[1]).all()


@pytest.mark.parametrize("decoder", DECODERS, ids=lambda d: d.__module__.rsplit(".", 1)[-1])
@pytest.mark.parametrize("kind", AREA_KINDS)
def test_area_missing_range_decodes_as_nan(kind, decoder):
    covjson = encode(kind)
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson, decoder), 2)


def test_multipointseries_missing_range_decodes_as_nan():
    covjson = encode("pointseries")
    assert covjson["domainType"] == "MultiPointSeries"
    check_omitted(covjson)
    first, second = decoded(covjson)
    # dims: (t, points)
    assert first["2t"].values.tolist() == [[1.0, 2.0]]
    assert first["tp"].values.tolist() == [[100.0, 101.0]]
    assert second["2t"].values.tolist() == [[11.0, 12.0]]
    assert np.isnan(second["tp"].values).all()


def test_point_series_missing_range_decodes_as_nan():
    covjson = encode("pointseries", two_date_tree(POINTS[:1]))
    assert covjson["domainType"] == "PointSeries"
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), 1)


@pytest.mark.parametrize("points", [POINTS[:1], POINTS], ids=["one-point", "two-points"])
def test_position_missing_range_decodes_as_nan(points):
    covjson = encode("position", two_date_tree(points))
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), len(points))


@pytest.mark.parametrize("points", [POINTS[:1], POINTS], ids=["one-point", "two-points"])
def test_vertical_profile_missing_range_decodes_as_nan(points):
    covjson = encode("verticalprofile", two_date_tree(points, levels=(500,)))
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), len(points))


@pytest.mark.parametrize("points", [POINTS[:1], POINTS], ids=["one-point", "two-points"])
def test_path_missing_range_decodes_as_nan(points):
    covjson = encode("path", two_date_tree(points))
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), len(points))


def test_grid_missing_range_decodes_as_nan():
    covjson = encode("grid", two_date_tree(POINTS[:1]))
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), 1)


def test_grid_range_missing_from_first_coverage_decodes_as_nan():
    """The parameter that is absent from the *first* coverage must still be decoded."""
    tree = two_date_tree(POINTS[:1])
    first, second = tree.children[0].children
    # Swap which date carries tp: tp now exists on the second date only.
    first_leaf = tip(first)
    second_leaf = tip(second)
    first_leaf.result, second_leaf.result = [np.float64(1.0), None], [np.float64(11.0), np.float64(101.0)]
    covjson = encode("grid", tree)
    assert [len(c["ranges"]) for c in covjson["coverages"]] == [1, 2]
    datasets = decoded(covjson)
    tp = flat(datasets, "tp")
    assert [v for v in tp if not np.isnan(v)] == [101.0]
    assert sum(np.isnan(tp)) == 1
    assert flat(datasets, "2t") == [1.0, 11.0]


def test_get_values_pads_missing_range():
    covjson = encode("boundingbox")
    values = Covjsonkit().decode(covjson).get_values()
    assert values["tp"] == [[100.0, 101.0], [None, None]]
    assert values["2t"] == [[1.0, 2.0], [11.0, 12.0]]


def legacy_axes(covjson):
    """Rename the spec axes x/y/z to the legacy longitude/latitude/levelist."""
    names = {"x": "longitude", "y": "latitude", "z": "levelist"}
    for coverage in covjson["coverages"]:
        axes = coverage["domain"]["axes"]
        coverage["domain"]["axes"] = {names.get(name, name): axis for name, axis in axes.items()}
    return covjson


@pytest.mark.parametrize("kind", ["pointseries", "position"])
def test_legacy_axes_missing_range_decodes_as_nan(kind):
    covjson = legacy_axes(encode(kind, two_date_tree(POINTS[:1])))
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), 1)


def test_legacy_vertical_profile_missing_range_decodes_as_nan():
    covjson = legacy_axes(encode("verticalprofile", two_date_tree(POINTS[:1], levels=(500,))))
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), 1)


def test_point_series_without_forecast_date_missing_range_decodes_as_nan():
    """The monthly-means decode path (no ``Forecast date`` in the metadata)."""
    covjson = encode("pointseries", two_date_tree(POINTS[:1]))
    for coverage in covjson["coverages"]:
        coverage["mars:metadata"].pop("Forecast date", None)
    check_omitted(covjson)
    check_nan_where_missing(decoded(covjson), 1)

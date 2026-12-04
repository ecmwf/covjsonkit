"""Raw MultiPointSeries request-to-cell mapping (CHANGES_GUIDE section 4)."""

import numpy as np
import pytest
from conftest import forecast_tree, make_point, month_tree, reforecast_separate_datetime_tree, tip
from test_encoder_labels import tagged
from test_encoder_no_data_points import make_null_point
from test_multipointseries import _step_tree

from covjsonkit.api import Covjsonkit


@pytest.mark.parametrize("method", ["from_polytope", "from_polytope_step", "from_polytope_month", "from_polytope_reforecast"])
@pytest.mark.parametrize("labelled", [True, False])
def test_mapping_request_order_duplicates_nulls(method, labelled):
    points = [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [None, None])]
    tags = {(48.0, 11.0): [(1, "A" if labelled else None), (2, "B" if labelled else None)],
            (50.0, 12.0): [(0, "Missing" if labelled else None)]}
    factory = tagged(make_null_point, tags)
    if method == "from_polytope":
        tree = forecast_tree(points, step=(0, 6), point_factory=factory)
    elif method == "from_polytope_month":
        tree = month_tree(points, years=(2020, 2021), point_factory=factory)
    elif method == "from_polytope_reforecast":
        tree = reforecast_separate_datetime_tree(
            points, (np.datetime64("2025-01-01"),), (np.timedelta64(0, "h"),),
            step=(0, 6), stream="efas", point_factory=factory
        )
    else:
        tree = _step_tree([])
        parent = tip(tree)
        for point in points:
            parent.add_child(factory(*point))
    cj = getattr(Covjsonkit().encode("CoverageCollection", "timeseries"), method)(tree)
    assert cj["domainType"] == "MultiPointSeries"
    assert len(cj["coverages"]) == 1
    cov = cj["coverages"][0]
    assert cov["domain"]["axes"]["composite"] == {
        "coordinates": ["x", "y"], "dataType": "tuple", "values": [[11.0, 48.0], [12.0, 50.0]]
    }
    assert cov["mars:pointCompositeIndices"] == [1, 0, 0]
    assert "label" not in cov["mars:metadata"]
    if labelled:
        assert cov["mars:pointLabels"] == ["Missing", "A", "B"]
    else:
        assert "mars:pointLabels" not in cov
    assert cov["ranges"]["2t"]["shape"] == [2, 2]
    assert cov["ranges"]["2t"]["values"] == [1.0, None, 2.0, None]
    ds = Covjsonkit().decode(cj).to_xarray()
    assert dict(ds.sizes) == {"t": 2, "points": 3}
    assert ds.longitude.values.tolist() == [12.0, 11.0, 11.0]
    assert np.isnan(ds["2t"].values[:, 0]).all()
    assert ds["2t"].values[:, 1:].tolist() == [[1.0, 1.0], [2.0, 2.0]]
    if labelled:
        assert ds.label.values.tolist() == ["Missing", "A", "B"]
    else:
        assert "label" not in ds.coords


@pytest.mark.parametrize("labelled", [True, False])
def test_two_requests_one_cell_still_mps(labelled):
    tags = {(48.0, 11.0): [(0, "A" if labelled else None), (1, "B" if labelled else None)]}
    tree = forecast_tree([(48.0, 11.0, [1.0])], point_factory=tagged(make_point, tags))
    cj = Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope(tree)
    assert cj["domainType"] == "MultiPointSeries"
    cov = cj["coverages"][0]
    assert cov["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0]]
    assert cov["mars:pointCompositeIndices"] == [0, 0]
    assert cov["ranges"]["2t"]["values"] == [1.0]


def test_untagged_has_no_extensions():
    tree = forecast_tree([(48.0, 11.0, [1.0]), (50.0, 12.0, [2.0])])
    cov = Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope(tree)["coverages"][0]
    assert "mars:pointCompositeIndices" not in cov
    assert "mars:pointLabels" not in cov


def test_multilevel_mapping_and_decoder():
    from conftest import reforecast_separate_datetime_vertical_tree

    tags = {(48.0, 11.0): [(1, "A"), (2, "B")], (50.0, 12.0): [(0, "C")]}
    tree = reforecast_separate_datetime_vertical_tree(
        [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [3.0, 4.0])],
        (np.datetime64("2025-01-01"),), (np.timedelta64(0, "h"),), (500, 850),
        point_factory=tagged(make_point, tags), stream="efas"
    )
    cj = Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope_reforecast(tree)
    cov = cj["coverages"][0]
    assert len(cj["coverages"]) == 1
    assert cov["mars:pointCompositeIndices"] == [[2, 3], [0, 1], [0, 1]]
    assert cov["mars:pointLabels"] == ["C", "A", "B"]
    assert cov["ranges"]["t"]["values"] == [1.0, 2.0, 3.0, 4.0]
    ds = Covjsonkit().decode(cj).to_xarray()
    assert dict(ds.sizes) == {"t": 1, "points": 3, "levelist": 2}
    assert ds["T"].values.tolist() == [[[3.0, 4.0], [1.0, 2.0], [1.0, 2.0]]]


@pytest.mark.parametrize("feature", ["timeseries", "position", "polygon"])
def test_bulk_per_point_tags_not_node_union(feature):
    from polytope_feature.datacube.tensor_index_tree import BulkMergedTensorIndexNode

    tree = forecast_tree([])
    bulk = BulkMergedTensorIndexNode(
        ("latitude", "longitude"), [(48.0, 11.0), (50.0, 12.0)], [0, 1],
        point_tags=[{(1, "West"), (2, "Duplicate")}, {(0, "East")}],
    )
    bulk.result = [np.asarray([1.0, 2.0])]
    tip(tree).add_child(bulk)
    cj = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    if feature == "timeseries":
        cov = cj["coverages"][0]
        assert cov["mars:pointCompositeIndices"] == [1, 0, 0]
        assert cov["mars:pointLabels"] == ["East", "West", "Duplicate"]
        assert cov["ranges"]["2t"]["values"] == [1.0, 2.0]
    else:
        assert [c["mars:metadata"]["label"] for c in cj["coverages"]] == ["East", "West", "Duplicate"]
        assert [c["ranges"]["2t"]["values"] for c in cj["coverages"]] == [[2.0], [1.0], [1.0]]
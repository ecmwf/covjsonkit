"""Value-level regressions: coordinates must stay aligned with values.

* TimeSeries MultiPointSeries cells whose runs share a valid time (EFCL-like).
* Climate-DT-like bounding box with a field missing for one date (golden defect 4).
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

# -- TimeSeries: runs with different references at the same valid time --

JAN1 = np.datetime64("2025-01-01T00:00:00")
JAN2 = np.datetime64("2025-01-02T00:00:00")
A = (48.0, 11.0)
B = (50.0, 12.0)


def efcl_runs_tree(factory):
    """Two EFCL-like runs sharing the valid time 2025-01-02T00:00.

    Run 1 (Jan 1, step 24h) holds point A only; run 2 (Jan 2, step 0h) holds A and B.
    """
    run1 = reforecast_branch(JAN1, [], step=(24,))
    tip(run1).add_child(factory(*A, [1.0]))
    run2 = reforecast_branch(JAN2, [], step=(0,))
    parent = tip(run2)
    parent.add_child(factory(*A, [2.0]))
    parent.add_child(factory(*B, [3.0]))
    return reforecast_tree([run1, run2])


@pytest.mark.parametrize("labelled", [False, True], ids=["unlabelled", "labelled"])
def test_multipointseries_aligns_runs_sharing_a_valid_time(labelled):
    factory = tagged(make_point, {A: [(0, "A")], B: [(1, "B")]}) if labelled else make_point
    result = Covjsonkit().encode("CoverageCollection", "pointseries").from_polytope_reforecast(efcl_runs_tree(factory))
    assert result["domainType"] == "MultiPointSeries"
    (coverage,) = result["coverages"]
    axes = coverage["domain"]["axes"]
    # Both runs are valid at the same instant: it appears once per run.
    assert axes["t"]["values"] == ["2025-01-02T00:00:00Z", "2025-01-02T00:00:00Z"]
    assert axes["composite"]["values"] == [[A[1], A[0]], [B[1], B[0]]]
    (array,) = coverage["ranges"].values()
    assert array["axisNames"] == ["t", "composite"]
    assert array["shape"] == [2, 2]
    # Row-major [t, composite]: B has no value for the first run.
    assert array["values"] == [1.0, None, 2.0, 3.0]


# -- Climate-DT-like bounding box with a missing field --

HOURS = (0, 12)
STEPS = (0, 6)
ROWS = [(40.0, (-105.0, -104.9)), (40.3, (-104.7,))]
COMPOSITE = [[-105.0, 40.0], [-104.9, 40.0], [-104.7, 40.3]]
PARAMS = {"165": "10u", "167": "2t"}


def field_value(param, hour, step, index):
    """Unique value per (param, hour, step, grid index), so any misplacement is visible."""
    return int(param) * 1000.0 + hour * 10 + step + 0.1 * index


def cdt_tree(missing):
    """One ``date`` node per hour, params 165/167, rows holding several longitudes per leaf.

    Fields in ``missing`` ((param, hour) pairs) hold ``None`` for every point, as when the
    field is absent from the FDB.
    """
    tree = chain(TensorIndexTree(), node("class", ("d1",)))
    root = tip(tree)
    for hour in HOURS:
        date = np.datetime64(f"2020-01-01T{hour:02d}:00:00")
        branch = chain(
            node("date", (date,)),
            node("expver", ("0001",)),
            node("levtype", ("sfc",)),
            node("param", tuple(PARAMS)),
            node("step", STEPS),
        )
        parent = tip(branch)
        index = 0
        for lat, lons in ROWS:
            leaf = node("longitude", lons)
            # Leaf layout: combination (param, step) major, longitude minor.
            leaf.result = [
                None if (param, hour) in missing else np.float64(field_value(param, hour, step, index + j))
                for param in PARAMS
                for step in STEPS
                for j in range(len(lons))
            ]
            index += len(lons)
            parent.add_child(chain(node("latitude", (lat,)), leaf))
        root.add_child(branch)
    return tree


def expected_values(param, hour, step):
    return [field_value(param, hour, step, index) for index in range(len(COMPOSITE))]


def coverage_for(result, hour, step):
    (coverage,) = [
        c
        for c in result["coverages"]
        if c["mars:metadata"]["Forecast date"] == f"2020-01-01T{hour:02d}:00:00Z" and c["mars:metadata"]["step"] == step
    ]
    return coverage


def test_bounding_box_missing_field_keeps_values_aligned():
    """Defect 4: 10u is missing at 12:00; every other value stays under its own coordinate."""
    result = Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope(cdt_tree({("165", 12)}))
    assert len(result["coverages"]) == len(HOURS) * len(STEPS)
    for hour in HOURS:
        for step in STEPS:
            coverage = coverage_for(result, hour, step)
            assert coverage["domain"]["axes"]["composite"]["values"] == COMPOSITE
            ranges = {name: array["values"] for name, array in coverage["ranges"].items()}
            expected = {"2t": expected_values("167", hour, step)}
            if hour == 0:
                expected["10u"] = expected_values("165", hour, step)
            assert ranges == expected
            for array in coverage["ranges"].values():
                assert array["shape"] == [len(COMPOSITE)]
    assert set(result["parameters"]) == {"10u", "2t"}


# -- Sparse steps: pruning an instant must keep ranges consistent with the domain --

SPARSE_STEPS = (0, 6, 12)


def sparse_leaf(lat, lon, values):
    """A point whose result holds real ``None`` (no field) rather than a bitmap NaN."""
    leaf = node("longitude", (lon,))
    leaf.result = [None if value is None else np.float64(value) for value in values]
    return chain(node("latitude", (lat,)), leaf)


def sparse_steps_tree(points):
    return forecast_tree(points, step=SPARSE_STEPS, point_factory=sparse_leaf)


@pytest.mark.parametrize("n_points", [1, 2])
def test_grid_keeps_sparse_step_as_null_row(n_points):
    """Step 6 holds no field: a Grid keeps the instant, as a null row, with its original shape."""
    points = [(48.0, 11.0 + i, [1.0 + 3 * i, None, 3.0 + 3 * i]) for i in range(n_points)]
    result = Covjsonkit().encode("CoverageCollection", "Grid").from_polytope(sparse_steps_tree(points))
    (coverage,) = result["coverages"]
    assert coverage["domain"]["axes"]["t"]["values"] == [
        "2025-01-01T00:00:00Z",
        "2025-01-01T06:00:00Z",
        "2025-01-01T12:00:00Z",
    ]
    (array,) = coverage["ranges"].values()
    assert array["axisNames"] == ["t", "y", "x"]
    assert array["shape"] == [3, 1, n_points]
    assert array["values"] == (
        [1.0 + 3 * i for i in range(n_points)] + [None] * n_points + [3.0 + 3 * i for i in range(n_points)]
    )
    dataset = Covjsonkit().decode(result).to_xarray()
    dataset = dataset[0] if isinstance(dataset, list) else dataset
    values = dataset["2t"].values.reshape(3, n_points)
    assert values[0].tolist() == [1.0 + 3 * i for i in range(n_points)]
    assert np.isnan(values[1]).all()
    assert values[2].tolist() == [3.0 + 3 * i for i in range(n_points)]


def test_grid_two_dates_with_different_missing_steps_round_trip():
    """[1, None, 3] and [4, None, None]: every step stays, nothing is invented at a missing step."""
    tree = sparse_steps_tree([(48.0, 11.0, [1.0, None, 3.0])])
    second = sparse_steps_tree([(48.0, 11.0, [4.0, None, None])]).children[0].children[0]
    second.values = (np.datetime64("2025-01-02T00:00:00"),)
    tree.children[0].add_child(second)
    result = Covjsonkit().encode("CoverageCollection", "Grid").from_polytope(tree)
    assert [c["ranges"]["2t"]["shape"] for c in result["coverages"]] == [[3, 1, 1], [3, 1, 1]]
    assert [c["ranges"]["2t"]["values"] for c in result["coverages"]] == [[1.0, None, 3.0], [4.0, None, None]]
    dataset = Covjsonkit().decode(result).to_xarray()
    dataset = dataset[0] if isinstance(dataset, list) else dataset
    # dims: datetimes, number, steps, levelist, latitude, longitude
    values = dataset["2t"].values.reshape(2, 3)
    assert values[0][0] == 1.0 and np.isnan(values[0][1]) and values[0][2] == 3.0
    assert values[1][0] == 4.0 and np.isnan(values[1][1]) and np.isnan(values[1][2])


@pytest.mark.parametrize("kind", ["pointseries", "position"])
def test_point_series_pruned_step_round_trips(kind):
    points = [(48.0, 11.0, [1.0, None, 3.0])]
    result = Covjsonkit().encode("CoverageCollection", kind).from_polytope(sparse_steps_tree(points))
    (coverage,) = result["coverages"]
    assert coverage["domain"]["axes"]["t"]["values"] == ["2025-01-01T00:00:00Z", "2025-01-01T12:00:00Z"]
    assert coverage["ranges"]["2t"]["shape"] == [2]
    dataset = Covjsonkit().decode(result).to_xarray()
    dataset = dataset[0] if isinstance(dataset, list) else dataset
    assert np.ravel(dataset["2t"].values).tolist() == [1.0, 3.0]


def test_multipointseries_pruned_step_round_trips():
    points = [(48.0, 11.0, [1.0, None, 3.0]), (48.0, 12.0, [4.0, None, 6.0])]
    result = Covjsonkit().encode("CoverageCollection", "pointseries").from_polytope(sparse_steps_tree(points))
    assert result["domainType"] == "MultiPointSeries"
    (coverage,) = result["coverages"]
    assert coverage["ranges"]["2t"]["shape"] == [2, 2]
    assert coverage["ranges"]["2t"]["values"] == [1.0, 4.0, 3.0, 6.0]
    dataset = Covjsonkit().decode(result).to_xarray()
    dataset = dataset[0] if isinstance(dataset, list) else dataset
    assert np.ravel(dataset["2t"].values).tolist() == [1.0, 4.0, 3.0, 6.0]

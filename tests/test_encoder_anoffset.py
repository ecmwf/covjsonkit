"""anoffset on the separate-datetime path (``from_polytope_reforecast``) used for every class=ce request.

For ``class`` in ``ce``/``ef``/``gf`` the valid time is ``date + time + step - anoffset`` while
``"Forecast date"`` stays the run (``date + time``); ``anoffset`` is kept in mars:metadata as
integer hours. Cases mirror the polytope-efas-configs anoffset fixtures.
"""

import numpy as np
import pytest
from conftest import chain, forecast_separate_datetime_tree, make_point, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

from covjsonkit.api import Covjsonkit

T00 = (np.timedelta64(0, "h"),)
T12 = (np.timedelta64(12, "h"),)
MULTIPOINT_FEATURES = ["boundingbox", "circle", "frame", "shapefile", "polygon"]


def _encode(feature, tree):
    return Covjsonkit().encode("CoverageCollection", feature).from_polytope_reforecast(tree)


@pytest.mark.parametrize("anoffset", [18, "18"])
def test_timeseries_anoffset_shifts_valid_time(anoffset):
    # fu-ecmf: 2026-05-01 00:00 run, steps 6/12/18, anoffset 18h.
    tree = forecast_separate_datetime_tree(
        [(50.7, 7.1, [1.0, 2.0, 3.0])], T00, step=(6, 12, 18), anoffset=(anoffset,), type_="fu"
    )
    cov = _encode("timeseries", tree)["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == [
        "2026-04-30T12:00:00Z",
        "2026-04-30T18:00:00Z",
        "2026-05-01T00:00:00Z",
    ]
    assert cov["ranges"]["dis06"]["values"] == [1.0, 2.0, 3.0]
    meta = cov["mars:metadata"]
    assert meta["Forecast date"] == "2026-05-01T00:00:00Z"
    assert meta["anoffset"] == 18
    assert "date" not in meta


def test_position_anoffset_shifts_valid_time():
    # fu-edzw: 12:00 run, step 6h, anoffset 30h -> previous day 12:00.
    tree = forecast_separate_datetime_tree([(50.7, 7.1, [1.0])], T12, step=(6,), anoffset=(30,), type_="fu")
    cov = _encode("position", tree)["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z"]
    assert cov["mars:metadata"]["Forecast date"] == "2026-05-01T12:00:00Z"
    assert cov["mars:metadata"]["anoffset"] == 30


@pytest.mark.parametrize("feature", MULTIPOINT_FEATURES)
def test_multipoint_anoffset_shifts_valid_time(feature):
    # sfo-ecmf rhombus: 00:00 run, steps 6/12, anoffset 90h.
    points = [(50.7, 7.1, [1.0, 2.0]), (50.8, 7.2, [3.0, 4.0])]
    tree = forecast_separate_datetime_tree(points, T00, step=(6, 12), anoffset=(90,), type_="sfo")
    covjson = _encode(feature, tree)
    (coverage,) = covjson["coverages"]
    assert coverage["mars:metadata"]["Forecast date"] == "2026-05-01T00:00:00Z"
    assert "step" not in coverage["mars:metadata"]
    assert coverage["domain"]["axes"]["t"]["values"] == ["2026-04-27T12:00:00Z", "2026-04-27T18:00:00Z"]
    assert coverage["ranges"]["dis06"]["values"] == [1.0, 3.0, 2.0, 4.0]
    assert all(c["mars:metadata"]["anoffset"] == 90 for c in covjson["coverages"])


def test_grid_anoffset_shifts_valid_time():
    points = [(50.7, 7.1, [1.0, 2.0]), (50.7, 7.2, [3.0, 4.0])]
    tree = forecast_separate_datetime_tree(points, T00, step=(6, 12), anoffset=(18,), type_="fu")
    cov = _encode("grid", tree)["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z", "2026-04-30T18:00:00Z"]
    assert cov["mars:metadata"]["anoffset"] == 18


def test_path_anoffset_shifts_valid_time():
    points = [(50.7, 7.1, [1.0]), (50.8, 7.2, [2.0])]
    tree = forecast_separate_datetime_tree(points, T00, step=(6,), anoffset=(18,), type_="fu")
    cov = _encode("path", tree)["coverages"][0]
    assert [v[0] for v in cov["domain"]["axes"]["composite"]["values"]] == [
        "2026-04-30T12:00:00Z",
        "2026-04-30T12:00:00Z",
    ]
    assert cov["mars:metadata"]["anoffset"] == 18


def test_verticalprofile_anoffset_shifts_valid_time_and_round_trips():
    # Layout (date, levelist, step, time) with one step and time: [L500, L850].
    tree = forecast_separate_datetime_tree(
        [(50.7, 7.1, [1.0, 2.0])], T12, step=(6,), anoffset=(30,), levels=(500, 850), param="130", type_="fu"
    )
    covjson = _encode("verticalprofile", tree)
    cov = covjson["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z"]
    assert cov["domain"]["axes"]["z"]["values"] == [500, 850]
    assert cov["ranges"]["t"]["values"] == [1.0, 2.0]
    assert cov["mars:metadata"]["anoffset"] == 30

    # The decoder rebuilds date + step - anoffset to place each coverage.
    ds = Covjsonkit().decode(covjson).to_xarray(legacy=True)
    assert ds["t"].values.ravel().tolist() == [1.0, 2.0]


def test_no_anoffset_leaves_valid_time_unchanged():
    tree = forecast_separate_datetime_tree([(50.7, 7.1, [1.0])], T00, step=(6,), type_="fu")
    cov = _encode("timeseries", tree)["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-05-01T06:00:00Z"]
    assert "anoffset" not in cov["mars:metadata"]


@pytest.mark.parametrize("feature", ["timeseries", "position", "boundingbox", "grid", "path"])
def test_multiple_anoffsets_rejected_on_reforecast_path(feature):
    # Layout (anoffset, date, step, time): two anoffsets x one step.
    tree = forecast_separate_datetime_tree([(50.7, 7.1, [1.0, 2.0])], T00, step=(6,), anoffset=(18, 42), type_="fu")
    with pytest.raises(ValueError, match="single anoffset"):
        _encode(feature, tree)


def test_multiple_anoffsets_rejected_on_from_polytope_path():
    tree = chain(
        TensorIndexTree(),
        node("anoffset", (18, 42)),
        node("class", ("ce",)),
        node("date", (np.datetime64("2026-05-01T00:00:00"),)),
        node("param", ("240023",)),
        node("step", (6,)),
        node("stream", ("efas",)),
    )
    tip(tree).add_child(make_point(50.7, 7.1, [1.0]))
    with pytest.raises(ValueError, match="single anoffset"):
        Covjsonkit().encode("CoverageCollection", "boundingbox").from_polytope(tree)


def test_other_flood_class_applies_anoffset():
    # class=gf (GloFAS) gets the same correction whatever its stream.
    tree = forecast_separate_datetime_tree([(50.7, 7.1, [1.0])], T00, step=(6,), anoffset=(18,), type_="fu", cls="gf")
    cov = _encode("timeseries", tree)["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z"]


# --- MultiPointSeries + anoffset -------------------------------------------------------------


def _from_polytope_efas_tree(points, anoffset):
    """class=ce/efas forecast for ``from_polytope``: one date, steps (6, 12), several points."""
    tree = chain(
        TensorIndexTree(),
        node("anoffset", (anoffset,)),
        node("class", ("ce",)),
        node("date", (np.datetime64("2026-05-01T00:00:00"),)),
        node("param", ("240023",)),
        node("step", (6, 12)),
        node("stream", ("efas",)),
    )
    leaf_parent = tip(tree)
    for lat, lon, result in points:
        leaf_parent.add_child(make_point(lat, lon, result))
    return tree


@pytest.mark.parametrize("domaintype", ["PointSeries", "MultiPointSeries"])
def test_multipointseries_anoffset_from_polytope(domaintype):
    # Two points: PointSeries auto-upgrades, MultiPointSeries is forced; both shift valid times by -18h.
    tree = _from_polytope_efas_tree([(50.7, 7.1, [1.0, 2.0]), (50.8, 7.2, [3.0, 4.0])], anoffset=18)
    covjson = Covjsonkit().encode("CoverageCollection", domaintype).from_polytope(tree)
    assert covjson["domainType"] == "MultiPointSeries"
    assert len(covjson["coverages"]) == 1
    cov = covjson["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z", "2026-04-30T18:00:00Z"]
    assert cov["domain"]["axes"]["composite"]["values"] == [[7.1, 50.7], [7.2, 50.8]]
    assert cov["ranges"]["dis06"]["shape"] == [2, 2]
    assert cov["ranges"]["dis06"]["axisNames"] == ["t", "composite"]
    assert cov["ranges"]["dis06"]["values"] == [1.0, 3.0, 2.0, 4.0]
    assert cov["mars:metadata"]["anoffset"] == 18


def test_multipointseries_forced_single_point_anoffset_from_polytope():
    tree = _from_polytope_efas_tree([(50.7, 7.1, [1.0, 2.0])], anoffset=18)
    covjson = Covjsonkit().encode("CoverageCollection", "MultiPointSeries").from_polytope(tree)
    assert covjson["domainType"] == "MultiPointSeries"
    cov = covjson["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z", "2026-04-30T18:00:00Z"]
    assert cov["mars:metadata"]["anoffset"] == 18


@pytest.mark.parametrize("domaintype", ["timeseries", "multipointseries"])
def test_multipointseries_anoffset_reforecast(domaintype):
    # separate-datetime path: 2 points, steps 6/12, anoffset 18h -> shared shifted t-axis.
    points = [(50.7, 7.1, [1.0, 2.0]), (50.8, 7.2, [3.0, 4.0])]
    tree = forecast_separate_datetime_tree(points, T00, step=(6, 12), anoffset=(18,), type_="fu")
    covjson = _encode(domaintype, tree)
    assert covjson["domainType"] == "MultiPointSeries"
    assert len(covjson["coverages"]) == 1
    cov = covjson["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z", "2026-04-30T18:00:00Z"]
    assert cov["domain"]["axes"]["composite"]["values"] == [[7.1, 50.7], [7.2, 50.8]]
    assert cov["ranges"]["dis06"]["shape"] == [2, 2]
    assert cov["ranges"]["dis06"]["values"] == [1.0, 3.0, 2.0, 4.0]
    meta = cov["mars:metadata"]
    assert meta["Forecast date"] == "2026-05-01T00:00:00Z"
    assert meta["anoffset"] == 18


def test_multipointseries_forced_single_point_anoffset_reforecast():
    tree = forecast_separate_datetime_tree([(50.7, 7.1, [1.0, 2.0])], T00, step=(6, 12), anoffset=(18,), type_="fu")
    covjson = _encode("multipointseries", tree)
    assert covjson["domainType"] == "MultiPointSeries"
    cov = covjson["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-04-30T12:00:00Z", "2026-04-30T18:00:00Z"]
    assert cov["mars:metadata"]["anoffset"] == 18


def test_multipointseries_without_anoffset_reforecast_unshifted():
    points = [(50.7, 7.1, [1.0]), (50.8, 7.2, [3.0])]
    tree = forecast_separate_datetime_tree(points, T00, step=(6,), type_="fu")
    cov = _encode("timeseries", tree)["coverages"][0]
    assert cov["domain"]["axes"]["t"]["values"] == ["2026-05-01T06:00:00Z"]
    assert "anoffset" not in cov["mars:metadata"]

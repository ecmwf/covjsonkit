"""Area MultiPointSeries in the spec layout; adapted from #149."""

import numpy as np
import pandas as pd
import pytest
from area_mps_trees import forecast_tree, separate_tree, value

from covjsonkit.api import Covjsonkit

FEATURES = ["BoundingBox", "polygon", "Circle", "Frame", "Shapefile"]
D1, D2 = np.datetime64("2025-01-01T00:00:00"), np.datetime64("2025-01-02T00:00:00")
H1, H2 = np.datetime64("2025-07-14T00:00:00"), np.datetime64("2025-07-15T00:00:00")
TIMES = (np.timedelta64(0, "h"), np.timedelta64(12, "h"))


def valid(ref, hours):
    return (pd.Timestamp(ref) + pd.Timedelta(hours=hours)).isoformat() + "Z"


def _series(covjson):
    assert covjson["domainType"] == "MultiPointSeries"
    for cov in covjson["coverages"]:
        n_t = len(cov["domain"]["axes"]["t"]["values"])
        n_c = len(cov["domain"]["axes"]["composite"]["values"])
        assert list(cov["domain"]["axes"]) == ["t", "composite"]
        for rng in cov["ranges"].values():
            assert rng["shape"] == [n_t, n_c]
            assert rng["axisNames"] == ["t", "composite"]
            assert len(rng["values"]) == n_t * n_c
    return covjson["coverages"]


@pytest.mark.parametrize("feature", FEATURES)
def test_from_polytope_layout(feature):
    """2 dates x 2 members x 3 steps x 2 levels x 2 points x 2 params: one coverage per (date, member)."""
    tree = forecast_tree([D1, D2], params=("167", "130"), steps=(0, 6, 12), numbers=(0, 1), levels=(500, 850))
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    covs = _series(covjson)

    assert [(c["mars:metadata"]["Forecast date"], c["mars:metadata"]["number"]) for c in covs] == [
        ("2025-01-01T00:00:00Z", 0),
        ("2025-01-01T00:00:00Z", 1),
        ("2025-01-02T00:00:00Z", 0),
        ("2025-01-02T00:00:00Z", 1),
    ]
    assert all("step" not in c["mars:metadata"] for c in covs)
    assert covs[0]["domain"]["axes"]["t"]["values"] == [
        "2025-01-01T00:00:00Z",
        "2025-01-01T06:00:00Z",
        "2025-01-01T12:00:00Z",
    ]
    assert covs[2]["domain"]["axes"]["t"]["values"][0] == "2025-01-02T00:00:00Z"
    # level-major composite, the points of a level together
    levels = [c[2] for c in covs[0]["domain"]["axes"]["composite"]["values"]]
    assert levels == [500, 500, 850, 850]
    assert [c[:2] for c in covs[0]["domain"]["axes"]["composite"]["values"]][:2] == [[11.0, 48.0], [12.0, 50.0]]
    assert list(covs[0]["ranges"]) == ["2t", "t"]  # parameters 167, 130 by shortname
    # row-major, time outer: row s of "2t" of (date 0, member 0) holds, for level l and point p, value
    # (date, point, level, member, param, step)
    rows = [covs[0]["ranges"]["2t"]["values"][s * 4 : (s + 1) * 4] for s in range(3)]
    assert rows == [[value(0, p, lev, 0, 0, s) for lev in range(2) for p in range(2)] for s in range(3)]
    # the missing-value-free case has no nulls
    assert None not in covs[0]["ranges"]["2t"]["values"]


def test_one_step_is_a_series_of_length_one():
    covjson = Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope(forecast_tree([D1]))
    (cov,) = _series(covjson)
    assert cov["domain"]["axes"]["t"] == {"values": ["2025-01-01T00:00:00Z"]}
    assert cov["ranges"]["2t"]["shape"] == [1, 2]


def test_hole_is_null_in_place():
    tree = forecast_tree([D1], params=("167",), steps=(0, 6), hole=(1, 0, 0, 0, 1))
    (cov,) = _series(Covjsonkit().encode("CoverageCollection", "polygon").from_polytope(tree))
    assert cov["ranges"]["2t"]["values"] == [
        value(0, 0, 0, 0, 0, 0),
        value(0, 1, 0, 0, 0, 0),
        value(0, 0, 0, 0, 0, 1),
        None,
    ]


@pytest.mark.parametrize("feature", FEATURES)
def test_separate_datetime_runs_do_not_merge(feature):
    """2 hdates x 2 times x 2 steps: four runs, each with its own two valid times."""
    tree = separate_tree((H1, H2), TIMES, steps=(0, 6))
    covs = _series(Covjsonkit().encode("CoverageCollection", feature).from_polytope_reforecast(tree))
    assert [c["domain"]["axes"]["t"]["values"] for c in covs] == [
        ["2025-07-14T00:00:00Z", "2025-07-14T06:00:00Z"],
        ["2025-07-14T12:00:00Z", "2025-07-14T18:00:00Z"],
        ["2025-07-15T00:00:00Z", "2025-07-15T06:00:00Z"],
        ["2025-07-15T12:00:00Z", "2025-07-15T18:00:00Z"],
    ]
    assert all("step" not in c["mars:metadata"] and "Forecast date" not in c["mars:metadata"] for c in covs)


def test_member_without_a_step_has_a_null_row():
    tree = separate_tree((H1,), (TIMES[0],), steps=(0, 6), numbers=(0, 1), missing={(0, 6)})
    covs = _series(Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope_reforecast(tree))
    assert [c["mars:metadata"]["number"] for c in covs] == [0, 1]
    assert covs[0]["domain"]["axes"]["t"] == covs[1]["domain"]["axes"]["t"]
    assert covs[0]["ranges"]["2t"]["values"][2:] == [None, None]
    assert None not in covs[1]["ranges"]["2t"]["values"]


def test_step_missing_for_every_member_stays_on_t_as_a_null_row():
    """A step without data for all members is still on the run's t axis (the planned time axis), as null rows."""
    tree = separate_tree((H1,), (TIMES[0],), steps=(0, 6, 12), numbers=(0, 1), missing={(0, 6), (1, 6)})
    covs = _series(Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope_reforecast(tree))
    assert len(covs) == 2
    for cov in covs:
        assert cov["domain"]["axes"]["t"]["values"] == [
            valid(H1, 0),
            valid(H1, 6),
            valid(H1, 12),
        ]
        rng = cov["ranges"]["2t"]
        assert rng["shape"] == [3, 2]
        assert rng["values"][2:4] == [None, None]
        assert None not in rng["values"][:2] + rng["values"][4:]


def test_xarray_encoding_is_unchanged():
    """from_xarray keeps its layout: only the polytope paths are MultiPointSeries."""
    enc = Covjsonkit().encode("CoverageCollection", "BoundingBox")
    assert enc.covjson["domainType"] == "MultiPoint"


def all_nodes(tree):
    yield tree
    for child in tree.children:
        yield from all_nodes(child)


@pytest.mark.parametrize("feature", FEATURES)
def test_missing_parameter_step_and_empty_run(feature):
    tree = forecast_tree([D1, D2], params=("167", "130", "165"), steps=(0, 6, 12))
    for branch in tree.children[0].children:
        for leaf in all_nodes(branch):
            if not leaf.children:
                # First run: all params absent at 6h; t absent at 12h; 10u absent entirely.
                leaf.result = [1.0, None, 3.0, 4.0, None, None, None, None, None]
                if branch is tree.children[0].children[1]:
                    leaf.result = [None] * 9
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    (coverage,) = _series(covjson)
    assert coverage["domain"]["axes"]["t"]["values"] == [valid(D1, s) for s in (0, 6, 12)]
    assert list(coverage["ranges"]) == list(covjson["parameters"]) == ["2t", "t"]
    assert coverage["ranges"]["2t"]["values"] == [1.0, 1.0, None, None, 3.0, 3.0]
    assert coverage["ranges"]["t"]["values"] == [4.0, 4.0, None, None, None, None]


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("labelled", [True, False])
def test_run_member_polygon_order_and_overlap(feature, labelled):
    # Input run/member order reversed deliberately. First cell is in both polygons.
    tree = forecast_tree([D2, D1], steps=(0, 6), numbers=(2, 1), levels=(850, 500))
    for leaf in all_nodes(tree):
        if getattr(getattr(leaf, "axis", None), "name", None) == "longitude":
            leaf.tags.update({(1, "second" if labelled else None)})
            if leaf.values[0] == 11.0:
                leaf.tags.add((0, "first" if labelled else None))
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    coverages = _series(covjson)
    assert len(coverages) == 8
    expected = [
        (valid(day, 0), member, label)
        for day in (D1, D2)
        for member in (1, 2)
        for label in (("first", "second") if labelled else (None, None))
    ]
    assert [
        (c["mars:metadata"]["Forecast date"], c["mars:metadata"]["number"], c["mars:metadata"].get("label"))
        for c in coverages
    ] == expected
    for first, second in zip(coverages[::2], coverages[1::2]):
        assert first["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0, 850], [11.0, 48.0, 500]]
        assert second["domain"]["axes"]["composite"]["values"] == [
            [11.0, 48.0, 850],
            [12.0, 50.0, 850],
            [11.0, 48.0, 500],
            [12.0, 50.0, 500],
        ]
        assert first["ranges"]["2t"]["values"] == second["ranges"]["2t"]["values"][::2]
        if not labelled:
            assert "label" not in first["mars:metadata"]


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("levels", [None, (850, 500)])
def test_all_decoder_routes(feature, levels):
    tree = forecast_tree([D1], params=("167", "130"), steps=(0, 6), numbers=(0, 1), levels=levels)
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    decoder = Covjsonkit().decode(covjson)
    ds = decoder.to_xarray()
    assert ds.area_id.values.tolist() == [0, 0]
    assert dict(ds.sizes) == {"step": 2, "number": 2, **({"levelist": 2} if levels else {}), "points": 2}
    assert ds["2t"].dims == ("step", "number", *(("levelist",) if levels else ()), "points")
    for ni in range(2):
        for si in range(2):
            expected = [[value(0, pi, li, ni, 0, si) for pi in range(2)] for li in range(len(levels or [0]))]
            actual = ds["2t"].isel(number=ni, step=si)
            if levels:
                actual = actual.sel(levelist=list(levels))
            np.testing.assert_array_equal(actual.values.reshape(-1), np.array(expected).reshape(-1))
    vt = decoder.to_xarray(time_dims="valid_time")
    assert vt.sizes["valid_time"] == 2
    legacy = decoder.to_xarray(legacy=True)
    assert len(legacy) == 2
    assert all(set(x.dims) == {"t", "points", *(("levelist",) if levels else ())} for x in legacy)
    fields = decoder.to_field_dicts()
    assert len(fields) == 8 * len(levels or [0])
    coords = decoder.get_coordinates()
    assert len(coords["2t"]) == 2
    assert all(len(c) == 4 * len(levels or [0]) for c in coords["2t"])
    geojson = decoder.to_geojson()
    assert len(geojson["features"]) == 8 * len(levels or [0])
    with pytest.raises(TypeError, match="Timeseries domain cannot be converted to GeoTIFF"):
        decoder.to_geotiff()


@pytest.mark.parametrize("feature", FEATURES)
def test_month_is_one_series_per_month(feature):
    from conftest import month_tree, node

    tree = month_tree([(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], years=(2020, 2021), months=(1, 2))
    child = tree.children.pop()
    child.values = ("ng",)
    stream = node("stream", ("clmn",))
    tree.add_child(stream)
    stream.add_child(child)
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope_month(tree)
    coverages = _series(covjson)
    assert [c["domain"]["axes"]["t"]["values"] for c in coverages] == [
        [f"{year}-{month:02d}-01T00:00:00Z"] for year in (2020, 2021) for month in (1, 2)
    ]
    assert [c["ranges"]["2t"]["values"] for c in coverages] == [[1.0], [2.0], [3.0], [4.0]]
    assert all(c["ranges"]["2t"]["shape"] == [1, 1] for c in coverages)


@pytest.mark.parametrize("feature", FEATURES)
def test_time_axis_groups_by_date_and_omits_forecast_date(feature):
    from area_mps_trees import step_tree

    tree = step_tree((D1, D2), TIMES + (np.timedelta64(24, "h"),), params=("167", "130"), levels=(500, 850))
    tree.children[0].values = ("ng",)
    coverages = _series(Covjsonkit().encode("CoverageCollection", feature).from_polytope_step(tree))
    assert len(coverages) == 2
    for di, c in enumerate(coverages):
        assert c["domain"]["axes"]["t"]["values"] == [valid((D1, D2)[di], h) for h in (0, 12, 24)]
        assert "Forecast date" not in c["mars:metadata"] and "step" not in c["mars:metadata"]
        assert c["ranges"]["2t"]["values"] == [
            value(pi, di, li, 0, ti) for ti in range(3) for li in range(2) for pi in range(3)
        ]


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("class_", ["ce", "ef", "gf", "od"])
def test_anoffset_and_surface_spec_references(feature, class_):
    from conftest import node

    tree = separate_tree((H1,), TIMES, steps=(0, 6), efas=True)
    tree.children[0].values = (class_,)
    parent = tree.children[0]
    branch = parent.children.pop()
    offset = node("anoffset", (6,))
    parent.add_child(offset)
    offset.add_child(branch)
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope_reforecast(tree)
    coverages = _series(covjson)
    shift = -6 if class_ in ("ce", "ef", "gf") else 0
    assert [c["mars:metadata"]["Forecast date"] for c in coverages] == [valid(H1, h) for h in (0, 12)]
    assert [c["domain"]["axes"]["t"]["values"] for c in coverages] == [
        [valid(H1, h + shift + s) for s in (0, 6)] for h in (0, 12)
    ]
    assert all(c["mars:metadata"]["anoffset"] == 6 for c in coverages)
    assert all(c["domain"]["axes"]["composite"]["coordinates"] == ["x", "y"] for c in coverages)
    assert [r["coordinates"] for r in covjson["referencing"]] == [["x", "y"], ["t"]]


def test_labelled_overlap_uses_labels_as_area_id():
    from test_decoder_stack_labels import labelled_polygons

    decoder = Covjsonkit().decode(labelled_polygons())
    ds = decoder.to_xarray()
    assert ds.area_id.values.tolist() == ["P", "P", "P", "Q", "Q"]
    assert ds.label.values.tolist() == ["P", "P", "P", "Q", "Q"]
    assert ds.longitude.values.tolist().count(11.5) == 2
    assert len(decoder.to_geojson()["features"]) == 10
    legacy = decoder.to_xarray(legacy=True)
    assert [d.attrs["label"] for d in legacy] == ["P", "Q"]


def test_parameter_absent_from_one_run_all_decoder_routes():
    tree = forecast_tree([D1, D2], params=("167", "130"), steps=(0, 6))
    for leaf in all_nodes(tree.children[0].children[0]):
        if not leaf.children:
            leaf.result[2:] = [None, None]
    covjson = Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope(tree)
    assert list(covjson["coverages"][0]["ranges"]) == ["2t"]
    decoder = Covjsonkit().decode(covjson)
    ds = decoder.to_xarray()
    assert np.isnan(ds["t"].isel(forecast_reference_time=0)).all()
    legacy = decoder.to_xarray(legacy=True)
    assert "T" not in legacy[0] and "T" in legacy[1]
    assert decoder.get_coordinates()["t"][0] == []
    assert decoder.get_values()["t"][0] == []
    assert len(decoder.to_field_dicts()) == 6
    assert len(decoder.to_geojson()["features"]) == 8
    pytest.importorskip("earthkit.data")
    assert len(decoder.to_fieldlist()) == 6


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("layout", ["ordinary", "merged", "bulk", "grid"])
def test_empty_leaf_result_keeps_planned_step(feature, layout):
    from conftest import bulkify
    from conftest import forecast_tree as make_forecast
    from conftest import gridify, make_merged_point, make_point, node
    from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

    root = TensorIndexTree()
    for step in (0, 6, 12):
        factory = make_merged_point if layout in ("merged", "bulk") else make_point
        branch = make_forecast([(48.0, 11.0, [1.0, 2.0])], step=(step,), point_factory=factory)
        child = branch.children.pop()
        members = node("number", (0, 1))
        branch.add_child(members)
        members.add_child(child)
        if layout == "bulk":
            branch = bulkify(branch)
        elif layout == "grid":
            branch = gridify(branch)
        if step == 6:
            for leaf in all_nodes(branch):
                if not leaf.children:
                    leaf.result = []
        for child in list(branch.children):
            root.add_child(child)
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope(root)
    coverages = _series(covjson)
    assert len(coverages) == 2
    for c in coverages:
        assert c["domain"]["axes"]["t"]["values"] == [valid(D1, s) for s in (0, 6, 12)]
        assert c["ranges"]["2t"]["values"][1] is None
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert np.isnan(ds["2t"].isel(step=1)).all()


@pytest.mark.parametrize("feature", FEATURES)
def test_wholly_absent_member_is_omitted(feature):
    tree = separate_tree((H1,), TIMES[:1], steps=(0, 6), numbers=(0, 1), missing={(0, 0), (0, 6)})
    coverages = _series(Covjsonkit().encode("CoverageCollection", feature).from_polytope_reforecast(tree))
    assert [c["mars:metadata"]["number"] for c in coverages] == [1]


@pytest.mark.parametrize("identical", [False, True])
def test_unlabelled_overlap_has_occurrence_area_ids(identical):
    from test_decoder_stack_labels import labelled_polygons

    decoder = Covjsonkit().decode(labelled_polygons(labelled=False, identical=identical))
    ds = decoder.to_xarray()
    counts = (4, 4) if identical else (3, 2)
    assert ds.area_id.values.tolist() == [0] * counts[0] + [1] * counts[1]
    expected = (
        [[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], [11.0, 12.0, 13.0, 14.0, 11.0, 12.0, 13.0, 14.0]]
        if identical
        else [[1.0, 2.0, 3.0, 3.0, 4.0], [11.0, 12.0, 13.0, 13.0, 14.0]]
    )
    np.testing.assert_array_equal(ds["2t"].values, expected)
    assert ds.longitude.values.tolist().count(11.5) == 2
    assert "label" not in ds.coords
    assert len(decoder.to_field_dicts()) == 2
    assert len(decoder.to_xarray(legacy=True)) == 2


@pytest.mark.parametrize("feature", FEATURES)
def test_no_selected_spatial_cells_is_empty(feature):
    from conftest import forecast_tree as empty_tree

    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope(empty_tree([]))
    assert covjson["domainType"] == "MultiPointSeries"
    assert covjson["coverages"] == [] and covjson["parameters"] == {}


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("levels", [None, (850, 500)])
def test_optional_earthkit_fieldlist_matches_fields(feature, levels):
    pytest.importorskip("earthkit.data")
    tree = forecast_tree([D1], params=("167", "130"), steps=(0, 6), numbers=(0, 1), levels=levels)
    decoder = Covjsonkit().decode(Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree))
    fields = decoder.to_field_dicts()
    fieldlist = decoder.to_fieldlist()
    assert len(fieldlist) == len(fields) == 8 * len(levels or [0])
    for field, earthkit_field in zip(fields, fieldlist):
        np.testing.assert_allclose(field["values"], earthkit_field.to_numpy().ravel())


@pytest.mark.parametrize("feature", FEATURES)
def test_class_ce_hindcast_reference_members_levels_values(feature):
    tree = separate_tree((H1, H2), TIMES, steps=(0, 6), params=("167", "130"), numbers=(0, 1), levels=(850, 500))
    for node in all_nodes(tree):
        if getattr(getattr(node, "axis", None), "name", None) == "stream":
            node.values = ("enfh",)
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope_reforecast(tree)
    coverages = _series(covjson)
    assert len(coverages) == 8
    assert [(c["mars:metadata"]["Forecast date"], c["mars:metadata"]["number"]) for c in coverages] == [
        (valid(hdate, hour), member) for hdate in (H1, H2) for hour in (0, 12) for member in (0, 1)
    ]
    for hi in range(2):
        for ti, hour in enumerate((0, 12)):
            for ni in range(2):
                c = coverages[hi * 4 + ti * 2 + ni]
                assert c["domain"]["axes"]["t"]["values"] == [valid((H1, H2)[hi], hour + s) for s in (0, 6)]
                assert "hdate" not in c["mars:metadata"] and "time" not in c["mars:metadata"]
                assert c["ranges"]["2t"]["values"] == [
                    value(pi, hi, li, ni, 0, si, ti) for si in range(2) for li in range(2) for pi in range(2)
                ]
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert dict(ds.sizes) == {"forecast_reference_time": 4, "step": 2, "number": 2, "levelist": 2, "points": 2}


@pytest.mark.parametrize("labelled", [False, True])
def test_mapped_point_mps_duplicate_keeps_guard(labelled):
    from copy import deepcopy

    from test_decoder_stack_labels import mapped_surface

    covjson = mapped_surface(labelled=labelled)
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert "area_id" not in ds.coords
    covjson["coverages"].append(deepcopy(covjson["coverages"][0]))
    decoder = Covjsonkit().decode(covjson)
    with pytest.raises(ValueError, match="genuine duplicate"):
        decoder.to_xarray()
    with pytest.raises(ValueError, match="genuine duplicate"):
        decoder.to_field_dicts()


def test_untagged_direct_api_point_mps_uses_area_convention():
    from copy import deepcopy

    covjson = (
        Covjsonkit().encode("CoverageCollection", "MultiPointSeries").from_polytope(forecast_tree([D1], steps=(0, 6)))
    )
    assert "mars:pointCompositeIndices" not in covjson["coverages"][0]
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert ds.area_id.values.tolist() == [0, 0]
    covjson["coverages"].append(deepcopy(covjson["coverages"][0]))
    repeated = Covjsonkit().decode(covjson).to_xarray()
    assert repeated.area_id.values.tolist() == [0, 0, 1, 1]
    np.testing.assert_array_equal(repeated["2t"].values[:, :2], repeated["2t"].values[:, 2:])


def test_labelled_area_duplicate_keeps_guard():
    from copy import deepcopy

    from test_decoder_stack_labels import labelled_polygons

    covjson = labelled_polygons()
    covjson["coverages"].append(deepcopy(covjson["coverages"][0]))
    with pytest.raises(ValueError, match="genuine duplicate"):
        Covjsonkit().decode(covjson).to_xarray()


@pytest.mark.parametrize("labelled", [False, True])
def test_area_ids_shared_across_runs_members_and_levels(labelled):
    tree = forecast_tree([D1, D2], steps=(0, 6), numbers=(0, 1), levels=(850, 500))
    for leaf in all_nodes(tree):
        if getattr(getattr(leaf, "axis", None), "name", None) == "longitude":
            leaf.tags.add((0, "P" if labelled else None))
            if leaf.values[0] == 11.0:
                leaf.tags.add((1, "Q" if labelled else None))
    covjson = Covjsonkit().encode("CoverageCollection", "polygon").from_polytope(tree)
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert ds.area_id.values.tolist() == (["P", "P", "Q"] if labelled else [0, 0, 1])
    assert dict(ds.sizes) == {"forecast_reference_time": 2, "step": 2, "number": 2, "levelist": 2, "points": 3}
    np.testing.assert_array_equal(ds["2t"].isel(points=0).values, ds["2t"].isel(points=2).values)

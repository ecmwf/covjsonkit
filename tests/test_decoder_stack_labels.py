"""The §9 decoder consumes the actual §3/§4 encoder stack, not hand-labelled fixtures."""

from copy import deepcopy

import numpy as np
import pytest
from area_helpers import TAGS, area_tree
from conftest import chain, forecast_tree, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree
from test_encoder_labels import tagged, vp_tree
from test_encoder_no_data_points import make_null_point

from covjsonkit.api import Covjsonkit


def mapped_surface(labelled=True):
    labels = ["Missing", "West", "Duplicate"] if labelled else [None] * 3
    tags = {(48.0, 11.0): [(1, labels[1]), (2, labels[2])], (50.0, 12.0): [(0, labels[0])]}
    tree = forecast_tree(
        [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [None, None])],
        step=(0, 6),
        point_factory=tagged(make_null_point, tags),
    )
    return Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope(tree)


def mapped_levels():
    tree = chain(
        TensorIndexTree(),
        node("class", ("od",)),
        node("date", (np.datetime64("2025-01-01T00:00:00"),)),
        node("levtype", ("pl",)),
        node("levelist", (850, 500)),
        node("number", (0, 1)),
        node("param", ("130",)),
        node("step", (0, 6)),
        node("stream", ("enfo",)),
        node("type", ("pf",)),
    )
    factory = tagged(make_null_point, {(48.0, 11.0): [(1, "West"), (2, "Duplicate")], (50.0, 12.0): [(0, "Missing")]})
    parent = tip(tree)
    parent.add_child(factory(48.0, 11.0, list(range(1, 9))))
    parent.add_child(factory(50.0, 12.0, [None] * 8))
    return Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope(tree)


def labelled_points(feature="position", labelled=True):
    labels = ["Missing", "West", "Duplicate"] if labelled else [None] * 3
    factory = tagged(make_null_point, {(48.0, 11.0): [(1, labels[1]), (2, labels[2])], (50.0, 12.0): [(0, labels[0])]})
    points = [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [None, None])]
    tree = (
        vp_tree(points, factory)
        if feature == "verticalprofile"
        else forecast_tree(points, step=(0, 6), point_factory=factory)
    )
    return Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)


def labelled_polygons(labelled=True, identical=False):
    if identical:
        tags = {row: {(0, None), (1, None)} for row in ("row48", "row49", "row50")}
    elif labelled:
        tags = TAGS
    else:
        tags = {"row48": {(0, None)}, "row49": {(0, None), (1, None)}, "row50": {(1, None)}}
    return Covjsonkit().encode("CoverageCollection", "polygon").from_polytope(area_tree(tags, step=(0, 6)))


@pytest.mark.parametrize("labelled", [True, False])
@pytest.mark.parametrize(
    "time_dims", ["auto", "forecast", "valid_time", ["valid_time"], ["step", "forecast_reference_time"]]
)
def test_default_mapped_surface_preserves_all_requests(labelled, time_dims):
    covjson = mapped_surface(labelled)
    ds = Covjsonkit().decode(covjson).to_xarray(time_dims=time_dims)
    time_name = "valid_time" if time_dims in ("valid_time", ["valid_time"]) else "step"
    assert dict(ds.sizes) == {time_name: 2, "points": 3}
    assert ds["2t"].dims == (time_name, "points")
    assert ds.longitude.values.tolist() == [12.0, 11.0, 11.0]
    np.testing.assert_allclose(ds["2t"].values, [[np.nan, 1.0, 1.0], [np.nan, 2.0, 2.0]], equal_nan=True)
    assert "number" not in ds.coords and "levelist" not in ds.coords
    if labelled:
        assert ds.label.values.tolist() == ["Missing", "West", "Duplicate"]
    else:
        assert "label" not in ds.coords
    if time_name == "step":
        assert ds.forecast_reference_time.ndim == 0
        np.testing.assert_array_equal(ds.step.values, np.array([0, 6], dtype="timedelta64[h]"))


def test_multilevel_mapped_members_are_shared_request_slots():
    decoder = Covjsonkit().decode(mapped_levels())
    ds = decoder.to_xarray()
    assert dict(ds.sizes) == {"step": 2, "number": 2, "levelist": 2, "points": 3}
    assert ds["t"].dims == ("step", "number", "levelist", "points")
    assert ds.levelist.values.tolist() == [500, 850]
    assert ds.label.values.tolist() == ["Missing", "West", "Duplicate"]
    assert np.isnan(ds["t"].isel(points=0)).all()
    np.testing.assert_array_equal(ds["t"].isel(points=1), ds["t"].isel(points=2))
    np.testing.assert_array_equal(
        ds["t"].sel(levelist=[850, 500]).isel(points=1).values, [[[1, 5], [3, 7]], [[2, 6], [4, 8]]]
    )
    fields = decoder.to_field_dicts()
    assert len(fields) == 8
    for field in fields:
        assert field["geography"]["longitudes"].tolist() == [12.0, 11.0, 11.0]
        assert np.isnan(field["values"][0]) and field["values"][1] == field["values"][2]


@pytest.mark.parametrize("feature", ["position", "verticalprofile"])
@pytest.mark.parametrize("labelled", [True, False])
def test_point_coverages_keep_label_or_unlabelled_occurrences(feature, labelled):
    ds = Covjsonkit().decode(labelled_points(feature, labelled)).to_xarray()
    assert ds.sizes["points"] == 3
    assert ds.longitude.values.tolist() == [12.0, 11.0, 11.0]
    variable = next(iter(ds.data_vars.values()))
    assert np.isnan(variable.isel(points=0)).all()
    np.testing.assert_array_equal(variable.isel(points=1), variable.isel(points=2))
    if labelled:
        assert ds.label.values.tolist() == ["Missing", "West", "Duplicate"]
    else:
        assert "label" not in ds.coords


@pytest.mark.parametrize("labelled,identical", [(True, False), (False, False), (False, True)])
def test_polygon_tags_give_one_unlabelled_area(labelled, identical):
    """Area features take no labels: tags are ignored, the decoder gives one area without label or area_id."""
    covjson = labelled_polygons(labelled, identical)
    assert all("label" not in c["mars:metadata"] for c in covjson["coverages"])
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert ds.sizes["points"] == 4
    assert "label" not in ds.coords and "area_id" not in ds.coords
    assert ds.longitude.values.tolist().count(11.5) == 1


def separate_polygons(area_a, area_b):
    """The encoded polygon output (one coverage per step) read as two areas of one request.

    The encoders write one area per coverage set; the case of several areas (other producers, older
    output) is built by hand: area A lists the grid points ``area_a`` (indices of the four of
    ``area_tree``), area B lists ``area_b`` with its values shifted by 1000. Neither area has a label.
    """
    covjson = labelled_polygons(False)
    areas = []
    for indices, offset in ((area_a, 0.0), (area_b, 1000.0)):
        for coverage in deepcopy(covjson["coverages"]):
            axes = coverage["domain"]["axes"]["composite"]
            axes["values"] = [axes["values"][i] for i in indices]
            for rng in coverage["ranges"].values():
                rng["values"] = [rng["values"][i] + offset for i in indices]
                rng["shape"] = [len(indices)]
            areas.append(coverage)
    covjson["coverages"] = areas
    return covjson


@pytest.mark.parametrize(
    "area_a,area_b",
    [((0, 1, 2), (2, 3)), ((0, 1, 2, 3), (0, 1, 2, 3))],
    ids=["overlapping", "identical"],
)
def test_default_decoder_keeps_unlabelled_areas_apart(area_a, area_b):
    """Overlapping or identical unlabelled areas keep their own points; values stay with their area."""
    base = labelled_polygons(False)
    assert len(base["coverages"]) == 2  # steps 0 and 6
    covjson = separate_polygons(area_a, area_b)
    assert len(covjson["coverages"]) == 4
    assert all("label" not in c["mars:metadata"] for c in covjson["coverages"])
    composite = base["coverages"][0]["domain"]["axes"]["composite"]
    assert composite["coordinates"][:2] == ["x", "y"]
    lons = [v[0] for v in composite["values"]]
    lats = [v[1] for v in composite["values"]]
    cells = [next(iter(c["ranges"].values()))["values"] for c in base["coverages"]]  # [step][cell]

    decoder = Covjsonkit().decode(covjson)
    ds = decoder.to_xarray()
    assert "area_id" not in ds.coords and "area_id" not in ds.variables and "label" not in ds.coords
    assert ds.sizes["points"] == len(area_a) + len(area_b)
    assert ds.latitude.values.tolist() == [lats[i] for i in area_a + area_b]
    assert ds.longitude.values.tolist() == [lons[i] for i in area_a + area_b]
    values = next(iter(ds.data_vars.values()))
    assert values.dims == ("step", "points")
    for row in range(2):
        expected = [cells[row][i] for i in area_a] + [cells[row][i] + 1000.0 for i in area_b]
        assert values.values[row].tolist() == expected
    fields = decoder.to_field_dicts()
    assert len(fields) == 2
    for field, row in zip(fields, range(2)):
        expected = [cells[row][i] for i in area_a] + [cells[row][i] + 1000.0 for i in area_b]
        assert field["values"].tolist() == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_default_decoder_identical_areas_with_an_absent_range(reverse):
    """The second of two identical unlabelled areas lacks a parameter: still two areas, NaN where absent."""
    covjson = separate_polygons((0, 1, 2, 3), (0, 1, 2, 3))
    name = next(iter(covjson["parameters"]))
    covjson["parameters"]["tp"] = deepcopy(covjson["parameters"][name])
    area_a, area_b = covjson["coverages"][:2], covjson["coverages"][2:]
    for coverage in area_a:  # area A also has "tp" (listed before the other range), area B does not
        rng = deepcopy(coverage["ranges"][name])
        rng["values"] = [v + 500.0 for v in rng["values"]]
        coverage["ranges"] = {"tp": rng, **coverage["ranges"]}
    covjson["coverages"] = area_b + area_a if reverse else area_a + area_b
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert ds.sizes["points"] == 8 and "area_id" not in ds.coords
    two_t, tp = ds[name].values, ds["tp"].values
    for row in range(2):
        a_values, b_values = two_t[row][:4].tolist(), two_t[row][4:].tolist()
        if reverse:
            a_values, b_values = b_values, a_values
        assert b_values == [v + 1000.0 for v in a_values]  # B carries the +1000 shift
        a_tp, b_tp = (tp[row][4:], tp[row][:4]) if reverse else (tp[row][:4], tp[row][4:])
        assert a_tp.tolist() == [v + 500.0 for v in a_values]
        assert np.isnan(b_tp).all()


def test_label_types_are_not_coerced_to_identical_strings():
    covjson = mapped_surface()
    covjson["coverages"][0]["mars:pointLabels"] = ["Missing", 0, "0"]
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert ds.label.values.tolist() == ["Missing", 0, "0"]
    assert type(ds.label.values[1]) is int and type(ds.label.values[2]) is str


def test_single_pointseries_integer_label():
    factory = tagged(make_null_point, {(48.0, 11.0): [(0, 42)]})
    tree = forecast_tree([(48.0, 11.0, [1.0])], point_factory=factory)
    covjson = Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope(tree)
    assert covjson["domainType"] == "PointSeries"
    ds = Covjsonkit().decode(covjson).to_xarray()
    assert dict(ds.sizes) == {"points": 1} and ds.label.values.tolist() == [42]


@pytest.mark.parametrize("builder", [mapped_surface, mapped_levels, labelled_points, labelled_polygons])
def test_fields_and_earthkit_round_trip_keep_requested_values(builder):
    ekd = pytest.importorskip("earthkit.data")
    from test_decoder_dataset import _records

    decoder = Covjsonkit().decode(builder())
    fields = decoder.to_field_dicts()
    direct = decoder.to_fieldlist()
    ds = decoder.to_xarray()
    wrapped = ekd.from_object(ds).to_fieldlist()
    assert len(direct) == len(wrapped) == len(fields)
    for field, from_dict in zip(fields, direct):
        np.testing.assert_allclose(from_dict.to_numpy().ravel(), field["values"], equal_nan=True)
    args = ("levelist" in ds.coords, "number" in ds.coords, "step" in ds.coords)
    a, b = _records(direct, *args), _records(wrapped, *args)
    assert set(a) == set(b)
    for key in a:
        for values_a, values_b in zip(a[key][:3], b[key][:3]):
            np.testing.assert_allclose(values_a, values_b, equal_nan=True)


@pytest.mark.parametrize("mapping", [[-1], [2], [True], [[0]], "0", None])
def test_bad_surface_mapping_is_rejected(mapping):
    covjson = mapped_surface()
    covjson["coverages"][0]["mars:pointCompositeIndices"] = mapping
    covjson["coverages"][0].pop("mars:pointLabels")
    with pytest.raises(ValueError, match="mapping|CompositeIndices"):
        Covjsonkit().decode(covjson).to_xarray()


def test_bad_label_count_and_list_z_mapping_are_rejected():
    covjson = mapped_levels()
    covjson["coverages"][0]["mars:pointLabels"] = ["only-one"]
    with pytest.raises(ValueError, match="one entry per requested point"):
        Covjsonkit().decode(covjson).to_field_dicts()
    covjson = mapped_levels()
    covjson["coverages"][0]["mars:pointCompositeIndices"][0] = [2]
    with pytest.raises(ValueError, match="valid horizontal position"):
        Covjsonkit().decode(covjson).to_xarray()


def test_decoding_does_not_mutate_mapping():
    covjson = mapped_surface()
    original = deepcopy(covjson)
    decoder = Covjsonkit().decode(covjson)
    decoder.to_xarray()
    decoder.to_xarray(legacy=True)
    decoder.to_field_dicts()
    assert covjson == original


def test_change_guide_section9_examples_and_legacy_members():
    from test_decoder_fields import forecast

    points = [(48.0, 11.0, [264.9, 263.8, 265.9, 264.8]), (50.0, 12.0, [274.9, 273.8, 275.9, 274.8])]
    tree = forecast(points, numbers=(0, 1), stream="enfo", type_="pf")
    decoder = Covjsonkit().decode(Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope(tree))
    ds = decoder.to_xarray()
    assert ds["2t"].dims == ("step", "number", "points")
    assert dict(ds.sizes) == {"step": 2, "number": 2, "points": 2}
    assert ds.latitude.values.tolist() == [48.0, 50.0]
    assert ds.longitude.values.tolist() == [11.0, 12.0]
    assert ds.number.values.tolist() == [0, 1]
    assert ds.forecast_reference_time.values == np.datetime64("2025-01-01T00:00:00")
    np.testing.assert_allclose(ds["2t"].values, [[[264.9, 274.9], [265.9, 275.9]], [[263.8, 273.8], [264.8, 274.8]]])
    valid = decoder.to_xarray(time_dims="valid_time")
    assert valid["2t"].dims == ("valid_time", "number", "points")
    np.testing.assert_array_equal(valid.valid_time.values, ds.valid_time.values)
    assert valid.forecast_reference_time.dims == ("valid_time",)
    legacy = decoder.to_xarray(legacy=True)
    assert isinstance(legacy, list) and len(legacy) == 2
    assert [dataset.attrs["number"] for dataset in legacy] == [0, 1]
    assert all(dict(dataset.sizes) == {"t": 2, "points": 2} for dataset in legacy)


def test_unknown_run_mapping_uses_valid_time_and_forced_forecast_raises():
    covjson = mapped_surface()
    for coverage in covjson["coverages"]:
        coverage["mars:metadata"].update({"class": "ce", "stream": "efcl"})
        # EFCL ignores even a present Forecast date.
    decoder = Covjsonkit().decode(covjson)
    ds = decoder.to_xarray()
    assert dict(ds.sizes) == {"valid_time": 2, "points": 3}
    assert "forecast_reference_time" not in ds.coords and "step" not in ds.coords
    assert all("base_datetime" not in field["time"] for field in decoder.to_field_dicts())
    with pytest.raises(ValueError, match="unknown|known"):
        decoder.to_xarray(time_dims="forecast")


def test_earthkit_coveragejson_reader_matches_direct_decoder(tmp_path):
    import orjson
    import xarray as xr

    ekd = pytest.importorskip("earthkit.data")
    covjson = mapped_surface()
    path = tmp_path / "mapped.covjson"
    path.write_bytes(orjson.dumps(covjson, option=orjson.OPT_SERIALIZE_NUMPY))
    via_reader = ekd.from_source("file", path).to_xarray()
    xr.testing.assert_identical(via_reader, Covjsonkit().decode(covjson).to_xarray())


@pytest.mark.parametrize("mapping", [[-1], [2], [True], [[0, 1]], [0.5]])
def test_bad_horizontal_mapping_with_levels_is_rejected(mapping):
    covjson = mapped_levels()
    covjson["coverages"][0]["mars:pointCompositeIndices"] = mapping
    covjson["coverages"][0].pop("mars:pointLabels")
    with pytest.raises(ValueError, match="valid horizontal position"):
        Covjsonkit().decode(covjson).to_xarray()


@pytest.mark.parametrize("sparse", [False, True])
def test_mapped_composite_requires_point_major_shared_levels(sparse):
    covjson = mapped_levels()
    coverage = covjson["coverages"][0]
    cells = coverage["domain"]["axes"]["composite"]["values"]
    # Keep ranges aligned while making the domain sparse or level-major.
    indices = [0, 1, 2] if sparse else [0, 2, 1, 3]
    coverage["domain"]["axes"]["composite"]["values"] = [cells[i] for i in indices]
    for rng in coverage["ranges"].values():
        rows = np.array(rng["values"], dtype=object).reshape(rng["shape"])
        rng["values"] = rows[:, indices].ravel().tolist()
        rng["shape"][1] = len(indices)
    with pytest.raises(ValueError, match="point-major.*same levels"):
        Covjsonkit().decode(covjson).to_xarray()

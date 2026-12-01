"""Public API of the decoders after the xarray refactor (task T3).

``Covjsonkit().decode(...)`` returns a decoder whose

* ``to_xarray()`` is the canonical Dataset (``legacy=False``), ``to_xarray(legacy=True)`` today's output;
* ``to_field_dicts()`` / ``to_fieldlist()`` give earthkit "list-of-dicts" fields / a FieldList.

The generic builders (``build_fields`` / ``build_dataset``) are tested in ``test_decoder_fields`` and
``test_decoder_dataset``; here every wired decoder is checked through the public API on encoder output.
Trajectories (Path) are out of scope and keep the legacy output.
"""

import copy
import json
import os
import sys

import numpy as np
import pytest
import xarray as xr
from conftest import forecast_tree
from test_decoder_dataset import (
    DAY,
    case_collision_fallback,
    case_efcl,
    case_grid,
    case_mps_levels_members,
    case_pointseries,
    case_vertical_profile,
    dt64,
)
from test_decoder_fields import encode, forecast

from covjsonkit.api import Covjsonkit
from covjsonkit.decoder import (
    BoundingBox,
    Circle,
    Frame,
    Grid,
    Path,
    Position,
    Shapefile,
    TimeSeries,
    VerticalProfile,
    Wkt,
)
from covjsonkit.decoder.dataset import build_dataset
from covjsonkit.decoder.fields import build_fields

POINTS = [(48.0, 11.0, [264.9, 263.8]), (50.0, 13.0, [265.1, 264.2])]
T0 = np.datetime64("2025-01-01T00:00:00")
T6 = np.datetime64("2025-01-01T06:00:00")


def decode(covjson, domain_type=None):
    """Decode through the public API, optionally re-labelling the domainType (selects the decoder)."""
    if domain_type is not None:
        covjson = {**copy.deepcopy(covjson), "domainType": domain_type}
    return Covjsonkit().decode(covjson)


def area_covjson():
    """Two points, two steps, from the BoundingBox encoder (its composite is read by every area decoder)."""
    return encode("BoundingBox", forecast_tree(POINTS, step=(0, 6)))


def point_covjson():
    return encode("PointSeries", forecast_tree(POINTS[:1], step=(0, 6)))


# (id, covjson builder, domainType override, decoder class, legacy dims)
FEATURES = [
    ("pointseries", case_pointseries, None, TimeSeries.TimeSeries),
    ("multipointseries", case_mps_levels_members, None, TimeSeries.TimeSeries),
    ("position", point_covjson, "position", Position.Position),
    ("verticalprofile", case_vertical_profile, None, VerticalProfile.VerticalProfile),
    ("boundingbox", area_covjson, None, BoundingBox.BoundingBox),
    ("circle", area_covjson, "circle", Circle.Circle),
    ("frame", area_covjson, "frame", Frame.Frame),
    ("wkt", area_covjson, "polygon", Wkt.Wkt),
    ("shapefile", area_covjson, "shapefile", Shapefile.Shapefile),
    ("grid", case_grid, None, Grid.Grid),
]
POINT_DIM_FEATURES = [f for f in FEATURES if f[0] != "grid"]
LEGACY_DIMS = {
    "pointseries": {"latitude", "longitude", "number", "datetime", "t"},
    "multipointseries": {"points", "levelist", "t"},  # a list: one Dataset per member
    "position": {"latitude", "longitude", "number", "datetime", "t"},
    "verticalprofile": {"latitude", "longitude", "number", "datetime", "time", "levelist"},
    "boundingbox": {"datetimes", "number", "steps", "points"},
    "circle": {"datetimes", "number", "steps", "points"},
    "frame": {"time", "points"},
    "wkt": {"time", "points"},
    "shapefile": {"time", "points"},
    "grid": {"datetimes", "number", "steps", "levelist", "latitude", "longitude"},
}
ids = [f[0] for f in FEATURES]


def as_list(result):
    """Legacy ``to_xarray`` returns a list of Datasets (one per member) for some multi-member inputs."""
    return result if isinstance(result, list) else [result]


def assert_legacy_identical(a, b):
    a, b = as_list(a), as_list(b)
    assert len(a) == len(b)
    for left, right in zip(a, b):
        xr.testing.assert_identical(left, right)


@pytest.fixture(params=FEATURES, ids=ids)
def feature(request):
    name, build, domain_type, cls = request.param
    covjson = build()
    if domain_type is not None:
        covjson = {**covjson, "domainType": domain_type}
    return name, Covjsonkit().decode(covjson), cls, covjson, domain_type


class TestDefaultIsCanonical:
    def test_decoder_class(self, feature):
        _, decoder, cls, _, _ = feature
        assert type(decoder) is cls

    def test_default_returns_the_canonical_dataset(self, feature):
        name, decoder, _, covjson, domain_type = feature
        ds = decoder.to_xarray()
        assert isinstance(ds, xr.Dataset)
        assert ds.sizes["valid_time"] >= 1
        assert "datetime" not in ds.dims and "datetimes" not in ds.dims and "steps" not in ds.dims
        expected = build_dataset(build_fields(covjson))
        xr.testing.assert_identical(ds, expected)
        if name == "grid":
            assert {"latitude", "longitude"} <= set(ds.dims) and "points" not in ds.dims
        else:
            assert "points" in ds.dims
            assert ds["latitude"].dims == ("points",) and ds["longitude"].dims == ("points",)

    def test_legacy_returns_the_old_layout(self, feature):
        name, decoder, _, _, _ = feature
        legacy = decoder.to_xarray(legacy=True)
        for ds in as_list(legacy):
            assert set(ds.dims) == LEGACY_DIMS[name]
            assert "valid_time" not in ds.dims

    def test_calls_are_repeatable_and_independent(self, feature):
        name, decoder, _, _, _ = feature
        first = decoder.to_xarray()
        fields = decoder.to_field_dicts()
        second = decoder.to_xarray()
        xr.testing.assert_identical(first, second)
        legacy_before = decoder.to_xarray(legacy=True)
        decoder.to_xarray()
        assert_legacy_identical(legacy_before, decoder.to_xarray(legacy=True))
        assert len(decoder.to_field_dicts()) == len(fields)

    def test_time_dims_is_ignored_by_legacy(self, feature):
        name, decoder, _, _, _ = feature
        assert_legacy_identical(decoder.to_xarray(legacy=True), decoder.to_xarray(time_dims="nonsense", legacy=True))


class TestValues:
    """Exact values and coordinates of the new layout, per feature, from the encoder inputs."""

    def test_pointseries(self):
        ds = decode(case_pointseries()).to_xarray()
        assert dict(ds.sizes) == {"valid_time": 2, "points": 1}
        np.testing.assert_array_equal(ds["valid_time"].values, [T0, T6])
        assert ds["valid_time"].attrs["standard_name"] == "time"
        np.testing.assert_array_equal(ds["latitude"], [48.0])
        np.testing.assert_array_equal(ds["longitude"], [11.0])
        np.testing.assert_array_equal(ds["2t"].values, [[264.9], [263.8]])
        assert "number" not in ds.coords and "levelist" not in ds.coords

    def test_position(self):
        ds = decode(point_covjson(), "position").to_xarray()
        assert dict(ds.sizes) == {"valid_time": 2, "points": 1}
        np.testing.assert_array_equal(ds["2t"].values, [[264.9], [263.8]])

    def test_multipointseries_members_levels(self):
        ds = decode(case_mps_levels_members()).to_xarray()
        assert list(ds.sizes) == ["valid_time", "number", "levelist", "points"]
        assert dict(ds.sizes) == {"valid_time": 2, "number": 2, "levelist": 2, "points": 3}
        np.testing.assert_array_equal(ds["levelist"], [500, 850])
        np.testing.assert_array_equal(ds["latitude"], [48.0, 49.0, 50.0])
        # per point i: 100 * i + product(levelist (850, 500), number (0, 1), step (0, 6)) index
        np.testing.assert_array_equal(ds["t"].sel(valid_time=T0, number=0, levelist=850), [0, 100, 200])
        np.testing.assert_array_equal(ds["t"].sel(valid_time=T6, number=1, levelist=850), [3, 103, 203])
        np.testing.assert_array_equal(ds["t"].sel(valid_time=T0, number=1, levelist=500), [6, 106, 206])

    def test_verticalprofile(self):
        ds = decode(case_vertical_profile()).to_xarray()
        assert dict(ds.sizes) == {"valid_time": 1, "levelist": 3, "points": 1}
        np.testing.assert_array_equal(ds["levelist"], [500, 850, 1000])
        np.testing.assert_array_equal(ds["t"].values[0, :, 0], [250.3, 280.2, 290.1])
        assert ds["levelist"].attrs["standard_name"] == "air_pressure"

    @pytest.mark.parametrize("domain_type", [None, "circle", "frame", "polygon", "shapefile"])
    def test_area_features(self, domain_type):
        ds = decode(area_covjson(), domain_type).to_xarray()
        assert dict(ds.sizes) == {"valid_time": 2, "points": 2}
        np.testing.assert_array_equal(ds["latitude"], [48.0, 50.0])
        np.testing.assert_array_equal(ds["longitude"], [11.0, 13.0])
        np.testing.assert_array_equal(ds["2t"].values, [[264.9, 265.1], [263.8, 264.2]])

    def test_grid(self):
        ds = decode(case_grid()).to_xarray()
        assert dict(ds.sizes) == {"valid_time": 2, "latitude": 2, "longitude": 3}
        np.testing.assert_array_equal(ds["latitude"], [48.0, 50.0])
        np.testing.assert_array_equal(ds["longitude"], [11.0, 12.0, 13.0])
        # value of (lat, lon) is lat * 10 + lon (+ 0.5 at the second time)
        np.testing.assert_array_equal(ds["2t"].values[0], [[491, 492, 493], [511, 512, 513]])
        np.testing.assert_array_equal(ds["2t"].values[1], [[491.5, 492.5, 493.5], [511.5, 512.5, 513.5]])

    def test_efcl_reanalysis_uses_valid_time_only(self):
        ds = decode(case_efcl()).to_xarray()
        assert "valid_time" in ds.dims
        assert "forecast_reference_time" not in ds.coords


class TestTimeDims:
    def test_default_is_auto(self):
        decoder = decode(case_pointseries())
        xr.testing.assert_identical(decoder.to_xarray(), decoder.to_xarray(time_dims="auto"))
        assert "valid_time" in decoder.to_xarray().dims

    def test_explicit_reference_time_and_step(self):
        ds = decode(case_pointseries()).to_xarray(time_dims=["forecast_reference_time", "step"])
        assert list(ds.sizes)[:2] == ["forecast_reference_time", "step"]
        assert ds["valid_time"].dims == ("forecast_reference_time", "step")
        np.testing.assert_array_equal(ds["forecast_reference_time"].values, [DAY])
        np.testing.assert_array_equal(ds["step"].values, np.array([0, 6], dtype="timedelta64[h]"))
        assert ds["valid_time"].values[0, 1] == T6

    def test_explicit_valid_time(self):
        ds = decode(case_pointseries()).to_xarray(time_dims=["valid_time"])
        assert ds.sizes["valid_time"] == 2

    def test_auto_falls_back_on_valid_time_collisions(self):
        ds = decode(case_collision_fallback()).to_xarray()
        assert "forecast_reference_time" in ds.dims and "step" in ds.dims
        np.testing.assert_array_equal(ds["forecast_reference_time"].values, dt64("2025-01-01", "2025-01-02"))

    def test_explicit_valid_time_on_collisions_raises(self):
        with pytest.raises(ValueError):
            decode(case_collision_fallback()).to_xarray(time_dims=["valid_time"])

    def test_invalid_time_dims(self):
        with pytest.raises(ValueError, match="time_dims"):
            decode(case_pointseries()).to_xarray(time_dims="step")

    def test_same_as_build_dataset(self):
        covjson = case_collision_fallback()
        for time_dims in ("auto", ["forecast_reference_time", "step"]):
            xr.testing.assert_identical(
                decode(covjson).to_xarray(time_dims=time_dims),
                build_dataset(build_fields(covjson), time_dims=time_dims),
            )


class TestFieldDicts:
    def test_structure(self):
        fields = decode(case_mps_levels_members()).to_field_dicts()
        assert isinstance(fields, list) and len(fields) == 2 * 2 * 2  # steps x members x levels
        for field in fields:
            assert set(field) >= {"parameter", "time", "vertical", "ensemble", "geography", "values"}
            assert field["parameter"]["variable"] == "t"
            assert field["parameter"]["units"] == "K"
            assert field["vertical"]["level_type"] == "pressure"
            assert len(field["values"]) == 3
            np.testing.assert_array_equal(field["geography"]["latitudes"], [48.0, 49.0, 50.0])
            np.testing.assert_array_equal(field["geography"]["longitudes"], [11.0, 12.0, 13.0])
            assert "step" not in field["time"]
        keys = {(f["time"]["valid_datetime"], f["ensemble"]["member"], f["vertical"]["level"]) for f in fields}
        assert len(keys) == 8
        assert {k[1] for k in keys} == {0, 1} and {k[2] for k in keys} == {500, 850}

    def test_values(self):
        fields = decode(case_mps_levels_members()).to_field_dicts()
        (field,) = [
            f
            for f in fields
            if f["vertical"]["level"] == 500
            and f["ensemble"]["member"] == 1
            and f["time"]["valid_datetime"].isoformat() == "2025-01-01T06:00:00"
        ]
        np.testing.assert_array_equal(field["values"], [7, 107, 207])

    def test_surface_pointseries_has_no_level(self):
        (first, second) = decode(case_pointseries()).to_field_dicts()
        assert "level" not in first.get("vertical", {})
        # field dicts keep the encoder's member (number 0); only the Dataset drops it for non-ensemble data
        assert first["ensemble"]["member"] == 0
        assert first["values"][0] == 264.9 and second["values"][0] == 263.8

    def test_grid(self):
        fields = decode(case_grid()).to_field_dicts()
        assert len(fields) == 2
        assert len(fields[0]["values"]) == 6

    @pytest.mark.parametrize("name,build,domain_type,cls", POINT_DIM_FEATURES, ids=[f[0] for f in POINT_DIM_FEATURES])
    def test_every_wired_feature(self, name, build, domain_type, cls):
        fields = decode(build(), domain_type).to_field_dicts()
        assert fields and all("values" in f and "geography" in f for f in fields)


class TestFieldList:
    def test_field_count_and_metadata(self):
        pytest.importorskip("earthkit.data")
        fieldlist = decode(case_mps_levels_members()).to_fieldlist()
        assert len(fieldlist) == 8
        assert {f.get("parameter.variable") for f in fieldlist} == {"t"}
        assert {int(f.get("vertical.level")) for f in fieldlist} == {500, 850}
        assert {int(f.get("ensemble.member")) for f in fieldlist} == {0, 1}
        assert len({f.get("time.valid_datetime") for f in fieldlist}) == 2
        for f in fieldlist:
            assert f.to_numpy().shape == (3,)
            lat, lon = f.geography.latlons()
            np.testing.assert_array_equal(np.ravel(lat), [48.0, 49.0, 50.0])
            np.testing.assert_array_equal(np.ravel(lon), [11.0, 12.0, 13.0])

    def test_values(self):
        pytest.importorskip("earthkit.data")
        fieldlist = decode(case_pointseries()).to_fieldlist()
        assert len(fieldlist) == 2
        np.testing.assert_array_equal([f.to_numpy().item() for f in fieldlist], [264.9, 263.8])

    @pytest.mark.parametrize("name,build,domain_type,cls", FEATURES, ids=ids)
    def test_every_wired_feature(self, name, build, domain_type, cls):
        pytest.importorskip("earthkit.data")
        decoder = decode(build(), domain_type)
        assert len(decoder.to_fieldlist()) == len(decoder.to_field_dicts())

    def test_import_error_without_earthkit(self, monkeypatch):
        # a ``None`` entry makes ``import earthkit.data`` raise ImportError, as if it was not installed
        monkeypatch.setitem(sys.modules, "earthkit.data", None)
        decoder = decode(case_pointseries())
        with pytest.raises(
            ImportError, match=r"to_fieldlist requires earthkit-data: pip install covjsonkit\[earthkit\]"
        ):
            decoder.to_fieldlist()
        # the other outputs need no earthkit
        assert len(decoder.to_field_dicts()) == 2
        assert isinstance(decoder.to_xarray(), xr.Dataset)


class TestCoverageInput:
    """A single Coverage (not a collection) is wrapped into a collection by the base class."""

    def coverage(self, collection, domain_type):
        (cov,) = collection["coverages"]
        cov = copy.deepcopy(cov)
        cov["domain"]["domainType"] = domain_type
        cov["parameters"] = collection["parameters"]
        cov["referencing"] = collection["referencing"]
        return cov

    def test_pointseries_coverage(self):
        collection = case_pointseries()
        cov = self.coverage(collection, "PointSeries")
        decoder = Covjsonkit().decode(cov)
        assert type(decoder) is TimeSeries.TimeSeries
        assert decoder.covjson["type"] == "CoverageCollection"
        ds = decoder.to_xarray()
        xr.testing.assert_identical(ds, decode(collection).to_xarray())
        assert dict(ds.sizes) == {"valid_time": 2, "points": 1}
        assert len(decoder.to_field_dicts()) == 2

    def test_coverage_legacy(self):
        collection = case_pointseries()
        cov = self.coverage(collection, "PointSeries")
        assert_legacy_identical(
            Covjsonkit().decode(cov).to_xarray(legacy=True), decode(collection).to_xarray(legacy=True)
        )

    def test_coverage_fieldlist(self):
        pytest.importorskip("earthkit.data")
        cov = self.coverage(case_pointseries(), "PointSeries")
        assert len(Covjsonkit().decode(cov).to_fieldlist()) == 2


class TestPath:
    """Trajectories keep the legacy output for both flags and have no field dicts."""

    @pytest.fixture
    def decoder(self):
        path = os.path.join(os.path.dirname(__file__), "data/test_path_coverage.json")
        with open(path) as f:
            return Covjsonkit().decode(json.load(f))

    def test_decoder_class(self, decoder):
        assert type(decoder) is Path.Path

    def test_to_xarray_is_legacy_either_way(self, decoder):
        legacy = decoder.to_xarray(legacy=True)
        xr.testing.assert_identical(decoder.to_xarray(), legacy)
        xr.testing.assert_identical(decoder.to_xarray(time_dims=["valid_time"]), legacy)
        assert {"datetimes", "number", "steps", "points"} <= set(legacy.dims)
        assert "valid_time" not in legacy.dims

    def test_to_field_dicts_not_supported(self, decoder):
        with pytest.raises(NotImplementedError, match="Path"):
            decoder.to_field_dicts()

    def test_to_fieldlist_not_supported(self, decoder):
        with pytest.raises(NotImplementedError, match="Path"):
            decoder.to_fieldlist()


def test_forecast_helper_covers_a_member_axis():
    """Sanity check of the shared builder used above: members become a dim through the public API."""
    points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
    covjson = encode("MultiPointSeries", forecast(points, numbers=(0, 1), stream="enfo", type_="pf"))
    ds = decode(covjson).to_xarray()
    assert dict(ds.sizes) == {"valid_time": 2, "number": 2, "points": 2}

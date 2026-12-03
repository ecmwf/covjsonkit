"""Tests for ``covjsonkit.decoder.dataset.build_dataset`` (task T2 of the xarray refactor).

Cases are built by running the EXISTING encoders (helpers shared with ``test_decoder_fields``). Hand-written
CoverageJSON is used only where no encoder produces the case (overlapping areas, labels, collisions with
several runs, null cells). Every encoder case is also run through BOTH earthkit routes:

* ``ekd.from_source("list-of-dicts", fieldset.fields)``;
* ``ekd.from_object(build_dataset(fieldset)).to_fieldlist()``;

and the two FieldLists must agree field by field.
"""

import datetime as _dt

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import chain, make_point, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree
from test_decoder_fields import (
    DAY,
    HDATES,
    META,
    NAN,
    T0,
    T00,
    T6,
    T12,
    XY2,
    collection,
    efas_tree,
    encode,
    forecast,
    forecast_separate_datetime_tree,
    forecast_tree,
    hand_cov,
    ndarray,
    reforecast_separate_datetime_tree,
    two_run_pointseries,
)

from covjsonkit.decoder.dataset import build_dataset
from covjsonkit.decoder.fields import build_fields

H = np.timedelta64(1, "h")


def dt64(*texts):
    return np.array(texts, dtype="datetime64[ns]")


def td64_h(*hours):
    return np.array(hours, dtype="timedelta64[h]").astype("timedelta64[ns]")


def ds_of(covjson, **kwargs):
    """The Dataset of ``covjson`` in the ``valid_time`` layout unless ``time_dims`` is given.

    Most layout tests below describe the ``valid_time`` layout (the default is ``forecast_reference_time`` +
    ``step``, see ``TestForecastLayout``), so they ask for it explicitly; ``ds_default`` uses the default.
    """
    kwargs.setdefault("time_dims", "valid_time")
    return build_dataset(build_fields(covjson), **kwargs)


def ds_default(covjson, **kwargs):
    return build_dataset(build_fields(covjson), **kwargs)


def assert_dataset(ds, dims, sizes):
    assert list(ds.sizes) == list(dims)
    assert tuple(ds.sizes.values()) == tuple(sizes)


# --- encoder cases (shared by the layout tests and the earthkit tests) --------------------------------


def case_pointseries():
    return encode("PointSeries", forecast([(48.0, 11.0, [264.9, 263.8])]))


def case_mps_surface():
    return encode("MultiPointSeries", forecast([(48.0, 11.0, [264.9, 263.8]), (50.0, 12.0, [274.9, 273.8])]))


def case_mps_levels_members():
    """3 points x 2 levels x 2 members x 2 steps; per point: product(levelist, number, step)."""
    points = [(48.0 + i, 11.0 + i, [100.0 * i + k for k in range(8)]) for i in range(3)]
    return encode(
        "MultiPointSeries", forecast(points, levels=(850, 500), numbers=(0, 1), param="130", stream="enfo", type_="pf")
    )


def case_mps_levels():
    points = [(48.0 + i, 11.0 + i, [10.0 * i + k for k in (1, 2, 3, 4)]) for i in range(3)]
    return encode("MultiPointSeries", forecast(points, levels=(850, 500), param="130"))


def case_mps_members():
    points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
    return encode("MultiPointSeries", forecast(points, numbers=(0, 1), stream="enfo", type_="pf"))


def case_enfo_one_member():
    """Ensemble data with one member: number 10 (a scalar coordinate)."""
    points = [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [3.0, 4.0])]
    return encode("MultiPointSeries", forecast(points, numbers=(10,), stream="enfo", type_="pf"))


def case_pl_one_level():
    points = [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [3.0, 4.0])]
    return encode("MultiPointSeries", forecast(points, levels=(850,), param="130"))


def case_enfo_one_member_one_level():
    points = [(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [3.0, 4.0])]
    tree = forecast(points, levels=(850,), numbers=(10,), param="130", stream="enfo", type_="pf")
    return encode("MultiPointSeries", tree)


def case_efas_ensemble_one_member():
    """class=ce, stream=efas, type=cf (control forecast; member number 0): still an ensemble."""
    tree = forecast_separate_datetime_tree([(50.7, 7.1, [1.0, 2.0, 3.0])], T00, step=(6, 12, 18), anoffset=(18,))
    return encode("PointSeries", tree, "from_polytope_reforecast")


def forecast_levtype(levtype, points, levels, param="130"):
    """Like ``forecast`` (oper, fc) but with any ``levtype`` (the shared helper only builds ``pl``)."""
    axes = [
        node("class", ("od",)),
        node("date", (DAY,)),
        node("domain", ("g",)),
        node("expver", ("0001",)),
        node("levtype", (levtype,)),
        node("levelist", tuple(levels)),
        node("param", (param,)),
        node("step", (0, 6)),
        node("stream", ("oper",)),
        node("type", ("fc",)),
    ]
    tree = chain(TensorIndexTree(), *axes)
    parent = tip(tree)
    for lat, lon, values in points:
        parent.add_child(make_point(lat, lon, values))
    return tree


def levtype_case(levtype, levels=(1, 5)):
    """MPS, 2 points, ``levels`` of a ``levtype``; per point the values are product(levelist, step)."""
    n = len(levels) * 2
    points = [(48.0, 11.0, [float(k) for k in range(n)]), (50.0, 12.0, [10.0 + k for k in range(n)])]
    return lambda: encode("MultiPointSeries", forecast_levtype(levtype, points, levels))


def case_bbox_surface():
    return encode(
        "BoundingBox", forecast_tree([(48.0, 11.0, [264.9, 263.8]), (50.0, 13.0, [265.1, 264.2])], step=(0, 6))
    )


def case_bbox_levels():
    points = [(48.0 + i, 11.0 + i, [10.0 * i + k for k in (1, 2, 3, 4)]) for i in range(3)]
    return encode("BoundingBox", forecast(points, levels=(850, 500), param="130"))


def case_vertical_profile():
    tree = chain(
        TensorIndexTree(),
        node("class", ("od",)),
        node("date", (DAY,)),
        node("domain", ("g",)),
        node("expver", ("0001",)),
        node("levtype", ("pl",)),
        node("param", ("130",)),
        node("step", (0,)),
        node("stream", ("oper",)),
        node("type", ("an",)),
    )
    tip(tree).add_child(chain(node("levelist", (1000, 850, 500)), make_point(48.0, 11.0, [290.1, 280.2, 250.3])))
    return encode("VerticalProfile", tree)


def case_grid():
    points = [(lat, lon, [lat * 10 + lon, lat * 10 + lon + 0.5]) for lat in (48.0, 50.0) for lon in (11.0, 12.0, 13.0)]
    return encode("Grid", forecast(points, type_="an"))


def case_efas_anoffset():
    tree = forecast_separate_datetime_tree(
        [(50.7, 7.1, [1.0, 2.0, 3.0])], T00, step=(6, 12, 18), anoffset=(18,), type_="fu"
    )
    return encode("PointSeries", tree, "from_polytope_reforecast")


def case_efas_bbox():
    return encode("BoundingBox", efas_tree([(48.0, 11.0, [1.0]), (50.0, 12.0, [2.0])], step=(6,), anoffset=18))


def case_efcl():
    times = (np.timedelta64(0, "h"), np.timedelta64(12, "h"))
    branch = chain(
        node("anoffset", (18,)),
        node("hdate", HDATES),
        node("domain", ("g",)),
        node("expver", ("4321",)),
        node("levtype", ("sfc",)),
        node("param", ("167",)),
        node("step", (0,)),
        node("stream", ("efcl",)),
        node("time", times),
        node("type", ("sfo",)),
    )
    tip(branch).add_child(make_point(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]))
    tree = chain(TensorIndexTree(), node("class", ("ce",)), node("date", (np.datetime64("2024-03-01"),)), branch)
    return encode("PointSeries", tree, "from_polytope_reforecast")


def case_hindcast_pointseries():
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], HDATES, T12, step=(0, 6), stream="enfh"
    )
    return encode("PointSeries", tree, "from_polytope_reforecast")


def case_hindcast_mps():
    points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
    tree = reforecast_separate_datetime_tree(points, HDATES, T12, step=(0, 6), stream="enfh")
    return encode("MultiPointSeries", tree, "from_polytope_reforecast")


def case_collision_fallback():
    """Two dates whose valid times meet (date 1 + 24 h = date 2 + 0 h): one coverage per date."""
    tree = chain(TensorIndexTree(), node("class", ("od",)))
    cls = tip(tree)
    for date, values in ((DAY, [1.0, 2.0]), (DAY + np.timedelta64(1, "D"), [3.0, 4.0])):
        branch = chain(
            node("date", (date,)),
            node("domain", ("g",)),
            node("expver", ("0001",)),
            node("levtype", ("sfc",)),
            node("param", ("167",)),
            node("step", (0, 24)),
            node("stream", ("oper",)),
            node("type", ("fc",)),
        )
        tip(branch).add_child(make_point(48.0, 11.0, values))
        cls.add_child(branch)
    return encode("PointSeries", tree)


def run_cov(base, valids, points, values, meta=None):
    """Hand-written coverage of ONE run (``Forecast date`` ``base``): ``values`` laid out as (valid, point)."""
    entries = [[lon, lat] for lat, lon in points]
    rng = ndarray(list(values), ["t", "composite"], [len(valids), len(points)])
    return hand_cov({**META, "Forecast date": base, **(meta or {})}, list(valids), composite=(["x", "y"], entries),
                    ranges={"2t": rng})  # fmt: skip


RUN_A, RUN_B = "2025-01-01T00:00:00Z", "2025-01-02T00:00:00Z"
UNKNOWN_RUN = {"class": "ce", "stream": "efcl"}  # no run time, whatever "Forecast date" says


def case_single_run_single_step():
    """One run, one step (6 h): both time axes have a single value."""
    return encode("PointSeries", forecast([(48.0, 11.0, [264.9])], steps=(6,)))


def case_multi_run_shared_step():
    """Two runs, each with the same effective step (6 h): valid times 06:00 on two different days."""
    covs = [
        run_cov(RUN_A, ["2025-01-01T06:00:00Z"], [(48.0, 11.0)], [1.0]),
        run_cov(RUN_B, ["2025-01-02T06:00:00Z"], [(48.0, 11.0)], [2.0]),
    ]
    return collection(covs, domain_type="MultiPointSeries")


def case_sparse_runs():
    """Run A has steps 0 and 6 h, run B only 12 h: the frt x step product has NaN holes."""
    covs = [
        run_cov(RUN_A, ["2025-01-01T00:00:00Z", "2025-01-01T06:00:00Z"], [(48.0, 11.0)], [1.0, 2.0]),
        run_cov(RUN_B, ["2025-01-02T12:00:00Z"], [(48.0, 11.0)], [3.0]),
    ]
    return collection(covs, domain_type="MultiPointSeries")


def case_disjoint_runs_same_valid():
    """Two known runs, one valid time (2025-01-02T00), on different points: no collision."""
    t = ["2025-01-02T00:00:00Z"]
    covs = [
        run_cov(RUN_A, t, [(48.0, 11.0)], [1.0]),
        run_cov(RUN_B, t, [(50.0, 12.0)], [2.0]),
    ]
    return collection(covs, domain_type="MultiPointSeries")


def case_mixed_known_unknown_runs():
    """A known run and a run without run time (efcl), same valid time, different points: no collision."""
    t = ["2025-01-02T00:00:00Z"]
    covs = [
        run_cov(RUN_A, t, [(48.0, 11.0)], [1.0]),
        run_cov(RUN_B, t, [(50.0, 12.0)], [2.0], UNKNOWN_RUN),
    ]
    return collection(covs, domain_type="MultiPointSeries")


def case_overlapping_areas():
    """Hand-written (no encoder emits two different areas): the areas overlap on (lat 49, lon 12)."""
    area_a = [[11.0, 48.0], [12.0, 48.0], [12.0, 49.0]]
    area_b = [[12.0, 49.0], [13.0, 49.0], [13.0, 50.0]]
    coverages = []
    for member in (0, 1):
        for ti, t in enumerate((T0, T6)):
            for ai, area in enumerate((area_a, area_b)):
                if (member, ti, ai) == (1, 1, 0):
                    continue  # area A has no coverage for member 1 at the second time
                values = [1000.0 * member + 100.0 * ti + 10.0 * ai + j for j in range(3)]
                if (member, ti, ai) == (1, 1, 1):
                    values[1] = None  # and area B has a null in the middle
                coverages.append(
                    hand_cov(
                        {**META, "number": member}, [t], composite=(["x", "y"], area), ranges={"2t": ndarray(values)}
                    )
                )
    return collection(coverages)


def case_labels():
    """Hand-written: labels come from mars:metadata.label (the labels branch is not merged)."""
    cov = [
        hand_cov(
            {**META, "label": label},
            [T0, T6],
            x=[lon],
            y=[lat],
            ranges={"2t": ndarray(values, ["t"], [2])},
            domain_type="PointSeries",
        )
        for label, lat, lon, values in (("bonn", 50.7, 7.1, [1.0, 2.0]), ("reading", 51.4, -1.0, [3.0, 4.0]))
    ]
    return collection(cov, domain_type="PointSeries")


ENCODER_CASES = {
    "pointseries": case_pointseries,
    "mps_surface": case_mps_surface,
    "mps_levels": case_mps_levels,
    "mps_members": case_mps_members,
    "mps_levels_members": case_mps_levels_members,
    "enfo_one_member": case_enfo_one_member,
    "pl_one_level": case_pl_one_level,
    "enfo_one_member_one_level": case_enfo_one_member_one_level,
    "efas_ensemble_one_member": case_efas_ensemble_one_member,
    "bbox_surface": case_bbox_surface,
    "bbox_levels": case_bbox_levels,
    "vertical_profile": case_vertical_profile,
    "grid": case_grid,
    "efas_anoffset": case_efas_anoffset,
    "efas_bbox": case_efas_bbox,
    "efcl": case_efcl,
    "hindcast_pointseries": case_hindcast_pointseries,
    "hindcast_mps": case_hindcast_mps,
    "collision_fallback": case_collision_fallback,
}
LEVTYPES = {
    "ml": "hybrid",
    "hl": "height_above_ground_level",
    "pt": "potential_temperature",
    "pv": "potential_vorticity",
    "sol": "depth_below_ground_level",
}
for _levtype in LEVTYPES:
    ENCODER_CASES[f"levtype_{_levtype}"] = levtype_case(_levtype)
    ENCODER_CASES[f"levtype_{_levtype}_one_level"] = levtype_case(_levtype, levels=(3,))
ALL_CASES = {
    **ENCODER_CASES,
    "overlapping_areas": case_overlapping_areas,
    "labels": case_labels,
    "single_run_single_step": case_single_run_single_step,
    "multi_run_shared_step": case_multi_run_shared_step,
    "sparse_runs": case_sparse_runs,
    "disjoint_runs_same_valid": case_disjoint_runs_same_valid,
    "two_runs_collide_sparse": two_run_pointseries,
}


# --- layout: point features ----------------------------------------------------------------------------


class TestPointFeatures:
    def test_pointseries_single_point(self):
        ds = ds_of(case_pointseries())
        # the encoder writes number=0 on oper data: not an ensemble, so no `number` at all
        assert_dataset(ds, ["valid_time", "points"], [2, 1])
        assert list(ds.data_vars) == ["2t"]
        assert ds["2t"].dims == ("valid_time", "points")
        np.testing.assert_array_equal(ds["2t"].values, [[264.9], [263.8]])
        assert ds["2t"].attrs == {"units": "K", "long_name": "2 metre temperature"}
        np.testing.assert_array_equal(ds.valid_time.values, dt64("2025-01-01T00", "2025-01-01T06"))
        assert ds.valid_time.dtype == np.dtype("datetime64[ns]")
        assert ds.valid_time.attrs == {"standard_name": "time", "long_name": "valid_time"}
        assert "number" not in ds.coords and "number" not in ds.dims
        np.testing.assert_array_equal(ds.latitude.values, [48.0])
        np.testing.assert_array_equal(ds.longitude.values, [11.0])
        assert ds.latitude.dims == ("points",) and ds.longitude.dims == ("points",)
        assert ds.latitude.attrs["standard_name"] == "latitude" and ds.latitude.attrs["units"] == "degrees_north"
        assert ds.longitude.attrs["standard_name"] == "longitude" and ds.longitude.attrs["units"] == "degrees_east"
        assert "levelist" not in ds.coords and "label" not in ds.coords and "area_id" not in ds.coords
        assert "step" not in ds.coords

    def test_run_time_is_kept_as_aux_coord(self):
        ds = ds_of(case_pointseries())
        assert ds.forecast_reference_time.dims == ("valid_time",)
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2025-01-01T00", "2025-01-01T00"))
        assert ds.forecast_reference_time.attrs == {"standard_name": "forecast_reference_time"}
        assert "forecast_reference_time" not in ds.indexes

    def test_global_attrs(self):
        ds = ds_of(case_pointseries())
        assert ds.attrs["class"] == "od" and ds.attrs["stream"] == "oper" and ds.attrs["type"] == "fc"
        # per-field keys never reach the global attrs
        assert not {"number", "levelist", "step", "Forecast date", "label"} & set(ds.attrs)
        assert all(isinstance(v, (str, int, float, bool)) for v in ds.attrs.values())

    def test_non_scalar_attrs_are_dropped(self):
        fs = build_fields(case_pointseries())
        fs.attrs.update({"nested": {"a": 1}, "items": [1, 2], "none": None, "np_int": np.int64(3), "flag": True})
        ds = build_dataset(fs)
        assert "nested" not in ds.attrs and "items" not in ds.attrs and "none" not in ds.attrs
        assert ds.attrs["np_int"] == 3 and type(ds.attrs["np_int"]) is int
        assert ds.attrs["flag"] is True

    def test_mps_surface(self):
        ds = ds_of(case_mps_surface())
        assert_dataset(ds, ["valid_time", "points"], [2, 2])
        np.testing.assert_array_equal(ds["2t"].values, [[264.9, 274.9], [263.8, 273.8]])
        np.testing.assert_array_equal(ds.latitude.values, [48.0, 50.0])
        np.testing.assert_array_equal(ds.longitude.values, [11.0, 12.0])

    def test_mps_two_levels(self):
        ds = ds_of(case_mps_levels())
        # points = number of horizontal points (3), NOT points x levels
        assert_dataset(ds, ["valid_time", "levelist", "points"], [2, 2, 3])
        assert ds.levelist.dtype == np.int64
        np.testing.assert_array_equal(ds.levelist.values, [500, 850])  # ascending
        assert ds.levelist.attrs == {"standard_name": "air_pressure", "units": "hPa", "positive": "down"}
        np.testing.assert_array_equal(ds.latitude.values, [48.0, 49.0, 50.0])
        t = ds["t"]
        assert t.dims == ("valid_time", "levelist", "points")
        # per point [l850 s0, l850 s6, l500 s0, l500 s6] = 10 i + (1, 2, 3, 4)
        np.testing.assert_array_equal(t.isel(valid_time=0, levelist=1).values, [1.0, 11.0, 21.0])  # 850
        np.testing.assert_array_equal(t.isel(valid_time=1, levelist=1).values, [2.0, 12.0, 22.0])
        np.testing.assert_array_equal(t.isel(valid_time=0, levelist=0).values, [3.0, 13.0, 23.0])  # 500
        np.testing.assert_array_equal(t.isel(valid_time=1, levelist=0).values, [4.0, 14.0, 24.0])
        assert t.attrs["units"] == "K"

    def test_two_members(self):
        ds = ds_of(case_mps_members())
        assert_dataset(ds, ["valid_time", "number", "points"], [2, 2, 2])
        np.testing.assert_array_equal(ds.number.values, [0, 1])
        assert ds.number.dtype == np.int64
        np.testing.assert_array_equal(ds["2t"].sel(number=0).values, [[1.0, 5.0], [2.0, 6.0]])
        np.testing.assert_array_equal(ds["2t"].sel(number=1).values, [[3.0, 7.0], [4.0, 8.0]])

    def test_two_levels_two_members(self):
        ds = ds_of(case_mps_levels_members())
        assert_dataset(ds, ["valid_time", "number", "levelist", "points"], [2, 2, 2, 3])
        # point i, values laid out product(levelist 850/500, number 0/1, step 0/6)
        for i in range(3):
            for li, level in enumerate((850, 500)):
                for number in (0, 1):
                    for si in (0, 1):
                        k = li * 4 + number * 2 + si
                        got = ds["t"].sel(levelist=level, number=number).isel(valid_time=si, points=i).item()
                        assert got == 100.0 * i + k

    def test_position_two_points_two_levels(self):
        points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 13.0, [5.0, 6.0, 7.0, 8.0])]
        ds = ds_of(encode("Position", forecast(points, levels=(850, 500), param="130")))
        assert_dataset(ds, ["valid_time", "levelist", "points"], [2, 2, 2])
        np.testing.assert_array_equal(ds["t"].sel(levelist=850).values, [[1.0, 5.0], [2.0, 6.0]])
        np.testing.assert_array_equal(ds["t"].sel(levelist=500).values, [[3.0, 7.0], [4.0, 8.0]])

    def test_vertical_profile(self):
        ds = ds_of(case_vertical_profile())
        assert_dataset(ds, ["valid_time", "levelist", "points"], [1, 3, 1])
        np.testing.assert_array_equal(ds.levelist.values, [500, 850, 1000])
        np.testing.assert_array_equal(ds["t"].values.ravel(), [250.3, 280.2, 290.1])
        assert ds.levelist.attrs["standard_name"] == "air_pressure"

    def test_non_pressure_levels_only_have_a_long_name(self):
        cov = hand_cov(
            {**META, "levtype": "ml"},
            [T0],
            x=[11.0],
            y=[48.0],
            z=[1, 5],
            ranges={"t": ndarray([1.0, 2.0], ["z"], [2])},
            domain_type="PointSeries",
        )
        ds = ds_of(collection([cov], domain_type="PointSeries"))
        assert ds.levelist.attrs == {
            "standard_name": "model_level_number",
            "long_name": "hybrid level",
            "levtype": "ml",
        }
        assert ds.levelist.dtype == np.int64

    def test_float_levels_stay_float(self):
        cov = hand_cov(
            {**META, "levtype": "hl"},
            [T0],
            x=[11.0],
            y=[48.0],
            z=[2.5, 10.0],
            ranges={"t": ndarray([1.0, 2.0], ["z"], [2])},
            domain_type="PointSeries",
        )
        ds = ds_of(collection([cov], domain_type="PointSeries"))
        assert ds.levelist.dtype == np.float64
        np.testing.assert_array_equal(ds.levelist.values, [2.5, 10.0])

    def test_two_parameters_are_two_variables_with_attrs(self):
        cov = hand_cov(META, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0]), "tp": ndarray([3.0, 4.0])})
        params = {
            "2t": {"unit": {"symbol": "K"}, "observedProperty": {"id": "2t", "label": {"en": "2 metre temperature"}}},
            "tp": {"unit": {"symbol": "m"}},
        }
        ds = ds_of(collection([cov], parameters=params))
        assert list(ds.data_vars) == ["2t", "tp"]
        assert ds["2t"].attrs == {"units": "K", "long_name": "2 metre temperature"}
        assert ds["tp"].attrs == {"units": "m"}
        np.testing.assert_array_equal(ds["tp"].values.ravel(), [3.0, 4.0])

    def test_no_parameter_info_means_no_attrs(self):
        cov = hand_cov(META, [T0], composite=XY2, ranges={"zz": ndarray([1.0, 2.0])})
        assert ds_of(collection([cov]))["zz"].attrs == {}

    def test_missing_levels_and_cells_are_nan(self):
        # hand-written: the second point has no level-500 value (encoder null cell)
        cov = hand_cov(
            META,
            [T0],
            composite=(
                ["x", "y", "z"],
                [[11.0, 48.0, 850], [11.0, 48.0, 500], [12.0, 50.0, 850], [12.0, 50.0, 500]],
            ),
            ranges={"t": ndarray([1.0, 3.0, 5.0, None], ["t", "composite"], [1, 4])},
            domain_type="MultiPointSeries",
        )
        ds = ds_of(collection([cov], domain_type="MultiPointSeries"))
        assert_dataset(ds, ["valid_time", "levelist", "points"], [1, 2, 2])
        np.testing.assert_array_equal(ds["t"].sel(levelist=850).values.ravel(), [1.0, 5.0])
        np.testing.assert_array_equal(ds["t"].sel(levelist=500).values.ravel(), [3.0, NAN])

    def test_no_member_means_no_number_dim(self):
        meta = {k: v for k, v in META.items() if k != "number"}
        ds = ds_of(
            collection(
                [
                    hand_cov(
                        meta,
                        [T0, T6],
                        composite=XY2,
                        ranges={"2t": ndarray([1.0, 2.0, 3.0, 4.0], ["t", "composite"], [2, 2])},
                    )
                ]
            )
        )
        assert_dataset(ds, ["valid_time", "points"], [2, 2])
        assert "number" not in ds.coords

    def test_mixed_levels_are_an_error(self):
        surface = hand_cov(META, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        profile = hand_cov(
            {**META, "number": 1, "levtype": "pl"}, [T0], composite=XY2, z=[850], ranges={"t": ndarray([1.0, 2.0])}
        )
        fs = build_fields(collection([surface, profile]))
        with pytest.raises(ValueError, match="vertical level"):
            build_dataset(fs)

    def test_empty_fieldset(self):
        ds = ds_of(collection([]))
        assert dict(ds.sizes) == {} and not ds.data_vars


# --- layout: semantic member / level dims -----------------------------------------------------------------


def scalar_coord(ds, name, value, dtype=None):
    assert ds[name].dims == () and name not in ds.dims and name not in ds.indexes
    assert ds[name].item() == value
    if dtype is not None:
        assert ds[name].dtype == dtype


class TestSemanticDims:
    def test_oper_surface_has_no_number_and_no_levelist(self):
        ds = ds_of(case_pointseries())
        assert "number" not in ds.coords and "levelist" not in ds.coords
        assert ds["2t"].dims == ("valid_time", "points")

    def test_oper_an_grid_and_profile_have_no_number(self):
        for case in (case_grid, case_vertical_profile, case_bbox_surface, case_mps_surface):
            assert "number" not in ds_of(case()).coords

    def test_one_ensemble_member_is_a_scalar_coordinate(self):
        covjson = case_enfo_one_member()
        assert covjson["coverages"][0]["mars:metadata"]["number"] == 10
        ds = ds_of(covjson)
        assert_dataset(ds, ["valid_time", "points"], [2, 2])
        scalar_coord(ds, "number", 10, np.int64)
        assert ds.number.attrs == {"long_name": "ensemble member"}
        assert ds["2t"].dims == ("valid_time", "points")
        np.testing.assert_array_equal(ds["2t"].values, [[1.0, 3.0], [2.0, 4.0]])
        assert "levelist" not in ds.coords
        # the scalar is a coordinate of the variable too
        assert ds["2t"].number.item() == 10

    def test_two_ensemble_members_are_a_dimension(self):
        ds = ds_of(case_mps_members())
        assert_dataset(ds, ["valid_time", "number", "points"], [2, 2, 2])
        np.testing.assert_array_equal(ds.number.values, [0, 1])
        assert "number" in ds.indexes

    def test_control_forecast_member_zero_is_an_ensemble(self):
        ds = ds_of(case_efas_ensemble_one_member())  # class ce, stream efas, type cf, member 0
        assert ds.attrs["class"] == "ce" and ds.attrs["stream"] == "efas" and ds.attrs["type"] == "cf"
        assert_dataset(ds, ["valid_time", "points"], [3, 1])
        scalar_coord(ds, "number", 0, np.int64)

    def test_perturbed_member_zero_is_an_ensemble_by_type_only(self):
        covjson = encode(
            "MultiPointSeries", forecast([(48.0, 11.0, [1.0, 2.0])], numbers=(0,), stream="enfo", type_="pf")
        )
        scalar_coord(ds_of(covjson), "number", 0)

    def test_non_zero_member_without_ensemble_type_is_an_ensemble(self):
        meta = {**META, "number": 3}
        cov = hand_cov(meta, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        scalar_coord(ds_of(collection([cov])), "number", 3)

    def test_two_members_numbered_zero_and_one_is_an_ensemble_without_type(self):
        covs = [
            hand_cov({**META, "number": n}, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])}) for n in (0, 1)
        ]
        assert "number" in ds_of(collection(covs)).dims

    def test_mars_types_are_recorded_by_build_fields(self):
        assert build_fields(case_enfo_one_member()).mars_types == frozenset({"pf"})
        assert build_fields(case_pointseries()).mars_types == frozenset({"fc"})
        covs = [
            hand_cov({**META, "number": 0, "type": "cf"}, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])}),
            hand_cov({**META, "number": 0, "type": "fc"}, [T6], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])}),
        ]
        fs = build_fields(collection(covs))
        assert fs.mars_types == frozenset({"cf", "fc"}) and "type" not in fs.attrs  # not uniform, but recorded
        scalar_coord(build_dataset(fs), "number", 0)

    def test_one_pressure_level_is_a_scalar_coordinate(self):
        ds = ds_of(case_pl_one_level())
        assert_dataset(ds, ["valid_time", "points"], [2, 2])
        scalar_coord(ds, "levelist", 850, np.int64)
        assert ds.levelist.attrs == {"standard_name": "air_pressure", "units": "hPa", "positive": "down"}
        assert "number" not in ds.coords
        assert ds["t"].dims == ("valid_time", "points")
        np.testing.assert_array_equal(ds["t"].values, [[1.0, 3.0], [2.0, 4.0]])

    def test_two_pressure_levels_are_a_dimension(self):
        ds = ds_of(case_mps_levels())
        assert "levelist" in ds.dims and "levelist" in ds.indexes

    def test_one_member_and_one_level(self):
        ds = ds_of(case_enfo_one_member_one_level())
        assert_dataset(ds, ["valid_time", "points"], [2, 2])
        scalar_coord(ds, "number", 10)
        scalar_coord(ds, "levelist", 850)

    def test_one_level_with_several_members_keeps_only_number_as_dim(self):
        points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
        ds = ds_of(encode("MultiPointSeries", forecast(points, levels=(850,), numbers=(0, 1), param="130", type_="pf")))
        assert_dataset(ds, ["valid_time", "number", "points"], [2, 2, 2])
        scalar_coord(ds, "levelist", 850)

    def test_surface_level_type_is_not_a_level(self):
        # hand-written: levtype sfc with a single domain z value
        cov = hand_cov(
            {**META, "levtype": "sfc"},
            [T0],
            x=[11.0],
            y=[48.0],
            z=[0],
            ranges={"t": ndarray([1.0], [], [])},
            domain_type="PointSeries",
        )
        ds = ds_of(collection([cov], domain_type="PointSeries"))
        assert "levelist" not in ds.coords

    def test_time_and_points_are_never_squeezed(self):
        ds = ds_of(case_efas_ensemble_one_member())
        assert ds.sizes["points"] == 1
        ds = ds_of(case_vertical_profile())
        assert ds.sizes["valid_time"] == 1 and ds.sizes["points"] == 1
        assert ds["t"].dims == ("valid_time", "levelist", "points")


# --- layout: areas, labels -----------------------------------------------------------------------------


class TestAreasAndLabels:
    def test_bounding_box_has_one_area(self):
        ds = ds_of(case_bbox_surface())
        assert_dataset(ds, ["valid_time", "points"], [2, 2])
        assert ds.area_id.dims == ("points",)
        np.testing.assert_array_equal(ds.area_id.values, [0, 0])
        assert ds.area_id.dtype == np.int64
        assert "label" not in ds.coords
        np.testing.assert_array_equal(ds["2t"].values, [[264.9, 265.1], [263.8, 264.2]])

    def test_bounding_box_levels_one_slot_per_point(self):
        ds = ds_of(case_bbox_levels())
        assert_dataset(ds, ["valid_time", "levelist", "points"], [2, 2, 3])
        np.testing.assert_array_equal(ds.area_id.values, [0, 0, 0])
        np.testing.assert_array_equal(ds["t"].sel(levelist=850).values, [[1.0, 11.0, 21.0], [2.0, 12.0, 22.0]])
        np.testing.assert_array_equal(ds["t"].sel(levelist=500).values, [[3.0, 13.0, 23.0], [4.0, 14.0, 24.0]])

    def test_overlapping_areas_keep_duplicate_points_and_nan_gaps(self):
        ds = ds_of(case_overlapping_areas())
        assert_dataset(ds, ["valid_time", "number", "points"], [2, 2, 6])
        np.testing.assert_array_equal(ds.latitude.values, [48.0, 48.0, 49.0, 49.0, 49.0, 50.0])
        np.testing.assert_array_equal(ds.longitude.values, [11.0, 12.0, 12.0, 12.0, 13.0, 13.0])
        np.testing.assert_array_equal(ds.area_id.values, [0, 0, 0, 1, 1, 1])
        assert "label" not in ds.coords
        v = ds["2t"]
        np.testing.assert_array_equal(v.sel(number=0).isel(valid_time=0).values, [0, 1, 2, 10, 11, 12])
        np.testing.assert_array_equal(v.sel(number=0).isel(valid_time=1).values, [100, 101, 102, 110, 111, 112])
        np.testing.assert_array_equal(v.sel(number=1).isel(valid_time=0).values, [1000, 1001, 1002, 1010, 1011, 1012])
        np.testing.assert_array_equal(v.sel(number=1).isel(valid_time=1).values, [NAN, NAN, NAN, 1110, NAN, 1112])

    def test_labelled_points(self):
        ds = ds_of(case_labels())
        assert_dataset(ds, ["valid_time", "points"], [2, 2])
        assert ds.label.dims == ("points",)
        assert list(ds.label.values) == ["bonn", "reading"]
        assert "area_id" not in ds.coords
        np.testing.assert_array_equal(ds.latitude.values, [50.7, 51.4])
        np.testing.assert_array_equal(ds.longitude.values, [7.1, -1.0])
        np.testing.assert_array_equal(ds["2t"].values, [[1.0, 3.0], [2.0, 4.0]])

    def test_labelled_areas_have_label_and_area_id(self):
        n = hand_cov(
            {**META, "label": "north"},
            [T0],
            composite=XY2,
            ranges={"2t": ndarray([1.0, 2.0])},
            domain_type="MultiPoint",
        )
        s = hand_cov(
            {**META, "label": "south"},
            [T0],
            composite=XY2,
            ranges={"2t": ndarray([3.0, 4.0])},
            domain_type="MultiPoint",
        )
        ds = ds_of(collection([n, s]))
        assert list(ds.label.values) == ["north", "north", "south", "south"]
        assert list(ds.area_id.values) == ["north", "north", "south", "south"]
        assert ds.area_id.dtype.kind == "U"
        np.testing.assert_array_equal(ds["2t"].values.ravel(), [1.0, 2.0, 3.0, 4.0])


# --- layout: grid ----------------------------------------------------------------------------------------


class TestGrid:
    def test_grid_is_two_dimensional(self):
        ds = ds_of(case_grid())
        assert_dataset(ds, ["valid_time", "latitude", "longitude"], [2, 2, 3])
        assert "points" not in ds.dims
        np.testing.assert_array_equal(ds.latitude.values, [48.0, 50.0])
        np.testing.assert_array_equal(ds.longitude.values, [11.0, 12.0, 13.0])
        assert "latitude" in ds.indexes and "longitude" in ds.indexes
        assert ds.latitude.attrs["units"] == "degrees_north" and ds.longitude.attrs["units"] == "degrees_east"
        assert ds["2t"].dims == ("valid_time", "latitude", "longitude")
        np.testing.assert_array_equal(ds["2t"].values[0], [[491.0, 492.0, 493.0], [511.0, 512.0, 513.0]])
        np.testing.assert_array_equal(ds["2t"].values[1], [[491.5, 492.5, 493.5], [511.5, 512.5, 513.5]])
        assert ds.attrs["type"] == "an"


# --- layout: time ----------------------------------------------------------------------------------------


class TestTime:
    def test_efas_anoffset_valid_time_and_run(self):
        ds = ds_of(case_efas_anoffset())
        assert_dataset(ds, ["valid_time", "points"], [3, 1])
        np.testing.assert_array_equal(ds.valid_time.values, dt64("2026-04-30T12", "2026-04-30T18", "2026-05-01T00"))
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2026-05-01T00").repeat(3))
        np.testing.assert_array_equal(ds[list(ds.data_vars)[0]].values.ravel(), [1.0, 2.0, 3.0])
        assert ds.attrs["anoffset"] == 18 and ds.attrs["stream"] == "efas"

    def test_efcl_has_no_run_time(self):
        ds = ds_of(case_efcl())
        assert_dataset(ds, ["valid_time", "points"], [4, 1])
        np.testing.assert_array_equal(
            ds.valid_time.values,
            dt64("2025-07-13T06", "2025-07-13T18", "2025-07-14T06", "2025-07-14T18"),
        )
        assert "forecast_reference_time" not in ds.coords and "step" not in ds.coords
        np.testing.assert_array_equal(ds["2t"].values.ravel(), [1.0, 2.0, 3.0, 4.0])

    def test_hindcast_runs_with_distinct_valid_times_keep_valid_time(self):
        ds = ds_of(case_hindcast_pointseries())
        assert_dataset(ds, ["valid_time", "points"], [4, 1])
        np.testing.assert_array_equal(
            ds.forecast_reference_time.values,
            dt64("2025-07-14T12", "2025-07-14T12", "2025-07-15T12", "2025-07-15T12"),
        )

    def test_collision_falls_back_to_reference_time_and_step(self):
        ds = ds_default(case_collision_fallback())  # valid_time is impossible here; forecast is the default anyway
        assert_dataset(ds, ["forecast_reference_time", "step", "points"], [2, 2, 1])
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2025-01-01T00", "2025-01-02T00"))
        assert ds.forecast_reference_time.attrs == {"standard_name": "forecast_reference_time"}
        np.testing.assert_array_equal(ds.step.values, td64_h(0, 24))
        assert ds.step.dtype == np.dtype("timedelta64[ns]")
        assert ds.step.attrs == {"standard_name": "forecast_period"}
        # aux 2-D valid_time
        assert ds.valid_time.dims == ("forecast_reference_time", "step")
        assert ds.valid_time.attrs == {"standard_name": "time", "long_name": "valid_time"}
        np.testing.assert_array_equal(
            ds.valid_time.values, dt64("2025-01-01T00", "2025-01-02T00", "2025-01-02T00", "2025-01-03T00").reshape(2, 2)
        )
        assert "valid_time" not in ds.indexes
        np.testing.assert_array_equal(ds["2t"].values[:, :, 0], [[1.0, 2.0], [3.0, 4.0]])
        assert ds["2t"].dims == ("forecast_reference_time", "step", "points")

    def test_fallback_with_missing_combinations_is_nan(self):
        fs = build_fields(two_run_pointseries())
        ds = build_dataset(fs)
        # run A 2025-01-01 (step 24 h) and run B 2025-01-02 (step 0): the other two combinations are empty
        assert_dataset(ds, ["forecast_reference_time", "step", "points"], [2, 2, 1])
        np.testing.assert_array_equal(ds["2t"].values[:, :, 0], [[NAN, 1.0], [2.0, NAN]])

    def test_negative_steps(self):
        fs = build_fields(case_efas_anoffset())
        ds = build_dataset(fs, time_dims=["forecast_reference_time", "step"])
        np.testing.assert_array_equal(ds.step.values, td64_h(-12, -6, 0))

    def test_explicit_reference_time_and_step_layout(self):
        ds = ds_of(case_hindcast_mps(), time_dims=["forecast_reference_time", "step"])
        assert_dataset(ds, ["forecast_reference_time", "step", "points"], [2, 2, 2])
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2025-07-14T12", "2025-07-15T12"))
        np.testing.assert_array_equal(ds.step.values, td64_h(0, 6))
        np.testing.assert_array_equal(ds["2t"].values, [[[1.0, 5.0], [2.0, 6.0]], [[3.0, 7.0], [4.0, 8.0]]])
        np.testing.assert_array_equal(
            ds.valid_time.values,
            dt64("2025-07-14T12", "2025-07-14T18", "2025-07-15T12", "2025-07-15T18").reshape(2, 2),
        )

    def test_explicit_valid_time_matches_the_shorthand(self):
        xr.testing.assert_identical(
            ds_of(case_efas_anoffset(), time_dims=["valid_time"]), ds_of(case_efas_anoffset(), time_dims="valid_time")
        )

    def test_explicit_valid_time_on_collision_raises(self):
        for time_dims in (["valid_time"], "valid_time"):
            with pytest.raises(ValueError, match="collide"):
                ds_of(case_collision_fallback(), time_dims=time_dims)

    def test_explicit_reference_time_and_step_with_unknown_bases_raises(self):
        with pytest.raises(ValueError, match="unknown"):
            ds_of(case_efcl(), time_dims=["forecast_reference_time", "step"])

    @pytest.mark.parametrize(
        "bad",
        [
            "valid",
            "step",
            "Forecast",
            "forecast_reference_time",
            ["valid_time", "step"],
            ["step"],
            ["forecast_reference_time"],
            ["forecast_reference_time", "step", "valid_time"],
            [],
            3,
            ["time"],
            None,
        ],
    )
    def test_invalid_time_dims(self, bad):
        with pytest.raises(ValueError, match="time_dims") as excinfo:
            ds_of(case_pointseries(), time_dims=bad)
        assert "'forecast'" in str(excinfo.value) and "['valid_time']" in str(excinfo.value)

    def test_unknown_bases_do_not_add_run_time(self):
        meta = {k: v for k, v in META.items() if k != "Forecast date"}
        ds = ds_of(collection([hand_cov(meta, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})]))
        assert "forecast_reference_time" not in ds.coords

    def test_non_uniform_runs_per_valid_time_do_not_add_run_time(self):
        # disjoint points, two runs, same valid time: base is dropped by build_fields -> no run coordinate
        t = "2025-01-02T00:00:00Z"
        a = hand_cov(
            {**META, "Forecast date": "2025-01-01T00:00:00Z"},
            [t],
            composite=(["x", "y"], [[11.0, 48.0]]),
            ranges={"2t": ndarray([1.0], [], [])},
        )
        b = hand_cov(
            {**META, "Forecast date": "2025-01-02T00:00:00Z"},
            [t],
            composite=(["x", "y"], [[12.0, 50.0]]),
            ranges={"2t": ndarray([2.0], [], [])},
        )
        ds = ds_of(collection([a, b], domain_type="MultiPointSeries"))
        assert "forecast_reference_time" not in ds.coords
        np.testing.assert_array_equal(ds["2t"].values.ravel(), [1.0, 2.0])

    def test_run_time_may_differ_between_valid_times(self):
        """Uniform per valid time is enough: each valid time has one run, runs may differ across them."""
        fs = build_fields(case_pointseries())
        fs.fields[1]["time"]["base_datetime"] = _dt.datetime(2025, 1, 1, 3)
        ds = build_dataset(fs, time_dims="valid_time")
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2025-01-01T00", "2025-01-01T03"))

    @pytest.mark.parametrize("time_dims", ["auto", "forecast", "valid_time"])
    def test_duplicate_cells_are_an_error(self, time_dims):
        fs = build_fields(case_pointseries())
        fs.fields.append(fs.fields[0])
        fs.steps.append(fs.steps[0])
        with pytest.raises(ValueError, match="more than once"):
            build_dataset(fs, time_dims=time_dims)

    @staticmethod
    def _disjoint_runs_fieldset():
        """Two known runs at one valid time on different points (no collision); values [1, NaN] and [NaN, 2]."""
        fs = build_fields(case_disjoint_runs_same_valid())
        assert fs.time_fallback is False and len(fs.fields) == 2
        fs.fields = [{**f, "time": dict(f["time"]), "values": f["values"].copy()} for f in fs.fields]
        return fs

    def test_valid_time_merge_of_the_same_run_twice_raises_even_when_all_nan(self):
        """Guard: the base, not the values, tells a genuine duplicate; all-NaN fields have no overlap to catch it."""
        fs = self._disjoint_runs_fieldset()
        for f in fs.fields:
            f["values"][:] = np.nan
        fs.fields[1]["time"]["base_datetime"] = fs.fields[0]["time"]["base_datetime"]
        with pytest.raises(ValueError, match="more than once"):
            build_dataset(fs, time_dims="valid_time")
        # two DIFFERENT runs that are all-NaN are fine: nothing to place, nothing duplicated
        fs = self._disjoint_runs_fieldset()
        for f in fs.fields:
            f["values"][:] = np.nan
        ds = build_dataset(fs, time_dims="valid_time")
        assert np.isnan(ds["2t"].values).all()

    def test_valid_time_merge_of_runs_with_overlapping_values_raises(self):
        """Guard: two different known runs giving a value for the same cell cannot share one valid_time cell.

        ``build_fields`` never produces this (it sets ``time_fallback`` for overlapping runs, so the valid_time
        layout raises "collide"; checked first), hence the hand-built FieldSet for the Dataset-level guard.
        """
        covs = [
            run_cov(RUN_A, ["2025-01-02T00:00:00Z"], [(48.0, 11.0)], [1.0]),
            run_cov(RUN_B, ["2025-01-02T00:00:00Z"], [(48.0, 11.0)], [2.0]),
        ]
        collide = build_fields(collection(covs, domain_type="MultiPointSeries"))
        assert collide.time_fallback is True
        with pytest.raises(ValueError, match="collide"):
            build_dataset(collide, time_dims="valid_time")

        fs = self._disjoint_runs_fieldset()
        fs.fields[1]["values"][0] = 3.0  # run B now also has a value on point 0, where run A has 1.0
        with pytest.raises(ValueError, match="more than once"):
            build_dataset(fs, time_dims="valid_time")

    def test_valid_time_merge_of_disjoint_runs_loses_no_value(self):
        """Disjoint non-NaN cells of two runs merge into one valid_time cell (also covered, end to end, by
        ``test_disjoint_known_runs_at_one_valid_time`` and ``test_non_uniform_runs_per_valid_time_...``)."""
        fs = self._disjoint_runs_fieldset()
        np.testing.assert_array_equal(fs.fields[0]["values"], [1.0, NAN])
        np.testing.assert_array_equal(fs.fields[1]["values"], [NAN, 2.0])
        for order in (fs.fields, fs.fields[::-1]):
            fs.fields = list(order)
            fs.steps = [f["time"]["valid_datetime"] - f["time"]["base_datetime"] for f in fs.fields]
            ds = build_dataset(fs, time_dims="valid_time")
            assert_dataset(ds, ["valid_time", "points"], [1, 2])
            np.testing.assert_array_equal(ds["2t"].values, [[1.0, 2.0]])
            assert not np.isnan(ds["2t"].values).any()


# --- layout: forecast_reference_time + step (the default) ---------------------------------------------------


def scalar_time(ds, name, value):
    """A squeezed time axis: a 0-D coordinate, neither a dimension nor an index."""
    assert ds[name].dims == () and name not in ds.dims and name not in ds.indexes
    assert ds[name].values == value
    assert ds[name].dtype == value.dtype


class TestForecastLayout:
    def test_single_run_several_steps(self):
        ds = ds_default(case_pointseries())
        assert_dataset(ds, ["step", "points"], [2, 1])  # the single run is squeezed to a scalar
        scalar_time(ds, "forecast_reference_time", dt64("2025-01-01T00")[0])
        assert ds.forecast_reference_time.attrs == {"standard_name": "forecast_reference_time"}
        np.testing.assert_array_equal(ds.step.values, td64_h(0, 6))
        assert ds.step.dtype == np.dtype("timedelta64[ns]") and "step" in ds.indexes
        assert ds.step.attrs == {"standard_name": "forecast_period"}
        # valid_time stays as an aux coordinate over the remaining dim
        assert ds.valid_time.dims == ("step",) and "valid_time" not in ds.indexes
        np.testing.assert_array_equal(ds.valid_time.values, dt64("2025-01-01T00", "2025-01-01T06"))
        assert ds.valid_time.attrs == {"standard_name": "time", "long_name": "valid_time"}
        assert ds["2t"].dims == ("step", "points")
        np.testing.assert_array_equal(ds["2t"].values, [[264.9], [263.8]])
        # the scalar is a coordinate of the variable too
        assert ds["2t"].forecast_reference_time.values == dt64("2025-01-01T00")[0]

    def test_several_runs(self):
        ds = ds_default(case_hindcast_mps())  # runs 2025-07-14 and -15 (12:00), steps 0 and 6 h, 2 points
        assert_dataset(ds, ["forecast_reference_time", "step", "points"], [2, 2, 2])
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2025-07-14T12", "2025-07-15T12"))
        np.testing.assert_array_equal(ds.step.values, td64_h(0, 6))
        assert ds.valid_time.dims == ("forecast_reference_time", "step")
        np.testing.assert_array_equal(ds["2t"].values, [[[1.0, 5.0], [2.0, 6.0]], [[3.0, 7.0], [4.0, 8.0]]])
        xr.testing.assert_identical(ds, ds_of(case_hindcast_mps(), time_dims="forecast"))

    def test_single_run_and_single_step(self):
        ds = ds_default(case_single_run_single_step())
        assert_dataset(ds, ["points"], [1])
        scalar_time(ds, "forecast_reference_time", dt64("2025-01-01T00")[0])
        scalar_time(ds, "step", td64_h(6)[0])
        scalar_time(ds, "valid_time", dt64("2025-01-01T06")[0])
        assert ds["2t"].dims == ("points",)
        np.testing.assert_array_equal(ds["2t"].values, [264.9])

    def test_vertical_profile_has_only_scalar_time(self):
        ds = ds_default(case_vertical_profile())
        assert_dataset(ds, ["levelist", "points"], [3, 1])
        scalar_time(ds, "forecast_reference_time", dt64("2025-01-01T00")[0])
        scalar_time(ds, "step", td64_h(0)[0])
        scalar_time(ds, "valid_time", dt64("2025-01-01T00")[0])
        # ... while the valid_time layout keeps its size-1 dimension (a deliberate difference from earthkit)
        assert_dataset(ds_of(case_vertical_profile()), ["valid_time", "levelist", "points"], [1, 3, 1])

    def test_dim_order_with_squeezed_time(self):
        ds = ds_default(case_mps_levels_members())
        assert_dataset(ds, ["step", "number", "levelist", "points"], [2, 2, 2, 3])
        assert ds["t"].dims == ("step", "number", "levelist", "points")
        assert "forecast_reference_time" not in ds.dims

    def test_several_runs_with_one_shared_step(self):
        ds = ds_default(case_multi_run_shared_step())
        assert_dataset(ds, ["forecast_reference_time", "points"], [2, 1])  # scalar step, frt dimension
        scalar_time(ds, "step", td64_h(6)[0])
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2025-01-01T00", "2025-01-02T00"))
        assert "forecast_reference_time" in ds.indexes
        assert ds.valid_time.dims == ("forecast_reference_time",)
        np.testing.assert_array_equal(ds.valid_time.values, dt64("2025-01-01T06", "2025-01-02T06"))
        assert ds["2t"].dims == ("forecast_reference_time", "points")
        np.testing.assert_array_equal(ds["2t"].values, [[1.0], [2.0]])

    def test_sparse_runs_leave_nan_holes(self):
        ds = ds_default(case_sparse_runs())
        assert_dataset(ds, ["forecast_reference_time", "step", "points"], [2, 3, 1])
        np.testing.assert_array_equal(ds.forecast_reference_time.values, dt64("2025-01-01T00", "2025-01-02T00"))
        np.testing.assert_array_equal(ds.step.values, td64_h(0, 6, 12))
        np.testing.assert_array_equal(ds["2t"].values[:, :, 0], [[1.0, 2.0, NAN], [NAN, NAN, 3.0]])
        # the aux valid_time is the full product
        np.testing.assert_array_equal(
            ds.valid_time.values,
            dt64("2025-01-01T00", "2025-01-01T06", "2025-01-01T12", "2025-01-02T00", "2025-01-02T06", "2025-01-02T12")
            .reshape(2, 3),
        )  # fmt: skip

    def test_sparse_collision_case(self):
        ds = ds_default(two_run_pointseries())  # same valid time, run A step 24 h, run B step 0
        np.testing.assert_array_equal(ds["2t"].values[:, :, 0], [[NAN, 1.0], [2.0, NAN]])

    def test_negative_effective_steps_of_anoffset(self):
        ds = ds_default(case_efas_anoffset())  # run 2026-05-01T00, MARS steps 6/12/18 h, anoffset 18 h
        assert_dataset(ds, ["step", "points"], [3, 1])
        scalar_time(ds, "forecast_reference_time", dt64("2026-05-01T00")[0])
        np.testing.assert_array_equal(ds.step.values, td64_h(-12, -6, 0))
        np.testing.assert_array_equal(ds.valid_time.values, dt64("2026-04-30T12", "2026-04-30T18", "2026-05-01T00"))
        # either order of the explicit list gives the same Dataset
        xr.testing.assert_identical(ds, ds_of(case_efas_anoffset(), time_dims=["step", "forecast_reference_time"]))

    def test_negative_effective_step_single_step(self):
        ds = ds_default(case_efas_bbox())  # one step: 6 h - 18 h
        assert_dataset(ds, ["points"], [2])
        scalar_time(ds, "forecast_reference_time", dt64("2026-01-01T00")[0])
        scalar_time(ds, "step", td64_h(-12)[0])
        scalar_time(ds, "valid_time", dt64("2025-12-31T12")[0])

    def test_unknown_run_time_falls_back_to_valid_time(self):
        ds = ds_default(case_efcl())
        assert_dataset(ds, ["valid_time", "points"], [4, 1])
        assert not {"forecast_reference_time", "step"} & set(ds.coords)
        xr.testing.assert_identical(ds, ds_of(case_efcl()))
        xr.testing.assert_identical(ds, ds_default(case_efcl(), time_dims="auto"))

    @pytest.mark.parametrize(
        "time_dims", ["forecast", ["forecast_reference_time", "step"], ["step", "forecast_reference_time"]]
    )
    def test_explicit_forecast_with_unknown_run_time_raises(self, time_dims):
        for covjson in (case_efcl(), case_mixed_known_unknown_runs()):
            with pytest.raises(ValueError, match="unknown"):
                ds_default(covjson, time_dims=time_dims)

    def test_shorthand_strings(self):
        covjson = case_hindcast_mps()
        forecast_ds = ds_default(covjson, time_dims="forecast")
        xr.testing.assert_identical(forecast_ds, ds_default(covjson, time_dims=["forecast_reference_time", "step"]))
        xr.testing.assert_identical(forecast_ds, ds_default(covjson, time_dims=["step", "forecast_reference_time"]))
        xr.testing.assert_identical(forecast_ds, ds_default(covjson, time_dims=("forecast_reference_time", "step")))
        xr.testing.assert_identical(forecast_ds, ds_default(covjson))  # = auto
        valid_ds = ds_default(covjson, time_dims="valid_time")
        xr.testing.assert_identical(valid_ds, ds_default(covjson, time_dims=["valid_time"]))
        assert "valid_time" in valid_ds.dims and "step" not in valid_ds.coords

    def test_disjoint_known_runs_at_one_valid_time(self):
        covjson = case_disjoint_runs_same_valid()
        fieldset = build_fields(covjson)
        assert fieldset.time_fallback is False
        # kept separate (one field per run, each with its base) ...
        assert [f["time"]["base_datetime"] for f in fieldset.fields] == [
            _dt.datetime(2025, 1, 1),
            _dt.datetime(2025, 1, 2),
        ]
        ds = build_dataset(fieldset)  # ... and in the forecast layout
        assert_dataset(ds, ["forecast_reference_time", "step", "points"], [2, 2, 2])
        np.testing.assert_array_equal(ds.step.values, td64_h(0, 24))
        np.testing.assert_array_equal(
            ds["2t"].values, [[[NAN, NAN], [1.0, NAN]], [[NAN, 2.0], [NAN, NAN]]]
        )  # fmt: skip
        # merged in the valid_time layout: one valid_time cell, no (non-uniform) run coordinate
        ds = build_dataset(fieldset, time_dims="valid_time")
        assert_dataset(ds, ["valid_time", "points"], [1, 2])
        np.testing.assert_array_equal(ds["2t"].values, [[1.0, 2.0]])
        assert "forecast_reference_time" not in ds.coords

    def test_mixed_known_and_unknown_runs_without_collision_fall_back_to_valid_time(self):
        covjson = case_mixed_known_unknown_runs()
        fieldset = build_fields(covjson)
        assert fieldset.time_fallback is False and len(fieldset.fields) == 2
        assert [f["time"].get("base_datetime") for f in fieldset.fields] == [_dt.datetime(2025, 1, 1), None]
        ds = build_dataset(fieldset)
        assert_dataset(ds, ["valid_time", "points"], [1, 2])
        np.testing.assert_array_equal(ds["2t"].values, [[1.0, 2.0]])
        assert "forecast_reference_time" not in ds.coords

    def test_mixed_known_and_unknown_runs_with_a_known_collision_raise(self):
        covs = two_run_pointseries()["coverages"] + [
            run_cov(RUN_A, ["2025-01-05T00:00:00Z"], [(48.0, 11.0)], [9.0], UNKNOWN_RUN)
        ]
        with pytest.raises(ValueError, match="legacy=True"):
            build_fields(collection(covs, domain_type="MultiPointSeries"))
        # and no layout can be built from a hand-made FieldSet in that state either
        fieldset = build_fields(two_run_pointseries())
        fieldset.fields.append({**fieldset.fields[0], "time": {"valid_datetime": _dt.datetime(2025, 1, 5)}})
        fieldset.steps.append(None)
        for time_dims in ("auto", "forecast", "valid_time"):
            with pytest.raises(ValueError, match="collide|unknown"):
                build_dataset(fieldset, time_dims=time_dims)


# --- determinism and sorting ----------------------------------------------------------------------------


class TestOrdering:
    def test_axes_are_sorted_ascending_whatever_the_field_order(self):
        fs = build_fields(case_mps_levels_members())
        shuffled = build_fields(case_mps_levels_members())
        order = np.random.default_rng(0).permutation(len(shuffled.fields))
        shuffled.fields = [shuffled.fields[i] for i in order]
        shuffled.steps = [shuffled.steps[i] for i in order]
        xr.testing.assert_identical(build_dataset(fs), build_dataset(shuffled))

    def test_repeated_calls_are_identical(self):
        xr.testing.assert_identical(ds_of(case_mps_levels_members()), ds_of(case_mps_levels_members()))

    def test_data_variable_dims_are_in_canonical_order(self):
        for name, builder in ALL_CASES.items():
            for time_dims in ("auto", "valid_time"):
                try:
                    ds = ds_default(builder(), time_dims=time_dims)
                except ValueError:  # valid_time is impossible when the runs collide
                    assert time_dims == "valid_time" and build_fields(builder()).time_fallback, name
                    continue
                for var in ds.data_vars.values():
                    time = [d for d in var.dims if d in ("valid_time", "forecast_reference_time", "step")]
                    assert var.dims[: len(time)] == tuple(time), name
                    rest = var.dims[len(time) :]
                    expected = [d for d in ("number", "levelist", "points", "latitude", "longitude") if d in rest]
                    assert list(rest) == expected, name


# --- earthkit: both routes agree ---------------------------------------------------------------------------


def _records(fieldlist, with_levels, with_members, with_base):
    """``{key: (latitudes, longitudes, values, field)}`` for every field of a FieldList.

    The key is (parameter, valid time, [base time], [level], [member]).
    """
    out = {}
    for field in fieldlist:
        key = [field.get("parameter.variable"), field.get("time.valid_datetime")]
        if with_base:
            key.append(field.get("time.base_datetime"))
        if with_levels:
            key.append(field.get("vertical.level"))
        if with_members:
            # earthkit returns the member as a string or an int depending on the route
            key.append(int(field.get("ensemble.member")))
        lat, lon = field.geography.latlons()
        assert tuple(key) not in out, f"duplicate earthkit field {key}"
        out[tuple(key)] = (np.ravel(lat), np.ravel(lon), np.ravel(field.to_numpy()), field)
    return out


def assert_earthkit_roundtrip(ekd, fieldset, ds):
    """The Dataset read back by earthkit holds the FieldSet's fields.

    * ``forecast_reference_time`` + ``step`` layout (every run known): the Dataset is the product of the runs
      and the steps, so earthkit enumerates a field for every combination, also those no run has. Every ORIGINAL
      field, keyed by (parameter, valid, base, level, member), must come back with identical values (NaN-equal)
      and the right ``time.valid_datetime`` / ``time.base_datetime`` / ``time.step``; extra fields are only
      allowed as all-NaN padding on keys the original does not have.
    * ``valid_time`` layout: the two FieldLists must agree field for field.
    """
    forecast = "valid_time" not in ds.dims and "step" in ds.coords
    via_dicts = ekd.from_source("list-of-dicts", fieldset.fields).to_fieldlist()
    via_wrap = ekd.from_object(ds).to_fieldlist()

    # `number` / `levelist` exist (as dims OR scalar coords) exactly when the data is an ensemble / has levels
    has_levels = "levelist" in ds.coords
    has_members = "number" in ds.coords
    assert len(via_dicts) == len(fieldset.fields)

    a = _records(via_dicts, has_levels, has_members, forecast)
    b = _records(via_wrap, has_levels, has_members, forecast)
    if forecast:
        assert set(a) <= set(b), f"fields lost by the Dataset route: {sorted(set(a) - set(b), key=repr)}"
        for key in set(b) - set(a):
            assert np.isnan(b[key][2]).all(), f"extra earthkit field {key} is not all-NaN padding"
        n_cells = np.prod([ds.sizes.get(d, 1) for d in ("forecast_reference_time", "step", "number", "levelist")])
        assert len(via_wrap) == n_cells * len(ds.data_vars)  # the full product, padding included
        for key in b:  # every field, padding included, has a consistent valid / base / step
            field = b[key][3]
            assert field.get("time.step") == field.get("time.valid_datetime") - field.get("time.base_datetime")
    else:
        assert len(via_wrap) == len(fieldset.fields)
        assert sorted(a, key=repr) == sorted(b, key=repr)  # parameter, valid_datetime, level, member
    for key in a:
        np.testing.assert_array_equal(a[key][0], b[key][0], err_msg=f"latitudes {key}")
        np.testing.assert_array_equal(a[key][1], b[key][1], err_msg=f"longitudes {key}")
        np.testing.assert_array_equal(a[key][2], b[key][2], err_msg=f"values {key}")  # NaN-aware
        assert len(a[key][0]) == fieldset.n_slots

    # the Dataset route has no member / level where the Dataset has no `number` / `levelist`
    for field in via_wrap:
        if not has_members:
            assert field.get("ensemble.member") is None
        if not has_levels:
            assert field.get("vertical.level") is None

    # and both match the FieldSet itself, with the right base time and step
    for f, step in zip(fieldset.fields, fieldset.steps):
        key = [f["parameter"]["variable"], pd.Timestamp(f["time"]["valid_datetime"]).to_pydatetime()]
        if forecast:
            key.append(f["time"]["base_datetime"])
        if has_levels:
            key.append(f["vertical"]["level"])
        if has_members:
            key.append(f["ensemble"]["member"])
        np.testing.assert_array_equal(b[tuple(key)][2], f["values"])
        if forecast:
            assert b[tuple(key)][3].get("time.step") == step
            assert b[tuple(key)][3].get("time.base_datetime") == f["time"]["base_datetime"]
            assert b[tuple(key)][3].get("time.valid_datetime") == f["time"]["valid_datetime"]
    return len(via_wrap)


@pytest.mark.parametrize("name", sorted(ALL_CASES))
def test_earthkit_roundtrip_default_layout(name):
    """The default Dataset (forecast layout when all runs are known, else valid_time) round-trips."""
    ekd = pytest.importorskip("earthkit.data")
    fieldset = build_fields(ALL_CASES[name]())
    ds = build_dataset(fieldset)
    known = all("base_datetime" in f["time"] for f in fieldset.fields)
    assert ("step" in ds.coords) == known and ("valid_time" in ds.dims) == (not known)
    assert_earthkit_roundtrip(ekd, fieldset, ds)


@pytest.mark.parametrize("name", sorted(ALL_CASES))
def test_earthkit_roundtrip_valid_time_layout(name):
    ekd = pytest.importorskip("earthkit.data")
    fieldset = build_fields(ALL_CASES[name]())
    if fieldset.time_fallback:
        pytest.skip("valid times collide between runs: no valid_time layout")
    ds = build_dataset(fieldset, time_dims="valid_time")
    if name == "disjoint_runs_same_valid":
        # the two fields (one per run) are ONE cell here: earthkit sees a single field with both runs' points
        (field,) = ekd.from_object(ds).to_fieldlist()
        np.testing.assert_array_equal(np.ravel(field.to_numpy()), [1.0, 2.0])
        return
    assert_earthkit_roundtrip(ekd, fieldset, ds)


@pytest.mark.parametrize(
    "name,sizes,padded",
    [
        ("pointseries", {"step": 2}, 0),  # single run: scalar frt
        ("mps_levels_members", {"step": 2, "number": 2, "levelist": 2}, 0),  # scalar frt with members and levels
        ("hindcast_mps", {"forecast_reference_time": 2, "step": 2}, 0),  # several runs
        ("single_run_single_step", {}, 0),  # scalar frt and scalar step
        ("vertical_profile", {"levelist": 3}, 0),  # scalar frt, step and valid_time
        ("multi_run_shared_step", {"forecast_reference_time": 2}, 0),  # scalar step, frt dimension
        ("sparse_runs", {"forecast_reference_time": 2, "step": 3}, 3),  # holes: 2 runs x 3 steps, 3 fields
        ("disjoint_runs_same_valid", {"forecast_reference_time": 2, "step": 2}, 2),
        ("two_runs_collide_sparse", {"forecast_reference_time": 2, "step": 2}, 2),
        ("efas_anoffset", {"step": 3}, 0),  # negative effective steps
    ],
)
def test_earthkit_maps_squeezed_and_sparse_forecast_layouts_back(name, sizes, padded):
    ekd = pytest.importorskip("earthkit.data")
    fieldset = build_fields(ALL_CASES[name]())
    ds = build_dataset(fieldset)
    assert {
        d: n for d, n in ds.sizes.items() if d in ("forecast_reference_time", "step", "number", "levelist")
    } == sizes
    n_fields = assert_earthkit_roundtrip(ekd, fieldset, ds)
    assert n_fields - len(fieldset.fields) == padded  # extra fields: all-NaN padding (checked in the helper)


# --- earthkit: vertical level type --------------------------------------------------------------------------

_PRESSURE_CASES = [
    "mps_levels",
    "mps_levels_members",
    "bbox_levels",
    "vertical_profile",
    "pl_one_level",
    "enfo_one_member_one_level",
]
_EARTHKIT_LEVEL_TYPES = {"ml": "hybrid"}  # the only non-pressure type earthkit's xarray reader can express
_XFAIL_LEVEL_TYPE = (
    "earthkit-data 1.3.1 maps an xarray level coordinate only to pressure, hybrid or surface "
    "(earthkit/data/field/xarray/vertical.py::_TYPES); any other type is reported as 'unknown'"
)


def _level_type_params():
    params = [pytest.param(name, id=name) for name in _PRESSURE_CASES]
    for levtype in LEVTYPES:
        for suffix in ("", "_one_level"):
            name = f"levtype_{levtype}{suffix}"
            marks = []
            if levtype not in _EARTHKIT_LEVEL_TYPES:
                marks = [pytest.mark.xfail(strict=True, reason=_XFAIL_LEVEL_TYPE)]
            params.append(pytest.param(name, id=name, marks=marks))
    return params


def _level_types(fieldlist):
    return sorted({(f.get("vertical.level"), f.get("vertical.level_type")) for f in fieldlist}, key=repr)


@pytest.mark.parametrize("name", _level_type_params())
def test_earthkit_routes_agree_on_level_type(name):
    ekd = pytest.importorskip("earthkit.data")
    fieldset = build_fields(ALL_CASES[name]())
    ds = build_dataset(fieldset)
    via_dicts = ekd.from_source("list-of-dicts", fieldset.fields).to_fieldlist()
    via_wrap = ekd.from_object(ds).to_fieldlist()
    assert "levelist" in ds.coords
    assert _level_types(via_dicts) == _level_types(via_wrap)


@pytest.mark.parametrize("levtype,level_type", sorted(LEVTYPES.items()))
def test_level_types_of_the_encoder_cases(levtype, level_type):
    """The field dicts carry the MARS levtype as an earthkit level type; the Dataset has no pressure attrs."""
    for suffix, n in (("", 2), ("_one_level", 1)):
        fieldset = build_fields(ALL_CASES[f"levtype_{levtype}{suffix}"]())
        assert {f["vertical"]["level_type"] for f in fieldset.fields} == {level_type}
        ds = build_dataset(fieldset)
        assert ds.levelist.size == n
        assert ds.levelist.attrs["levtype"] == levtype
        assert ds.levelist.attrs.get("standard_name") != "air_pressure" and ds.levelist.attrs.get("units") != "hPa"


@pytest.mark.parametrize("levtype", sorted(LEVTYPES))
def test_non_pressure_levels_are_never_reported_as_pressure_by_earthkit(levtype):
    """Regression: a ``levelist`` coordinate without a recognised attr used to default to pressure."""
    ekd = pytest.importorskip("earthkit.data")
    for suffix in ("", "_one_level"):
        ds = build_dataset(build_fields(ALL_CASES[f"levtype_{levtype}{suffix}"]()))
        wrapped = ekd.from_object(ds).to_fieldlist()
        assert {f.get("vertical.level_type") for f in wrapped} == {_EARTHKIT_LEVEL_TYPES.get(levtype, "unknown")}


def test_levels_of_unknown_type_are_not_reported_as_pressure_by_earthkit():
    ekd = pytest.importorskip("earthkit.data")
    meta = {k: v for k, v in META.items() if k != "levtype"}
    cov = hand_cov(
        meta,
        [T0],
        x=[11.0],
        y=[48.0],
        z=[1, 5],
        ranges={"t": ndarray([1.0, 2.0], ["z"], [2])},
        domain_type="PointSeries",
    )
    fieldset = build_fields(collection([cov], domain_type="PointSeries"))
    ds = build_dataset(fieldset)
    assert ds.levelist.attrs == {"long_name": "level", "levtype": "unknown"}
    assert {f.get("vertical.level_type") for f in ekd.from_object(ds).to_fieldlist()} == {"unknown"}
    assert {f.get("vertical.level_type") for f in ekd.from_source("list-of-dicts", fieldset.fields).to_fieldlist()} == {
        "unknown"
    }

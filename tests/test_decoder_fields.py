"""Tests for ``covjsonkit.decoder.fields.build_fields`` (task T1 of the xarray refactor).

Cases are built by running the EXISTING encoders on synthetic polytope trees. Hand-written CoverageJSON
is used only where no encoder produces the case; each such test says so:

* labels (the labels branch is not merged),
* overlapping areas (the area encoders emit one area per coverage set, never two different ones),
* subsets of levels / repeated points inside one coverage,
* collisions with unknown, identical or disjoint bases,
* layout normalisation (0-D ranges, omitted singleton axes, legacy composite names, ``levelist`` metadata).
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

import numpy as np
import orjson
import pytest
from conftest import (
    chain,
    efas_tree,
    forecast_separate_datetime_tree,
    forecast_tree,
    make_point,
    node,
    reforecast_separate_datetime_tree,
    tip,
)
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

from covjsonkit.api import Covjsonkit
from covjsonkit.decoder.fields import FieldSet, build_fields

NAN = np.nan
DAY = np.datetime64("2025-01-01T00:00:00")
T00 = (np.timedelta64(0, "h"),)
T12 = (np.timedelta64(12, "h"),)
HDATES = (np.datetime64("2025-07-14T00:00:00"), np.datetime64("2025-07-15T00:00:00"))


def dt(text):
    return datetime.fromisoformat(text)


def encode(feature, tree, method="from_polytope"):
    """Run an existing encoder and round-trip through JSON, as a decoded file would arrive."""
    covjson = getattr(Covjsonkit().encode("CoverageCollection", feature), method)(tree)
    return json.loads(orjson.dumps(covjson, option=orjson.OPT_SERIALIZE_NUMPY))


def forecast(points, steps=(0, 6), levels=None, numbers=None, param="167", stream="oper", type_="fc", dates=(DAY,)):
    """Forecast tree (class=od); ``points`` are ``(lat, lon, values)`` added under ONE parent.

    The values of a point are laid out as product(date, levelist, number, step), the tree axis order.
    """
    axes = [
        node("class", ("od",)),
        node("date", tuple(dates)),
        node("domain", ("g",)),
        node("expver", ("0001",)),
        node("levtype", ("pl" if levels else "sfc",)),
    ]
    if levels:
        axes.append(node("levelist", tuple(levels)))
    if numbers:
        axes.append(node("number", tuple(numbers)))
    axes += [node("param", (param,)), node("step", tuple(steps)), node("stream", (stream,)), node("type", (type_,))]
    tree = chain(TensorIndexTree(), *axes)
    parent = tip(tree)
    for lat, lon, values in points:
        parent.add_child(make_point(lat, lon, values))
    return tree


def only(fieldset, **wanted):
    """The single field with the given ``variable``/``valid``/``level``/``member`` (None = must be absent)."""
    found = select(fieldset, **wanted)
    assert len(found) == 1, f"{len(found)} fields match {wanted}"
    return found[0]


def select(fieldset, variable=None, valid=None, level="any", member="any", base="any"):
    out = []
    for f in fieldset.fields:
        if variable is not None and f["parameter"]["variable"] != variable:
            continue
        if valid is not None and f["time"]["valid_datetime"] != dt(valid):
            continue
        if level != "any" and f.get("vertical", {}).get("level") != level:
            continue
        if member != "any" and f.get("ensemble", {}).get("member") != member:
            continue
        if base != "any" and f["time"].get("base_datetime") != (dt(base) if base else None):
            continue
        out.append(f)
    return out


def assert_values(field, expected):
    np.testing.assert_array_equal(field["values"], np.array(expected, dtype=float))


def assert_slots(fieldset, lats, lons):
    np.testing.assert_array_equal(fieldset.slots["latitude"].to_numpy(), np.array(lats, dtype=float))
    np.testing.assert_array_equal(fieldset.slots["longitude"].to_numpy(), np.array(lons, dtype=float))
    for f in fieldset.fields:
        np.testing.assert_array_equal(f["geography"]["latitudes"], np.array(lats, dtype=float))
        np.testing.assert_array_equal(f["geography"]["longitudes"], np.array(lons, dtype=float))
        assert len(f["values"]) == len(lats)


def step_of(fieldset, field):
    """The ``FieldSet.steps`` entry of one of its fields."""
    return fieldset.steps[[id(f) for f in fieldset.fields].index(id(field))]


def assert_schema(fieldset):
    """Properties every field must have, whatever the feature."""
    assert isinstance(fieldset, FieldSet)
    for f in fieldset.fields:
        assert isinstance(f["values"], np.ndarray) and f["values"].dtype == np.float64
        assert isinstance(f["time"]["valid_datetime"], datetime)
        # earthkit accepts only TWO of valid_datetime / base_datetime / step: the dicts carry valid + base
        assert "step" not in f["time"]
    assert len(fieldset.steps) == len(fieldset.fields)
    for f, step in zip(fieldset.fields, fieldset.steps):
        if "base_datetime" in f["time"]:
            assert isinstance(step, timedelta)  # never int seconds
            assert step == f["time"]["valid_datetime"] - f["time"]["base_datetime"]
        else:
            assert step is None
        assert ("level" in f.get("vertical", {})) == ("level_type" in f.get("vertical", {}))


# --- helpers for hand-written CoverageJSON ----------------------------------------------------------


def hand_cov(metadata, t, composite=None, x=None, y=None, z=None, ranges=None, domain_type=None):
    axes = {"t": {"values": list(t)}}
    if composite is not None:
        coordinates, values = composite
        axes["composite"] = {"dataType": "tuple", "coordinates": coordinates, "values": values}
    if x is not None:
        axes["x"] = {"values": list(x)}
    if y is not None:
        axes["y"] = {"values": list(y)}
    if z is not None:
        axes["z"] = {"values": list(z)}
    domain = {"type": "Domain", "axes": axes}
    if domain_type:
        domain["domainType"] = domain_type
    return {"type": "Coverage", "mars:metadata": metadata, "domain": domain, "ranges": ranges}


def ndarray(values, axis_names=None, shape=None):
    if axis_names is None:
        axis_names, shape = ["composite"], [len(values)]
    return {"type": "NdArray", "dataType": "float", "shape": shape, "axisNames": axis_names, "values": values}


def collection(coverages, domain_type="MultiPoint", parameters=None):
    doc = {"type": "CoverageCollection", "domainType": domain_type, "coverages": coverages}
    if parameters is not None:
        doc["parameters"] = parameters
    return doc


META = {"class": "od", "stream": "oper", "levtype": "sfc", "Forecast date": "2025-01-01T00:00:00Z", "number": 0}
T0 = "2025-01-01T00:00:00Z"
T6 = "2025-01-01T06:00:00Z"
XY2 = (["x", "y"], [[11.0, 48.0], [12.0, 50.0]])


# --- encoder -> decoder: point features -------------------------------------------------------------


class TestPointSeries:
    def test_single_point_two_steps(self):
        fs = build_fields(encode("PointSeries", forecast([(48.0, 11.0, [264.9, 263.8])])))
        assert_schema(fs)
        assert len(fs.fields) == 2
        assert_slots(fs, [48.0], [11.0])
        assert list(fs.slots["label"]) == [None]
        assert fs.time_fallback is False and fs.grid_shape is None
        f0, f1 = fs.fields
        assert f0["parameter"] == {"variable": "2t", "units": "K"}
        assert f0["time"] == {
            "valid_datetime": dt("2025-01-01T00:00:00"),
            "base_datetime": dt("2025-01-01T00:00:00"),
        }
        assert fs.steps == [timedelta(0), timedelta(hours=6)]
        assert f1["time"]["valid_datetime"] == dt("2025-01-01T06:00:00")
        assert_values(f0, [264.9])
        assert_values(f1, [263.8])
        # surface output: no vertical, even though the encoder wrote ``levelist: 0`` in mars:metadata
        assert all("vertical" not in f for f in fs.fields)
        assert all(f["ensemble"] == {"member": 0} for f in fs.fields)

    def test_levelist_metadata_never_makes_a_level(self):
        covjson = encode("PointSeries", forecast([(48.0, 11.0, [264.9, 263.8])]))
        assert covjson["coverages"][0]["mars:metadata"]["levelist"] == 0
        assert all("vertical" not in f for f in build_fields(covjson).fields)

    def test_levels_are_one_coverage_each_with_domain_z(self):
        tree = forecast([(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], levels=(850, 500), param="130")
        fs = build_fields(encode("PointSeries", tree))
        assert_schema(fs)
        assert_slots(fs, [48.0], [11.0])
        assert [(f["vertical"]["level"], f["time"]["valid_datetime"].hour) for f in fs.fields] == [
            (850, 0),
            (850, 6),
            (500, 0),
            (500, 6),
        ]
        assert all(f["vertical"]["level_type"] == "pressure" for f in fs.fields)
        assert_values(only(fs, valid="2025-01-01T06:00:00", level=500), [4.0])
        assert_values(only(fs, valid="2025-01-01T00:00:00", level=850), [1.0])

    def test_position_two_points_share_slots_across_levels(self):
        tree = forecast([(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 13.0, [5.0, 6.0, 7.0, 8.0])], levels=(850, 500))
        fs = build_fields(encode("Position", tree))
        assert_slots(fs, [48.0, 50.0], [11.0, 13.0])  # 2 points x 2 levels x 2 steps -> still 2 slots
        assert len(fs.fields) == 4
        # Position emits one coverage per (point, level) with ONE point each: the slots are filled apart.
        assert_values(only(fs, valid="2025-01-01T00:00:00", level=850), [1.0, 5.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00", level=500), [4.0, 8.0])

    def test_position_surface_two_points_in_order(self):
        fs = build_fields(
            encode("Position", forecast_tree([(48.0, 11.0, [264.9, 263.8]), (50.0, 13.0, [1.0, 2.0])], step=(0, 6)))
        )
        assert_slots(fs, [48.0, 50.0], [11.0, 13.0])
        assert_values(only(fs, valid="2025-01-01T00:00:00"), [264.9, 1.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00"), [263.8, 2.0])
        assert len(fs.fields) == 2  # one field per time, not one per coverage


class TestMultiPointSeries:
    def test_two_tuple_surface(self):
        tree = forecast([(48.0, 11.0, [264.9, 263.8]), (50.0, 12.0, [274.9, 273.8])])
        covjson = encode("MultiPointSeries", tree)
        assert covjson["coverages"][0]["domain"]["axes"]["composite"]["coordinates"] == ["x", "y"]
        fs = build_fields(covjson)
        assert_schema(fs)
        assert fs.domain_type == "MultiPointSeries"
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert [f["time"]["valid_datetime"].hour for f in fs.fields] == [0, 6]
        assert_values(fs.fields[0], [264.9, 274.9])
        assert_values(fs.fields[1], [263.8, 273.8])
        assert all("vertical" not in f for f in fs.fields)

    def test_members_are_one_coverage_each(self):
        # per point: [number0 step0, number0 step6, number1 step0, number1 step6]
        points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
        fs = build_fields(encode("MultiPointSeries", forecast(points, numbers=(0, 1), stream="enfo", type_="pf")))
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert len(fs.fields) == 4
        assert_values(only(fs, valid="2025-01-01T00:00:00", member=0), [1.0, 5.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00", member=0), [2.0, 6.0])
        assert_values(only(fs, valid="2025-01-01T00:00:00", member=1), [3.0, 7.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00", member=1), [4.0, 8.0])

    def test_three_tuple_levels_point_major(self):
        """MPS composite is point-major (p0 l850, p0 l500, p1 l850, ...): 3 points -> 3 slots, not 6."""
        points = [(48.0 + i, 11.0 + i, [10.0 * i + k for k in (1, 2, 3, 4)]) for i in range(3)]
        covjson = encode("MultiPointSeries", forecast(points, levels=(850, 500), param="130"))
        composite = covjson["coverages"][0]["domain"]["axes"]["composite"]
        assert composite["coordinates"] == ["x", "y", "z"]
        assert [v[2] for v in composite["values"]] == [850, 500] * 3  # point-major
        fs = build_fields(covjson)
        assert_schema(fs)
        assert_slots(fs, [48.0, 49.0, 50.0], [11.0, 12.0, 13.0])
        assert len(fs.fields) == 4  # 2 steps x 2 levels
        # per point [l850 s0, l850 s6, l500 s0, l500 s6] = 10 i + (1, 2, 3, 4)
        assert_values(only(fs, valid="2025-01-01T00:00:00", level=850), [1.0, 11.0, 21.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00", level=850), [2.0, 12.0, 22.0])
        assert_values(only(fs, valid="2025-01-01T00:00:00", level=500), [3.0, 13.0, 23.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00", level=500), [4.0, 14.0, 24.0])
        assert all(f["vertical"]["level_type"] == "pressure" for f in fs.fields)

    def test_three_tuple_with_null_cell(self):
        # hand-written: the encoder's null cell (second point has no level-500 data) becomes NaN
        covjson = collection(
            [
                hand_cov(
                    META,
                    [T0],
                    composite=(
                        ["x", "y", "z"],
                        [[11.0, 48.0, 850], [11.0, 48.0, 500], [12.0, 50.0, 850], [12.0, 50.0, 500]],
                    ),
                    ranges={"t": ndarray([1.0, 3.0, 5.0, None], ["t", "composite"], [1, 4])},
                )
            ],
            domain_type="MultiPointSeries",
        )
        fs = build_fields(covjson)
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert_values(only(fs, level=850), [1.0, 5.0])
        assert_values(only(fs, level=500), [3.0, NAN])


class TestAreas:
    def test_bounding_box_surface(self):
        tree = forecast_tree([(48.0, 11.0, [264.9, 263.8]), (50.0, 13.0, [265.1, 264.2])], step=(0, 6))
        fs = build_fields(encode("BoundingBox", tree))
        assert_schema(fs)
        assert fs.domain_type == "MultiPoint"
        assert_slots(fs, [48.0, 50.0], [11.0, 13.0])
        assert len(fs.fields) == 2
        assert_values(only(fs, valid="2025-01-01T00:00:00"), [264.9, 265.1])
        assert_values(only(fs, valid="2025-01-01T06:00:00"), [263.8, 264.2])
        assert step_of(fs, only(fs, valid="2025-01-01T06:00:00")) == timedelta(hours=6)

    def test_polygon_surface(self):
        tree = forecast_tree([(48.0, 11.0, [264.9, 263.8]), (50.0, 13.0, [265.1, 264.2])], step=(0, 6))
        fs = build_fields(encode("Polygon", tree))
        assert_slots(fs, [48.0, 50.0], [11.0, 13.0])
        assert_values(only(fs, valid="2025-01-01T00:00:00"), [264.9, 265.1])
        assert_values(only(fs, valid="2025-01-01T06:00:00"), [263.8, 264.2])

    @pytest.mark.parametrize("feature", ["BoundingBox", "Polygon"])
    def test_multi_level_is_level_major_and_gives_one_slot_per_point(self, feature):
        """The area encoders write all points of level 1, then all points of level 2."""
        points = [(48.0 + i, 11.0 + i, [10.0 * i + k for k in (1, 2, 3, 4)]) for i in range(3)]
        covjson = encode(feature, forecast(points, levels=(850, 500), param="130"))
        composite = covjson["coverages"][0]["domain"]["axes"]["composite"]
        assert [v[2] for v in composite["values"]] == [850] * 3 + [500] * 3  # level-major
        fs = build_fields(covjson)
        assert_schema(fs)
        assert_slots(fs, [48.0, 49.0, 50.0], [11.0, 12.0, 13.0])  # 3, not 3 x 2
        assert len(fs.fields) == 4
        assert_values(only(fs, valid="2025-01-01T00:00:00", level=850), [1.0, 11.0, 21.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00", level=850), [2.0, 12.0, 22.0])
        assert_values(only(fs, valid="2025-01-01T00:00:00", level=500), [3.0, 13.0, 23.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00", level=500), [4.0, 14.0, 24.0])

    def test_two_overlapping_areas_two_times_two_members(self):
        """Hand-written (no encoder emits two different areas): they overlap on (lat 49, lon 12)."""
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
                            {**META, "number": member},
                            [t],
                            composite=(["x", "y"], area),
                            ranges={"2t": ndarray(values)},
                        )
                    )
        fs = build_fields(collection(coverages))
        assert_schema(fs)
        # 6 slots: the shared grid point appears once per area, in distinct slots.
        assert_slots(fs, [48.0, 48.0, 49.0, 49.0, 49.0, 50.0], [11.0, 12.0, 12.0, 12.0, 13.0, 13.0])
        assert list(fs.slots["label"]) == [None] * 6
        assert not fs.has_labels
        assert [(f["ensemble"]["member"], f["time"]["valid_datetime"].hour) for f in fs.fields] == [
            (0, 0),
            (0, 6),
            (1, 0),
            (1, 6),
        ]
        assert_values(only(fs, member=0, valid="2025-01-01T00:00:00"), [0, 1, 2, 10, 11, 12])
        assert_values(only(fs, member=0, valid="2025-01-01T06:00:00"), [100, 101, 102, 110, 111, 112])
        assert_values(only(fs, member=1, valid="2025-01-01T00:00:00"), [1000, 1001, 1002, 1010, 1011, 1012])
        # NaN placement: area A absent, area B has a null in its middle point
        assert_values(only(fs, member=1, valid="2025-01-01T06:00:00"), [NAN, NAN, NAN, 1110, NAN, 1112])

    def test_labelled_areas_keep_separate_slots(self):
        """Hand-written: labels come from mars:metadata.label (labels branch not merged)."""
        cov_n = hand_cov({**META, "label": "north"}, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        cov_s = hand_cov({**META, "label": "south"}, [T0], composite=XY2, ranges={"2t": ndarray([3.0, 4.0])})
        fs = build_fields(collection([cov_n, cov_s]))
        # identical geometry under two labels stays in two sets of slots
        assert_slots(fs, [48.0, 50.0, 48.0, 50.0], [11.0, 12.0, 11.0, 12.0])
        assert list(fs.slots["label"]) == ["north", "north", "south", "south"]
        assert fs.has_labels
        assert_values(fs.fields[0], [1.0, 2.0, 3.0, 4.0])

    def test_unlabelled_identical_areas_of_different_members_share_slots(self):
        a = hand_cov(META, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        b = hand_cov({**META, "number": 1}, [T0], composite=XY2, ranges={"2t": ndarray([3.0, 4.0])})
        fs = build_fields(collection([a, b]))
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])

    @pytest.mark.parametrize("absent_first", [False, True])
    def test_identical_unlabelled_areas_with_different_ranges_stay_apart(self, absent_first):
        """Which ranges a coverage has (or their order) does not decide which area it is."""
        full = hand_cov(META, [T0], composite=XY2, ranges={"tp": ndarray([10.0, 20.0]), "2t": ndarray([1.0, 2.0])})
        partial = hand_cov(META, [T0], composite=XY2, ranges={"2t": ndarray([3.0, 4.0])})
        fs = build_fields(collection([partial, full] if absent_first else [full, partial]))
        assert_slots(fs, [48.0, 50.0, 48.0, 50.0], [11.0, 12.0, 11.0, 12.0])
        first_two_t, second_two_t = ([3.0, 4.0], [1.0, 2.0]) if absent_first else ([1.0, 2.0], [3.0, 4.0])
        assert_values(only(fs, variable="2t"), first_two_t + second_two_t)
        tp = [NAN, NAN, 10.0, 20.0] if absent_first else [10.0, 20.0, NAN, NAN]
        assert_values(only(fs, variable="tp"), tp)

    def test_label_with_different_points_is_an_error(self):
        a = hand_cov({**META, "label": "x"}, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        other = (["x", "y"], [[11.0, 48.0], [99.0, 50.0]])
        b = hand_cov({**META, "label": "x", "number": 1}, [T0], composite=other, ranges={"2t": ndarray([3.0, 4.0])})
        with pytest.raises(ValueError, match="legacy=True"):
            build_fields(collection([a, b]))


class TestCompositeVerticalSeparation:
    """Hand-written composites: the encoders only emit complete point x level products."""

    def test_level_major_with_level_subset(self):
        # level 850: p0, p1; level 500: p0 only
        comp = (["x", "y", "z"], [[11.0, 48.0, 850], [12.0, 50.0, 850], [11.0, 48.0, 500]])
        covjson = collection([hand_cov(META, [T0], composite=comp, ranges={"2t": ndarray([1.0, 2.0, 3.0])})])
        fs = build_fields(covjson)
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert_values(only(fs, level=850), [1.0, 2.0])
        assert_values(only(fs, level=500), [3.0, NAN])

    def test_point_major_with_level_subset(self):
        comp = (["x", "y", "z"], [[11.0, 48.0, 850], [11.0, 48.0, 500], [12.0, 50.0, 500]])
        covjson = collection([hand_cov(META, [T0], composite=comp, ranges={"2t": ndarray([1.0, 3.0, 4.0])})])
        fs = build_fields(covjson)
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert_values(only(fs, level=850), [1.0, NAN])
        assert_values(only(fs, level=500), [3.0, 4.0])

    @pytest.mark.parametrize("major", ["point", "level"])
    def test_repeated_point_gets_occurrence_within_a_level(self, major):
        pts = [[11.0, 48.0], [11.0, 48.0], [12.0, 50.0]]  # the first point is requested twice
        levels = [850, 500]
        if major == "point":
            entries = [[*p, lev] for p in pts for lev in levels]
            values = [10.0 * pi + li for pi in range(3) for li in range(2)]
        else:
            entries = [[*p, lev] for lev in levels for p in pts]
            values = [10.0 * pi + li for li in range(2) for pi in range(3)]
        covjson = collection(
            [hand_cov(META, [T0], composite=(["x", "y", "z"], entries), ranges={"t": ndarray(values)})]
        )
        fs = build_fields(covjson)
        assert_slots(fs, [48.0, 48.0, 50.0], [11.0, 11.0, 12.0])
        assert list(fs.slots["occurrence"]) == [0, 1, 0]
        assert_values(only(fs, level=850), [0, 10, 20])
        assert_values(only(fs, level=500), [1, 11, 21])

    @staticmethod
    def sparse(cells, values, meta=None, t=T0):
        """Hand-written coverage whose composite lists only ``cells`` = [(point index, level), ...]."""
        pts = {0: [11.0, 48.0], 1: [12.0, 50.0]}
        entries = [[*pts[p], level] for p, level in cells]
        return hand_cov(
            {**META, **(meta or {})}, [t], composite=(["x", "y", "z"], entries), ranges={"t": ndarray(values)}
        )

    @pytest.mark.parametrize("domain_type", ["MultiPointSeries", "MultiPoint"])
    def test_complementary_sparse_fragments_merge(self, domain_type):
        """Two coverages list different (point, level) cells of the same field: 4 cells, no duplicate."""
        a = self.sparse([(0, 850), (1, 500)], [1.0, 2.0])
        b = self.sparse([(0, 500), (1, 850)], [3.0, 4.0])
        fs = build_fields(collection([a, b], domain_type))
        assert fs.time_fallback is False
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])  # 2 slots x 2 levels
        assert len(fs.fields) == 2
        assert_values(only(fs, level=850), [1.0, 4.0])
        assert_values(only(fs, level=500), [3.0, 2.0])
        # the order of the fragments does not matter
        fs2 = build_fields(collection([b, a], domain_type))
        assert len(fs2.slots) == 2
        by_point = {
            (lat, lon): (v850, v500)
            for lat, lon, v850, v500 in zip(
                fs2.slots["latitude"],
                fs2.slots["longitude"],
                only(fs2, level=850)["values"],
                only(fs2, level=500)["values"],
            )
        }
        assert by_point == {(48.0, 11.0): (1.0, 3.0), (50.0, 12.0): (4.0, 2.0)}

    def test_fragments_with_disjoint_points_and_levels_merge(self):
        # each fragment lists only part of the grid; absent cells stay NaN
        a = self.sparse([(0, 850)], [1.0])
        b = self.sparse([(1, 500)], [2.0])
        fs = build_fields(collection([a, b], "MultiPointSeries"))
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert_values(only(fs, level=850), [1.0, NAN])
        assert_values(only(fs, level=500), [NAN, 2.0])

    def test_partially_overlapping_fragments_with_a_real_duplicate_cell_raise(self):
        a = self.sparse([(0, 850), (1, 500)], [1.0, 2.0])
        b = self.sparse([(0, 500), (1, 500)], [3.0, 4.0])  # (p1, 500) is listed by both
        with pytest.raises(ValueError, match="legacy=True") as excinfo:
            build_fields(collection([a, b], "MultiPointSeries"))
        assert "2025-01-01T00:00:00" in str(excinfo.value)

    def test_explicit_null_is_present_but_absent_cell_is_free(self):
        a = self.sparse([(0, 850), (1, 500)], [None, 2.0])  # (p0, 850) listed with a null value
        # another coverage listing that same cell is a duplicate, although the value is NaN
        dup = self.sparse([(0, 850)], [5.0])
        with pytest.raises(ValueError, match="legacy=True"):
            build_fields(collection([a, dup], "MultiPointSeries"))
        # an unlisted cell, (p1, 850), may be given by another coverage; the null stays NaN
        free = self.sparse([(1, 850)], [6.0])
        fs = build_fields(collection([a, free], "MultiPointSeries"))
        assert_values(only(fs, level=850), [NAN, 6.0])
        assert_values(only(fs, level=500), [NAN, 2.0])

    def test_sparse_fragments_with_different_bases_collide_only_on_shared_cells(self):
        a = self.sparse([(0, 850)], [1.0], {"Forecast date": "2025-01-01T00:00:00Z"})
        b = self.sparse([(1, 850)], [2.0], {"Forecast date": "2024-12-31T00:00:00Z"})
        fs = build_fields(collection([a, b], "MultiPointSeries"))
        assert fs.time_fallback is False  # disjoint cells: no collision, but one field per run (base kept)
        assert [f["time"]["base_datetime"] for f in fs.fields] == [dt("2025-01-01T00:00:00"), dt("2024-12-31T00:00:00")]
        c = self.sparse([(0, 850)], [3.0], {"Forecast date": "2024-12-31T00:00:00Z"})
        assert build_fields(collection([a, c], "MultiPointSeries")).time_fallback is True  # same cell, different runs

    def test_legacy_composite_names(self):
        comp = (["latitude", "longitude", "levelist"], [[48.0, 11.0, 850], [50.0, 12.0, 850]])
        fs = build_fields(collection([hand_cov(META, [T0], composite=comp, ranges={"t": ndarray([1.0, 2.0])})]))
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert_values(only(fs, level=850), [1.0, 2.0])

    def test_unreadable_composite_component(self):
        comp = (["x", "y", "t"], [[11.0, 48.0, 0]])
        with pytest.raises(ValueError, match="trajector"):
            build_fields(collection([hand_cov(META, [T0], composite=comp, ranges={"t": ndarray([1.0])})]))


# --- encoder -> decoder: vertical profile and grid --------------------------------------------------


class TestVerticalProfile:
    def test_profile(self):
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
        fs = build_fields(encode("VerticalProfile", tree))
        assert_schema(fs)
        assert fs.domain_type == "VerticalProfile"
        assert_slots(fs, [48.0], [11.0])
        assert [f["vertical"]["level"] for f in fs.fields] == [1000, 850, 500]
        assert [f["values"][0] for f in fs.fields] == [290.1, 280.2, 250.3]
        assert all(f["time"]["valid_datetime"] == dt("2025-01-01T00:00:00") for f in fs.fields)
        assert fs.steps == [timedelta(0)] * 3
        assert all(f["vertical"]["level_type"] == "pressure" for f in fs.fields)


class TestGrid:
    def make(self):
        # 2 latitudes x 3 longitudes; per point [step0, step6]
        points = [
            (lat, lon, [lat * 10 + lon, lat * 10 + lon + 0.5]) for lat in (48.0, 50.0) for lon in (11.0, 12.0, 13.0)
        ]
        tree = forecast(points, type_="an")
        return encode("Grid", tree)

    def test_row_major_latitude_outer(self):
        covjson = self.make()
        assert covjson["domainType"] == "Grid"
        fs = build_fields(covjson)
        assert_schema(fs)
        assert fs.grid_shape == (2, 3)
        np.testing.assert_array_equal(fs.grid_latitudes, [48.0, 50.0])
        np.testing.assert_array_equal(fs.grid_longitudes, [11.0, 12.0, 13.0])
        assert_slots(fs, [48.0] * 3 + [50.0] * 3, [11.0, 12.0, 13.0] * 2)
        assert fs.slots["latitude"].to_numpy().reshape(fs.grid_shape)[:, 0].tolist() == [48.0, 50.0]
        assert len(fs.fields) == 2
        assert_values(only(fs, valid="2025-01-01T00:00:00"), [491.0, 492.0, 493.0, 511.0, 512.0, 513.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00"), [491.5, 492.5, 493.5, 511.5, 512.5, 513.5])

    def test_x_before_y_in_axis_names_is_mapped_by_name(self):
        """Hand-written: a range stored ``[t, x, y]`` is transposed by name, not read by position."""
        cov = hand_cov(
            META,
            [T0],
            x=[11.0, 12.0, 13.0],
            y=[48.0, 50.0],
            ranges={"2t": ndarray([1.0, 4.0, 2.0, 5.0, 3.0, 6.0], ["t", "x", "y"], [1, 3, 2])},
            domain_type="Grid",
        )
        fs = build_fields(collection([cov], domain_type="Grid"))
        assert fs.grid_shape == (2, 3)
        assert_values(fs.fields[0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_point_series_is_not_a_grid(self):
        fs = build_fields(encode("PointSeries", forecast([(48.0, 11.0, [1.0, 2.0])])))
        assert fs.grid_shape is None and fs.grid_latitudes is None


# --- encoder -> decoder: base time per stream -------------------------------------------------------


class TestBaseAndStep:
    def test_efas_anoffset_effective_step(self):
        # class=ce / efas, 00:00 run, steps 6/12/18, anoffset 18h: valid times move back 18h
        tree = forecast_separate_datetime_tree(
            [(50.7, 7.1, [1.0, 2.0, 3.0])], T00, step=(6, 12, 18), anoffset=(18,), type_="fu"
        )
        fs = build_fields(encode("PointSeries", tree, "from_polytope_reforecast"))
        assert_schema(fs)
        assert fs.time_fallback is False
        assert_slots(fs, [50.7], [7.1])
        assert [f["time"]["valid_datetime"] for f in fs.fields] == [
            dt("2026-04-30T12:00:00"),
            dt("2026-04-30T18:00:00"),
            dt("2026-05-01T00:00:00"),
        ]
        assert all(f["time"]["base_datetime"] == dt("2026-05-01T00:00:00") for f in fs.fields)
        # effective step = valid - base, anoffset included (the MARS step was 6/12/18h)
        assert fs.steps == [timedelta(hours=-12), timedelta(hours=-6), timedelta(0)]
        assert [f["values"][0] for f in fs.fields] == [1.0, 2.0, 3.0]
        assert fs.attrs["anoffset"] == 18 and fs.attrs["stream"] == "efas"

    def test_efcl_anoffset_has_no_base_and_no_step(self):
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
        covjson = encode("PointSeries", tree, "from_polytope_reforecast")
        assert covjson["coverages"][0]["mars:metadata"]["date"] == "2024-03-01"  # present, but must be ignored
        fs = build_fields(covjson)
        assert_schema(fs)
        assert fs.time_fallback is False
        assert [f["time"]["valid_datetime"] for f in fs.fields] == [
            dt("2025-07-13T06:00:00"),
            dt("2025-07-13T18:00:00"),
            dt("2025-07-14T06:00:00"),
            dt("2025-07-14T18:00:00"),
        ]
        assert all(set(f["time"]) == {"valid_datetime"} for f in fs.fields)
        assert fs.steps == [None] * 4
        assert [f["values"][0] for f in fs.fields] == [1.0, 2.0, 3.0, 4.0]

    def test_efcl_ignores_a_forecast_date_in_the_metadata(self):
        """Hand-written: even if a Forecast date is present for class=ce, stream=efcl, the base is unknown."""
        meta = {**META, "class": "ce", "stream": "efcl"}
        cov = hand_cov(meta, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        fs = build_fields(collection([cov]))
        assert set(fs.fields[0]["time"]) == {"valid_datetime"}

    def test_hindcast_nonzero_time_pointseries(self):
        """Non-EFAS hindcast: base = hdate + time (task TE), one coverage per run."""
        tree = reforecast_separate_datetime_tree(
            [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], HDATES, T12, step=(0, 6), stream="enfh"
        )
        fs = build_fields(encode("PointSeries", tree, "from_polytope_reforecast"))
        assert_schema(fs)
        assert fs.time_fallback is False
        assert_slots(fs, [48.0], [11.0])
        assert [
            (f["time"]["base_datetime"], f["time"]["valid_datetime"], step, f["values"][0])
            for f, step in zip(fs.fields, fs.steps)
        ] == [
            (dt("2025-07-14T12:00:00"), dt("2025-07-14T12:00:00"), timedelta(0), 1.0),
            (dt("2025-07-14T12:00:00"), dt("2025-07-14T18:00:00"), timedelta(hours=6), 2.0),
            (dt("2025-07-15T12:00:00"), dt("2025-07-15T12:00:00"), timedelta(0), 3.0),
            (dt("2025-07-15T12:00:00"), dt("2025-07-15T18:00:00"), timedelta(hours=6), 4.0),
        ]

    def test_hindcast_nonzero_time_multipointseries(self):
        points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
        tree = reforecast_separate_datetime_tree(points, HDATES, T12, step=(0, 6), stream="enfh")
        fs = build_fields(encode("MultiPointSeries", tree, "from_polytope_reforecast"))
        assert_schema(fs)
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        assert [(f["time"]["base_datetime"].day, step, list(f["values"])) for f, step in zip(fs.fields, fs.steps)] == [
            (14, timedelta(0), [1.0, 5.0]),
            (14, timedelta(hours=6), [2.0, 6.0]),
            (15, timedelta(0), [3.0, 7.0]),
            (15, timedelta(hours=6), [4.0, 8.0]),
        ]
        assert all(f["time"]["base_datetime"].hour == 12 for f in fs.fields)

    def test_bounding_box_efas_anoffset(self):
        tree = efas_tree([(48.0, 11.0, [1.0]), (50.0, 12.0, [2.0])], step=(6,), anoffset=18)
        fs = build_fields(encode("BoundingBox", tree))
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        (field,) = fs.fields
        assert field["time"] == {
            "valid_datetime": dt("2025-12-31T12:00:00"),  # 2026-01-01T00 + 6 h - 18 h
            "base_datetime": dt("2026-01-01T00:00:00"),
        }
        assert fs.steps == [timedelta(hours=-12)]
        assert_values(field, [1.0, 2.0])


# --- collisions -------------------------------------------------------------------------------------


def two_run_pointseries(base_a="2025-01-01T00:00:00Z", base_b="2025-01-02T00:00:00Z", meta_a=None, meta_b=None):
    """Hand-written: two coverages, one point, both valid at 2025-01-02T00:00:00Z."""
    a = {**META, **(meta_a or {})}
    b = {**META, **(meta_b or {})}
    for meta, base in ((a, base_a), (b, base_b)):
        if base is None:
            meta.pop("Forecast date", None)
        else:
            meta["Forecast date"] = base
    t = "2025-01-02T00:00:00Z"
    rng = lambda v: {"2t": ndarray([v], [], [])}  # noqa: E731 - 0-D ranges, single t
    return collection(
        [
            hand_cov(a, [t], composite=(["x", "y"], [[11.0, 48.0]]), ranges=rng(1.0)),
            hand_cov(b, [t], composite=(["x", "y"], [[11.0, 48.0]]), ranges=rng(2.0)),
        ],
        domain_type="MultiPointSeries",
    )


class TestCollisions:
    def test_encoder_two_dates_whose_valid_times_meet_fall_back(self):
        """Date 1 + 24 h = date 2 + 0 h. Real encoder output: one coverage per date."""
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
        covjson = encode("PointSeries", tree)
        assert len(covjson["coverages"]) == 2  # one coverage per date
        fs = build_fields(covjson)
        assert_schema(fs)
        assert fs.time_fallback is True
        meeting = select(fs, valid="2025-01-02T00:00:00")
        assert len(meeting) == 2
        assert {(f["time"]["base_datetime"], step_of(fs, f)) for f in meeting} == {
            (dt("2025-01-01T00:00:00"), timedelta(hours=24)),
            (dt("2025-01-02T00:00:00"), timedelta(0)),
        }
        assert {float(f["values"][0]) for f in meeting} == {2.0, 3.0}
        assert len(fs.fields) == 4  # nothing merged or dropped

    def test_known_different_bases_fall_back(self):
        fs = build_fields(two_run_pointseries())
        assert fs.time_fallback is True
        assert len(fs.fields) == 2
        assert fs.steps == [timedelta(hours=24), timedelta(0)]
        assert [f["values"][0] for f in fs.fields] == [1.0, 2.0]

    @pytest.mark.parametrize(
        "base_a,base_b",
        [
            (None, "2025-01-02T00:00:00Z"),
            ("2025-01-01T00:00:00Z", None),
            (None, None),
            ("2025-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
        ],
        ids=["unknown-known", "known-unknown", "unknown-unknown", "identical"],
    )
    def test_unresolvable_collisions_raise(self, base_a, base_b):
        with pytest.raises(ValueError, match="legacy=True") as excinfo:
            build_fields(two_run_pointseries(base_a, base_b))
        assert "2025-01-02T00:00:00" in str(excinfo.value)

    def test_efcl_both_unknown_even_with_forecast_dates_raises(self):
        meta = {"class": "ce", "stream": "efcl"}
        with pytest.raises(ValueError, match="legacy=True"):
            build_fields(two_run_pointseries(meta_a=meta, meta_b=meta))

    def test_fallback_needs_every_base_known(self):
        """A resolvable collision plus a field without a base cannot use forecast_reference_time + step."""
        doc = two_run_pointseries()
        extra = hand_cov(
            {**META, "class": "ce", "stream": "efcl"},
            ["2025-01-05T00:00:00Z"],
            composite=(["x", "y"], [[11.0, 48.0]]),
            ranges={"2t": ndarray([9.0], [], [])},
        )
        doc["coverages"].append(extra)
        with pytest.raises(ValueError, match="legacy=True"):
            build_fields(doc)

    def test_same_valid_time_different_runs_with_disjoint_points_is_not_a_collision(self):
        """Hand-written: the runs cover different points, so no collision: one field per run, base kept."""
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
        fs = build_fields(collection([a, b], domain_type="MultiPointSeries"))
        assert_schema(fs)
        assert fs.time_fallback is False
        assert_slots(fs, [48.0, 50.0], [11.0, 12.0])
        # runs are never merged (as GRIB fields are not): each keeps its base and its effective step
        assert len(fs.fields) == 2
        field_a, field_b = fs.fields
        assert field_a["time"] == {
            "valid_datetime": dt("2025-01-02T00:00:00"),
            "base_datetime": dt("2025-01-01T00:00:00"),
        }
        assert field_b["time"] == {
            "valid_datetime": dt("2025-01-02T00:00:00"),
            "base_datetime": dt("2025-01-02T00:00:00"),
        }
        assert fs.steps == [timedelta(hours=24), timedelta(0)]
        assert_values(field_a, [1.0, NAN])
        assert_values(field_b, [NAN, 2.0])

    def test_known_and_unknown_runs_without_a_collision_stay_separate_fields(self):
        """Hand-written: a run with a base and an efcl run (no base) on different points: not a collision."""
        t = "2025-01-02T00:00:00Z"
        known = hand_cov(META, [t], composite=(["x", "y"], [[11.0, 48.0]]), ranges={"2t": ndarray([1.0], [], [])})
        unknown = hand_cov(
            {**META, "class": "ce", "stream": "efcl"},
            [t],
            composite=(["x", "y"], [[12.0, 50.0]]),
            ranges={"2t": ndarray([2.0], [], [])},
        )
        fs = build_fields(collection([known, unknown], domain_type="MultiPointSeries"))
        assert fs.time_fallback is False
        assert len(fs.fields) == 2
        assert [f["time"].get("base_datetime") for f in fs.fields] == [dt("2025-01-01T00:00:00"), None]
        assert fs.steps == [timedelta(hours=24), None]
        assert_values(fs.fields[0], [1.0, NAN])
        assert_values(fs.fields[1], [NAN, 2.0])

    def test_labelled_points_of_one_run_merge_into_one_field(self):
        """Hand-written labels: one coverage per labelled point is NOT a collision."""
        a = hand_cov(
            {**META, "label": "bonn"},
            [T0],
            x=[7.1],
            y=[50.7],
            ranges={"2t": ndarray([1.0], [], [])},
            domain_type="PointSeries",
        )
        b = hand_cov(
            {**META, "label": "reading"},
            [T0],
            x=[-1.0],
            y=[51.4],
            ranges={"2t": ndarray([2.0], [], [])},
            domain_type="PointSeries",
        )
        c = hand_cov(  # the same coordinates as 'bonn' under another label: its own slot
            {**META, "label": "bonn-2"},
            [T0],
            x=[7.1],
            y=[50.7],
            ranges={"2t": ndarray([3.0], [], [])},
            domain_type="PointSeries",
        )
        fs = build_fields(collection([a, b, c], domain_type="PointSeries"))
        assert fs.time_fallback is False
        assert list(fs.slots["label"]) == ["bonn", "reading", "bonn-2"]
        assert_slots(fs, [50.7, 51.4, 50.7], [7.1, -1.0, 7.1])
        (field,) = fs.fields
        assert_values(field, [1.0, 2.0, 3.0])


class TestParameterSplitPoints:
    """Point features split across coverages by parameter: identity is the label, else the occurrence.

    Identical unlabelled coverages at the same member/run/time/level are separate occurrences, even with
    disjoint parameter sets; a producer that splits one identity across coverages must label them alike.
    """

    @staticmethod
    def fragments(domain_type, label):
        meta = {**META, "label": label} if label is not None else META
        kwargs = {"z": [500]} if domain_type == "VerticalProfile" else {}
        one = hand_cov(
            meta, [T0], x=[7.1], y=[50.7], ranges={"2t": ndarray([1.0], [], [])}, domain_type=domain_type, **kwargs
        )
        two = hand_cov(
            meta, [T0], x=[7.1], y=[50.7], ranges={"tp": ndarray([2.0], [], [])}, domain_type=domain_type, **kwargs
        )
        return collection([one, two], domain_type=domain_type)

    @pytest.mark.parametrize("domain_type", ["PointSeries", "VerticalProfile"])
    def test_unlabelled_fragments_are_separate_occurrences(self, domain_type):
        fs = build_fields(self.fragments(domain_type, None))
        assert_slots(fs, [50.7, 50.7], [7.1, 7.1])
        assert list(fs.slots["occurrence"]) == [0, 1]
        assert_values(only(fs, variable="2t"), [1.0, NAN])
        assert_values(only(fs, variable="tp"), [NAN, 2.0])

    @pytest.mark.parametrize("domain_type", ["PointSeries", "VerticalProfile"])
    def test_fragments_with_a_consistent_label_share_one_slot(self, domain_type):
        fs = build_fields(self.fragments(domain_type, "bonn"))
        assert_slots(fs, [50.7], [7.1])
        assert list(fs.slots["label"]) == ["bonn"]
        assert_values(only(fs, variable="2t"), [1.0])
        assert_values(only(fs, variable="tp"), [2.0])


# --- normalisation ----------------------------------------------------------------------------------


class TestNormalisation:
    def test_zero_d_range_and_omitted_singleton_axes_broadcast(self):
        cov = hand_cov(META, [T0], x=[11.0], y=[48.0], ranges={"2t": ndarray([5.5], [], [])}, domain_type="PointSeries")
        fs = build_fields(collection([cov], domain_type="PointSeries"))
        assert len(fs.fields) == 1
        assert_values(fs.fields[0], [5.5])

    def test_range_axis_order_is_mapped_by_name(self):
        # domain order t, composite; range stored [composite, t]
        cov = hand_cov(
            META,
            [T0, T6],
            composite=XY2,
            ranges={"2t": ndarray([1.0, 2.0, 3.0, 4.0], ["composite", "t"], [2, 2])},
            domain_type="MultiPointSeries",
        )
        fs = build_fields(collection([cov], domain_type="MultiPointSeries"))
        assert_values(only(fs, valid="2025-01-01T00:00:00"), [1.0, 3.0])
        assert_values(only(fs, valid="2025-01-01T06:00:00"), [2.0, 4.0])

    def test_missing_axis_that_is_not_singleton_is_an_error(self):
        cov = hand_cov(
            META, [T0, T6], x=[11.0], y=[48.0], ranges={"2t": ndarray([1.0], [], [])}, domain_type="PointSeries"
        )
        with pytest.raises(ValueError, match="'t'"):
            build_fields(collection([cov], domain_type="PointSeries"))

    def test_shape_mismatch_is_an_error(self):
        cov = hand_cov(
            META,
            [T0, T6],
            x=[11.0],
            y=[48.0],
            ranges={"2t": ndarray([1.0, 2.0, 3.0], ["t"], [3])},
            domain_type="PointSeries",
        )
        with pytest.raises(ValueError):
            build_fields(collection([cov], domain_type="PointSeries"))

    def test_levels_only_from_domain_z_not_metadata(self):
        cov = hand_cov(
            {**META, "levtype": "pl", "levelist": 1000},
            [T0],
            x=[11.0],
            y=[48.0],
            z=[850],
            ranges={"t": ndarray([1.0], [], [])},
            domain_type="PointSeries",
        )
        fs = build_fields(collection([cov], domain_type="PointSeries"))
        assert fs.fields[0]["vertical"] == {"level": 850, "level_type": "pressure"}

    @pytest.mark.parametrize(
        "levtype,expected", [("pl", "pressure"), ("ml", "hybrid"), ("pt", "potential_temperature"), (None, "unknown")]
    )
    def test_level_type_from_levtype(self, levtype, expected):
        meta = {k: v for k, v in META.items() if k != "levtype"}
        if levtype:
            meta["levtype"] = levtype
        cov = hand_cov(
            meta, [T0], x=[11.0], y=[48.0], z=[850], ranges={"t": ndarray([1.0], [], [])}, domain_type="PointSeries"
        )
        fs = build_fields(collection([cov], domain_type="PointSeries"))
        assert fs.fields[0]["vertical"]["level_type"] == expected

    def test_domain_z_and_composite_z_together_is_an_error(self):
        cov = hand_cov(
            META,
            [T0],
            composite=(["x", "y", "z"], [[11.0, 48.0, 850]]),
            z=[850],
            ranges={"t": ndarray([1.0], [], [])},
        )
        with pytest.raises(ValueError, match="both"):
            build_fields(collection([cov]))

    def test_member_absent_means_no_ensemble_key(self):
        meta = {k: v for k, v in META.items() if k != "number"}
        cov = hand_cov(meta, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        fs = build_fields(collection([cov]))
        assert "ensemble" not in fs.fields[0]

    def test_no_forecast_date_means_unknown_base(self):
        meta = {k: v for k, v in META.items() if k != "Forecast date"}
        cov = hand_cov(meta, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])})
        fs = build_fields(collection([cov]))
        assert set(fs.fields[0]["time"]) == {"valid_datetime"}

    def test_coverage_level_domain_type_and_single_coverage_input(self):
        cov = hand_cov(META, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])}, domain_type="MultiPoint")
        fs = build_fields(cov)  # a bare Coverage, domainType on its domain
        assert_values(fs.fields[0], [1.0, 2.0])

    def test_units_and_parameter_info_from_collection_parameters(self):
        cov = hand_cov(META, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0]), "tp": ndarray([3.0, 4.0])})
        params = {
            "2t": {"unit": {"symbol": "K"}, "observedProperty": {"id": "2t", "label": {"en": "2 metre temperature"}}},
            "tp": {"unit": {"symbol": {"value": "m", "type": "x"}}},
        }
        fs = build_fields(collection([cov], parameters=params))
        assert fs.parameters["2t"] == {"units": "K", "long_name": "2 metre temperature"}
        assert only(fs, variable="tp")["parameter"] == {"variable": "tp", "units": "m"}
        no_units = build_fields(collection([cov]))
        assert all("units" not in f["parameter"] for f in no_units.fields)

    def test_empty_collection(self):
        fs = build_fields(collection([]))
        assert fs.fields == [] and len(fs.slots) == 0
        assert list(fs.slots.columns) == ["latitude", "longitude", "label", "occurrence"]


# --- earthkit acceptance (optional dependency) ----------------------------------------------------------


def test_field_dicts_are_accepted_by_earthkit():
    """The ``time`` dict must hold only a combination earthkit can build a ForecastTime from."""
    ekd = pytest.importorskip("earthkit.data")
    points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
    tree = reforecast_separate_datetime_tree(points, HDATES, T12, step=(0, 6), stream="enfh")
    with_base = build_fields(encode("MultiPointSeries", tree, "from_polytope_reforecast"))
    anoffset = forecast_separate_datetime_tree(
        [(50.7, 7.1, [1.0, 2.0, 3.0])], T00, step=(6, 12, 18), anoffset=(18,), type_="fu"
    )
    negative = build_fields(encode("PointSeries", anoffset, "from_polytope_reforecast"))
    without_base = build_fields(
        collection(
            [
                hand_cov(
                    {**META, "class": "ce", "stream": "efcl"}, [T0], composite=XY2, ranges={"2t": ndarray([1.0, 2.0])}
                )
            ]
        )
    )
    for fs in (with_base, negative, without_base):
        fieldlist = ekd.from_source("list-of-dicts", fs.fields).to_fieldlist()
        assert len(fieldlist) == len(fs.fields)
        for ek_field, field, step in zip(fieldlist, fs.fields, fs.steps):
            assert ek_field.get("time.valid_datetime") == field["time"]["valid_datetime"]
            if step is not None:
                assert ek_field.get("time.step") == step
                assert ek_field.get("time.base_datetime") == field["time"]["base_datetime"]
            assert len(ek_field.geography.latitudes()) == len(fs.slots)
            np.testing.assert_array_equal(ek_field.to_numpy().ravel(), field["values"])


# --- determinism ------------------------------------------------------------------------------------

_DETERMINISM_SCRIPT = """
import json, sys
sys.path.insert(0, {tests!r})
from test_decoder_fields import collection, hand_cov, ndarray, META
from covjsonkit.decoder.fields import build_fields

areas = [[[11.0, 48.0], [12.0, 48.0]], [[12.0, 48.0], [13.0, 49.0]], [[11.0, 48.0], [12.0, 48.0]]]
covs = []
for m in (0, 1):
    for t in ("2025-01-01T00:00:00Z", "2025-01-01T06:00:00Z"):
        for i, a in enumerate(areas):
            covs.append(hand_cov({{**META, "number": m, "label": "a%d" % i}}, [t], composite=(["x", "y", "z"],
                [[p[0], p[1], l] for l in (850, 500, 300) for p in a]),
                ranges={{"t": ndarray([float(m + i + j) for j in range(6)])}}))
fs = build_fields(collection(covs))
print(json.dumps([[f["parameter"]["variable"], str(f["time"]["valid_datetime"]), f["vertical"]["level"],
                   f["ensemble"]["member"], f["values"].tolist()] for f in fs.fields]))
print(fs.slots.to_json())
"""


def test_output_order_does_not_depend_on_hash_seed():
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    outputs = set()
    for seed in ("0", "1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        run = subprocess.run(
            [sys.executable, "-c", _DETERMINISM_SCRIPT.format(tests=tests_dir)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        outputs.add(run.stdout)
    assert len(outputs) == 1


def test_repeated_calls_are_identical():
    covjson = encode("MultiPointSeries", forecast([(48.0, 11.0, [1.0, 2.0]), (50.0, 12.0, [3.0, 4.0])]))
    first, second = build_fields(covjson), build_fields(covjson)
    assert first.slots.equals(second.slots)
    assert [f["time"] for f in first.fields] == [f["time"] for f in second.fields]
    for a, b in zip(first.fields, second.fields):
        np.testing.assert_array_equal(a["values"], b["values"])

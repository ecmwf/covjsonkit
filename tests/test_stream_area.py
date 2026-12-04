"""Spec area-series rows, partition order, bounded storage and lifecycle."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from covjsonkit.stream import CovjsonStreamEncoder
from covjsonkit.stream_area import _Spill


def header(polygons=False, levels=()):
    return NS(
        feature_type="polygon" if polygons else "boundingbox",
        domain_type="MultiPointSeries",
        time_axis="date",
        referencing_coordinates=("x", "y"),
        include_z=bool(levels),
        extra={"series_kind": "area"},
        parameters=tuple(NS(id=p, shortname=p, name=p, unit="K", description="") for p in ("a", "b", "absent")),
        request_inventory=((0, "west"), (1, 7)) if polygons else (),
        tag_sets=[frozenset({(0, "west")}), frozenset({(0, "west"), (1, 7)})],
    )


def group(run=0, member=0, time_index=0, levels=()):
    times = tuple(f"2024-01-0{run + 1}T{hour:02d}:00:00Z" for hour in (0, 6, 12))
    return NS(
        coverage_key=(run, member),
        series_times=times,
        time_index=time_index,
        levels=levels,
        n_points=2,
        t=(times[time_index],),
        mars_metadata={"number": member, "Forecast date": times[0]},
    )


def coords(g):
    return NS(group=g, lat=np.array([50.0, 51.0]), lon=np.array([10.0, 11.0]), tag_ids=np.array([0, 1]))


def feed(enc, g, chunks):
    chunks.extend(enc.encode_iter(coords(g)))
    for i, level in enumerate(g.levels or (None,)):
        for param in ("a", "b"):
            if param == "b" and g.time_index == 2:
                continue
            values = np.array([100 * i + 10 * g.time_index + 1.0, 100 * i + 10 * g.time_index + 2.0])
            chunks.extend(enc.encode_iter(NS(group=g, param=param, level=level, values=values)))
    chunks.extend(enc.encode_iter(NS(group=g)))


@pytest.mark.parametrize("cap", [0, 16, 100000])
@pytest.mark.parametrize("fragment", [1, 80, 8 * 1024 * 1024])
@pytest.mark.parametrize("levels", [(), (500,), (500, 850)])
@pytest.mark.parametrize("polygons", [False, True])
def test_area_series_exact_rows(cap, fragment, levels, polygons):
    enc = CovjsonStreamEncoder({"spill_memory_limit": cap}, max_fragment_bytes=fragment, layout="spec")
    chunks = [enc.begin(header(polygons, levels))]
    for time_index in (0, 2):
        feed(enc, group(time_index=time_index, levels=levels), chunks)
    chunks.extend(enc.end_iter())
    raw = b"".join(chunks)
    doc = json.loads(raw)
    assert raw == json.dumps(doc).encode()
    assert doc["domainType"] == "MultiPointSeries"
    assert len(doc["coverages"]) == (2 if polygons else 1)
    assert list(doc["parameters"]) == ["a", "b"]
    for polygon, cov in enumerate(doc["coverages"]):
        points = [1] if polygons and polygon == 1 else [0, 1]
        expected = [[10.0 + p, 50.0 + p] + ([level] if levels else []) for level in levels or (None,) for p in points]
        assert cov["domain"]["axes"]["composite"]["values"] == expected
        assert cov["domain"]["axes"]["t"]["values"] == list(group().series_times)
        for param in ("a", "b"):
            values = [
                None if t == 1 or (param == "b" and t == 2) else 100 * lev + 10 * t + p + 1.0
                for t in range(3)
                for lev in range(max(1, len(levels)))
                for p in points
            ]
            assert cov["ranges"][param] == {
                "type": "NdArray",
                "dataType": "float",
                "shape": [3, len(expected)],
                "axisNames": ["t", "composite"],
                "values": values,
            }
        if polygons:
            assert cov["mars:metadata"]["label"] == ("west" if polygon == 0 else 7)
        else:
            assert "label" not in cov["mars:metadata"]
    assert enc._area_writer.spill is None
    assert enc.spill_bytes == (16 * max(1, len(levels)) * 3 if cap < 100000 else 0)


def test_run_member_polygon_order_and_early_close():
    enc = CovjsonStreamEncoder(layout="spec")
    chunks = [enc.begin(header(True))]
    for run in range(2):
        for member in range(2):
            for t in (0, 2):
                feed(enc, group(run, member, t), chunks)
            # Close on the last planned GroupEnd, before fetching the next unit.
            assert enc.n_coverages == 2 * (2 * run + member + 1)
            assert enc._area_writer.spill is None
    chunks.extend(enc.end_iter())
    coverages = json.loads(b"".join(chunks))["coverages"]
    assert [
        (c["mars:metadata"]["Forecast date"], c["mars:metadata"]["number"], c["mars:metadata"]["label"])
        for c in coverages
    ] == [
        (group(run).series_times[0], member, label) for run in range(2) for member in range(2) for label in ("west", 7)
    ]


@pytest.mark.parametrize("bad", [-1, True, 1.5, "10", None])
def test_spill_limit_validation(bad):
    with pytest.raises(ValueError, match="spill_memory_limit"):
        CovjsonStreamEncoder({"spill_memory_limit": bad})


def test_spill_cap_is_shared_and_migrates_all_rows():
    spill = _Spill(24, 8)
    try:
        spill.put("a", np.array([1.0, 2.0]))
        assert spill.memory_bytes == 16 and spill.file is None
        spill.put("b", np.array([3.0, 4.0]))
        assert spill.memory_bytes == 0 and spill.disk_bytes == 32
        assert spill.read("a", 0, 2).tolist() == [1.0, 2.0]
        assert spill.read("b", 0, 2).tolist() == [3.0, 4.0]
        with pytest.raises(ValueError, match="Duplicate"):
            spill.put("a", np.zeros(2))
        file = spill.file
    finally:
        spill.close()
    assert file.closed


@pytest.mark.parametrize("scenario", ["success", "close", "abandon_finalization", "coords_error", "values_error"])
def test_spill_cleanup(scenario):
    enc = CovjsonStreamEncoder(layout="spec", max_fragment_bytes=80)
    enc.begin(header())
    chunks = []
    g = group()
    feed(enc, g, chunks)
    file = enc._area_writer.spill.file
    assert not file.closed
    if scenario == "success":
        list(enc.end_iter())
    elif scenario == "close":
        enc.close()
        enc.close()
    elif scenario == "abandon_finalization":
        final = enc.end_iter()
        next(final)
        final.close()
    elif scenario == "coords_error":
        bad = coords(group(time_index=2))
        bad.lat[0] += 1
        with pytest.raises(ValueError, match="changed"):
            list(enc.encode_iter(bad))
    elif scenario == "values_error":
        with pytest.raises(ValueError, match="match coordinates"):
            list(enc.encode_iter(NS(group=g, param="a", level=None, values=np.zeros(3))))
    assert file.closed
    assert enc._area_writer.spill is None


def test_finalization_error_closes_spill(monkeypatch):
    enc = CovjsonStreamEncoder(layout="spec")
    enc.begin(header())
    feed(enc, group(), [])
    file = enc._area_writer.spill.file

    def fail(*args):
        raise OSError("disk read error")

    monkeypatch.setattr(enc._area_writer.spill, "read", fail)
    with pytest.raises(OSError, match="disk read error"):
        list(enc.end_iter())
    assert file.closed


def test_all_empty_and_reuse():
    enc = CovjsonStreamEncoder(layout="spec")
    for i in range(2):
        chunks = [enc.begin(header())]
        chunks.extend(enc.encode_iter(coords(group())))
        chunks.extend(enc.end_iter())
        doc = json.loads(b"".join(chunks))
        assert doc["coverages"] == []
        assert doc["parameters"] == {}

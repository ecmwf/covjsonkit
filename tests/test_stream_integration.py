"""Integration guards: MPS point/area routes and both cleanup paths coexist."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from covjsonkit.stream import CovjsonStreamEncoder


def header(kind):
    return NS(
        feature_type="timeseries" if kind == "point" else "polygon",
        domain_type="MultiPointSeries",
        time_axis="date",
        include_z=True,
        referencing_coordinates=("x", "y", "z"),
        extra={"series_kind": kind},
        parameters=(NS(id="1", shortname="p", name="P", description="", unit="K"),),
        request_inventory=((0, "first"), (1, "second")),
        tag_sets=[frozenset({(0, "first")}), frozenset({(1, "second")})],
    )


def blocks():
    g = NS(
        index=0,
        path={},
        t=("2024-01-01T00:00:00Z",),
        params=("1",),
        levels=(500, 850),
        n_points=2,
        mars_metadata={"number": 1},
        series_key=("run", 1),
        coverage_key=("run", 1),
        series_times=("2024-01-01T00:00:00Z", "2024-01-01T06:00:00Z"),
        time_index=0,
    )
    return [
        NS(group=g, lat=np.array([40.0, 50.0]), lon=np.array([10.0, 20.0]), tag_ids=np.array([0, 1])),
        NS(group=g, param="1", level=500, values=np.array([1.0, 2.0])),
        NS(group=g, param="1", level=850, values=np.array([3.0, 4.0])),
        NS(group=g),
    ]


def test_point_area_point_reuse_preserves_route_and_composite_order():
    encoder = CovjsonStreamEncoder({"layout": "spec", "max_point_buffer_bytes": 100000})
    for kind in ("point", "area", "point"):
        out = [encoder.begin(header(kind))]
        for block in blocks():
            out.extend(encoder.encode_iter(block))
        if kind == "area":
            file = encoder._area_writer.spill.file
            assert not file.closed
            assert encoder.point_buffer_estimated_bytes_max == 0
            assert encoder.memory_reservation() == (0, 48)
        else:
            assert encoder._area_writer is None
            assert encoder.point_buffer_estimated_bytes > 0
            assert encoder.memory_reservation() == (0, 0)
        out.extend(encoder.end_iter())
        raw = b"".join(out)
        assert raw == json.dumps(json.loads(raw)).encode()
        covs = json.loads(raw)["coverages"]
        if kind == "point":
            assert len(covs) == 1
            cov = covs[0]
            assert cov["domain"]["axes"]["composite"]["values"] == [
                [10.0, 40.0, 500],
                [10.0, 40.0, 850],
                [20.0, 50.0, 500],
                [20.0, 50.0, 850],
            ]
            assert cov["mars:pointCompositeIndices"] == [[0, 1], [2, 3]]
            assert cov["ranges"]["p"]["values"] == [1.0, 3.0, 2.0, 4.0]
        else:
            assert len(covs) == 2 and file.closed
            assert all("mars:pointCompositeIndices" not in c for c in covs)
            assert [c["mars:metadata"]["label"] for c in covs] == ["first", "second"]
            assert covs[0]["ranges"]["p"]["values"] == [1.0, 3.0, None, None]
        assert encoder._buffered == []
        assert encoder.point_buffer_estimated_bytes == 0


@pytest.mark.parametrize("kind", ["point", "area"])
def test_combined_close_releases_both_resource_kinds(kind):
    encoder = CovjsonStreamEncoder(layout="spec")
    encoder.begin(header(kind))
    for block in blocks():
        list(encoder.encode_iter(block))
    file = encoder._area_writer.spill.file if kind == "area" else None
    encoder.close()
    encoder.close()
    assert encoder._buffered == []
    assert encoder.point_buffer_estimated_bytes == 0
    if file is not None:
        assert file.closed and encoder._area_writer.spill is None


def test_area_ignores_point_refusal_cap():
    encoder = CovjsonStreamEncoder({"layout": "spec", "max_point_buffer_bytes": 1})
    out = [encoder.begin(header("area"))]
    for block in blocks():
        out.extend(encoder.encode_iter(block))
    out.extend(encoder.end_iter())
    assert len(json.loads(b"".join(out))["coverages"]) == 2
    assert encoder.point_buffer_estimated_bytes_max == 0

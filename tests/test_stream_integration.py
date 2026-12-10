"""Integration guards: point MultiPointSeries stream reuse and cleanup."""

import json
from types import SimpleNamespace as NS

import numpy as np

from covjsonkit.stream import CovjsonStreamEncoder


def header():
    return NS(
        feature_type="timeseries",
        domain_type="MultiPointSeries",
        time_axis="date",
        include_z=True,
        referencing_coordinates=("x", "y", "z"),
        extra={},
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
    )
    return [
        NS(group=g, lat=np.array([40.0, 50.0]), lon=np.array([10.0, 20.0]), tag_ids=np.array([0, 1])),
        NS(group=g, param="1", level=500, values=np.array([1.0, 2.0])),
        NS(group=g, param="1", level=850, values=np.array([3.0, 4.0])),
        NS(group=g),
    ]


def test_encoder_reuse_preserves_composite_order_and_releases_buffers():
    encoder = CovjsonStreamEncoder({"layout": "spec", "max_point_buffer_bytes": 100000})
    for _ in range(2):
        out = [encoder.begin(header())]
        for block in blocks():
            out.extend(encoder.encode_iter(block))
        assert encoder.point_buffer_estimated_bytes > 0
        out.extend(encoder.end_iter())
        raw = b"".join(out)
        assert raw == json.dumps(json.loads(raw)).encode()
        covs = json.loads(raw)["coverages"]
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
        assert encoder._buffered == []
        assert encoder.point_buffer_estimated_bytes == 0


def test_close_releases_buffered_arrays_and_is_idempotent():
    encoder = CovjsonStreamEncoder(layout="spec")
    encoder.begin(header())
    for block in blocks():
        list(encoder.encode_iter(block))
    assert encoder._buffered
    encoder.close()
    encoder.close()
    assert encoder._buffered == []
    assert encoder.point_buffer_estimated_bytes == 0

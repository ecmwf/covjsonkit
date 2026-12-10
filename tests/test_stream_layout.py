"""Both stream layout policies over structural blocks, with exact JSON serialization."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from covjsonkit.stream import CovjsonStreamEncoder, spec_composite_tuples


def encode(domain, layout, levels=(), n=2, limit=80, time_axis="date"):
    header = SimpleNamespace(
        feature_type={
            "MultiPoint": "boundingbox",
            "PointSeries": "timeseries",
            "VerticalProfile": "verticalprofile",
            "Trajectory": "trajectory",
        }[domain],
        domain_type=domain,
        time_axis=time_axis,
        parameters=(),
        extra={},
        referencing_coordinates=("x", "y", "z") if levels else ("x", "y"),
        include_z=bool(levels),
        layout=layout,
    )
    p = SimpleNamespace(id="167", shortname="2t", name="Temperature", unit="K", description="é")
    header.parameters = (p,)
    group = SimpleNamespace(
        index=0,
        path={},
        t=("2024-01-01T00:00:00Z",),
        params=("167",),
        levels=levels,
        n_points=n,
        mars_metadata={"class": "od"},
    )
    encoder = CovjsonStreamEncoder(layout=layout, max_fragment_bytes=limit)
    result = [encoder.begin(header)]
    result.extend(
        encoder.encode_iter(
            SimpleNamespace(group=group, lat=np.arange(n, dtype=float), lon=np.arange(n, dtype=float) + 10)
        )
    )
    for level in levels or (None,):
        result.extend(
            encoder.encode_iter(SimpleNamespace(group=group, param="167", level=level, values=np.full(n, 1e-5)))
        )
    result.extend(encoder.encode_iter(SimpleNamespace(group=group)))
    result.append(encoder.end())
    return b"".join(result), result


@pytest.mark.parametrize("domain", ["MultiPoint", "PointSeries", "VerticalProfile", "Trajectory"])
@pytest.mark.parametrize("levels", [(), (500,), (500, 850)])
@pytest.mark.parametrize("layout", ["legacy", "spec"])
def test_layout_axes_references_and_bytes(domain, levels, layout):
    raw, _ = encode(domain, layout, levels)
    doc = json.loads(raw)
    assert raw == json.dumps(doc).encode()
    cov = doc["coverages"][0]
    axes = cov["domain"]["axes"]
    if layout == "legacy":
        assert len(doc["referencing"]) == 1
        if domain in ("MultiPoint", "Trajectory"):
            values = axes["composite"]["values"][0]
            assert values[-3:-1] == [0.0, 10.0]
        else:
            assert list(axes) == ["latitude", "longitude", "levelist", "t"]
    else:
        assert [r["coordinates"] for r in doc["referencing"]] == (
            [["x", "y"]] + ([["z"]] if levels else []) + [["t"]]
            if domain == "VerticalProfile"
            else [["x", "y"], ["t"]] + ([["z"]] if levels else [])
        )
        if domain in ("MultiPoint", "Trajectory"):
            assert axes["composite"]["values"][0] == (["2024-01-01T00:00:00Z"] if domain == "Trajectory" else []) + [
                10.0,
                0.0,
            ] + ([levels[0]] if levels else [])
        else:
            assert list(axes) == ["x", "y"] + (["z"] if levels else []) + ["t"]


@pytest.mark.parametrize("domain", ["MultiPoint", "PointSeries", "VerticalProfile", "Trajectory"])
def test_spec_scalar_range(domain):
    raw, _ = encode(domain, "spec", n=1)
    rng = json.loads(raw)["coverages"][0]["ranges"]["2t"]
    assert rng == {"type": "NdArray", "dataType": "float", "shape": [], "axisNames": [], "values": [1e-5]}


@pytest.mark.parametrize("levels", [(), (500, 850)])
def test_spec_array_fragments_are_bounded_and_invariant(levels):
    small, pieces = encode("MultiPoint", "spec", levels, n=2000, limit=128)
    large, _ = encode("MultiPoint", "spec", levels, n=2000, limit=1000000)
    assert small == large
    # Structural fragments are not subject to the array fragment bound.
    assert all(len(piece) <= 128 for piece in pieces if piece.startswith((b"[", b", [", b"1e-05", b", 1e-05")))


def test_spec_float_null_and_signed_zero_formatting():
    lat, lon = np.array([1e-5, -0.0, np.nan]), np.array([2e-6, 0.0, np.inf])
    expected = [[2e-6, 1e-5], [0.0, -0.0], [None, None]]
    assert spec_composite_tuples(lat, lon, None, False) == json.dumps(expected).encode()[1:-1]


def test_legacy_default_and_layout_validation():
    assert CovjsonStreamEncoder().layout == "legacy"
    assert CovjsonStreamEncoder({"layout": "spec"}).layout == "spec"
    with pytest.raises(ValueError, match="layout"):
        CovjsonStreamEncoder(layout="invalid")


def test_spec_hdate_trajectory_stays_fragmented_and_streamed():
    raw, pieces = encode("Trajectory", "spec", n=2000, limit=128, time_axis="hdate")
    large, _ = encode("Trajectory", "spec", n=2000, limit=1000000, time_axis="hdate")
    assert raw == large
    assert b'"Coverage"' in pieces[1]
    cov = json.loads(raw)["coverages"][0]
    assert cov["domain"]["axes"]["composite"]["values"][0] == ["2024-01-01T00:00:00Z", 10.0, 0.0]
    assert all(len(piece) <= 128 for piece in pieces if piece.startswith((b"[", b", [")))

"""Horizontal request indices are independent of level count in both encoders."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import chain, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree
from test_encoder_labels import tagged
from test_encoder_no_data_points import make_null_point

from covjsonkit.api import Covjsonkit
from covjsonkit.stream import CovjsonStreamEncoder


@pytest.mark.parametrize("levels", [(850,), (850, 500), (850, 500, 1000)])
@pytest.mark.parametrize("labelled", [False, True])
def test_horizontal_index_stream_encoder_bytes_and_decoder_round_trip(levels, labelled):
    labels = ["North", "West", "Duplicate"] if labelled else [None] * 3
    tags = [{(1, labels[1]), (2, labels[2])}, {(0, labels[0])}]
    tree = chain(
        TensorIndexTree(),
        node("class", ("od",)),
        node("date", (np.datetime64("2025-01-01T00:00:00"),)),
        node("levtype", ("pl",)),
        node("levelist", levels),
        node("param", ("130",)),
        node("step", (0, 6)),
        node("stream", ("oper",)),
        node("type", ("fc",)),
    )
    # For multiple levels West has a null level; North is entirely null.
    west = [
        None if li == 0 and len(levels) > 1 else float(10 * li + ti) for li in range(len(levels)) for ti in range(2)
    ]
    factory = tagged(make_null_point, {(48.0, 11.0): tags[0], (50.0, 12.0): tags[1]})
    parent = tip(tree)
    parent.add_child(factory(48.0, 11.0, west))
    parent.add_child(factory(50.0, 12.0, [None] * len(west)))
    oracle = Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope(tree)
    expected = oracle["coverages"][0]
    head = NS(
        feature_type="timeseries",
        domain_type="MultiPointSeries",
        time_axis="date",
        include_z=True,
        referencing_coordinates=("x", "y", "z"),
        extra={},
        parameters=(NS(id="130", shortname="t", name="Temperature", description="", unit="K"),),
        tag_sets=[frozenset(t) for t in tags],
    )
    encoder = CovjsonStreamEncoder(layout="spec")
    chunks = [encoder.begin(head)]
    for ti, time in enumerate(("2025-01-01T00:00:00Z", "2025-01-01T06:00:00Z")):
        group = NS(
            index=ti,
            path={},
            t=(time,),
            params=("130",),
            levels=levels,
            n_points=2,
            mars_metadata=expected["mars:metadata"],
        )
        blocks = [NS(group=group, lat=np.array([48.0, 50.0]), lon=np.array([11.0, 12.0]), tag_ids=np.array([0, 1]))]
        for li, level in enumerate(levels):
            blocks.append(
                NS(group=group, param="130", level=level, values=np.array([west[li * 2 + ti], None], dtype=float))
            )
        blocks.append(NS(group=group))
        for block in blocks:
            chunks.extend(encoder.encode_iter(block))
    chunks.append(encoder.end())
    streamed = json.loads(b"".join(chunks))
    actual = streamed["coverages"][0]
    assert json.dumps(actual).encode() == json.dumps(expected).encode()
    assert actual["mars:pointCompositeIndices"] == [1, 0, 0]
    composite = actual["domain"]["axes"]["composite"]["values"]
    for point_index in actual["mars:pointCompositeIndices"]:
        assert [composite[point_index * len(levels) + li][2] for li in range(len(levels))] == list(levels)
    for document in (oracle, streamed):
        for legacy in (False, True):
            ds = Covjsonkit().decode(document).to_xarray(legacy=legacy)
            assert ds.sizes["points"] == 3
            assert ds.longitude.values.tolist() == [12.0, 11.0, 11.0]
            if labelled:
                assert ds.label.values.tolist() == labels
            else:
                assert "label" not in ds.coords
            variable = next(iter(ds.data_vars.values()))
            assert np.isnan(variable.isel(points=0)).all()
            np.testing.assert_array_equal(variable.isel(points=1), variable.isel(points=2))
            assert set(np.atleast_1d(ds.levelist.values)) == set(levels)
            for li, level in enumerate(levels):
                values = variable.sel(levelist=level) if "levelist" in variable.dims else variable
                np.testing.assert_allclose(
                    values.isel(points=1).values.ravel(),
                    [np.nan, np.nan] if li == 0 and len(levels) > 1 else [10 * li, 10 * li + 1],
                    equal_nan=True,
                )

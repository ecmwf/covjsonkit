"""Area features (polygon, bounding box, circle, frame, shapefile) take no labels.

Labels apply to point features only. An area tree that carries polytope tags must give exactly the
output of the same tree without tags: one MultiPoint coverage per (date, number, step), no ``label``
and no per-area grouping, as before labels existed.
"""

import numpy as np
import pytest
from area_helpers import (
    AREA_KINDS,
    DECODERS,
    TAGS,
    P,
    Q,
    area_tree,
    decoded,
    encode_area,
)
from conftest import make_point, month_tree, reforecast_separate_datetime_tree

MONTH_KINDS = ["polygon", "boundingbox", "circle"]


@pytest.mark.parametrize("kind", AREA_KINDS)
@pytest.mark.parametrize("step", [(0,), (0, 6)])
def test_tags_ignored(kind, step):
    tagged = encode_area(kind, area_tree(TAGS, step=step))
    plain = encode_area(kind, area_tree({}, step=step))
    assert tagged == plain
    assert len(plain["coverages"]) == len(step)
    for coverage in tagged["coverages"]:
        assert "label" not in coverage["mars:metadata"]
        # All four grid points, once each: no per-area split and no duplicated overlap cell
        assert len(coverage["domain"]["axes"]["composite"]["values"]) == 4


@pytest.mark.parametrize("kind", AREA_KINDS)
def test_unlabelled_tags_ignored(kind):
    unlabelled = {"row48": {(0, None)}, "row49": {(0, None), (1, None)}, "row50": {(1, None)}}
    assert encode_area(kind, area_tree(unlabelled, step=(0, 6))) == encode_area(kind, area_tree({}, step=(0, 6)))


@pytest.mark.parametrize("kind", AREA_KINDS)
def test_untagged_layout(kind):
    (coverage,) = encode_area(kind, area_tree({}))["coverages"]
    assert [tuple(p[:2]) for p in coverage["domain"]["axes"]["composite"]["values"]] == [
        (11.0, 48.0),
        (11.1, 48.0),
        (11.5, 49.0),
        (12.0, 50.0),
    ]
    assert list(coverage["ranges"].values())[0]["values"] == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("kind", ["polygon", "boundingbox", "circle"])
def test_levels_tags_ignored(kind):
    tagged = encode_area(kind, area_tree(TAGS, levels=(500, 850)))
    assert tagged == encode_area(kind, area_tree({}, levels=(500, 850)))
    (coverage,) = tagged["coverages"]
    assert list(coverage["ranges"].values())[0]["values"] == [1.0, 2.0, 3.0, 4.0, 101.0, 102.0, 103.0, 104.0]


def month_factory(tagged):
    def factory(lat, lon, result):
        point = make_point(lat, lon, result)
        if tagged:
            tags = {48.0: {P}, 49.0: {P, Q}, 50.0: {Q}}[lat]
            point.tags.update(tags)
            point.children[0].tags.update(tags)
        return point

    return factory


@pytest.mark.parametrize("kind", MONTH_KINDS)
def test_month_tags_ignored(kind):
    points = [(48.0, 11.0, [1.0, 2.0]), (49.0, 11.5, [3.0, 4.0]), (50.0, 12.0, [5.0, 6.0])]
    tagged = encode_area(kind, month_tree(points, point_factory=month_factory(True)), "from_polytope_month")
    plain = encode_area(kind, month_tree(points, point_factory=month_factory(False)), "from_polytope_month")
    assert tagged == plain
    assert len(plain["coverages"]) == 2  # one per month
    assert all("label" not in c["mars:metadata"] for c in tagged["coverages"])


def test_reforecast_separate_datetime_tags_ignored():
    def factory_for(tagged):
        def factory(lat, lon, result):
            point = make_point(lat, lon, result)
            if tagged:
                point.children[0].tags.update({48.0: {P}, 50.0: {P, Q}}[lat])
            return point

        return factory

    hdates = (np.datetime64("2025-07-14T00:00:00"),)
    times = (np.timedelta64(0, "h"),)
    points = [(48.0, 11.0, [1.0]), (50.0, 12.0, [2.0])]
    outputs = [
        encode_area(
            "polygon",
            reforecast_separate_datetime_tree(points, hdates, times, point_factory=factory_for(tagged)),
            "from_polytope_reforecast",
        )
        for tagged in (True, False)
    ]
    assert outputs[0] == outputs[1]
    (coverage,) = outputs[0]["coverages"]
    assert "label" not in coverage["mars:metadata"]
    assert len(coverage["domain"]["axes"]["composite"]["values"]) == 2


@pytest.mark.parametrize("decoder", DECODERS, ids=lambda d: d.__name__)
def test_decoder_single_dataset(decoder):
    """Area decoders return one dataset, not a list per area."""
    covjson = encode_area("polygon", area_tree(TAGS, step=(0, 6)))
    ds = decoder(covjson).to_xarray()
    assert not isinstance(ds, list)
    assert ds.sizes["points"] == 4
    assert "label" not in ds.attrs
    assert len(decoded(covjson, decoder)) == 1

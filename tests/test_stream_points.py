"""Spec identity/range assembly, including sparse cells and explicit memory refusal."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from covjsonkit.stream import CovjsonStreamEncoder


def header(domain="MultiPointSeries", levels=(), table=None):
    return NS(
        domain_type=domain,
        feature_type="timeseries" if domain != "VerticalProfile" else "verticalprofile",
        time_axis="date",
        parameters=(NS(id="1", shortname="p", description="", unit="K", name="P"),),
        referencing_coordinates=("x", "y"),
        include_z=bool(levels),
        extra={},
        tag_sets=table if table is not None else [frozenset({(0, "north"), (2, 7)}), frozenset({(1, None)})],
        request_inventory=((0, "north"), (1, None), (2, 7)),
    )


def group(index, coords=((50, 10), (40, 20)), levels=(), values=None, tags=(0, 1)):
    g = NS(
        index=index,
        path={},
        t=(f"2024-01-01T{index:02}:00:00Z",),
        params=("1",),
        levels=levels,
        n_points=len(coords),
        mars_metadata={"class": "od", "number": 1},
    )
    a = np.array(coords, dtype=float)
    out = [NS(group=g, lat=a[:, 0], lon=a[:, 1], tag_ids=np.array(tags, dtype=np.int32))]
    for li, level in enumerate(levels or (None,)):
        vals = np.array(values if values is not None else [10 + li, np.nan], dtype=float)
        out.append(NS(group=g, param="1", level=level, values=vals))
    out.append(NS(group=g))
    return out


def encode(head, groups, **config):
    encoder = CovjsonStreamEncoder({"layout": "spec", **config})
    chunks = [encoder.begin(head)]
    for block in groups:
        chunks.extend(encoder.encode_iter(block))
    chunks.append(encoder.end())
    raw = b"".join(chunks)
    assert raw == json.dumps(json.loads(raw)).encode()
    return json.loads(raw), encoder


@pytest.mark.parametrize("levels", [(), (500, 850)])
def test_mps_point_major_levels_sorted_unique_and_typed_mapping(levels):
    doc, encoder = encode(header(levels=levels), group(0, levels=levels) + group(1, levels=levels))
    cov = doc["coverages"][0]
    composite = cov["domain"]["axes"]["composite"]["values"]
    assert composite == (
        [[20.0, 40.0, 500], [20.0, 40.0, 850], [10.0, 50.0, 500], [10.0, 50.0, 850]]
        if levels
        else [[20.0, 40.0], [10.0, 50.0]]
    )
    assert cov["mars:pointCompositeIndices"] == [1, 0, 1]
    assert cov["mars:pointLabels"] == ["north", None, 7]
    assert cov["ranges"]["p"]["values"] == ([None, None, 10.0, 11.0] * 2 if levels else [None, 10.0] * 2)
    assert cov["ranges"]["p"]["shape"] == [2, 4 if levels else 2]
    assert cov["ranges"]["p"]["axisNames"] == ["t", "composite"]
    assert encoder.point_buffer_estimated_bytes == 0
    assert encoder.point_buffer_estimated_bytes_max > 0
    assert encoder.max_point_buffer_bytes is None


def test_mps_sparse_cells_use_one_canonical_domain_and_null_padding():
    doc, _ = encode(
        header(),
        group(0, coords=((50, 10),), values=[1], tags=(0,)) + group(1, coords=((40, 20),), values=[2], tags=(1,)),
    )
    cov = doc["coverages"][0]
    assert cov["ranges"]["p"]["values"] == [None, 1.0, 2.0, None]
    assert cov["mars:pointCompositeIndices"] == [1, 0, 1]


@pytest.mark.parametrize("domain", ["PointSeries", "VerticalProfile"])
def test_point_coverages_expand_requests_labels_and_null_points(domain):
    doc, _ = encode(header(domain), group(0))
    covs = doc["coverages"]
    assert len(covs) == 3
    assert [c["mars:metadata"].get("label") for c in covs] == ["north", None, 7]
    assert [c["ranges"]["p"]["values"] for c in covs] == [[10.0], [None], [10.0]]
    assert "label" not in covs[1]["mars:metadata"]


def test_unlabelled_mapping_and_no_scalar_mps_shape():
    head = header(table=[frozenset({(0, None), (1, None)})])
    doc, _ = encode(head, group(0, coords=((50, 10),), values=[1e-5], tags=(0,)))
    cov = doc["coverages"][0]
    assert cov["mars:pointCompositeIndices"] == [0, 0]
    assert "mars:pointLabels" not in cov
    assert cov["ranges"]["p"]["shape"] == [1, 1]


def test_point_buffer_cap_refuses_before_retaining_more_arrays_and_close_releases():
    enc = CovjsonStreamEncoder({"layout": "spec", "max_point_buffer_bytes": 1})
    enc.begin(header())
    with pytest.raises(ValueError, match="max_point_buffer_bytes"):
        list(enc.encode_iter(group(0)[0]))
    assert enc._buffered == []
    enc.close()
    assert enc.point_buffer_estimated_bytes == 0


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "32"])
def test_point_cap_requires_positive_integer(bad):
    with pytest.raises(ValueError, match="max_point_buffer_bytes"):
        CovjsonStreamEncoder({"max_point_buffer_bytes": bad})


def test_legacy_ignores_the_spec_point_buffer_cap():
    enc = CovjsonStreamEncoder({"layout": "legacy", "max_point_buffer_bytes": 1})
    chunks = [enc.begin(header("PointSeries"))]
    for block in group(0):
        chunks.extend(enc.encode_iter(block))
    chunks.append(enc.end())
    assert len(json.loads(b"".join(chunks))["coverages"]) == 2
    assert enc.point_buffer_estimated_bytes_max == 0


def test_bad_tag_ids_and_value_lengths_are_rejected():
    blocks = group(0)
    blocks[0].tag_ids = np.array([0, 9])
    with pytest.raises(ValueError, match="tag id"):
        encode(header(), blocks)
    blocks = group(0)
    blocks[1].values = np.zeros(1)
    with pytest.raises(ValueError, match="equal lengths"):
        encode(header(), blocks)


def test_partial_levels_share_one_series_and_keep_null_cells():
    blocks = group(0, levels=(500, 850)) + group(1, levels=(500,))
    doc, _ = encode(header(levels=(500, 850)), blocks)
    assert len(doc["coverages"]) == 1
    cov = doc["coverages"][0]
    assert cov["ranges"]["p"]["shape"] == [2, 4]
    assert cov["ranges"]["p"]["values"] == [None, None, 10.0, 11.0, None, None, 10.0, None]
    assert cov["mars:pointCompositeIndices"] == [1, 0, 1]
    composite = cov["domain"]["axes"]["composite"]["values"]
    for point_index in cov["mars:pointCompositeIndices"]:
        assert [composite[point_index * 2 + level][2] for level in range(2)] == [500, 850]


def test_raw_run_identity_is_independent_of_equal_display_metadata():
    first, second = group(0), group(1)
    first[0].group.series_key = ("run-a", 1)
    second[0].group.series_key = ("run-b", 1)
    doc, _ = encode(header(), first + second)
    assert len(doc["coverages"]) == 2


def test_sparse_domain_expansion_is_checked_before_output_allocation():
    blocks = group(0, coords=((50, 10),), levels=(500,), values=[1], tags=(0,))
    blocks += group(1, coords=((40, 20),), levels=(850,), values=[2], tags=(1,))
    _, enc = encode(header(levels=(500, 850)), blocks)
    # Input fits, but the union-domain Cartesian matrix needs an extra reservation.
    cap = enc.point_buffer_estimated_bytes_max - 1
    with pytest.raises(ValueError, match="max_point_buffer_bytes"):
        encode(header(levels=(500, 850)), blocks, max_point_buffer_bytes=cap)


def test_position_level_axes_and_metadata_follow_each_expanded_coverage():
    head = header("PointSeries", levels=(500, 850))
    head.feature_type = "position"
    doc, _ = encode(head, group(0, levels=(500, 850)))
    assert [c["mars:metadata"]["levelist"] for c in doc["coverages"]] == [500, 850] * 3
    assert [c["domain"]["axes"]["z"]["values"] for c in doc["coverages"]] == [[500], [850]] * 3


@pytest.mark.parametrize("config", [{}, {"max_point_buffer_bytes": None}])
def test_default_or_null_point_limit_keeps_estimates_without_refusal(config):
    encoder = CovjsonStreamEncoder({"layout": "spec", **config})
    encoder.begin(header())
    assert encoder.max_point_buffer_bytes is None
    # Model a realistic large ensemble without allocating its whole collection.
    estimate = 1000 * 51 * 40 * 72
    encoder._charge_point_bytes(estimate)
    assert estimate > 32 * 1024 * 1024
    assert encoder.point_buffer_estimated_bytes_max == estimate
    encoder.close()


def test_point_present_at_a_later_instant_only_keeps_identity_label_and_order():
    # (50, 10) is "north" and absent from the first instant: it must still lead the request order.
    blocks = group(0, coords=((40, 20),), values=[1], tags=(1,)) + group(1, values=[2, 3], tags=(0, 1))
    doc, _ = encode(header("PointSeries"), blocks)
    covs = doc["coverages"]
    assert [c["mars:metadata"].get("label") for c in covs] == ["north", None, 7]
    assert [(c["domain"]["axes"]["y"]["values"], c["domain"]["axes"]["x"]["values"]) for c in covs] == [
        ([50.0], [10.0]),
        ([40.0], [20.0]),
        ([50.0], [10.0]),
    ]
    assert [c["ranges"]["p"]["values"] for c in covs] == [[None, 2.0], [1.0, 3.0], [None, 2.0]]
    assert all(c["domain"]["axes"]["t"]["values"] == ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"] for c in covs)


@pytest.mark.parametrize("domain", ["PointSeries", "VerticalProfile", "MultiPointSeries"])
def test_group_without_any_field_has_no_coverage(domain):
    absent = group(0)
    absent[0].group.params = ()
    del absent[1]  # no values block: the field does not exist
    present = group(1, values=[5, 6])
    present[0].group.mars_metadata = {"class": "od", "number": 2}  # a different series
    doc, _ = encode(header(domain), absent + present)
    assert doc["coverages"]
    assert all(c["ranges"] for c in doc["coverages"])
    assert {c["mars:metadata"]["number"] for c in doc["coverages"]} == {2}
    assert list(doc["parameters"]) == ["p"]


def test_field_of_nulls_is_kept():
    blocks = group(0, values=[np.nan, np.nan])
    doc, _ = encode(header("PointSeries"), blocks)
    assert [c["ranges"]["p"]["values"] for c in doc["coverages"]] == [[None]] * 3


def two_parameters(head):
    head.parameters += (NS(id="2", shortname="q", description="", unit="K", name="Q"),)
    return head


def with_second_parameter(blocks):
    """Each values block followed by a second parameter's, at ten times the values."""
    result = []
    for block in blocks:
        result.append(block)
        if hasattr(block, "values"):
            result.append(NS(group=block.group, param="2", level=block.level, values=block.values * 10))
    for block in result:
        if hasattr(block, "lat"):
            block.group.params = ("1", "2")
    return result


@pytest.mark.parametrize("levels", [(), (500, 850)])
def test_multipoint_series_keeps_every_parameter(levels):
    blocks = with_second_parameter(group(0, levels=levels, values=[1, 2]) + group(1, levels=levels, values=[3, 4]))
    doc, _ = encode(two_parameters(header(levels=levels)), blocks)
    cov = doc["coverages"][0]
    assert list(cov["ranges"]) == ["p", "q"] and list(doc["parameters"]) == ["p", "q"]
    assert cov["ranges"]["q"]["values"] == [v * 10 if v is not None else None for v in cov["ranges"]["p"]["values"]]
    assert cov["ranges"]["q"]["shape"] == cov["ranges"]["p"]["shape"]


@pytest.mark.parametrize("domain", ["PointSeries", "VerticalProfile"])
def test_point_coverages_keep_every_parameter(domain):
    blocks = with_second_parameter(group(0, values=[1, 2]) + group(1, values=[3, 4]))
    doc, _ = encode(two_parameters(header(domain)), blocks)
    assert list(doc["parameters"]) == ["p", "q"]
    assert doc["coverages"] and all(list(c["ranges"]) == ["p", "q"] for c in doc["coverages"])
    for c in doc["coverages"]:
        assert c["ranges"]["q"]["values"] == [v * 10 if v is not None else None for v in c["ranges"]["p"]["values"]]

"""Requested no-data points survive pruning of absent fields and instants."""

import numpy as np
import pytest
from conftest import forecast_tree
from test_encoder_defects import field_point
from test_encoder_labels import tagged

from covjsonkit.api import Covjsonkit


@pytest.mark.parametrize("feature", ["Position", "PointSeries"])
@pytest.mark.parametrize("labelled", [True, False])
@pytest.mark.parametrize("bitmap", [True, False])
def test_missing_point_is_not_a_missing_field(feature, labelled, bitmap):
    labels = ["missing", "available"] if labelled else [None, None]
    factory = tagged(field_point, {(48.0, 11.0): [(1, labels[1])], (50.0, 12.0): [(0, labels[0])]})
    middle = np.nan if bitmap else None
    tree = forecast_tree(
        [(48.0, 11.0, [1.0, middle, 3.0, None, None, None]), (50.0, 12.0, [None] * 6)],
        step=(0, 6, 12),
        point_factory=factory,
    )
    current = tree
    while current.axis.name != "param":
        current = current.children[0]
    current.values = ("167", "228")
    result = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    assert list(result["parameters"]) == ["2t"]  # tp is absent for every point/time
    expected_times = ["2025-01-01T00:00:00Z", "2025-01-01T12:00:00Z"]
    if bitmap:
        expected_times.insert(1, "2025-01-01T06:00:00Z")
    for coverage in result["coverages"]:
        assert coverage["domain"]["axes"]["t"]["values"] == expected_times
        assert list(coverage["ranges"]) == ["2t"]
    if feature == "Position":
        assert len(result["coverages"]) == 2
        missing, available = result["coverages"]
        assert missing["domain"]["axes"]["y"]["values"] == [50.0]
        assert missing["ranges"]["2t"]["values"] == [None] * len(expected_times)
        assert available["ranges"]["2t"]["values"] == ([1.0, None, 3.0] if bitmap else [1.0, 3.0])
        assert [c["mars:metadata"].get("label") for c in result["coverages"]] == labels
    else:
        assert len(result["coverages"]) == 1
        coverage = result["coverages"][0]
        assert coverage["mars:pointCompositeIndices"] == [1, 0]
        assert coverage.get("mars:pointLabels") == (labels if labelled else None)
        assert coverage["ranges"]["2t"]["values"] == (
            [1.0, None, None, None, 3.0, None] if bitmap else [1.0, None, 3.0, None]
        )

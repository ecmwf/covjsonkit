"""Regression tests for defects identified by the streaming golden corpus."""

import json

import numpy as np
import pytest
from conftest import forecast_tree

from covjsonkit.api import Covjsonkit


@pytest.mark.parametrize("feature", ["BoundingBox", "Circle", "Frame", "Polygon", "Position", "PointSeries"])
def test_bitmap_nan_is_json_null(feature):
    tree = forecast_tree([(48.0, 11.0, [np.nan]), (50.0, 12.0, [2.0])])
    result = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    values = [v for cov in result["coverages"] for v in cov["ranges"]["2t"]["values"]]
    assert values == [None, 2.0]
    json.dumps(result, allow_nan=False)
"""Non-EFAS hindcasts retain hdate + time and split coverages by run (#148)."""

import numpy as np
from conftest import reforecast_separate_datetime_tree

from covjsonkit.api import Covjsonkit

HDATES = (np.datetime64("2025-07-14T00:00:00"), np.datetime64("2025-07-15T00:00:00"))
TIMES = (np.timedelta64(0, "h"), np.timedelta64(6, "h"))


def encode(values, hdates=HDATES, steps=(0,), stream="enfh"):
    tree = reforecast_separate_datetime_tree([(48.0, 11.0, values)], hdates, TIMES, step=steps, stream=stream)
    return Covjsonkit().encode("CoverageCollection", "PointSeries").from_polytope_reforecast(tree)


def test_enfh_forecast_date_includes_time_offset():
    covjson = encode([1.0, 2.0, 3.0, 4.0], hdates=HDATES[:1], steps=(0, 12))
    assert [
        (c["mars:metadata"]["Forecast date"], c["domain"]["axes"]["t"]["values"], c["ranges"]["2t"]["values"])
        for c in covjson["coverages"]
    ] == [
        ("2025-07-14T00:00:00Z", ["2025-07-14T00:00:00Z", "2025-07-14T12:00:00Z"], [1.0, 3.0]),
        ("2025-07-14T06:00:00Z", ["2025-07-14T06:00:00Z", "2025-07-14T18:00:00Z"], [2.0, 4.0]),
    ]
    assert all("hdate" not in c["mars:metadata"] and "time" not in c["mars:metadata"] for c in covjson["coverages"])


def test_enfh_multiple_hdates_and_times_one_coverage_per_run():
    covjson = encode([1.0, 2.0, 3.0, 4.0])
    assert [c["mars:metadata"]["Forecast date"] for c in covjson["coverages"]] == [
        "2025-07-14T00:00:00Z",
        "2025-07-14T06:00:00Z",
        "2025-07-15T00:00:00Z",
        "2025-07-15T06:00:00Z",
    ]


def test_efcl_still_has_no_forecast_date():
    covjson = encode([1.0, 2.0, 3.0, 4.0], stream="efcl")
    assert len(covjson["coverages"]) == 1
    assert "Forecast date" not in covjson["coverages"][0]["mars:metadata"]


def test_labelled_enfh_multipointseries_two_runs():
    from conftest import make_point
    from test_encoder_labels import tagged

    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [10.0, 20.0, 30.0, 40.0])],
        HDATES[:1],
        TIMES,
        step=(0, 12),
        stream="enfh",
        point_factory=tagged(make_point, {(48.0, 11.0): [(1, "West")], (50.0, 12.0): [(0, "East")]}),
    )
    cj = Covjsonkit().encode("CoverageCollection", "timeseries").from_polytope_reforecast(tree)
    assert cj["domainType"] == "MultiPointSeries"
    assert len(cj["coverages"]) == 2
    for cov in cj["coverages"]:
        assert cov["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0], [12.0, 50.0]]
        assert cov["mars:pointCompositeIndices"] == [1, 0]
        assert cov["mars:pointLabels"] == ["East", "West"]
        assert cov["ranges"]["2t"]["shape"] == [2, 2]
        assert "label" not in cov["mars:metadata"]
        assert "hdate" not in cov["mars:metadata"] and "time" not in cov["mars:metadata"]
    first, second = cj["coverages"]
    assert first["mars:metadata"]["Forecast date"] == "2025-07-14T00:00:00Z"
    assert second["mars:metadata"]["Forecast date"] == "2025-07-14T06:00:00Z"
    assert first["domain"]["axes"]["t"]["values"] == ["2025-07-14T00:00:00Z", "2025-07-14T12:00:00Z"]
    assert second["domain"]["axes"]["t"]["values"] == ["2025-07-14T06:00:00Z", "2025-07-14T18:00:00Z"]
    assert first["ranges"]["2t"]["values"] == [1.0, 10.0, 3.0, 30.0]
    assert second["ranges"]["2t"]["values"] == [2.0, 20.0, 4.0, 40.0]

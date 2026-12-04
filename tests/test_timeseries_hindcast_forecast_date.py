"""Non-EFAS hindcasts retain hdate + time and split coverages by run (#148)."""

import numpy as np
from conftest import reforecast_separate_datetime_tree

from covjsonkit.api import Covjsonkit

HDATES = (np.datetime64("2025-07-14T00:00:00"), np.datetime64("2025-07-15T00:00:00"))
TIMES = (np.timedelta64(0, "h"), np.timedelta64(6, "h"))


def encode(values, hdates=HDATES, steps=(0,), stream="enfh"):
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, values)], hdates, TIMES, step=steps, stream=stream
    )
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
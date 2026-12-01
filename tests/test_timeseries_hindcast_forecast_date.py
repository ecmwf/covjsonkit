"""Non-EFAS hindcast (e.g. ``stream=enfh``) ``"Forecast date"`` is the real run time.

``hdate``/``time`` are removed from ``mars:metadata`` by the TimeSeries reforecast
encoder, so ``"Forecast date"`` must carry the full run reference ``hdate + time``
(the same rule as the shared reforecast path and the efas forecast path). Each
``(hdate, time)`` run is therefore its own coverage.
"""

import numpy as np
import pytest
from conftest import reforecast_separate_datetime_tree

from covjsonkit.api import Covjsonkit

HDATES = (np.datetime64("2025-07-14T00:00:00"), np.datetime64("2025-07-15T00:00:00"))
TIMES = (np.timedelta64(0, "h"), np.timedelta64(6, "h"))
STEPS = (0, 12)


def _encoder(feature):
    return Covjsonkit().encode("CoverageCollection", feature)


def _runs(covjson):
    return [
        (
            c["mars:metadata"]["Forecast date"],
            c["domain"]["axes"]["t"]["values"],
            next(iter(c["ranges"].values()))["values"],
        )
        for c in covjson["coverages"]
    ]


def test_enfh_pointseries_forecast_date_includes_time_offset():
    # Layout product(hdate, step, time): s0t0, s0t6, s12t0, s12t6.
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], HDATES[:1], TIMES, step=STEPS, stream="enfh"
    )
    covjson = _encoder("PointSeries").from_polytope_reforecast(tree)

    assert covjson["domainType"] == "PointSeries"
    assert _runs(covjson) == [
        ("2025-07-14T00:00:00Z", ["2025-07-14T00:00:00Z", "2025-07-14T12:00:00Z"], [1.0, 3.0]),
        ("2025-07-14T06:00:00Z", ["2025-07-14T06:00:00Z", "2025-07-14T18:00:00Z"], [2.0, 4.0]),
    ]
    for cov in covjson["coverages"]:
        meta = cov["mars:metadata"]
        assert "hdate" not in meta and "time" not in meta
        assert meta["stream"] == "enfh"


def test_enfh_two_time_offsets_on_one_hdate_are_separate_coverages():
    tree = reforecast_separate_datetime_tree([(48.0, 11.0, [1.0, 2.0])], HDATES[:1], TIMES, stream="enfh")
    covjson = _encoder("PointSeries").from_polytope_reforecast(tree)

    assert len(covjson["coverages"]) == 2
    assert [c["mars:metadata"]["Forecast date"] for c in covjson["coverages"]] == [
        "2025-07-14T00:00:00Z",
        "2025-07-14T06:00:00Z",
    ]
    assert [c["domain"]["axes"]["t"]["values"] for c in covjson["coverages"]] == [
        ["2025-07-14T00:00:00Z"],
        ["2025-07-14T06:00:00Z"],
    ]


def test_enfh_multiple_hdates_and_times_one_coverage_per_run():
    # Layout product(hdate, step, time) with a single step: h0t0, h0t6, h1t0, h1t6.
    tree = reforecast_separate_datetime_tree([(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], HDATES, TIMES, stream="enfh")
    covjson = _encoder("PointSeries").from_polytope_reforecast(tree)

    assert [c["mars:metadata"]["Forecast date"] for c in covjson["coverages"]] == [
        "2025-07-14T00:00:00Z",
        "2025-07-14T06:00:00Z",
        "2025-07-15T00:00:00Z",
        "2025-07-15T06:00:00Z",
    ]


@pytest.mark.parametrize("feature", ["MultiPointSeries", "PointSeries"])
def test_enfh_multipointseries_forecast_date_includes_time_offset(feature):
    # Two points; each laid out product(hdate, step, time): s0t0, s0t6, s12t0, s12t6.
    points = [
        (48.0, 11.0, [1.0, 2.0, 3.0, 4.0]),
        (50.0, 12.0, [10.0, 20.0, 30.0, 40.0]),
    ]
    tree = reforecast_separate_datetime_tree(points, HDATES[:1], TIMES, step=STEPS, stream="enfh")
    covjson = _encoder(feature).from_polytope_reforecast(tree)

    assert covjson["domainType"] == "MultiPointSeries"
    assert len(covjson["coverages"]) == 2
    first, second = covjson["coverages"]
    assert first["mars:metadata"]["Forecast date"] == "2025-07-14T00:00:00Z"
    assert second["mars:metadata"]["Forecast date"] == "2025-07-14T06:00:00Z"
    assert first["domain"]["axes"]["t"]["values"] == ["2025-07-14T00:00:00Z", "2025-07-14T12:00:00Z"]
    assert second["domain"]["axes"]["t"]["values"] == ["2025-07-14T06:00:00Z", "2025-07-14T18:00:00Z"]
    assert first["domain"]["axes"]["composite"]["values"] == [[11.0, 48.0], [12.0, 50.0]]
    # Row-major [t, composite].
    (name,) = first["ranges"].keys()
    assert first["ranges"][name]["values"] == [1.0, 10.0, 3.0, 30.0]
    assert second["ranges"][name]["values"] == [2.0, 20.0, 4.0, 40.0]


def test_efcl_still_has_no_forecast_date():
    tree = reforecast_separate_datetime_tree([(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], HDATES, TIMES, stream="efcl")
    covjson = _encoder("PointSeries").from_polytope_reforecast(tree)

    assert len(covjson["coverages"]) == 1
    assert "Forecast date" not in covjson["coverages"][0]["mars:metadata"]

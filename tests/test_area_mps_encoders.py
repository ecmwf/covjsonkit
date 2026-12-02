"""Area encoders (BoundingBox, polygon/Wkt, Circle, Frame, Shapefile) emit MultiPointSeries (experiment).

The streaming base writes an area as one MultiPoint coverage per (run, step, member); the experiment writes one
MultiPointSeries coverage per (run, member) with every valid time of the run on ``t``.  Each case here encodes a
polytope result tree with the *base* encoders (the baseline copy of the base commit, imported in a child process
so it never shadows the working ``covjsonkit``), re-arranges that MultiPoint output with
``area_mps_reference.mps_from_multipoint`` and requires the experimental encoders' output to be equal to it, byte
for byte after JSON serialisation (key order included).

The reference takes the coverage identity (the run's reference datetime and the member) and the planned valid times
explicitly.  Both come from the case's own description of its tree, not from the new encoder's output.  Before
the re-arrangement the old output is normalised where the base layout has no equivalent: its ``t`` becomes the
valid time (the base ``from_polytope`` wrote the run date, the base Wkt step path a space-separated string) and
its ``mars:metadata`` loses ``step`` (it varies along ``t`` in the series).
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import orjson
import pandas as pd
import pytest
from area_mps_reference import mps_from_multipoint
from conftest import chain, month_tree, node, reforecast_branch, reforecast_tree, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

from covjsonkit.api import Covjsonkit

BASELINE_ROOT = Path(
    os.environ.get(
        "AREA_MPS_BASELINE",
        "/private/var/folders/qy/bx1nc4t15s5ft57ts9vz3rjr0000gn/T/opencode/area-mps-baseline/covjsonkit",
    )
)
TESTS_DIR = Path(__file__).resolve().parent

FEATURES = ["BoundingBox", "polygon", "Circle", "Frame", "Shapefile"]
#: the encoders whose base output groups a month by (number, date); Frame and Shapefile stack the months of a
#: number in one coverage
PER_DATE_MONTH = ["BoundingBox", "polygon", "Circle"]

POINTS = [(48.0, 11.0), (50.0, 12.0), (52.0, 13.0)]


def iso(ts) -> str:
    return pd.Timestamp(ts).isoformat() + "Z"


def valid(ref, hours) -> str:
    return iso(pd.Timestamp(ref) + pd.Timedelta(hours=hours))


def run_ref(date) -> str:
    """The base encoders' ``Forecast date`` of a tree date."""
    return f"{date}Z"


def leaf(lat, lon, result):
    """A latitude -> longitude leaf whose ``result`` may hold ``None`` (a missing value)."""
    lat_n = node("latitude", (lat,))
    lon_n = node("longitude", (lon,))
    lon_n.result = [None if r is None else np.float64(r) for r in result]
    lat_n.add_child(lon_n)
    return lat_n


def value(*index) -> float:
    """A distinct, exactly representable value per index tuple."""
    return float(sum(i * 10**k for k, i in enumerate(reversed(index)))) + 0.25


# -- trees ---------------------------------------------------------------------------------------------------


def forecast_tree(dates, params=("167",), steps=(0,), numbers=None, levels=None, hole=None, date_key="date"):
    """Forecast tree: one branch per date; per point the result is the product (level, number, param, step).

    ``hole`` = (point, level, number, param, step) index of one missing value.
    """
    tree = chain(TensorIndexTree(), node("class", ("od",)))
    cls = tip(tree)
    for di, date in enumerate(dates):
        axes = [
            node(date_key, (date,)),
            node("domain", ("g",)),
            node("expver", ("0001",)),
            node("levtype", ("pl" if levels else "sfc",)),
        ]
        if levels:
            axes.append(node("levelist", levels))
        if numbers:
            axes.append(node("number", numbers))
        axes += [node("param", params), node("step", steps), node("stream", ("oper",)), node("type", ("fc",))]
        branch = chain(*axes)
        parent = tip(branch)
        for pi, (lat, lon) in enumerate(POINTS[:2]):
            result = []
            for li in range(len(levels or [0])):
                for ni in range(len(numbers or [0])):
                    for qi in range(len(params)):
                        for si in range(len(steps)):
                            idx = (pi, li, ni, qi, si)
                            result.append(None if hole == idx and di == 0 else value(di, *idx))
            parent.add_child(leaf(lat, lon, result))
        cls.add_child(branch)
    return tree


def separate_tree(
    hdates,
    times,
    steps=(0,),
    params=("167",),
    numbers=None,
    levels=None,
    efas=False,
    missing=(),
):
    """Separate-datetime tree (class ce): per point the result is the product (hdate, level, number, param, step,
    time) in tree order.  ``efas``: ``date`` is the run's date, no ``hdate`` axis.  ``missing``: (number, step)
    pairs without values (all ``None``).
    """
    axes = [node("date" if efas else "hdate", hdates), node("domain", ("g",)), node("expver", ("4321",))]
    axes.append(node("levtype", ("pl" if levels else "sfc",)))
    if efas:
        axes += [node("model", ("lisflood",)), node("origin", ("ecmf",))]
    if levels:
        axes.append(node("levelist", levels))
    if numbers:
        axes.append(node("number", numbers))
    axes += [
        node("param", params),
        node("step", steps),
        node("stream", ("efas" if efas else "efcl",)),
        node("time", times),
        node("type", ("cf" if efas else "sfo",)),
    ]
    branch = chain(*axes)
    parent = tip(branch)
    for pi, (lat, lon) in enumerate(POINTS[:2]):
        result = []
        for hi in range(len(hdates)):
            for li in range(len(levels or [0])):
                for ni, number in enumerate(numbers or [0]):
                    for qi in range(len(params)):
                        for si, step in enumerate(steps):
                            for ti in range(len(times)):
                                result.append(None if (number, step) in missing else value(pi, hi, li, ni, qi, si, ti))
        parent.add_child(leaf(lat, lon, result))
    tree = chain(TensorIndexTree(), node("class", ("ce",)))
    if not efas:
        tip(tree).add_child(node("date", (np.datetime64("2024-03-01"),)))
    tip(tree).add_child(branch)
    return tree


def step_tree(dates, times, params=("167",), levels=None):
    """Tree for the Wkt ``from_polytope_step`` walker: per point the result is the product (date, level, param,
    time)."""
    axes = [
        node("date", dates),
        node("domain", ("g",)),
        node("expver", ("0001",)),
        node("levtype", ("pl" if levels else "sfc",)),
    ]
    if levels:
        axes.append(node("levelist", levels))
    axes += [node("param", params), node("stream", ("oper",)), node("time", times), node("type", ("fc",))]
    branch = chain(*axes)
    parent = tip(branch)
    for pi, (lat, lon) in enumerate(POINTS):
        result = [
            value(pi, di, li, qi, ti)
            for di in range(len(dates))
            for li in range(len(levels or [0]))
            for qi in range(len(params))
            for ti in range(len(times))
        ]
        parent.add_child(leaf(lat, lon, result))
    tree = chain(TensorIndexTree(), node("class", ("od",)))
    tip(tree).add_child(branch)
    return tree


# -- the cases -------------------------------------------------------------------------------------------------


@dataclass
class Case:
    method: str
    build: Callable[[], object]
    prepare: Callable[[dict], tuple]  # old output -> (old, planned_t, identity)
    n_coverages: int
    features: tuple = tuple(FEATURES)


def prepare_forecast(dates, steps, numbers):
    """Base ``from_polytope``: coverage (date, number, step), ``t`` = the date, ``Forecast date`` = the run."""

    def prepare(old):
        old = copy.deepcopy(old)
        identity = []
        for cov in old["coverages"]:
            mm = cov["mars:metadata"]
            step = mm.pop("step")
            ref = mm["Forecast date"]
            cov["domain"]["axes"]["t"]["values"] = [valid(ref[:-1], step)]
            identity.append((ref, mm["number"]))
        planned = {
            (run_ref(date), num): [valid(date, s) for s in sorted(steps)] for date in dates for num in (numbers or [0])
        }
        return old, planned, identity

    return prepare


def prepare_separate(refs, steps, numbers, missing=()):
    """Base separate-datetime reforecast: coverage (reference, step, number), ``t`` = the valid time."""

    def prepare(old):
        old = copy.deepcopy(old)
        identity = []
        for cov in old["coverages"]:
            mm = cov["mars:metadata"]
            step = mm.pop("step")
            (t,) = cov["domain"]["axes"]["t"]["values"]
            identity.append((valid(pd.Timestamp(t[:-1]), -step), mm["number"]))
        planned = {}
        for ref in refs:
            for num in numbers or [0]:
                planned[(iso(ref), num)] = [valid(ref, s) for s in sorted(steps)]
        return old, planned, identity

    return prepare


def prepare_month_per_date(old):
    """Base month path (BoundingBox, Wkt, Circle): coverage (number, date), single ``t`` = ``Forecast date``."""
    old = copy.deepcopy(old)
    identity, planned = [], {}
    for cov in old["coverages"]:
        mm = cov["mars:metadata"]
        key = (mm["number"], mm["Forecast date"])
        identity.append(key)
        planned[key] = [mm["Forecast date"]]
    return old, planned, identity


def prepare_month_stacked(dates):
    """Base month path (Frame, Shapefile): one coverage per number with every month's values concatenated."""

    def prepare(old):
        out = copy.deepcopy(old)
        out["coverages"] = []
        identity = []
        for cov in old["coverages"]:
            n = len(cov["domain"]["axes"]["composite"]["values"])
            for param, rng in cov["ranges"].items():
                assert len(rng["values"]) == n * len(dates)
            for di, date in enumerate(dates):
                part = copy.deepcopy(cov)
                part["domain"]["axes"]["t"]["values"] = [date]
                for rng in part["ranges"].values():
                    rng["values"] = rng["values"][di * n : (di + 1) * n]
                    rng["shape"] = [n]
                out["coverages"].append(part)
                identity.append(cov["mars:metadata"]["number"])
        number = old["coverages"][0]["mars:metadata"]["number"]
        return out, {number: list(dates)}, identity

    return prepare


def prepare_step(dates, times_hours, numbers=(0,)):
    """Base Wkt ``from_polytope_step``: coverage (time, number, date), ``t`` = ``"YYYY-MM-DD HH:MM:SSZ"``."""

    def prepare(old):
        old = copy.deepcopy(old)
        identity = []
        for idx, cov in enumerate(old["coverages"]):
            d = idx % len(dates)
            n = (idx // len(dates)) % len(numbers)
            identity.append((run_ref(dates[d]), numbers[n]))
            (t,) = cov["domain"]["axes"]["t"]["values"]
            cov["domain"]["axes"]["t"]["values"] = [t.replace(" ", "T")]
        planned = {
            (run_ref(date), num): [valid(date, h) for h in sorted(times_hours)] for date in dates for num in numbers
        }
        return old, planned, identity

    return prepare


D1, D2 = np.datetime64("2025-01-01T00:00:00"), np.datetime64("2025-01-02T00:00:00")
H1, H2 = np.datetime64("2025-07-14T00:00:00"), np.datetime64("2025-07-15T00:00:00")
TIMES = (np.timedelta64(0, "h"), np.timedelta64(12, "h"))
MONTH_POINTS = [(48.0, 11.0, [264.9, 265.9, 266.9, 267.9]), (50.0, 12.0, [270.1, 271.1, 272.1, 273.1])]


def _hindcast_tree():
    return reforecast_tree(
        [
            reforecast_branch(H1, [(48.0, 11.0, [1.5, 2.5]), (50.0, 12.0, [3.5, 4.5])], step=(0, 6)),
            reforecast_branch(H2, [(48.0, 11.0, [5.5, 6.5]), (50.0, 12.0, [7.5, 8.5])], step=(0, 6)),
        ]
    )


def _hindcast_prepare(old):
    old = copy.deepcopy(old)
    identity = []
    for cov in old["coverages"]:
        mm = cov["mars:metadata"]
        step = mm.pop("step")
        ref = mm["Forecast date"]
        cov["domain"]["axes"]["t"]["values"] = [valid(ref[:-1], step)]
        identity.append((ref, mm["number"]))
    planned = {(run_ref(h), 0): [valid(h, 0), valid(h, 6)] for h in (H1, H2)}
    return old, planned, identity


CASES: dict[str, Case] = {
    "forecast_single": Case(
        "from_polytope",
        lambda: forecast_tree([D1]),
        prepare_forecast([D1], (0,), None),
        1,
    ),
    "forecast_multi_step_member_param_level": Case(
        "from_polytope",
        lambda: forecast_tree(
            [D1, D2], params=("167", "130"), steps=(0, 6, 12), numbers=(0, 1), levels=(500, 850), hole=(1, 1, 1, 1, 2)
        ),
        prepare_forecast([D1, D2], (0, 6, 12), (0, 1)),
        4,
    ),
    "forecast_steps_only": Case(
        "from_polytope",
        lambda: forecast_tree([D1], steps=(0, 3, 6, 9)),
        prepare_forecast([D1], (0, 3, 6, 9), None),
        1,
    ),
    "forecast_param_level": Case(
        "from_polytope",
        lambda: forecast_tree([D1], params=("167", "165"), steps=(0, 24), levels=(1000, 500)),
        prepare_forecast([D1], (0, 24), None),
        1,
    ),
    "hindcast_legacy_two_hdates": Case(
        "from_polytope_reforecast",
        _hindcast_tree,
        _hindcast_prepare,
        2,
    ),
    "separate_efcl_hdates_times_steps": Case(
        "from_polytope_reforecast",
        lambda: separate_tree((H1, H2), TIMES, steps=(0, 6)),
        prepare_separate(
            [pd.Timestamp(h) + pd.Timedelta(hours=t) for h in (H1, H2) for t in (0, 12)],
            (0, 6),
            None,
        ),
        4,
    ),
    "separate_efcl_members_params_levels": Case(
        "from_polytope_reforecast",
        lambda: separate_tree(
            (H1, H2), TIMES, steps=(0, 6, 12), params=("167", "130"), numbers=(0, 1, 2), levels=(500, 850)
        ),
        prepare_separate(
            [pd.Timestamp(h) + pd.Timedelta(hours=t) for h in (H1, H2) for t in (0, 12)],
            (0, 6, 12),
            (0, 1, 2),
        ),
        12,
    ),
    "separate_efcl_member_without_a_step": Case(
        "from_polytope_reforecast",
        lambda: separate_tree((H1,), (TIMES[0],), steps=(0, 6, 12), numbers=(0, 1), missing={(0, 6)}),
        prepare_separate([pd.Timestamp(H1)], (0, 6, 12), (0, 1)),
        2,
    ),
    "separate_efas_runs": Case(
        "from_polytope_reforecast",
        lambda: separate_tree((np.datetime64("2026-05-01"),), TIMES, steps=(6, 24), efas=True),
        prepare_separate(
            [pd.Timestamp("2026-05-01") + pd.Timedelta(hours=t) for t in (0, 12)],
            (6, 24),
            None,
        ),
        2,
    ),
    "month_two_years": Case(
        "from_polytope_month",
        lambda: month_tree(MONTH_POINTS, years=(2020, 2021), months=(1, 2)),
        prepare_month_per_date,
        4,
        features=tuple(PER_DATE_MONTH),
    ),
    "month_two_years_stacked": Case(
        "from_polytope_month",
        lambda: month_tree(MONTH_POINTS, years=(2020, 2021), months=(1, 2)),
        prepare_month_stacked(
            [f"{y}-{m:02d}-01T00:00:00Z" for y in (2020, 2021) for m in (1, 2)],
        ),
        1,
        features=("Frame", "Shapefile"),
    ),
    "wkt_step_dates_times_levels": Case(
        "from_polytope_step",
        lambda: step_tree((D1, D2), TIMES + (np.timedelta64(24, "h"),), params=("167", "130"), levels=(500, 850)),
        prepare_step([str(D1), str(D2)], (0, 12, 24)),
        2,
        features=("polygon",),
    ),
}


def encode_case(name: str, feature: str = None):
    """Encode a case with whichever ``covjsonkit`` is imported: ``{feature: JSON-able output}``."""
    case = CASES[name]
    out = {}
    for feat in [feature] if feature else case.features:
        enc = Covjsonkit().encode("CoverageCollection", feat)
        covjson = getattr(enc, case.method)(case.build())
        out[feat] = json.loads(orjson.dumps(covjson, option=orjson.OPT_SERIALIZE_NUMPY))
    return out


# -- the baseline ------------------------------------------------------------------------------------------------

CHILD = """
import json, sys
sys.path.insert(0, {root!r})
sys.path.insert(1, {tests!r})
import covjsonkit
assert covjsonkit.__file__.startswith({root!r}), covjsonkit.__file__
import test_area_mps_encoders as m
out = {{name: m.encode_case(name) for name in m.CASES}}
with open({dest!r}, "w") as f:
    json.dump(out, f)
"""


@pytest.fixture(scope="module")
def base_outputs():
    """Every case's MultiPoint output from the base encoders (baseline copy, child process)."""
    if not (BASELINE_ROOT / "covjsonkit" / "__init__.py").exists():
        pytest.skip(f"baseline copy of the base covjsonkit not found at {BASELINE_ROOT} (set AREA_MPS_BASELINE)")
    with tempfile.TemporaryDirectory() as tmp:
        dest = os.path.join(tmp, "base.json")
        subprocess.run(
            [sys.executable, "-c", CHILD.format(root=str(BASELINE_ROOT), tests=str(TESTS_DIR), dest=dest)],
            check=True,
            cwd=tmp,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
        with open(dest) as f:
            return json.load(f)


def _cases():
    return [(name, feat) for name, case in CASES.items() for feat in case.features]


@pytest.mark.parametrize("name,feature", _cases())
def test_equals_reference_of_base_output(base_outputs, name, feature):
    case = CASES[name]
    old = base_outputs[name][feature]
    assert old["domainType"] == "MultiPoint"
    new = encode_case(name, feature)[feature]

    prepared, planned_t, identity = case.prepare(old)
    expected = mps_from_multipoint(prepared, planned_t, identity)

    assert new["domainType"] == "MultiPointSeries"
    assert len(new["coverages"]) == case.n_coverages
    assert json.dumps(new) == json.dumps(expected)


# -- layout, checked by hand ---------------------------------------------------------------------------------------


def _series(covjson):
    assert covjson["domainType"] == "MultiPointSeries"
    for cov in covjson["coverages"]:
        n_t = len(cov["domain"]["axes"]["t"]["values"])
        n_c = len(cov["domain"]["axes"]["composite"]["values"])
        assert list(cov["domain"]["axes"]) == ["t", "composite"]
        for rng in cov["ranges"].values():
            assert rng["shape"] == [n_t, n_c]
            assert rng["axisNames"] == ["t", "composite"]
            assert len(rng["values"]) == n_t * n_c
    return covjson["coverages"]


@pytest.mark.parametrize("feature", FEATURES)
def test_from_polytope_layout(feature):
    """2 dates x 2 members x 3 steps x 2 levels x 2 points x 2 params: one coverage per (date, member)."""
    tree = forecast_tree([D1, D2], params=("167", "130"), steps=(0, 6, 12), numbers=(0, 1), levels=(500, 850))
    covjson = Covjsonkit().encode("CoverageCollection", feature).from_polytope(tree)
    covs = _series(covjson)

    assert [(c["mars:metadata"]["Forecast date"], c["mars:metadata"]["number"]) for c in covs] == [
        ("2025-01-01T00:00:00Z", 0),
        ("2025-01-01T00:00:00Z", 1),
        ("2025-01-02T00:00:00Z", 0),
        ("2025-01-02T00:00:00Z", 1),
    ]
    assert all("step" not in c["mars:metadata"] for c in covs)
    assert covs[0]["domain"]["axes"]["t"]["values"] == [
        "2025-01-01T00:00:00Z",
        "2025-01-01T06:00:00Z",
        "2025-01-01T12:00:00Z",
    ]
    assert covs[2]["domain"]["axes"]["t"]["values"][0] == "2025-01-02T00:00:00Z"
    # level-major composite, the points of a level together
    levels = [c[2] for c in covs[0]["domain"]["axes"]["composite"]["values"]]
    assert levels == [500, 500, 850, 850]
    assert [c[:2] for c in covs[0]["domain"]["axes"]["composite"]["values"]][:2] == [[48.0, 11.0], [50.0, 12.0]]
    assert list(covs[0]["ranges"]) == ["2t", "t"]  # parameters 167, 130 by shortname
    # row-major, time outer: row s of "2t" of (date 0, member 0) holds, for level l and point p, value
    # (date, point, level, member, param, step)
    rows = [covs[0]["ranges"]["2t"]["values"][s * 4 : (s + 1) * 4] for s in range(3)]
    assert rows == [[value(0, p, lev, 0, 0, s) for lev in range(2) for p in range(2)] for s in range(3)]
    # the missing-value-free case has no nulls
    assert None not in covs[0]["ranges"]["2t"]["values"]


def test_one_step_is_a_series_of_length_one():
    covjson = Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope(forecast_tree([D1]))
    (cov,) = _series(covjson)
    assert cov["domain"]["axes"]["t"] == {"values": ["2025-01-01T00:00:00Z"]}
    assert cov["ranges"]["2t"]["shape"] == [1, 2]


def test_hole_is_null_in_place():
    tree = forecast_tree([D1], params=("167",), steps=(0, 6), hole=(1, 0, 0, 0, 1))
    (cov,) = _series(Covjsonkit().encode("CoverageCollection", "polygon").from_polytope(tree))
    assert cov["ranges"]["2t"]["values"] == [
        value(0, 0, 0, 0, 0, 0),
        value(0, 1, 0, 0, 0, 0),
        value(0, 0, 0, 0, 0, 1),
        None,
    ]


@pytest.mark.parametrize("feature", FEATURES)
def test_separate_datetime_runs_do_not_merge(feature):
    """2 hdates x 2 times x 2 steps: four runs, each with its own two valid times."""
    tree = separate_tree((H1, H2), TIMES, steps=(0, 6))
    covs = _series(Covjsonkit().encode("CoverageCollection", feature).from_polytope_reforecast(tree))
    assert [c["domain"]["axes"]["t"]["values"] for c in covs] == [
        ["2025-07-14T00:00:00Z", "2025-07-14T06:00:00Z"],
        ["2025-07-14T12:00:00Z", "2025-07-14T18:00:00Z"],
        ["2025-07-15T00:00:00Z", "2025-07-15T06:00:00Z"],
        ["2025-07-15T12:00:00Z", "2025-07-15T18:00:00Z"],
    ]
    assert all("step" not in c["mars:metadata"] and "Forecast date" not in c["mars:metadata"] for c in covs)


def test_member_without_a_step_has_a_null_row():
    tree = separate_tree((H1,), (TIMES[0],), steps=(0, 6), numbers=(0, 1), missing={(0, 6)})
    covs = _series(Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope_reforecast(tree))
    assert [c["mars:metadata"]["number"] for c in covs] == [0, 1]
    assert covs[0]["domain"]["axes"]["t"] == covs[1]["domain"]["axes"]["t"]
    assert covs[0]["ranges"]["2t"]["values"][2:] == [None, None]
    assert None not in covs[1]["ranges"]["2t"]["values"]


def test_step_missing_for_every_member_stays_on_t_as_a_null_row():
    """A step without data for all members is still on the run's t axis (the planned time axis), as null rows."""
    tree = separate_tree((H1,), (TIMES[0],), steps=(0, 6, 12), numbers=(0, 1), missing={(0, 6), (1, 6)})
    covs = _series(Covjsonkit().encode("CoverageCollection", "BoundingBox").from_polytope_reforecast(tree))
    assert len(covs) == 2
    for cov in covs:
        assert cov["domain"]["axes"]["t"]["values"] == [
            valid(H1, 0),
            valid(H1, 6),
            valid(H1, 12),
        ]
        rng = cov["ranges"]["2t"]
        assert rng["shape"] == [3, 2]
        assert rng["values"][2:4] == [None, None]
        assert None not in rng["values"][:2] + rng["values"][4:]


def test_xarray_encoding_is_unchanged():
    """from_xarray keeps its layout: only the polytope paths are MultiPointSeries."""
    enc = Covjsonkit().encode("CoverageCollection", "BoundingBox")
    assert enc.covjson["domainType"] == "MultiPoint"

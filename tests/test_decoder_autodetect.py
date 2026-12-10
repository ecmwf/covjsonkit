"""Wire-layout detection and compatibility with deployed Polytope documents."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import xarray as xr

from covjsonkit.api import Covjsonkit, features_decoder
from covjsonkit.decoder.decoder import is_legacy_layout
from covjsonkit.stream import CovjsonStreamEncoder

DATA = Path(__file__).parent / "data"
GOLDEN = Path(
    os.environ.get(
        "POLYTOPE_MARS_GOLDEN",
        Path(__file__).resolve().parents[2] / "polytope-mars" / "tests" / "golden",
    )
)
LEGACY_FIXTURES = {
    "test_coverage1.json",
    "test_coverage2.json",
    "test_geotiff.json",
    "test_multipoint_coverage.json",
    "test_path_coverage.json",
    "test_verticalprofile_coverage.json",
    "test_verticalprofile_param_t.json",
    "test_verticalprofile_xyz_coverage.json",
}


def load(path):
    return json.loads(path.read_text())


def assert_result_identical(left, right):
    assert isinstance(left, list) == isinstance(right, list)
    if not isinstance(left, list):
        left, right = [left], [right]
    assert len(left) == len(right)
    for a, b in zip(left, right):
        xr.testing.assert_identical(a, b)


FIXTURES = [
    path for path in sorted(DATA.rglob("*.json")) if load(path).get("type") in ("Coverage", "CoverageCollection")
]


@pytest.mark.parametrize("path", FIXTURES, ids=lambda path: str(path.relative_to(DATA)))
def test_fixture_layout(path):
    assert is_legacy_layout(load(path)) is (path.name in LEGACY_FIXTURES)


GOLDENS = [
    (path, layout != "expected_spec")
    for layout in ("expected", "expected_fixed", "expected_spec")
    for path in sorted((GOLDEN / layout).glob("*.covjson"))
]


@pytest.mark.skipif(not GOLDENS, reason="set POLYTOPE_MARS_GOLDEN to the polytope-mars golden directory")
@pytest.mark.parametrize("path,legacy", GOLDENS, ids=[str(p.relative_to(GOLDEN)) for p, _ in GOLDENS])
def test_golden_layout_and_default(path, legacy):
    document = load(path)
    assert is_legacy_layout(document) is legacy
    # Two original oracle files are malformed, not today's corrected service bytes.
    # expected_fixed repairs the missing-field file; spec repairs the trajectory.
    broken = path.parent.name == "expected" and path.stem in {
        "cdt_bbox_missing_field",
        "efcl_trajectory_hdate",
    }
    if broken:
        for mode in (None, legacy):
            with pytest.raises(ValueError):
                Covjsonkit().decode(copy.deepcopy(document)).to_xarray(legacy=mode)
    else:
        auto = Covjsonkit().decode(copy.deepcopy(document)).to_xarray()
        explicit = Covjsonkit().decode(copy.deepcopy(document)).to_xarray(legacy=legacy)
        assert_result_identical(auto, explicit)


@pytest.mark.parametrize("legacy", [None, True, False])
@pytest.mark.parametrize("feature", sorted(features_decoder))
@pytest.mark.parametrize("layout", ["legacy", "spec"])
def test_empty_collection(feature, legacy, layout):
    document = {
        "type": "CoverageCollection",
        "domainType": feature,
        "coverages": [],
        "parameters": {},
        "referencing": [
            {
                "coordinates": ["latitude", "longitude", "levelist"] if layout == "legacy" else ["x", "y"],
                "system": {"type": "GeographicCRS"},
            }
        ],
    }
    xr.testing.assert_identical(Covjsonkit().decode(document).to_xarray(legacy=legacy), xr.Dataset())


@pytest.mark.parametrize("legacy", [None, True, False])
@pytest.mark.parametrize("layout", ["legacy", "spec"])
@pytest.mark.parametrize("domain", ["PointSeries", "MultiPointSeries", "MultiPoint", "VerticalProfile", "Trajectory"])
def test_streamed_empty_collection(domain, layout, legacy):
    header = SimpleNamespace(
        feature_type="timeseries",
        domain_type=domain,
        time_axis="date",
        include_z=False,
        referencing_coordinates=("latitude", "longitude", "levelist"),
        extra={},
        parameters=(),
    )
    encoder = CovjsonStreamEncoder({"layout": layout})
    document = json.loads(encoder.begin(header) + encoder.end())
    xr.testing.assert_identical(Covjsonkit().decode(document).to_xarray(legacy=legacy), xr.Dataset())


@pytest.mark.parametrize("filename", ["cdt_polygon_sfc", "cdt_polygon_single_param", "clmn_bbox"])
@pytest.mark.skipif(not GOLDENS, reason="requires polytope-mars golden corpus")
def test_legacy_mislabelled_area_coordinates(filename):
    document = load(GOLDEN / "expected" / f"{filename}.covjson")
    composite = document["coverages"][0]["domain"]["axes"]["composite"]
    assert composite["coordinates"] == ["x", "y", "z"]
    for mode in (None, True):
        ds = Covjsonkit().decode(copy.deepcopy(document)).to_xarray(legacy=mode)
        assert ds.latitude.values.tolist() == [c[0] for c in composite["values"]]
        assert ds.longitude.values.tolist() == [c[1] for c in composite["values"]]


@pytest.mark.parametrize("layout", ["expected", "expected_spec"])
@pytest.mark.skipif(not GOLDENS, reason="requires polytope-mars golden corpus")
def test_earthkit_no_argument_call(layout, tmp_path):
    ekd = pytest.importorskip("earthkit.data")
    document = load(GOLDEN / layout / "cdt_polygon_sfc.covjson")
    path = tmp_path / "input.covjson"
    path.write_text(json.dumps(document))
    expected = Covjsonkit().decode(copy.deepcopy(document)).to_xarray()
    assert_result_identical(ekd.from_source("file", str(path)).to_xarray(), expected)


@pytest.mark.parametrize("names", [["x", "y"], ["x", "y", "z"]])
def test_reference_structure_not_composite_names(names):
    document = {
        "type": "CoverageCollection",
        "coverages": [{"domain": {"axes": {"composite": {"coordinates": names}}}}],
        "referencing": [{"coordinates": names, "system": {"type": "GeographicCRS"}}],
    }
    assert is_legacy_layout(document) is (len(names) == 3)
    # Referencing on a standalone Coverage's domain works too.
    coverage = document["coverages"][0]
    coverage["domain"]["referencing"] = document.pop("referencing")
    assert is_legacy_layout(coverage) is (len(names) == 3)


@pytest.mark.parametrize(
    "axes,ranges,legacy",
    [
        ({"latitude": {}, "longitude": {}}, {}, True),
        ({"composite": {"coordinates": ["latitude", "longitude"]}}, {}, True),
        ({"t": {}}, {"2t": {"axisNames": ["2t"]}}, True),
        ({"x": {}, "y": {}}, {"2t": {"axisNames": []}}, False),
        ({"t": {}, "composite": {}}, {"2t": {"axisNames": ["t", "composite"]}}, False),
    ],
)
def test_without_referencing(axes, ranges, legacy):
    assert is_legacy_layout({"domain": {"axes": axes}, "ranges": ranges}) is legacy


@pytest.mark.parametrize(
    "filename,legacy",
    [
        ("test_multipoint_coverage.json", True),
        ("test_timeseries_coverage.json", False),
        ("legacy_xarray/boundingbox/input.json", False),
        ("test_path_coverage.json", True),
    ],
)
def test_default_and_explicit_modes(filename, legacy):
    document = load(DATA / filename)
    auto = Covjsonkit().decode(copy.deepcopy(document)).to_xarray()
    explicit = Covjsonkit().decode(copy.deepcopy(document)).to_xarray(legacy=legacy)
    assert_result_identical(auto, explicit)


def test_legacy_composite_labels_do_not_swap_values():
    document = load(DATA / "test_multipoint_coverage.json")
    expected = Covjsonkit().decode(copy.deepcopy(document)).to_xarray(legacy=True)
    for coverage in document["coverages"]:
        coverage["domain"]["axes"]["composite"]["coordinates"] = ["x", "y", "z"]
    document["referencing"][0]["coordinates"] = ["x", "y", "z"]
    assert_result_identical(Covjsonkit().decode(document).to_xarray(), expected)


@pytest.mark.parametrize("filename", ["test_multipoint_coverage.json", "legacy_xarray/boundingbox/input.json"])
@pytest.mark.parametrize("empty", [False, True])
def test_earthkit_local_fixtures(filename, empty, tmp_path):
    ekd = pytest.importorskip("earthkit.data")
    document = load(DATA / filename)
    if empty:
        document.update(coverages=[], parameters={})
    path = tmp_path / "input.covjson"
    path.write_text(json.dumps(document))
    expected = Covjsonkit().decode(copy.deepcopy(document)).to_xarray()
    assert_result_identical(ekd.from_source("file", str(path)).to_xarray(), expected)


def test_explicit_canonical_does_not_silently_use_legacy():
    document = load(DATA / "test_multipoint_coverage.json")
    with pytest.raises(ValueError):
        Covjsonkit().decode(document).to_xarray(legacy=False)

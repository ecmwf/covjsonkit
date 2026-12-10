import numpy as np
import xarray as xr
from conftest import assert_valid_covjson

from covjsonkit.api import Covjsonkit


def _build_dataset(include_z):
    lats = [48.0, 49.0]
    lons = [10.0, 11.0]
    steps = [0, 6]
    nums = [0, 1]
    dts = ["2024-01-01T00:00:00"]
    if include_z:
        levs = [500, 850]
        data = np.random.rand(len(dts), len(nums), len(steps), len(levs), len(lats), len(lons))
        ds = xr.Dataset(
            {"2t": (["datetimes", "number", "steps", "levelist", "latitude", "longitude"], data)},
            coords={
                "datetimes": dts,
                "number": nums,
                "steps": steps,
                "levelist": levs,
                "latitude": lats,
                "longitude": lons,
            },
        )
    else:
        data = np.random.rand(len(dts), len(nums), len(steps), len(lats), len(lons))
        ds = xr.Dataset(
            {"2t": (["datetimes", "number", "steps", "latitude", "longitude"], data)},
            coords={
                "datetimes": dts,
                "number": nums,
                "steps": steps,
                "latitude": lats,
                "longitude": lons,
            },
        )
    ds.attrs["class"] = "od"
    return ds


class TestGridXarray:
    def test_from_xarray_surface(self):
        ds = _build_dataset(include_z=False)
        encoder = Covjsonkit().encode("CoverageCollection", "grid")
        covjson = encoder.from_xarray(ds)

        assert covjson["type"] == "CoverageCollection"
        assert covjson["domainType"] == "Grid"
        # One coverage per (datetime, number, step): 1 * 2 * 2 = 4
        assert len(covjson["coverages"]) == 4

        rng = covjson["coverages"][0]["ranges"]
        key = list(rng.keys())[0]
        # Surface: t-dim is 1, no z axis; shape product must equal value count.
        assert rng[key]["shape"] == [1, 2, 2]
        assert rng[key]["axisNames"] == ["t", "y", "x"]
        assert len(rng[key]["values"]) == 4

        assert_valid_covjson(covjson)

    def test_from_xarray_levels(self):
        ds = _build_dataset(include_z=True)
        encoder = Covjsonkit().encode("CoverageCollection", "grid")
        covjson = encoder.from_xarray(ds)

        assert len(covjson["coverages"]) == 4

        rng = covjson["coverages"][0]["ranges"]
        key = list(rng.keys())[0]
        assert rng[key]["shape"] == [1, 2, 2, 2]
        assert rng[key]["axisNames"] == ["t", "z", "y", "x"]
        assert len(rng[key]["values"]) == 8

        assert_valid_covjson(covjson)

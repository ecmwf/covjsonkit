import json
import os

from covjsonkit.api import Covjsonkit


class TestPointSeriesXarray:
    def setup_method(self):
        current_dir = os.path.dirname(__file__)
        file_path = os.path.join(current_dir, "data/test_timeseries_coverage.json")
        with open(file_path, "r") as f:
            self.test_covjson = json.load(f)

        xyz_path = os.path.join(current_dir, "data/test_timeseries_xyz_coverage.json")
        with open(xyz_path, "r") as f:
            self.test_covjson_xyz = json.load(f)

    def test_to_xarray(self):
        decoder_obj = Covjsonkit().decode(self.test_covjson)
        ds = decoder_obj.to_xarray(legacy=True)
        assert len(ds) == 2
        assert ds[0].latitude.values[0] == -0.035149384216
        assert ds[0].longitude.values[0] == 0.981308411215
        assert "levelist" not in ds[0].dims
        assert len(ds[0].number.values) == 2
        assert len(ds[0].t.values) == 4
        encoder_obj = Covjsonkit().encode("CoverageCollection", "PointSeries")
        assert encoder_obj.covjson["type"] == "CoverageCollection"

    def test_from_xarray(self):
        decoder_obj = Covjsonkit().decode(self.test_covjson_xyz)
        ds = decoder_obj.to_xarray(legacy=True)

        encoder_obj = Covjsonkit().encode("CoverageCollection", "PointSeries")
        covjson_result = encoder_obj.from_xarray(ds)

        assert covjson_result["type"] == self.test_covjson_xyz["type"]
        assert len(covjson_result["coverages"]) == len(self.test_covjson_xyz["coverages"])
        assert (
            covjson_result["coverages"][0]["mars:metadata"]["number"]
            == self.test_covjson_xyz["coverages"][0]["mars:metadata"]["number"]
        )
        assert (
            covjson_result["coverages"][0]["ranges"]["2t"]["values"][0]
            == self.test_covjson_xyz["coverages"][0]["ranges"]["2t"]["values"][0]
        )
        assert set(covjson_result["coverages"][0]["domain"]["axes"].keys()) == {"x", "y", "z", "t"}
        assert covjson_result["referencing"] == [
            {
                "coordinates": ["x", "y"],
                "system": {"type": "GeographicCRS", "id": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
            },
            {"coordinates": ["t"], "system": {"type": "TemporalRS", "calendar": "Gregorian"}},
            {"coordinates": ["z"], "system": {"type": "VerticalCRS"}},
        ]

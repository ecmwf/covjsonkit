import json
import os

from covjsonkit.api import Covjsonkit


def test_covjson_ibl_to_xarray():
    current_dir = os.path.dirname(__file__)
    file_path = os.path.join(current_dir, "data/test_coverage_start_stop_num_axis.json")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    decoder = Covjsonkit().decode(data)
    ds = decoder.to_xarray()
    assert ds is not None

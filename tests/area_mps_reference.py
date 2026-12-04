"""Explicit per-field projection for retained MultiPoint semantic/decoder tests.

This is NOT the raw area output oracle. test_area_mps_encoders checks the actual
MPS grouping, order, shape, references and missing rows independently. Older tests
which exercise MultiPoint decoders or individual fields use this named view.
"""

from copy import deepcopy

import pandas as pd

from covjsonkit.encoder.encoder import (
    anoffset_timedelta,
    normalize_step_value,
    range_shape,
)


def multipoint_field_view(covjson):
    if covjson["domainType"] != "MultiPointSeries":
        return covjson
    out = deepcopy(covjson)
    out["domainType"] = "MultiPoint"
    out["coverages"] = []
    for coverage in covjson["coverages"]:
        assert "step" not in coverage["mars:metadata"]
        axes = coverage["domain"]["axes"]
        times = axes["t"]["values"]
        width = len(axes["composite"]["values"])
        for array in coverage["ranges"].values():
            assert array["axisNames"] == ["t", "composite"]
            assert array["shape"] == [len(times), width]
            assert len(array["values"]) == len(times) * width
        for i, stamp in enumerate(times):
            part = deepcopy(coverage)
            part["domain"]["axes"]["t"]["values"] = [stamp]
            meta = part["mars:metadata"]
            if "Forecast date" in meta:
                delta = pd.Timestamp(stamp) - pd.Timestamp(meta["Forecast date"]) + anoffset_timedelta(meta)
                meta["step"] = normalize_step_value(delta.to_pytimedelta())
            for array in part["ranges"].values():
                array["values"] = array["values"][i * width : (i + 1) * width]
                array["shape"], array["axisNames"] = range_shape(array["values"], "composite")
            out["coverages"].append(part)
    # Old per-polygon tests inspect all fields of each polygon together.
    labels = list(dict.fromkeys(c["mars:metadata"].get("label") for c in out["coverages"]))
    if any(label is not None for label in labels):
        out["coverages"].sort(key=lambda c: labels.index(c["mars:metadata"].get("label")))
    return out

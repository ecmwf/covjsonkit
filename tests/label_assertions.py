"""Logical per-request PointSeries view for the pre-MPS label contract assertions.

These tests predate #132. Project the new representation without changing the
encoder, retaining their checks of request identity, values, nulls and metadata.
Raw MPS layout and decoder tests live in test_multipointseries_labels.py.
"""

from copy import deepcopy


def pointseries_view(covjson):
    if covjson.get("domainType") != "MultiPointSeries":
        return covjson
    result = deepcopy(covjson)
    result["domainType"] = "PointSeries"
    coverages = []
    for coverage in covjson["coverages"]:
        axes = coverage["domain"]["axes"]
        composite = axes["composite"]
        cells = composite["values"]
        assert len(set(map(tuple, cells))) == len(cells)
        width = len(cells)
        times = axes["t"]["values"]
        assert all(r["shape"] == [len(times), width] for r in coverage["ranges"].values())
        n_levels = len({cell[2] for cell in cells}) if "z" in composite["coordinates"] else 1
        mapping = coverage.get("mars:pointCompositeIndices", list(range(width // n_levels)))
        names = coverage.get("mars:pointLabels", [None] * len(mapping))
        assert len(names) == len(mapping)
        for request_index, (entry, label) in enumerate(zip(mapping, names)):
            for index in range(entry * n_levels, (entry + 1) * n_levels):
                point = deepcopy(coverage)
                point.pop("mars:pointCompositeIndices", None)
                point.pop("mars:pointLabels", None)
                point["domain"]["axes"] = {
                    name: {"values": [value]} for name, value in zip(composite["coordinates"], cells[index])
                }
                point["domain"]["axes"]["t"] = deepcopy(axes["t"])
                if "z" in point["domain"]["axes"]:
                    point["mars:metadata"]["levelist"] = point["domain"]["axes"]["z"]["values"][0]
                if label is not None:
                    point["mars:metadata"]["label"] = label
                for r in point["ranges"].values():
                    assert len(r["values"]) == len(times) * width
                    r["values"] = r["values"][index::width]
                    r["shape"] = [len(times)] if len(times) > 1 else []
                    r["axisNames"] = ["t"] if len(times) > 1 else []
                coverages.append((request_index, point))
    # Pre-MPS point contract was point-major, then run/member.
    coverages.sort(key=lambda item: item[0])
    result["coverages"] = [point for _, point in coverages]
    return result

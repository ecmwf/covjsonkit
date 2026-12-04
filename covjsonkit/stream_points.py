"""Spec point identity and logical series assembly over the structural block IR.

Source cells remain unique and sorted only for MultiPointSeries. Request identities
are independent: duplicate queries map to one composite cell, or expand to separate
PointSeries/VerticalProfile coverages. No area or polygon routing lives here.
"""

import numpy as np


def point_tags(group, header):
    ids = group.get("tag_ids")
    table = getattr(header, "tag_sets", ())
    if ids is None:
        return [frozenset()] * len(group["lat"])
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or len(ids) != len(group["lat"]):
        raise ValueError("Point tag ids must be parallel to coordinates")
    if len(ids) and (ids.min() < -1 or ids.max() >= len(table)):
        raise ValueError("Point tag id outside the header tag table")
    return [table[int(i)] if i >= 0 else frozenset() for i in ids]


def entries(tags):
    """(source index, optional label) in requested identity order; untagged cells last."""
    indexed, untagged = [], []
    for i, point in enumerate(tags):
        if not point:
            untagged.append((i, None))
        for index, label in point:
            indexed.append((index, i, label))
    indexed.sort(key=lambda entry: (entry[0], entry[1]))
    return [(i, label) for _, i, label in indexed] + untagged


def metadata(base, label):
    result = dict(base)
    if label is not None:
        result["label"] = label
    return result


def points_coverages(groups, header, shortnames):
    from .stream import _py_values, _range, _series

    series_list = _series(groups)
    lookups = {
        id(group): {cell: i for i, cell in reversed(list(enumerate(zip(group["lat"], group["lon"]))))}
        for group in groups
    }

    # Every series retains its own coordinates and tags: a missing cell does not
    # borrow another run's selected coordinate, label or source index.
    def coverage(series, i, label, level):
        first = series[0]
        axes = {"x": {"values": [first["lon"][i].item()]}, "y": {"values": [first["lat"][i].item()]}}
        vertical = header.domain_type == "VerticalProfile"
        levels = first["levels"] or (None,)
        if header.include_z:
            axes["z"] = {"values": list(levels) if vertical else [level]}
        axes["t"] = {"values": list(first["t"]) if vertical else [t for group in series for t in group["t"]]}
        ranges = {}
        for param in header.parameters:
            if not any(param.id in group["values_params"] for group in series):
                continue
            if vertical:
                vals = []
                for lev in levels:
                    array = first["values"].get((param.id, lev))
                    vals.append(array[i].item() if array is not None else None)
            else:
                vals = []
                for group in series:
                    # Coordinate identity can vary at a missing time: match by cell,
                    # not by the position of its array in a different instant.
                    source = lookups[id(group)].get((first["lat"][i], first["lon"][i]))
                    values = group["values"].get((param.id, level))
                    vals.append(values[source].item() if values is not None and source is not None else None)
            rng = _range("z" if vertical else "t", _py_values(vals))
            if len(vals) == 1:
                rng["shape"], rng["axisNames"] = [], []
            ranges[shortnames[param.id]] = rng
        base = first["meta"]
        if header.feature_type == "position" and header.time_axis != "hdate":
            base = {**base, "levelist": 0 if level is None else level}
        return {
            "mars:metadata": metadata(base, label),
            "type": "Coverage",
            "domain": {"type": "Domain", "axes": axes},
            "ranges": ranges,
        }

    # Position and vertical profile are request-major. EFAS TimeSeries is run-major.
    order = (header.extra or {}).get("pointseries_order", "point_major")
    if header.domain_type == "VerticalProfile":
        series_list = [[group] for group in groups]
    indexed = [entries(point_tags(series[0], header)) for series in series_list]

    def one(series, entry):
        i, label = entry
        levels = (None,) if header.domain_type == "VerticalProfile" else series[0]["levels"] or (None,)
        for level in levels:
            yield coverage(series, i, label, level)

    if order == "series_major":
        for series, points in zip(series_list, indexed):
            for entry in points:
                yield from one(series, entry)
    else:
        for index in range(max((len(points) for points in indexed), default=0)):
            for series, points in zip(series_list, indexed):
                if index < len(points):
                    yield from one(series, points[index])


def multipoint_coverages(groups, header, shortnames, reserve_output=None):
    from .stream import _py_values

    series_list = []
    for group in groups:
        if len(group["t"]) != 1:
            raise ValueError("A point field group must describe exactly one time instant")
        if (
            series_list
            and series_list[-1][0]["meta"] == group["meta"]
            and series_list[-1][0].get("run") == group.get("run")
        ):
            series_list[-1].append(group)
        else:
            series_list.append([group])
    for series in series_list:
        first = series[0]
        # A canonical per-series cell dictionary. Merge tags across instants so a
        # requested point with entirely missing values still keeps its mapping.
        tagged = {}
        source = []
        first_lookup = None
        for group in series:
            if (
                first_lookup is not None
                and np.array_equal(group["lat"], first["lat"])
                and np.array_equal(group["lon"], first["lon"])
                and np.array_equal(group.get("tag_ids"), first.get("tag_ids"))
            ):
                source.append(first_lookup)
                continue
            coords = list(zip(group["lat"].tolist(), group["lon"].tolist()))
            lookup = {cell: i for i, cell in reversed(list(enumerate(coords)))}
            source.append(lookup)
            if first_lookup is None:
                first_lookup = lookup
            for cell, tags in zip(coords, point_tags(group, header)):
                tagged.setdefault(cell, set()).update(tags)
        cells = sorted(tagged)
        levels = (
            tuple(dict.fromkeys(level for group in series for level in group["levels"]))
            if header.include_z
            else (None,)
        )
        if reserve_output is not None:
            width = len(cells) * len(levels)
            reserve_output(128 * width + 72 * len(series) * width * len(header.parameters))
        composite = [[lon, lat] + ([level] if header.include_z else []) for lat, lon in cells for level in levels]
        times = [t for group in series for t in group["t"]]
        permutations = {}
        for lookup in source:
            if id(lookup) not in permutations:
                indices = np.array([lookup.get(cell, -1) for cell in cells], dtype=np.intp)
                permutations[id(lookup)] = (indices, indices >= 0)
        ranges = {}
        for param in header.parameters:
            if not any(param.id in group["values_params"] for group in series):
                continue
            values = np.full((len(series), len(cells), len(levels)), np.nan)
            for ti, (group, lookup) in enumerate(zip(series, source)):
                indices, present = permutations[id(lookup)]
                for li, level in enumerate(levels):
                    array = group["values"].get((param.id, level))
                    if array is not None:
                        values[ti, present, li] = array[indices[present]]
            ranges[shortnames[param.id]] = {
                "type": "NdArray",
                "dataType": "float",
                "shape": [len(times), len(composite)],
                "axisNames": ["t", "composite"],
                "values": _py_values(values.reshape(-1).tolist()),
            }
        cov = {
            "mars:metadata": dict(first["meta"]),
            "type": "Coverage",
            "domain": {
                "type": "Domain",
                "axes": {
                    "t": {"values": times},
                    "composite": {
                        "dataType": "tuple",
                        "coordinates": ["x", "y"] + (["z"] if header.include_z else []),
                        "values": composite,
                    },
                },
            },
            "ranges": ranges,
        }
        point_entries = entries([tagged[cell] for cell in cells])
        if any(tagged.values()):
            indices = [i for i, _ in point_entries]
            cov["mars:pointCompositeIndices"] = (
                [[i * len(levels) + j for j in range(len(levels))] for i in indices] if header.include_z else indices
            )
            labels = [label for _, label in point_entries]
            if any(label is not None for label in labels):
                cov["mars:pointLabels"] = labels
        yield cov

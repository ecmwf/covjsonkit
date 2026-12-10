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


def present_params(series):
    """Ids of the parameters some group of the series holds a values array for."""
    return {key[0] for group in series for key in group["values"]}


def series_identities(series, header):
    """Series-wide point inventory: ``(cells, tags, lookups)``.

    ``cells`` are the ``(lat, lon)`` of every cell seen in any group of the series, in order of first
    appearance; ``tags`` their tags merged over the groups (a requested point present at some instants
    only keeps its identity); ``lookups`` map each group's cells to their index in that group's arrays.
    """
    cells, tags, lookups = {}, [], []
    for group in series:
        lookup = {}
        coords = zip(group["lat"].tolist(), group["lon"].tolist())
        for index, (cell, point) in enumerate(zip(coords, point_tags(group, header))):
            lookup.setdefault(cell, index)
            if cell not in cells:
                cells[cell] = len(cells)
                tags.append(set())
            tags[cells[cell]].update(point)
        lookups.append(lookup)
    return list(cells), tags, lookups


def points_coverages(groups, header, shortnames):
    from .stream import _py_values, _range, _series

    series_list = _series(groups)
    vertical = header.domain_type == "VerticalProfile"
    # Position and vertical profile are request-major. EFAS TimeSeries is run-major.
    order = (header.extra or {}).get("pointseries_order", "point_major")
    if vertical:
        series_list = [[group] for group in groups]

    # One identity inventory per series. A cell missing at the first instant is still a point of the
    # series, and a missing cell does not borrow another run's selected coordinate, label or index.
    # A series that holds no values for any parameter has no coverage at all.
    inventories, indexed = [], []
    for series in series_list:
        cells, tags, lookups = series_identities(series, header)
        present = present_params(series)
        inventories.append((cells, lookups, [param for param in header.parameters if param.id in present]))
        indexed.append(entries(tags) if present else [])

    def coverage(series, inventory, i, label, level):
        cells, lookups, params = inventory
        first = series[0]
        lat, lon = cells[i]
        axes = {"x": {"values": [lon]}, "y": {"values": [lat]}}
        levels = first["levels"] or (None,)
        if header.include_z:
            axes["z"] = {"values": list(levels) if vertical else [level]}
        axes["t"] = {"values": list(first["t"]) if vertical else [t for group in series for t in group["t"]]}
        ranges = {}
        for param in params:
            vals = []
            # Coordinate identity can vary at a missing time: match by cell, not by the position of
            # its array in a different instant.
            for group, lookup in zip(series, lookups):
                source = lookup.get(cells[i])
                for lev in levels if vertical else (level,):
                    array = group["values"].get((param.id, lev))
                    vals.append(array[source].item() if array is not None and source is not None else None)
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

    def one(series, inventory, entry):
        i, label = entry
        levels = (None,) if vertical else series[0]["levels"] or (None,)
        for level in levels:
            yield coverage(series, inventory, i, label, level)

    if order == "series_major":
        for series, inventory, points in zip(series_list, inventories, indexed):
            for entry in points:
                yield from one(series, inventory, entry)
    else:
        for index in range(max((len(points) for points in indexed), default=0)):
            for series, inventory, points in zip(series_list, inventories, indexed):
                if index < len(points):
                    yield from one(series, inventory, points[index])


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
        present = present_params(series)
        if not present:
            # No group of the series holds any value: no coverage, as the non-streaming encoders drop it.
            continue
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
            if param.id not in present:
                continue
            values = np.full((len(series), len(cells), len(levels)), np.nan)
            for ti, (group, lookup) in enumerate(zip(series, source)):
                indices, in_group = permutations[id(lookup)]
                for li, level in enumerate(levels):
                    array = group["values"].get((param.id, level))
                    if array is not None:
                        values[ti, in_group, li] = array[indices[in_group]]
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

"""Synthetic area trees adapted from covjsonkit #149 (b7a704d)."""

import numpy as np
from conftest import chain, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

POINTS = [(48.0, 11.0), (50.0, 12.0), (52.0, 13.0)]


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

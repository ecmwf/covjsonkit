"""Shared fixtures for the area (MultiPoint) encoder and decoder tests."""

import numpy as np
from conftest import chain, node, tip
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree

from covjsonkit.api import Covjsonkit
from covjsonkit.decoder import BoundingBox as BoundingBoxDecoder
from covjsonkit.decoder import Circle as CircleDecoder
from covjsonkit.decoder import Frame as FrameDecoder
from covjsonkit.decoder import Shapefile as ShapefileDecoder
from covjsonkit.decoder import Wkt as WktDecoder

P = (0, "P")
Q = (1, "Q")

AREA_KINDS = ["polygon", "boundingbox", "circle", "frame", "shapefile"]

DECODERS = [
    BoundingBoxDecoder.BoundingBox,
    CircleDecoder.Circle,
    FrameDecoder.Frame,
    ShapefileDecoder.Shapefile,
    WktDecoder.Wkt,
]

TAGS = {"row48": {P}, "row49": {P, Q}, "row50": {Q}}


def area_tree(tags, step=(0,), levels=None):
    """Forecast tree with four grid points in two latitude rows.

    Row 48.0 has a compressed longitude leaf with two cells (11.0, 11.1), both inside P.
    Row 49.0 has a cell inside both P and Q (11.5). Row 50.0 has a cell inside Q only (12.0).
    ``tags`` maps each leaf to its tags, e.g. ``{"row48": {P}, "row49": {P, Q}, "row50": {Q}}``.
    Results are ordered [level][step][cell].
    """
    n_levels = len(levels) if levels else 1
    n_steps = len(step)

    def result(base, n_cells):
        return [base + 100 * lv + 10 * s + c for lv in range(n_levels) for s in range(n_steps) for c in range(n_cells)]

    rows = [
        ("row48", 48.0, (11.0, 11.1), 1.0),
        ("row49", 49.0, (11.5,), 3.0),
        ("row50", 50.0, (12.0,), 4.0),
    ]
    axes = [
        node("class", ("od",)),
        node("date", (np.datetime64("2025-01-01T00:00:00"),)),
        node("domain", ("g",)),
        node("expver", ("0001",)),
    ]
    if levels:
        axes.append(node("levelist", levels))
    axes += [
        node("levtype", ("pl" if levels else "sfc",)),
        node("param", ("167",)),
        node("step", step),
        node("stream", ("oper",)),
        node("type", ("fc",)),
    ]
    tree = chain(TensorIndexTree(), *axes)
    parent = tip(tree)
    for name, lat, lons, base in rows:
        lat_node = node("latitude", (lat,))
        leaf = node("longitude", lons)
        leaf.result = [np.float64(r) for r in result(base, len(lons))]
        leaf.tags.update(tags.get(name, ()))
        lat_node.tags.update(tags.get(name, ()))
        lat_node.add_child(leaf)
        parent.add_child(lat_node)
    return tree


def encode_area(kind, tree, method="from_polytope"):
    return getattr(Covjsonkit().encode("CoverageCollection", kind), method)(tree)


def decoded(covjson, decoder=None):
    if decoder is None:
        ds = Covjsonkit().decode(covjson).to_xarray(legacy=True)
    else:
        ds = decoder(covjson).to_xarray(legacy=True)
    return ds if isinstance(ds, list) else [ds]

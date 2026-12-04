"""Regenerate the legacy ``to_xarray()`` snapshots in this directory.

DELIBERATE USE ONLY. The snapshots pin what ``to_xarray()`` returned before the xarray
refactor, so that ``to_xarray(legacy=True)`` can be proved identical. Regenerating them with
refactored code defeats that purpose. Run it only when a snapshot case has to change on purpose:

    .venv-latest/bin/python tests/data/legacy_xarray/generate.py --regenerate [CASE ...]

Pass case names to regenerate only those; with none, every case is regenerated.

Per case ``<name>/`` it writes:

* ``input.json``  the CoverageJSON, produced once by today's encoders from a synthetic tree;
* ``output.nc`` (or ``output_0.nc``, ``output_1.nc``, ... for list results) the ``to_xarray()`` result,
  decoded from the *stored* ``input.json``;
* ``meta.json``   return type, length, and per-dataset attrs/dims/dtypes (the netCDF files hold no attrs;
  see the test module).

Never imported by the test run: pytest does not collect this file.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import orjson

HERE = Path(__file__).resolve().parent
TESTS = HERE.parents[1]
sys.path.insert(0, str(TESTS))

from conftest import (  # noqa: E402
    chain,
    forecast_separate_datetime_tree,
    forecast_tree,
    make_point,
    node,
    reforecast_separate_datetime_tree,
    tip,
)
from polytope_feature.datacube.tensor_index_tree import TensorIndexTree  # noqa: E402
from test_xarray_legacy_snapshot import (  # noqa: E402
    CASE_NAMES,
    NETCDF_ENGINE,
    NETCDF_FORMAT,
    as_dataset_list,
    describe,
    output_paths,
    strip_attrs,
    to_xarray,
)

from covjsonkit.api import Covjsonkit  # noqa: E402

T00 = (np.timedelta64(0, "h"),)
T12 = (np.timedelta64(12, "h"),)
HDATES = (np.datetime64("2025-07-14T00:00:00"), np.datetime64("2025-07-15T00:00:00"))
TWO_POINTS = [(48.0, 11.0, [264.9, 263.8]), (50.0, 13.0, [265.1, 264.2])]


def _encode(feature, tree, method="from_polytope"):
    return getattr(Covjsonkit().encode("CoverageCollection", feature), method)(tree)


def _forecast_tree(points, steps, param="167", levtype="sfc", levels=None, numbers=None, stream="oper", type_="fc"):
    """Single-date forecast tree (class=od); optional ``levelist`` / ``number`` axes."""
    axes = [
        node("class", ("od",)),
        node("date", (np.datetime64("2025-01-01T00:00:00"),)),
        node("domain", ("g",)),
        node("expver", ("0001",)),
        node("levtype", (levtype,)),
    ]
    if levels:
        axes.append(node("levelist", levels))
    if numbers:
        axes.append(node("number", numbers))
    axes += [
        node("param", (param,)),
        node("step", tuple(steps)),
        node("stream", (stream,)),
        node("type", (type_,)),
    ]
    tree = chain(TensorIndexTree(), *axes)
    # All points are siblings under the same parent (calling tip() per point would nest them).
    parent = tip(tree)
    for lat, lon, values in points:
        parent.add_child(make_point(lat, lon, values))
    return tree


def case_pointseries_single():
    return _encode("PointSeries", _forecast_tree([(48.0, 11.0, [264.9, 263.8])], steps=(0, 6)))


def case_mps_surface():
    points = [(48.0, 11.0, [264.9, 263.8]), (50.0, 12.0, [274.9, 273.8])]
    return _encode("MultiPointSeries", _forecast_tree(points, steps=(0, 6)))


def case_mps_levels():
    # per point: [lvl850 step0, lvl850 step6, lvl500 step0, lvl500 step6]
    points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
    return _encode("MultiPointSeries", _forecast_tree(points, steps=(0, 6), levtype="pl", levels=(850, 500)))


def case_mps_members():
    # per point: [number0 step0, number0 step6, number1 step0, number1 step6]
    points = [(48.0, 11.0, [264.9, 263.8, 265.9, 264.8]), (50.0, 12.0, [274.9, 273.8, 275.9, 274.8])]
    tree = _forecast_tree(points, steps=(0, 6), numbers=(0, 1), stream="enfo", type_="pf")
    return _encode("MultiPointSeries", tree)


def case_position():
    return _encode("Position", forecast_tree(TWO_POINTS, step=(0, 6)))


def case_verticalprofile():
    tree = _forecast_tree([], steps=(0,), param="130", levtype="pl", type_="an")
    tip(tree).add_child(chain(node("levelist", (1000, 850, 500)), make_point(48.0, 11.0, [290.1, 280.2, 250.3])))
    return _encode("VerticalProfile", tree)


def case_boundingbox():
    return _encode("BoundingBox", forecast_tree(TWO_POINTS, step=(0, 6)))


def case_polygon():
    return _encode("Polygon", forecast_tree(TWO_POINTS, step=(0, 6)))


def case_grid():
    points = [
        (48.0, 11.0, [264.9, 1.0]),
        (48.0, 12.0, [265.1, 2.0]),
        (50.0, 11.0, [266.3, 3.0]),
        (50.0, 12.0, [267.5, 4.0]),
    ]
    return _encode("Grid", _forecast_tree(points, steps=(0, 6), type_="an"))


def case_efas_anoffset():
    # class=ce / stream=efas, 00:00 run, steps 6/12/18, anoffset 18h: valid times shift back 18h.
    tree = forecast_separate_datetime_tree(
        [(50.7, 7.1, [1.0, 2.0, 3.0])], T00, step=(6, 12, 18), anoffset=(18,), type_="fu"
    )
    return _encode("PointSeries", tree, "from_polytope_reforecast")


def case_efcl_anoffset():
    # class=ce / stream=efcl reforecast with anoffset 18h: hdate x time layout, product(hdate, step, time).
    times = (np.timedelta64(0, "h"), np.timedelta64(12, "h"))
    branch = chain(
        node("anoffset", (18,)),
        node("hdate", HDATES),
        node("domain", ("g",)),
        node("expver", ("4321",)),
        node("levtype", ("sfc",)),
        node("param", ("167",)),
        node("step", (0,)),
        node("stream", ("efcl",)),
        node("time", times),
        node("type", ("sfo",)),
    )
    tip(branch).add_child(make_point(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]))
    tree = chain(TensorIndexTree(), node("class", ("ce",)), node("date", (np.datetime64("2024-03-01"),)), branch)
    return _encode("PointSeries", tree, "from_polytope_reforecast")


def case_hindcast_enfh_time():
    # Non-EFAS hindcast with a non-zero ``time`` offset: encoded with the encoder as it is TODAY
    # ("Forecast date" is the bare hdate, not hdate + time).
    tree = reforecast_separate_datetime_tree(
        [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0])], HDATES, T12, step=(0, 6), stream="enfh"
    )
    return _encode("PointSeries", tree, "from_polytope_reforecast")


def case_hindcast_enfh_time_mps():
    points = [(48.0, 11.0, [1.0, 2.0, 3.0, 4.0]), (50.0, 12.0, [5.0, 6.0, 7.0, 8.0])]
    tree = reforecast_separate_datetime_tree(points, HDATES, T12, step=(0, 6), stream="enfh")
    return _encode("MultiPointSeries", tree, "from_polytope_reforecast")


def case_mps_request_mapping():
    from test_decoder_stack_labels import mapped_surface

    return mapped_surface()


def case_mps_request_mapping_levels():
    from test_decoder_stack_labels import mapped_levels

    return mapped_levels()


def case_position_labels():
    from test_decoder_stack_labels import labelled_points

    return labelled_points()


def case_verticalprofile_labels():
    from test_decoder_stack_labels import labelled_points

    return labelled_points("verticalprofile")


def case_polygon_labels():
    from test_decoder_stack_labels import labelled_polygons

    return labelled_polygons()


BUILDERS = {name: globals()[f"case_{name}"] for name in CASE_NAMES}


def generate_case(name):
    case_dir = HERE / name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir()

    covjson = BUILDERS[name]()
    (case_dir / "input.json").write_bytes(
        orjson.dumps(covjson, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY)
    )

    # Decode the STORED input, exactly as the test does.
    stored = json.loads((case_dir / "input.json").read_text())
    result = to_xarray(stored)
    datasets = as_dataset_list(result)
    paths = output_paths(case_dir, len(datasets), is_list=isinstance(result, list))
    for ds, path in zip(datasets, paths):
        strip_attrs(ds).to_netcdf(path, engine=NETCDF_ENGINE, format=NETCDF_FORMAT)

    meta = {
        "domainType": covjson["domainType"],
        "return_type": "list" if isinstance(result, list) else "Dataset",
        "length": len(datasets),
        "datasets": [describe(ds) for ds in datasets],
    }
    (case_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{name}: {meta['domainType']} -> {meta['return_type']}[{meta['length']}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "cases", nargs="*", choices=CASE_NAMES, metavar="CASE", help="cases to regenerate (default: all)"
    )
    parser.add_argument("--regenerate", action="store_true", help="overwrite the stored snapshots")
    args = parser.parse_args()
    if not args.regenerate:
        parser.error("pass --regenerate to deliberately overwrite the stored snapshots")
    for name in args.cases or CASE_NAMES:
        generate_case(name)


if __name__ == "__main__":
    main()

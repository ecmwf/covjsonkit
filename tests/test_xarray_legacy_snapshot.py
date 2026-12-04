"""Pin ``to_xarray()`` as it was before the xarray refactor (task T0).

Each case under ``tests/data/legacy_xarray/<case>/`` holds:

* ``input.json``  CoverageJSON captured ONCE from today's encoders (never re-encoded here, so
  later encoder changes cannot move the snapshot);
* ``output.nc`` (``output_0.nc``, ``output_1.nc``, ... when ``to_xarray()`` returns a list) the stored result;
* ``meta.json``   return type, length, and per dataset the dataset/variable attrs, dims and dtypes.

netCDF cannot hold every attr (the Grid parameters carry nested dicts) nor keep exact attr/dtype
types (ints become int32, strings become char arrays). So the ``.nc`` files hold data, coords and
dims only; ALL attrs (dataset and variable) live in ``meta.json`` next to the dims and dtypes.

The test decodes ``input.json`` and compares with the stored result: ``xr.testing.assert_identical``
against the netCDF data with the stored attrs re-attached (values, coords, dims, attrs), then the
attrs/dims/dtypes explicitly against ``meta.json``, exact JSON types included.

The files are netCDF3 (``scipy`` engine) because ``scipy`` is a hard dependency of covjsonkit,
unlike ``netCDF4``/``h5netcdf``.

Regenerate deliberately with ``tests/data/legacy_xarray/generate.py --regenerate``.
"""

import json
from pathlib import Path

import pytest

import xarray as xr
from covjsonkit.api import Covjsonkit

DATA_DIR = Path(__file__).parent / "data" / "legacy_xarray"
NETCDF_ENGINE = "scipy"
NETCDF_FORMAT = "NETCDF3_64BIT"

# Case name -> (builder ``case_<name>`` in tests/data/legacy_xarray/generate.py).
CASE_NAMES = [
    "pointseries_single",
    "mps_surface",
    "mps_levels",
    "mps_members",
    "position",
    "verticalprofile",
    "boundingbox",
    "polygon",
    "grid",
    "efas_anoffset",
    "efcl_anoffset",
    "hindcast_enfh_time",
    "hindcast_enfh_time_mps",
    # Captured from sa/labels 8476d1d, before the public xarray default changed.
    "mps_request_mapping",
    "mps_request_mapping_levels",
    "position_labels",
    "verticalprofile_labels",
    "polygon_labels",
]


def to_xarray(covjson):
    """The ONE place that produces the output under test (``to_xarray(legacy=True)``: the pre-refactor layout)."""
    return Covjsonkit().decode(covjson).to_xarray(legacy=True)


def normalise(ds):
    """Sort the ``datetime`` coordinate, whose legacy order is arbitrary.

    The TimeSeries/Position/VerticalProfile decoders build it as ``list(set(<ISO strings>))``, so with
    two or more run times (hindcasts) its order, and the data along it, changes with ``PYTHONHASHSEED``
    from one process to the next. Everything else the legacy decoders return is deterministic.
    """
    if "datetime" in ds.dims:
        ds = ds.sortby("datetime")
    return ds


def as_dataset_list(result):
    """The result as a list of normalised Datasets (a single Dataset becomes a one-element list)."""
    return [normalise(ds) for ds in (result if isinstance(result, list) else [result])]


def output_paths(case_dir, n, is_list):
    """``output.nc`` for a Dataset result, ``output_<i>.nc`` for each element of a list result."""
    if not is_list:
        return [Path(case_dir) / "output.nc"]
    return [Path(case_dir) / f"output_{i}.nc" for i in range(n)]


def describe(ds):
    """JSON-able description of what netCDF cannot be trusted to keep: attrs, dims and dtypes.

    ``json.dumps`` is deliberately strict (no ``default=``): an attr that is not a plain JSON
    value (e.g. a numpy scalar) makes this raise rather than being silently coerced.
    """
    description = {
        "attrs": dict(ds.attrs),
        "variables": {
            str(name): {"dims": list(var.dims), "dtype": str(var.dtype), "attrs": dict(var.attrs)}
            for name, var in ds.variables.items()
        },
    }
    return json.loads(json.dumps(description))


def strip_attrs(ds):
    """Copy of ``ds`` without any attrs, for writing to netCDF (attrs are stored in ``meta.json``)."""
    bare = ds.copy(deep=True)
    bare.attrs = {}
    for var in bare.variables.values():
        var.attrs = {}
    return bare


def attach_attrs(ds, description):
    """Put the attrs stored in a ``describe`` result back onto a dataset read from netCDF."""
    ds.attrs = dict(description["attrs"])
    for name, var in ds.variables.items():
        var.attrs = dict(description["variables"][str(name)]["attrs"])
    return ds


def _canonical(description):
    """Order-insensitive, type-exact text form (``1`` vs ``1.0`` vs ``"1"`` vs ``true`` all differ)."""
    return json.dumps(description, sort_keys=True)


@pytest.mark.parametrize("case", CASE_NAMES)
def test_to_xarray_matches_snapshot(case):
    case_dir = DATA_DIR / case
    covjson = json.loads((case_dir / "input.json").read_text())
    meta = json.loads((case_dir / "meta.json").read_text())

    result = to_xarray(covjson)

    # Return type and length.
    assert type(result).__name__ == ("list" if meta["return_type"] == "list" else "Dataset")
    actual = as_dataset_list(result)
    assert len(actual) == meta["length"] == len(meta["datasets"])

    paths = output_paths(case_dir, len(actual), is_list=meta["return_type"] == "list")
    for ds, path, expected_description in zip(actual, paths, meta["datasets"]):
        assert isinstance(ds, xr.Dataset)

        # Values, coords, dims against the stored netCDF, with the stored attrs re-attached.
        with xr.open_dataset(path, engine=NETCDF_ENGINE) as stored:
            expected = attach_attrs(stored.load(), expected_description)
        xr.testing.assert_identical(ds, expected)

        # Attrs / dims / dtypes against the JSON copy, exact types included.
        description = describe(ds)
        assert description == expected_description
        assert _canonical(description) == _canonical(expected_description)

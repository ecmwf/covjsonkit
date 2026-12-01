"""Build the canonical, earthkit-compatible ``xarray.Dataset`` from a :class:`~covjsonkit.decoder.fields.FieldSet`.

Layout (see ``docs/xarray_refactor_design.md`` §1):

* one data variable per parameter (``units`` / ``long_name`` when known);
* time: ``valid_time`` (``datetime64[ns]``, ``standard_name: time``) or, on valid-time collisions between
  runs, ``forecast_reference_time`` + ``step`` with a 2-D auxiliary ``valid_time`` coordinate;
* ``number`` (members) only for ensemble data (several distinct members, a non-zero member number, or MARS
  ``type`` pf/cf): a dimension for several members, a scalar coordinate for one; none for non-ensemble data
  (the encoders write ``number: 0`` on oper/an data). ``levelist`` likewise: none for surface data, a scalar
  coordinate for one level, a dimension for several;
* space: a ``points`` dimension with ``latitude``/``longitude`` (+ ``label``, ``area_id``) coordinates, or
  ``latitude``/``longitude`` index dimensions for a grid;
* dimension order: time dims, ``number``, ``levelist``, then ``points`` or ``latitude``/``longitude``;
* ``NaN`` for every combination without data; every axis sorted ascending, ``points`` in slot order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from covjsonkit.decoder.fields import FieldSet

__all__ = ["build_dataset"]

_REF = "forecast_reference_time"
_STEP = "step"
_VALID = "valid_time"

# MARS ``type`` values that make a single member number an ensemble member (perturbed / control forecast).
_ENSEMBLE_TYPES = frozenset({"pf", "cf"})

# Attributes of the ``levelist`` coordinate per level type. earthkit-data's xarray wrap guesses the vertical
# type from them (``earthkit/data/readers/xarray/flavour.py::_is_level``) and otherwise DEFAULTS TO PRESSURE for
# a coordinate called ``levelist``. It reads, in this order: ``standard_name`` ``model_level_number`` (hybrid),
# ``long_name`` ``height`` + ``units`` ``m`` (height), ``standard_name`` ``air_pressure`` + ``units`` ``hPa``
# (pressure), then the coordinate's own ``levtype`` attribute (MARS vocabulary). Its level types are limited to
# pressure / hybrid / surface: every other type is reported as ``unknown`` (never as pressure), which is the
# most it can express. ``levtype`` is set explicitly so that none of them falls back to pressure.
_LEVEL_ATTRS = {
    "pressure": {"standard_name": "air_pressure", "units": "hPa", "positive": "down"},
    "hybrid": {"standard_name": "model_level_number", "long_name": "hybrid level", "levtype": "ml"},
    "potential_temperature": {"long_name": "potential temperature level", "levtype": "pt"},
    "potential_vorticity": {"long_name": "potential vorticity level", "levtype": "pv"},
    "height_above_ground_level": {
        "standard_name": "height",
        "long_name": "height",
        "units": "m",
        "positive": "up",
        "levtype": "hl",
    },
    "depth_below_ground_level": {"long_name": "depth below ground level", "levtype": "sol"},
    "surface": {"long_name": "surface", "levtype": "sfc"},
}
_UNKNOWN_LEVEL_ATTRS = {"long_name": "level", "levtype": "unknown"}


def _datetime64(values):
    return np.array([np.datetime64(v, "ns") for v in values], dtype="datetime64[ns]")


def _timedelta64(values):
    return np.array([np.timedelta64(v, "ns") for v in values], dtype="timedelta64[ns]")


def _resolve_time_dims(time_dims):
    """``"auto"`` or the canonical tuple ``("valid_time",)`` / ``("forecast_reference_time", "step")``."""
    if isinstance(time_dims, str):
        if time_dims == "auto":
            return "auto"
        raise ValueError(
            f"Invalid time_dims {time_dims!r}: use 'auto', ['valid_time'] or ['forecast_reference_time', 'step']"
        )
    try:
        requested = list(time_dims)
    except TypeError:
        requested = None
    if requested == [_VALID]:
        return (_VALID,)
    if requested is not None and sorted(requested) == sorted([_REF, _STEP]):
        return (_REF, _STEP)
    raise ValueError(
        f"Invalid time_dims {time_dims!r}: use 'auto', ['valid_time'] or ['forecast_reference_time', 'step']"
    )


def _json_attrs(attrs):
    """Global attributes: scalars only (str, bool, int, float), numpy scalars converted."""
    out = {}
    for key, value in attrs.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (str, bool, int, float)):
            out[str(key)] = value
    return out


def _level_array(levels):
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in levels):
        return np.array(levels, dtype=np.int64)
    return np.array(levels, dtype=np.float64)


def _level_attrs(level_types):
    types = set(level_types)
    if len(types) == 1:
        return dict(_LEVEL_ATTRS.get(next(iter(types)), _UNKNOWN_LEVEL_ATTRS))
    return dict(_UNKNOWN_LEVEL_ATTRS)


def _check_uniform(fields, key, what):
    has = [key in f for f in fields]
    if any(has) and not all(has):
        raise ValueError(
            f"Some fields have {what} and some do not, so they cannot share one Dataset. "
            "Use to_xarray(legacy=True) to read this data."
        )
    return all(has)


def _point_coords(slots):
    """Coordinates over ``points``: latitude, longitude and, when present, label and area_id."""
    coords = {
        "latitude": (
            "points",
            slots["latitude"].to_numpy(dtype=float),
            {"standard_name": "latitude", "long_name": "latitude", "units": "degrees_north"},
        ),
        "longitude": (
            "points",
            slots["longitude"].to_numpy(dtype=float),
            {"standard_name": "longitude", "long_name": "longitude", "units": "degrees_east"},
        ),
    }
    if slots["label"].notna().any():
        labels = ["" if pd.isna(v) else str(v) for v in slots["label"]]
        coords["label"] = ("points", np.array(labels, dtype=str), {"long_name": "label"})
    if slots["area_id"].notna().any():
        ids = list(slots["area_id"])
        if all(isinstance(v, (int, np.integer)) for v in ids if not pd.isna(v)):
            area = np.array([-1 if pd.isna(v) else int(v) for v in ids], dtype=np.int64)
        else:
            area = np.array(["" if pd.isna(v) else str(v) for v in ids], dtype=str)
        coords["area_id"] = ("points", area, {"long_name": "area id"})
    return coords


def build_dataset(fieldset: FieldSet, time_dims="auto") -> xr.Dataset:
    """Assemble the canonical Dataset from a :class:`FieldSet`.

    Args:
        fieldset: the result of :func:`covjsonkit.decoder.fields.build_fields`.
        time_dims: ``"auto"`` (default) uses a ``valid_time`` dimension, or ``forecast_reference_time`` +
            ``step`` (with a 2-D ``valid_time`` auxiliary coordinate) when ``fieldset.time_fallback`` is
            set. ``["valid_time"]`` and ``["forecast_reference_time", "step"]`` force a layout.

    Returns:
        A Dataset with dims ``(time dims, [number], [levelist], points | latitude, longitude)``,
        where ``number`` and ``levelist`` are dimensions only for several members / levels. With the
        ``valid_time`` layout and known, per-valid-time uniform run times, ``forecast_reference_time`` is an
        auxiliary coordinate on ``valid_time``.

    Raises:
        ValueError: if ``time_dims`` is invalid or impossible for the data (valid times collide between
            runs, run times are unknown for the ``forecast_reference_time`` + ``step`` layout, or the same
            (parameter, member, level, time) occurs twice), or if only some fields have a member or level.
    """
    mode = _resolve_time_dims(time_dims)
    fields = fieldset.fields
    attrs = _json_attrs(fieldset.attrs)
    if not fields:
        return xr.Dataset(attrs=attrs)

    bases = [f["time"].get("base_datetime") for f in fields]
    known_bases = all(b is not None for b in bases)

    if mode == "auto":
        mode = (_REF, _STEP) if fieldset.time_fallback else (_VALID,)
    if mode == (_VALID,) and fieldset.time_fallback:
        raise ValueError(
            "Valid times collide between runs, so valid_time cannot be a dimension; "
            "use time_dims=['forecast_reference_time', 'step']."
        )
    if mode == (_REF, _STEP) and not known_bases:
        raise ValueError(
            "The run (base) time is unknown for some fields, so forecast_reference_time + step cannot be "
            "used; use time_dims=['valid_time'] or to_xarray(legacy=True)."
        )

    # --- time axes ---------------------------------------------------------------------------------
    valids = [f["time"]["valid_datetime"] for f in fields]
    if mode == (_VALID,):
        time_axes = {_VALID: sorted(set(valids))}
        position = {v: i for i, v in enumerate(time_axes[_VALID])}
        time_index = [(position[v],) for v in valids]
        time_values = {_VALID: _datetime64(time_axes[_VALID])}
        time_attrs = {_VALID: {"standard_name": "time", "long_name": "valid_time"}}
    else:
        ref_axis = sorted(set(bases))
        step_axis = sorted(set(fieldset.steps))
        ref_pos = {v: i for i, v in enumerate(ref_axis)}
        step_pos = {v: i for i, v in enumerate(step_axis)}
        time_index = [(ref_pos[b], step_pos[s]) for b, s in zip(bases, fieldset.steps)]
        time_values = {_REF: _datetime64(ref_axis), _STEP: _timedelta64(step_axis)}
        time_attrs = {
            _REF: {"standard_name": "forecast_reference_time"},
            _STEP: {"standard_name": "forecast_period"},
        }

    # --- number / levelist axes ----------------------------------------------------------------------
    member_values = sorted({f["ensemble"]["member"] for f in fields if "ensemble" in f})
    is_ensemble = bool(member_values) and (
        len(member_values) > 1 or member_values[0] != 0 or bool(fieldset.mars_types & _ENSEMBLE_TYPES)
    )
    members = member_values if is_ensemble and _check_uniform(fields, "ensemble", "an ensemble member") else []
    has_levels = _check_uniform(fields, "vertical", "a vertical level")
    levels = sorted({f["vertical"]["level"] for f in fields}) if has_levels else []
    level_types = [f["vertical"].get("level_type", "unknown") for f in fields if "vertical" in f]
    if has_levels and len(levels) == 1 and set(level_types) == {"surface"}:
        has_levels, levels = False, []  # levtype sfc: a surface is not a level
    # one member / one level: a scalar coordinate, several: a dimension
    number_dim, level_dim = len(members) > 1, len(levels) > 1
    member_pos = {v: i for i, v in enumerate(members)}
    level_pos = {v: i for i, v in enumerate(levels)}

    # --- spatial layout ------------------------------------------------------------------------------
    n_slots = fieldset.n_slots
    grid = fieldset.grid_shape
    if grid is not None and (int(np.prod(grid)) != n_slots or fieldset.grid_latitudes is None):
        grid = None
    spatial_dims = ("latitude", "longitude") if grid is not None else ("points",)
    spatial_shape = tuple(grid) if grid is not None else (n_slots,)

    # --- data variables ------------------------------------------------------------------------------
    parameters = []
    for f in fields:
        name = f["parameter"]["variable"]
        if name not in parameters:
            parameters.append(name)

    dims = list(time_values) + (["number"] if number_dim else []) + (["levelist"] if level_dim else [])
    shape = tuple(len(v) for v in time_values.values())
    shape += (len(members),) if number_dim else ()
    shape += (len(levels),) if level_dim else ()
    arrays = {name: np.full(shape + spatial_shape, np.nan) for name in parameters}
    filled = set()
    for f, t_index in zip(fields, time_index):
        index = t_index
        if number_dim:
            index += (member_pos[f["ensemble"]["member"]],)
        if level_dim:
            index += (level_pos[f["vertical"]["level"]],)
        name = f["parameter"]["variable"]
        if (name, index) in filled:
            raise ValueError(
                f"Parameter {name!r} occurs more than once for the same time, member and level "
                f"(valid time {f['time']['valid_datetime'].isoformat()}); the fields cannot be placed in one "
                "Dataset. Use to_xarray(legacy=True) to read this data."
            )
        filled.add((name, index))
        arrays[name][index] = np.asarray(f["values"], dtype=float).reshape(spatial_shape)

    # --- coordinates ---------------------------------------------------------------------------------
    coords = {}
    for name, values in time_values.items():
        coords[name] = (name, values, time_attrs[name])
    if mode == (_REF, _STEP):
        valid_grid = time_values[_REF][:, None] + time_values[_STEP][None, :]
        coords[_VALID] = ((_REF, _STEP), valid_grid, {"standard_name": "time", "long_name": "valid_time"})
    elif known_bases:
        run_of = {}
        uniform = True
        for v, b in zip(valids, bases):
            if run_of.setdefault(v, b) != b:
                uniform = False
                break
        if uniform:
            runs = _datetime64([run_of[v] for v in time_axes[_VALID]])
            coords[_REF] = (_VALID, runs, {"standard_name": "forecast_reference_time"})
    if members:
        # a 0-D array when there is a single member
        values = np.array(members, dtype=np.int64) if number_dim else np.int64(members[0])
        coords["number"] = (("number",) if number_dim else (), values, {"long_name": "ensemble member"})
    if has_levels:
        values = _level_array(levels) if level_dim else _level_array(levels)[0]
        coords["levelist"] = (("levelist",) if level_dim else (), values, _level_attrs(level_types))
    if grid is not None:
        coords["latitude"] = (
            "latitude",
            np.asarray(fieldset.grid_latitudes, dtype=float),
            {"standard_name": "latitude", "long_name": "latitude", "units": "degrees_north"},
        )
        coords["longitude"] = (
            "longitude",
            np.asarray(fieldset.grid_longitudes, dtype=float),
            {"standard_name": "longitude", "long_name": "longitude", "units": "degrees_east"},
        )
    else:
        coords.update(_point_coords(fieldset.slots))

    all_dims = tuple(dims) + spatial_dims
    data_vars = {}
    for name in parameters:
        var_attrs = {k: v for k, v in fieldset.parameters.get(name, {}).items() if k in ("units", "long_name")}
        data_vars[name] = (all_dims, arrays[name], var_attrs)

    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)

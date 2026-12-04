"""Build the canonical, earthkit-compatible ``xarray.Dataset`` from a :class:`~covjsonkit.decoder.fields.FieldSet`.

Layout (see ``docs/xarray_refactor_design.md`` §1):

* one data variable per parameter (``units`` / ``long_name`` when known);
* time: by default (``time_dims="auto"``) ``forecast_reference_time`` + ``step`` (earthkit-data 1.x's
  default ``time_dims``) with an auxiliary ``valid_time`` coordinate, as long as every field's run time is
  known; ``valid_time`` (``datetime64[ns]``, ``standard_name: time``) as the only time dimension otherwise
  (e.g. ``class=ce, stream=efcl``) or on request. In the forecast layout a size-1 ``forecast_reference_time``
  and/or ``step`` is squeezed to a scalar coordinate (earthkit's ``squeeze=True``); the ``valid_time`` layout
  is never squeezed (a deliberate difference from earthkit);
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


_TIME_DIMS_HELP = (
    "use 'auto', 'forecast', 'valid_time', ['forecast_reference_time', 'step'] (either order) or ['valid_time']"
)


def _resolve_time_dims(time_dims):
    """``"auto"`` or the canonical tuple ``("valid_time",)`` / ``("forecast_reference_time", "step")``.

    Accepted: ``"auto"``, the shorthands ``"forecast"`` (= ``["forecast_reference_time", "step"]``) and
    ``"valid_time"`` (= ``["valid_time"]``), and those two lists (the forecast pair in either order).
    """
    if isinstance(time_dims, str):
        if time_dims == "auto":
            return "auto"
        if time_dims == "forecast":
            return (_REF, _STEP)
        if time_dims == _VALID:
            return (_VALID,)
        raise ValueError(f"Invalid time_dims {time_dims!r}: {_TIME_DIMS_HELP}")
    try:
        requested = list(time_dims)
    except TypeError:
        requested = None
    if requested == [_VALID]:
        return (_VALID,)
    if requested is not None and sorted(requested) == sorted([_REF, _STEP]):
        return (_REF, _STEP)
    raise ValueError(f"Invalid time_dims {time_dims!r}: {_TIME_DIMS_HELP}")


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
        labels = list(slots["label"])
        if all(isinstance(v, str) or pd.isna(v) for v in labels):
            labels = np.array(["" if pd.isna(v) else v for v in labels], dtype=str)
        else:
            # Integer identifiers and strings such as 0 / "0" must stay distinguishable.
            labels = np.array(labels, dtype=object)
        coords["label"] = ("points", labels, {"long_name": "label"})
    if slots["area_id"].notna().any():
        ids = list(slots["area_id"])
        if all(isinstance(v, (int, np.integer)) for v in ids if not pd.isna(v)):
            area = np.array([-1 if pd.isna(v) else int(v) for v in ids], dtype=np.int64)
        elif all(isinstance(v, str) or pd.isna(v) for v in ids):
            area = np.array(["" if pd.isna(v) else v for v in ids], dtype=str)
        else:
            area = np.array(ids, dtype=object)
        coords["area_id"] = ("points", area, {"long_name": "area id"})
    return coords


def build_dataset(fieldset: FieldSet, time_dims="auto") -> xr.Dataset:
    """Assemble the canonical Dataset from a :class:`FieldSet`.

    Args:
        fieldset: the result of :func:`covjsonkit.decoder.fields.build_fields`.
        time_dims: which time layout to build (earthkit-data 1.x's ``time_dims``; 0.x called it
            ``time_dim_mode``):

            * ``"auto"`` (default): ``forecast_reference_time`` + ``step`` when every field's run time is
              known, else ``valid_time`` (e.g. ``class=ce, stream=efcl``, which has no run time);
            * ``"forecast"`` or ``["forecast_reference_time", "step"]`` (either order): force the forecast
              layout; raises if a run time is unknown;
            * ``"valid_time"`` or ``["valid_time"]``: force ``valid_time`` as the only time dimension;
              raises if valid times collide between runs.

    Returns:
        A Dataset with dims ``(time dims, [number], [levelist], points | latitude, longitude)``,
        where ``number`` and ``levelist`` are dimensions only for several members / levels.

        In the forecast layout the time dims are ``forecast_reference_time`` and ``step`` (the EFFECTIVE step,
        ``valid - run``, negative for an anoffset shift); one of them with a single value is squeezed to a
        scalar coordinate (earthkit's ``squeeze=True``). ``valid_time`` is an auxiliary coordinate over the
        remaining time dims (a scalar when both are squeezed). The product ``forecast_reference_time`` x
        ``step`` is filled with ``NaN`` where a run has no such step (sparse runs).

        In the ``valid_time`` layout the dimension is never squeezed (a deliberate difference from earthkit),
        fields of different runs and disjoint cells share one ``valid_time`` cell, and with known runs that
        are uniform per valid time ``forecast_reference_time`` is an auxiliary coordinate on ``valid_time``.

    Raises:
        ValueError: if ``time_dims`` is invalid or impossible for the data (valid times collide between
            runs, run times are unknown for the forecast layout, or the same (parameter, member, level,
            time) occurs twice), or if only some fields have a member or level.
    """
    mode = _resolve_time_dims(time_dims)
    fields = fieldset.fields
    attrs = _json_attrs(fieldset.attrs)
    if not fields:
        return xr.Dataset(attrs=attrs)

    bases = [f["time"].get("base_datetime") for f in fields]
    known_bases = all(b is not None for b in bases)

    if mode == "auto":
        if known_bases:
            mode = (_REF, _STEP)
        elif fieldset.time_fallback:
            raise ValueError(
                "Valid times collide between runs, but some fields have no known base time, so neither "
                "valid_time nor forecast_reference_time + step can be used. Use to_xarray(legacy=True)."
            )
        else:
            mode = (_VALID,)
    if mode == (_VALID,) and fieldset.time_fallback:
        raise ValueError(
            "Valid times collide between runs, so valid_time cannot be a dimension; "
            "use time_dims='forecast' (['forecast_reference_time', 'step'])."
        )
    if mode == (_REF, _STEP) and not known_bases:
        raise ValueError(
            "The run (base) time is unknown for some fields, so forecast_reference_time + step cannot be "
            "used; use time_dims='valid_time' (['valid_time']) or to_xarray(legacy=True)."
        )

    # --- time axes ---------------------------------------------------------------------------------
    # time_values: the time DIMENSIONS; scalar_time: size-1 forecast axes squeezed to scalar coordinates.
    valids = [f["time"]["valid_datetime"] for f in fields]
    scalar_time = {}
    if mode == (_VALID,):
        time_axes = {_VALID: sorted(set(valids))}
        position = {v: i for i, v in enumerate(time_axes[_VALID])}
        time_index = [(position[v],) for v in valids]
        time_values = {_VALID: _datetime64(time_axes[_VALID])}
        time_attrs = {_VALID: {"standard_name": "time", "long_name": "valid_time"}}
    else:
        ref_axis = sorted(set(bases))
        step_axis = sorted(set(fieldset.steps))
        ref_values, step_values = _datetime64(ref_axis), _timedelta64(step_axis)
        ref_dim, step_dim = len(ref_axis) > 1, len(step_axis) > 1
        ref_pos = {v: i for i, v in enumerate(ref_axis)}
        step_pos = {v: i for i, v in enumerate(step_axis)}
        time_index = []
        for b, s in zip(bases, fieldset.steps):
            index = (ref_pos[b],) if ref_dim else ()
            time_index.append(index + ((step_pos[s],) if step_dim else ()))
        time_attrs = {
            _REF: {"standard_name": "forecast_reference_time"},
            _STEP: {"standard_name": "forecast_period"},
        }
        time_values = {}
        for name, values, is_dim in ((_REF, ref_values, ref_dim), (_STEP, step_values, step_dim)):
            if is_dim:
                time_values[name] = values
            else:
                scalar_time[name] = values[0]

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
    filled = {}  # (name, index) -> the bases of the fields already placed there
    for f, t_index in zip(fields, time_index):
        index = t_index
        if number_dim:
            index += (member_pos[f["ensemble"]["member"]],)
        if level_dim:
            index += (level_pos[f["vertical"]["level"]],)
        name = f["parameter"]["variable"]
        values = np.asarray(f["values"], dtype=float).reshape(spatial_shape)
        base = f["time"].get("base_datetime")
        placed = filled.setdefault((name, index), set())
        if not placed:
            arrays[name][index] = values
            placed.add(base)
            continue
        # Several fields for one cell: only possible in the valid_time layout, where fields of different
        # runs with disjoint cells (build_fields found no collision) share one valid time. They are merged
        # NaN-aware; the same run twice, or a point given twice, is a genuine duplicate.
        current = arrays[name][index]
        if mode != (_VALID,) or base in placed or (~np.isnan(current) & ~np.isnan(values)).any():
            raise ValueError(
                f"Parameter {name!r} occurs more than once for the same time, member and level "
                f"(valid time {f['time']['valid_datetime'].isoformat()}); the fields cannot be placed in one "
                "Dataset. Use to_xarray(legacy=True) to read this data."
            )
        placed.add(base)
        arrays[name][index] = np.where(np.isnan(current), values, current)

    # --- coordinates ---------------------------------------------------------------------------------
    coords = {}
    for name, values in time_values.items():
        coords[name] = (name, values, time_attrs[name])
    for name, value in scalar_time.items():
        coords[name] = ((), np.asarray(value), time_attrs[name])
    if mode == (_REF, _STEP):
        # the product of the FULL axes, kept over the remaining (non-squeezed) time dims only
        valid_grid = ref_values[:, None] + step_values[None, :]
        valid_grid = valid_grid[:, 0] if not step_dim else valid_grid
        valid_grid = np.asarray(valid_grid[0] if not ref_dim else valid_grid)
        valid_dims = tuple(name for name in (_REF, _STEP) if name in time_values)
        coords[_VALID] = (valid_dims, valid_grid, {"standard_name": "time", "long_name": "valid_time"})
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

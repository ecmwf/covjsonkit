from __future__ import annotations

import itertools
import re
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import orjson
import pandas as pd
from covjson_pydantic.coverage import CoverageCollection
from covjson_pydantic.domain import DomainType

from covjsonkit.param_db import get_param_ids, get_params, get_units

try:
    # Polytope compacts unstructured-grid (e.g. ICON, Lambert LAM) leaves into a single
    # MergedTensorIndexNode holding axes=(lat_axis, lon_axis) and values=(lat, lon).
    from polytope_feature.datacube.tensor_index_tree import MergedTensorIndexNode
except ImportError:  # older polytope without merged nodes
    MergedTensorIndexNode = None

try:
    # Polytope compacts all the lat/lon points under one path into a single
    # BulkMergedTensorIndexNode (unstructured grids), or its BulkGridTensorIndexNode
    # subclass (structured grids), holding ``coordinates`` (N, 2) and one result array
    # of N values per combination of the compressed axes above it.
    from polytope_feature.datacube.tensor_index_tree import BulkMergedTensorIndexNode
except ImportError:  # older polytope without bulk nodes
    BulkMergedTensorIndexNode = None


def is_bulk_node(node) -> bool:
    """True if ``node`` is a polytope ``BulkMergedTensorIndexNode`` (an array-backed lat/lon leaf).

    Falls back to duck-typing (``.coordinates`` and ``.point_count`` present) if the
    polytope import was unavailable.
    """
    if BulkMergedTensorIndexNode is not None:
        return isinstance(node, BulkMergedTensorIndexNode)
    return hasattr(node, "coordinates") and hasattr(node, "point_count")


def is_merged_node(node) -> bool:
    """True if ``node`` is a polytope ``MergedTensorIndexNode`` (a compacted lat/lon leaf).

    Such nodes carry ``axes=(lat_axis, lon_axis)`` and ``values=(lat, lon)`` for a single
    spatial point, and are always leaves. Bulk nodes, although a subclass, are not
    single points and are excluded. Falls back to duck-typing (``.axes`` present)
    if the polytope import was unavailable.
    """
    if is_bulk_node(node):
        return False
    if MergedTensorIndexNode is not None:
        return isinstance(node, MergedTensorIndexNode)
    return hasattr(node, "axes") and getattr(node, "axes", None) is not None


def number_or_none(value):
    """Convert bitmap-missing NaN to JSON null without dropping its grid point."""
    return None if value is None or np.isnan(value) else float(value)


def range_shape(values, axis_name):
    """Return ``(shape, axisNames)`` for a one-dimensional NdArray range.

    A single value is emitted as a 0D array (``[]``, ``[]``): the spec allows
    single-valued axes to be omitted and covjson-validator rejects them.
    """
    if len(values) == 1:
        return [], []
    return [len(values)], [axis_name]


def bulk_flat_result(node) -> list:
    """Flatten a bulk node's result into the layout of a legacy leaf holding all its points.

    The legacy layout is combination-major: one block per combination of the compressed
    axes, each block holding the values of all the points.
    """
    if len(node.result) == 0:
        return [None] * node.point_count
    return np.concatenate([np.asarray(values, dtype=object).reshape(-1) for values in node.result]).tolist()


def bulk_point_results(node):
    """Yield ``(lat, lon, result)`` per point of a bulk node, as if it were a single-point leaf."""
    if len(node.result) == 0:
        values = np.full((1, node.point_count), None, dtype=object)
    else:
        values = np.stack([np.asarray(r, dtype=object).reshape(-1) for r in node.result])
    for i, (lat, lon) in enumerate(node.coordinates.tolist()):
        yield lat, lon, values[:, i].tolist()


def timedelta_to_step_string(td: timedelta) -> str:
    """
    Convert a timedelta object to a step string in the format 'XhYm'.

    Args:
        td: timedelta object representing the step

    Returns:
        String in format 'Xh', 'Ym', or 'XhYm' depending on the timedelta value

    Examples:
        timedelta(hours=13) -> "13h"
        timedelta(hours=13, minutes=30) -> "13h30m"
        timedelta(minutes=30) -> "30m"
        timedelta(hours=0, minutes=0) -> "0h"
    """
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60

    if hours > 0 and minutes > 0:
        return f"{hours}h{minutes}m"
    elif hours > 0:
        return f"{hours}h"
    elif minutes > 0:
        return f"{minutes}m"
    else:
        return "0h"


def parse_step_string(step_str: str) -> float:
    """
    Parse a step value and return total hours as float.

    Accepts every format understood by :func:`step_to_timedelta`.

    Examples:
        parse_step_string("13h") -> 13.0
        parse_step_string("13h30m") -> 13.5
        parse_step_string("30m") -> 0.5
        parse_step_string("6") -> 6.0
        parse_step_string("0-6") -> 6.0
    """
    return step_to_timedelta(step_str).total_seconds() / 3600.0


_STEP_UNITS_RE = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?")


def step_to_timedelta(step) -> timedelta:
    """Convert a MARS/polytope ``step`` value to a :class:`datetime.timedelta`.

    Accepts timedelta-likes, hour counts (int, float or numeric string), unit
    strings (``"6h"``, ``"30m"``, ``"13h30m"``) and single-element sequences.
    A step range ``"a-b"`` (accumulations, means) is valid at the end of its
    period, so ``b`` is used.
    """
    if step is None:
        return timedelta(0)
    if isinstance(step, (list, tuple, np.ndarray)):
        if len(step) != 1:
            raise ValueError(f"Expected a single step value, got {step!r}")
        return step_to_timedelta(step[0])
    if isinstance(step, (timedelta, pd.Timedelta, np.timedelta64)):
        return pd.Timedelta(step).to_pytimedelta()
    if isinstance(step, (int, float, np.integer, np.floating)):
        return timedelta(hours=float(step))

    text = str(step).strip()
    if "-" in text.lstrip("-"):
        text = text.rsplit("-", 1)[1]
    try:
        return timedelta(hours=float(text))
    except ValueError:
        pass
    match = _STEP_UNITS_RE.fullmatch(text)
    if not match or not any(match.groups()):
        raise ValueError(f"Unrecognised step value: {step!r}")
    hours, minutes = match.groups()
    return timedelta(hours=float(hours or 0), minutes=float(minutes or 0))


def time_to_timedelta(value) -> timedelta:
    """Convert a MARS ``time`` (time-of-day) value to a :class:`datetime.timedelta`.

    Accepts timedelta-likes, ``"HH:MM[:SS]"`` strings and ``HHMM`` numbers or
    strings (``600``, ``"0600"``, ``"1200"``). Numbers below 100 are hours.
    """
    if value is None:
        return timedelta(0)
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != 1:
            raise ValueError(f"Expected a single time value, got {value!r}")
        return time_to_timedelta(value[0])
    if isinstance(value, (timedelta, pd.Timedelta, np.timedelta64)):
        return pd.Timedelta(value).to_pytimedelta()
    if isinstance(value, str) and ":" in value:
        return pd.to_timedelta(value).to_pytimedelta()
    try:
        number = int(float(str(value)))
    except ValueError:
        return pd.to_timedelta(value).to_pytimedelta()
    if number < 100:
        return timedelta(hours=number)
    return timedelta(hours=number // 100, minutes=number % 100)


def to_naive_utc(value) -> pd.Timestamp:
    """Return ``value`` as a timezone-naive UTC :class:`pandas.Timestamp`.

    Accepts anything ``pandas.Timestamp`` does, including ISO strings with a
    trailing ``"Z"`` and timezone-aware values (converted to UTC).
    """
    if isinstance(value, str):
        value = value.strip()
        if value.endswith("Z"):
            value = value[:-1]
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def iso_utc(value) -> str:
    """Format a datetime-like as an ISO-8601 UTC string with a trailing ``"Z"``."""
    return to_naive_utc(value).isoformat() + "Z"


def reference_datetime(date, time=None) -> pd.Timestamp:
    """Reference datetime of a forecast/reforecast: ``date`` (or ``hdate``) + ``time``."""
    return to_naive_utc(date) + time_to_timedelta(time)


def valid_datetime(date, step=0, time=None, anoffset=None) -> pd.Timestamp:
    """Valid datetime: ``date + time + step - anoffset`` (see :func:`step_to_timedelta`).

    ``anoffset`` is a time difference in hours (see :func:`anoffset_timedelta`).
    """
    return reference_datetime(date, time) + step_to_timedelta(step) - step_to_timedelta(anoffset)


def sort_step_values(steps: list) -> list:
    """
    Sort a list of step values that might be in various formats.

    Args:
        steps: List of step values (strings like "13h30m", integers, or floats)

    Returns:
        Sorted list of step values in their original format

    Examples:
        sort_step_values(["13h30m", "12h", "14h"]) -> ["12h", "13h30m", "14h"]
    """
    # Create tuples of (original_value, numeric_value) for sorting
    step_tuples = [(step, parse_step_string(step)) for step in steps]
    # Sort by numeric value
    step_tuples.sort(key=lambda x: x[1])
    # Return original values in sorted order
    return [step[0] for step in step_tuples]


def normalize_step_value(step):
    """
    Normalize a step value from various formats, preserving integers when possible.

    Handles:
    - timedelta objects (datetime.timedelta) - converts to int if whole hours, else string "XhYm"
    - numpy.timedelta64 objects - converts to int if whole hours, else string "XhYm"
    - integers - returns as-is (legacy compatibility)
    - floats - converts to int if whole hours, else string "XhYm"
    - strings - returns as-is if already in correct format

    Args:
        step: Step value in various formats

    Returns:
        Integer for whole hour values, string in 'XhYm' format for sub-hourly values

    Examples:
        normalize_step_value(timedelta(hours=13, minutes=30)) -> "13h30m"
        normalize_step_value(timedelta(hours=13)) -> 13
        normalize_step_value(13) -> 13
        normalize_step_value(13.5) -> "13h30m"
        normalize_step_value("13h30m") -> "13h30m"
    """
    # If it's already a string, return as-is (assumes it's already in correct format)
    if isinstance(step, str):
        return step

    # If it's a timedelta or pd.Timedelta, check if it has sub-hourly components
    if isinstance(step, (timedelta, pd.Timedelta)):
        if isinstance(step, pd.Timedelta):
            td = step.to_pytimedelta()
        else:
            td = step

        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60

        # If there are minutes, return string format
        if minutes > 0:
            return timedelta_to_step_string(td)
        # Otherwise return integer hours
        return hours

    # If it's a numpy timedelta64, convert to Python timedelta first
    if isinstance(step, np.timedelta64):
        td = pd.Timedelta(step).to_pytimedelta()
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60

        if minutes > 0:
            return timedelta_to_step_string(td)
        return hours

    # If it's an integer, return as-is (legacy compatibility)
    if isinstance(step, (int, np.integer)):
        return int(step)

    # If it's a float, check if it has fractional hours
    if isinstance(step, (float, np.floating)):
        hours = int(step)
        total_minutes = int(step * 60)
        minutes = total_minutes % 60

        if minutes > 0:
            if hours > 0:
                return f"{hours}h{minutes}m"
            else:
                return f"{minutes}m"
        return hours

    # Fallback: convert to string
    return str(step)


def valid_time(date, step=0, time=None, anoffset=None) -> str:
    """Return the ISO-8601 valid-time string ``date + time + step - anoffset`` with a trailing ``"Z"``.

    ``date`` may be any value accepted by :func:`to_naive_utc`, ``time`` any
    value accepted by :func:`time_to_timedelta`, and ``step`` and ``anoffset``
    any value accepted by :func:`step_to_timedelta`.
    """
    return iso_utc(valid_datetime(date, step, time, anoffset))


def anoffset_value(values):
    """The single ``anoffset`` of a tree node or record, as integer hours when whole.

    MARS defines ``anoffset`` as an integer number of hours; polytope may hand it
    over as a string. Only one ``anoffset`` per request is supported.
    """
    if isinstance(values, (list, tuple, np.ndarray)):
        if len(values) != 1:
            raise ValueError(f"Only a single anoffset value is supported, got {list(values)!r}")
        values = values[0]
    hours = step_to_timedelta(values).total_seconds() / 3600.0
    return int(hours) if hours.is_integer() else hours


#: MARS classes whose ``anoffset`` shifts the valid time (CEMS flood: EFAS and GloFAS), whatever the stream.
ANOFFSET_CLASSES = frozenset({"ce", "ef", "gf"})


def anoffset_timedelta(mars_metadata) -> timedelta:
    """The ``anoffset`` subtracted from valid times, for the :data:`ANOFFSET_CLASSES` only.

    ``anoffset`` shifts the analysis reference time back from the forecast run
    (``date + time``) and ``step`` is counted from that shifted reference, so
    ``valid = date + time + step - anoffset``. Other classes may carry an
    ``anoffset`` but are not shifted; without one this is zero.
    """
    if mars_metadata.get("class") not in ANOFFSET_CLASSES:
        return timedelta(0)
    value = mars_metadata.get("anoffset")
    if value is None:
        return timedelta(0)
    return timedelta(hours=anoffset_value(value))


def is_reanalysis(mars_metadata: dict, date_key: str = "date") -> bool:
    """True for the collapsed reanalysis path (``class=ce``, ``stream=efcl``).

    When walking the ``hdate`` axis for ``class=ce``/``stream=efcl`` requests the
    encoders omit the scalar ``"Forecast date"`` metadata and expose only the
    valid-time on the ``t`` axis, mirroring the PointSeries behaviour.
    """
    return date_key == "hdate" and mars_metadata.get("class") == "ce" and mars_metadata.get("stream") == "efcl"


def set_forecast_date(meta: dict, reference) -> dict:
    """Apply the ``"Forecast date"`` rules to ``meta`` in place and return it.

    * ``class=ce, stream=efcl`` (reanalysis): no forecast date; ``t`` carries
      the valid time.
    * ``class=ce, stream=efas`` (forecast): ``date + time`` is the run
      reference, so the raw ``date`` is dropped in favour of ``"Forecast date"``.
    * otherwise ``"Forecast date"`` is ``reference``.
    """
    is_ce = meta.get("class") == "ce"
    if is_ce and meta.get("stream") == "efcl":
        meta.pop("Forecast date", None)
        return meta
    if is_ce and meta.get("stream") == "efas":
        meta.pop("date", None)
    meta["Forecast date"] = iso_utc(reference)
    return meta


class Encoder(ABC):
    def __init__(self, type, domaintype):
        """
        Base class for encoding data into CovJSON format.

        The Encoder class provides functionality to initialize and manage the encoding
        process for various domain types, including point series, multi-point, vertical profiles,
        and trajectories. It handles parameters, referencing systems, and domain types, and
        supports conversion between parameter IDs and parameter names.

        Attributes:
            covjson (dict): The CovJSON representation being constructed.
            type (str): The type of data being encoded.
            referencing (list): A list of referencing systems used in the encoding.
            units (dict): Units associated with the parameters, retrieved from the database.
            params (dict): Parameters associated with the data type, retrieved from the database.
            param_ids (dict): Mapping of parameter names to their IDs.
            domaintype (str): The domain type of the data being encoded.
            pydantic_coverage (CoverageCollection): A Pydantic representation of the coverage collection.
            parameters (list): A list of parameters included in the encoding.

        Methods:
            add_parameter(param): Adds a parameter to the CovJSON representation.
            add_reference(reference): Adds a referencing system to the CovJSON representation.
            convert_param_id_to_param(paramid): Converts a parameter ID to its corresponding parameter name.
            convert_param_to_param_id(param): Converts a parameter name to its corresponding parameter ID.
            get_json(): Returns the CovJSON representation as a JSON string.
            walk_tree(tree, fields, coords, mars_metadata, range_dict): Processes a hierarchical tree structure
                to extract data and populate the CovJSON representation.
            walk_tree_step(tree, fields, coords, mars_metadata, range_dict): Processes a hierarchical tree structure
                with step-based data to extract and populate the CovJSON representation.

        Abstract Methods:
            add_coverage(mars_metadata, coords, values): Abstract method for adding coverage data.
            add_domain(coverage, domain): Abstract method for adding domain information.
            add_range(coverage, range): Abstract method for adding range information.
            add_mars_metadata(coverage, metadata): Abstract method for adding Mars metadata.
            from_xarray(dataset): Abstract method for encoding data from an xarray dataset.
            from_polytope(result): Abstract method for encoding data from a polytope result.
        """

        self.covjson = {}
        self.covjson["type"] = "CoverageCollection"

        self.type = type

        self.referencing = []

        self.units = get_units(self.type)
        self.params = get_params(self.type)
        self.param_ids = get_param_ids(self.type)

        domaintype = domaintype.lower()

        if domaintype == "pointseries":
            self.domaintype = DomainType.point_series
        elif domaintype == "multipointseries":
            self.domaintype = DomainType.multi_point_series
        elif domaintype == "multipoint":
            self.domaintype = DomainType.multi_point
        elif domaintype == "polygon":
            self.domaintype = DomainType.multi_point
        elif domaintype == "boundingbox":
            self.domaintype = DomainType.multi_point
        elif domaintype == "shapefile":
            self.domaintype = DomainType.multi_point
        elif domaintype == "frame":
            self.domaintype = DomainType.multi_point
        elif domaintype == "circle":
            self.domaintype = DomainType.multi_point
        elif domaintype == "verticalprofile":
            self.domaintype = DomainType.vertical_profile
        elif domaintype == "path":
            self.domaintype = "Trajectory"
        elif domaintype == "grid":
            self.domaintype = "Grid"
        elif domaintype == "position":
            self.domaintype = DomainType.point_series

        # Trajectory not yet implemented in covjson-pydantic
        if self.domaintype != "Trajectory" and self.domaintype != "Grid":
            self.pydantic_coverage = CoverageCollection(
                type="CoverageCollection", coverages=[], domainType=self.domaintype, parameters={}, referencing=[]
            )
        self.parameters = []

    def add_parameter(self, param):
        # param_dict = get_param_from_db(param)
        # unit = get_unit_from_db(param_dict["unit_id"])
        param_dict = self.params[str(param)]
        if isinstance(param_dict["unit_id"], str):
            unit = {"name": param_dict["unit_id"]}
        else:
            unit = self.units[str(param_dict["unit_id"])]
        parameter = {
            "type": "Parameter",
            "description": {"en": param_dict["description"]},
            "unit": {"symbol": unit["name"]},
            "observedProperty": {
                "id": param_dict["shortname"],
                "label": {"en": param_dict["name"]},
            },
        }
        # self.pydantic_coverage.parameters[param_dict["shortname"]] = Parameter.model_validate_json(
        #    json.dumps(parameter)
        # )
        if "parameters" not in self.covjson:
            self.covjson["parameters"] = {}
            self.covjson["parameters"][param_dict["shortname"]] = parameter
        else:
            self.covjson["parameters"][param_dict["shortname"]] = parameter
        self.parameters.append(param)

    def add_reference(self, reference):
        # self.pydantic_coverage.referencing.append(
        #    ReferenceSystemConnectionObject.model_validate_json(json.dumps(reference))
        # )
        # self.pydantic_coverage.referencing.append(reference)
        # for ref in reference["coordinates"]:
        #    if ref not in self.referencing:
        # self.referencing.append(ref)
        self.covjson["referencing"] = [reference]

    def convert_param_id_to_param(self, paramid):
        try:
            param = int(paramid)
        except BaseException:
            return paramid
        # param_dict = get_param_from_db(int(param))
        param_dict = self.params[str(param)]
        return param_dict["shortname"]

    def convert_param_to_param_id(self, param):
        if isinstance(param, int):
            return param
        # param_dict = get_param_from_db(param)
        param_id = self.param_ids[param]
        return param_id

    def get_json(self):
        # self.covjson = self.pydantic_coverage.model_dump_json(exclude_none=True, indent=4)
        return orjson.dumps(self.covjson)

    @staticmethod
    def _time_slots(times):
        """Identify repeated valid times by occurrence without losing any field."""
        counts = {}
        slots = []
        for stamp in times:
            occurrence = counts.get(stamp, 0)
            slots.append((stamp, occurrence))
            counts[stamp] = occurrence + 1
        return slots

    @staticmethod
    def _present_times(times, values, width=1):
        """Drop instants with no field; retain null cells where other fields exist."""
        if any(isinstance(data, dict) for data in values.values()):
            return times, values
        keep = [
            index
            for index in range(len(times))
            if any(value is not None for data in values.values() for value in data[index * width : (index + 1) * width])
        ]
        return [times[index] for index in keep], {
            parameter: [value for index in keep for value in data[index * width : (index + 1) * width]]
            for parameter, data in values.items()
        }

    def _finalize_collection(self):
        """Declare only parameters which occur in an emitted coverage, in tree order."""
        present = {parameter for coverage in self.covjson["coverages"] for parameter in coverage["ranges"]}
        parameters = self.covjson.pop("parameters", {})
        self.covjson["parameters"] = {name: parameter for name, parameter in parameters.items() if name in present}
        return self.covjson

    @staticmethod
    def _present_values(values):
        """Omit absent fields, but retain bitmap-missing fields as null arrays."""
        return {
            parameter: data if isinstance(data, dict) else [number_or_none(value) for value in data]
            for parameter, data in values.items()
            if any(value is not None for value in data)
        }

    def walk_tree(self, tree, fields, coords, mars_metadata, range_dict, date_key="date"):
        self._walk_tree(tree, fields, coords, mars_metadata, range_dict, date_key)
        present_dates = {key[0] for key in range_dict}
        fields["dates"] = [date for date in fields["dates"] if date in present_dates]

    def _walk_tree(
        self,
        tree,
        fields: dict[str, Any],
        coords: dict[str, dict[str, list]],
        mars_metadata: dict[str, Any],
        range_dict: dict[tuple, list],
        date_key: str = "date",
    ) -> None:
        """Walk the polytope result tree, extracting data into fields, coords, and range_dict.

        ``date_key`` controls which tree axis is treated as the time dimension
        (e.g. ``"date"`` for forecasts, ``"hdate"`` for hindcast/reforecast data).
        Any other axis with the default name falls through to ``mars_metadata``
        instead.  Regardless of ``date_key``, values are always stored under
        ``fields["dates"]``.
        """

        def create_composite_key(date, level, num, para, s):
            return (date, level, num, para, s)

        def handle_non_leaf_node(child):
            non_leaf_axes = ["latitude", "longitude", "param", date_key]
            if child.axis.name not in non_leaf_axes:
                val = child.values[0]
                if isinstance(val, np.datetime64):
                    val = str(val)
                elif isinstance(val, timedelta):
                    val = timedelta_to_step_string(val)
                elif child.axis.name == "step":
                    # Step is not a timedelta! Need to normalize it
                    val = normalize_step_value(val)
                if child.axis.name == "anoffset":
                    val = self._single_anoffset(mars_metadata, child.values)
                mars_metadata[child.axis.name] = val

        def handle_specific_axes(child):
            if child.axis.name == "latitude":
                return child.values[0]
            if child.axis.name == "levelist":
                return child.values
            if child.axis.name == "param":
                return child.values
            if child.axis.name == date_key:
                dates = [f"{date}Z" for date in child.values]
                mars_metadata["Forecast date"] = str(child.values[0])
                for date in dates:
                    coords[date] = {}
                    coords[date]["composite"] = []
                    coords[date]["t"] = [date]
                return dates
            if child.axis.name == "time":
                fold_time_into_date(child.values)
                return None
            if child.axis.name == "number":
                return child.values
            if child.axis.name == "step":
                return child.values
            return None

        def fold_time_into_date(times):
            """Shift the current date key by a single time-of-day offset.

            Independent ``date``/``time`` axes with several times are encoded by
            ``from_polytope_step``/``from_polytope_reforecast``; here only a
            single time can be folded into the date dimension.
            """
            if len(times) != 1:
                raise ValueError(
                    "A multi-valued 'time' axis is not supported by from_polytope; "
                    "use from_polytope_step or from_polytope_reforecast."
                )
            base_dates = fields.setdefault("_base_dates", {})
            current = fields["dates"][-1]
            base = base_dates.get(current, current)
            shifted = iso_utc(reference_datetime(base, times[0]))
            if shifted == current:
                return
            base_dates[shifted] = base
            entry = coords.pop(current)
            entry["t"] = [shifted]
            coords.setdefault(shifted, entry)
            fields["dates"][-1] = shifted
            mars_metadata["Forecast date"] = shifted

        def calculate_index_bounds(level_len, num_len, para_len, step_len, l, i, j, k):  # noqa: E741
            start_index = int(l * level_len) + int(i * num_len) + int(j * para_len) + int(k * step_len)
            end_index = start_index + int(step_len)
            return start_index, end_index

        def append_composite_coords(dates, points, coords):
            # for date in dates:
            for lat, lon in points:
                coords[dates]["composite"].append([lat, lon])

        def emit_leaf(points, result):
            """Emit one spatial leaf: append [lat, lon] composite coords and slice results.

            Shared by the legacy longitude-leaf path (``points`` pairs the parent latitude
            with each of the leaf's longitudes), the compacted ``MergedTensorIndexNode``
            path (a single point) and the ``BulkMergedTensorIndexNode`` path (all its
            points, with ``result`` flattened by :func:`bulk_flat_result`).
            """
            points = [(lat, float(lon)) for lat, lon in points]
            if all(val is None for val in result):
                return
            else:
                result = [float(val) if val is not None else None for val in result]
                level_len = len(result) / len(fields["levels"])
                num_len = level_len / len(fields["number"])
                para_len = num_len / len(fields["param"])
                step_len = para_len / len(fields["step"])

                append_composite_coords(fields["dates"][-1], points, coords)

                for l, level in enumerate(fields["levels"]):  # noqa: E741
                    for i, num in enumerate(fields["number"]):
                        for j, para in enumerate(fields["param"]):
                            for k, s in enumerate(fields["step"]):
                                start_index, end_index = calculate_index_bounds(
                                    level_len, num_len, para_len, step_len, l, i, j, k
                                )
                                key = create_composite_key(fields["dates"][-1], level, num, para, s)
                                if key not in range_dict:
                                    range_dict[key] = []
                                range_dict[key].extend(result[start_index:end_index])

        if len(tree.children) != 0:
            for child in tree.children:
                # Bulk leaf: all points under this path at once.
                if is_bulk_node(child):
                    emit_leaf(child.coordinates.tolist(), bulk_flat_result(child))
                    continue
                # Compacted unstructured leaf: values=(lat, lon), own result. Emit directly.
                if is_merged_node(child):
                    emit_leaf([(child.values[0], child.values[1])], child.result)
                    continue
                handle_non_leaf_node(child)
                result = handle_specific_axes(child)
                if result is not None:
                    if child.axis.name == "latitude":
                        fields["lat"] = result
                    elif child.axis.name == "levelist":
                        fields["levels"] = result
                        if "has_level_axis" in fields:
                            fields["has_level_axis"] = True
                        if "l" in fields:
                            fields["l"].extend(result)
                    elif child.axis.name == "param":
                        fields["param"] = result
                    elif child.axis.name == date_key:
                        fields["dates"].extend(result)
                    elif child.axis.name == "number":
                        fields["number"] = result
                    elif child.axis.name == "step":
                        fields["step"] = result
                        if "s" in fields:
                            fields["s"].extend(result)

                self._walk_tree(child, fields, coords, mars_metadata, range_dict, date_key=date_key)
        else:
            emit_leaf([(fields["lat"], lon) for lon in tree.values], tree.result)

    def walk_tree_reforecast(self, tree, fields, coords, mars_metadata, range_dict):
        """Walk the result tree for reforecast/reanalysis with an independent ``time`` axis.

        Unlike :meth:`walk_tree` (which, for the legacy merged representation,
        folds any ``time`` axis into the ``hdate`` time dimension), this walker
        treats ``hdate`` as the branching time axis and captures the separate
        ``time`` axis as a scalar time-of-day offset stored in
        ``fields["time_offset"]``. The valid-time for each hdate is then
        ``hdate + time_offset + step`` (computed downstream in the collapse step).

        For efcl the ``date`` and ``step`` axes are single-valued and ``time`` is a
        single timedelta, so the offset is a scalar. Backward compatibility with
        merged trees (no separate ``time`` node) is preserved: ``time_offset``
        simply stays absent and the timestamps reduce to ``hdate + step``.
        """
        date_key = "hdate"

        def create_composite_key(date, level, num, para, s):
            return (date, level, num, para, s)

        def handle_non_leaf_node(child):
            non_leaf_axes = ["latitude", "longitude", "param", date_key, "time"]
            if child.axis.name not in non_leaf_axes:
                val = child.values[0]
                if isinstance(val, np.datetime64):
                    val = str(val)
                elif isinstance(val, timedelta):
                    val = timedelta_to_step_string(val)
                elif child.axis.name == "step":
                    # Step is not a timedelta! Need to normalize it
                    val = normalize_step_value(val)
                if child.axis.name == "anoffset":
                    val = self._single_anoffset(mars_metadata, child.values)
                mars_metadata[child.axis.name] = val

        def handle_specific_axes(child):
            if child.axis.name == "latitude":
                return child.values[0]
            if child.axis.name == "levelist":
                return child.values
            if child.axis.name == "param":
                return child.values
            if child.axis.name == date_key:
                dates = [f"{date}Z" for date in child.values]
                mars_metadata["Forecast date"] = str(child.values[0])
                for date in dates:
                    coords[date] = {}
                    coords[date]["composite"] = []
                    coords[date]["t"] = [date]
                return dates
            if child.axis.name == "time":
                # Independent time-of-day axis: capture as a scalar offset rather
                # than folding it into the hdate time dimension. efcl guarantees a
                # single time value; take the first if a span is ever returned.
                fields["time_offset"] = time_to_timedelta(child.values[0])
                return None
            if child.axis.name == "number":
                return child.values
            if child.axis.name == "step":
                return child.values
            return None

        def calculate_index_bounds(level_len, num_len, para_len, step_len, l, i, j, k):  # noqa: E741
            start_index = int(l * level_len) + int(i * num_len) + int(j * para_len) + int(k * step_len)
            end_index = start_index + int(step_len)
            return start_index, end_index

        def append_composite_coords(dates, tree_values, lat, coords):
            for value in tree_values:
                coords[dates]["composite"].append([lat, value])

        def emit_leaf(lat, lon_values, result):
            lon_values = [float(val) for val in lon_values]
            if all(val is None for val in result):
                fields["dates"] = fields["dates"][:-1]
                for date in fields["dates"]:
                    for level in fields["levels"]:
                        for num in fields["number"]:
                            for para in fields["param"]:
                                for s in fields["step"]:
                                    key = create_composite_key(date, level, num, para, s)
                                    if key in range_dict:
                                        del range_dict[key]
            else:
                result = [float(val) if val is not None else None for val in result]
                level_len = len(result) / len(fields["levels"])
                num_len = level_len / len(fields["number"])
                para_len = num_len / len(fields["param"])
                step_len = para_len / len(fields["step"])

                append_composite_coords(fields["dates"][-1], lon_values, lat, coords)

                for l, level in enumerate(fields["levels"]):  # noqa: E741
                    for i, num in enumerate(fields["number"]):
                        for j, para in enumerate(fields["param"]):
                            for k, s in enumerate(fields["step"]):
                                start_index, end_index = calculate_index_bounds(
                                    level_len, num_len, para_len, step_len, l, i, j, k
                                )
                                key = create_composite_key(fields["dates"][-1], level, num, para, s)
                                if key not in range_dict:
                                    range_dict[key] = []
                                range_dict[key].extend(result[start_index:end_index])

        if len(tree.children) != 0:
            for child in tree.children:
                # Bulk leaf: emit each point as a compacted single-point leaf.
                if is_bulk_node(child):
                    for lat, lon, result in bulk_point_results(child):
                        emit_leaf(lat, [lon], result)
                    continue
                # Compacted unstructured leaf: values=(lat, lon), own result. Emit directly.
                if is_merged_node(child):
                    emit_leaf(child.values[0], [child.values[1]], child.result)
                    continue
                handle_non_leaf_node(child)
                result = handle_specific_axes(child)
                if result is not None:
                    if child.axis.name == "latitude":
                        fields["lat"] = result
                    elif child.axis.name == "levelist":
                        fields["levels"] = result
                        if "has_level_axis" in fields:
                            fields["has_level_axis"] = True
                        if "l" in fields:
                            fields["l"].extend(result)
                    elif child.axis.name == "param":
                        fields["param"] = result
                    elif child.axis.name == date_key:
                        fields["dates"].extend(result)
                    elif child.axis.name == "number":
                        fields["number"] = result
                    elif child.axis.name == "step":
                        fields["step"] = result
                        if "s" in fields:
                            fields["s"].extend(result)

                self.walk_tree_reforecast(child, fields, coords, mars_metadata, range_dict)
        else:
            emit_leaf(fields["lat"], tree.values, tree.result)

    def walk_tree_step(self, tree, fields, coords, mars_metadata, range_dict):
        def create_composite_key_step(date, level, num, para):
            return (date, level, num, para)

        def handle_non_leaf_node_step(child):
            non_leaf_axes = ["latitude", "longitude", "param", "date", "time"]
            if child.axis.name not in non_leaf_axes:
                val = child.values[0]
                if isinstance(val, np.datetime64):
                    val = str(val)
                elif isinstance(val, timedelta):
                    val = timedelta_to_step_string(val)
                elif child.axis.name == "step":
                    # Step is not a timedelta! Need to normalize it
                    val = normalize_step_value(val)
                if child.axis.name == "anoffset":
                    val = self._single_anoffset(mars_metadata, child.values)
                mars_metadata[child.axis.name] = val

        def handle_specific_axes_step(child):
            if child.axis.name == "latitude":
                return child.values[0]
            if child.axis.name == "levelist":
                return child.values
            if child.axis.name == "param":
                return child.values
            if child.axis.name in ["date"]:
                dates = [f"{date}Z" for date in child.values]
                # mars_metadata["Forecast date"] = str(child.values[0])
                # for date in dates:
                #    coords[date] = {}
                #    coords[date]["composite"] = []
                #    coords[date]["t"] = [date]
                return dates
            if child.axis.name == "number":
                return child.values
            if child.axis.name == "step":
                return child.values
            if child.axis.name == "time":
                for date in fields["dates"]:
                    coords[date] = {}
                    coords[date]["composite"] = []
                    coords[date]["t"] = [self._step_path_valid_time(date, time, fields) for time in child.values]
                return child.values
            return None

        def calculate_index_bounds_step(level_len, num_len, para_len, step_len, l, i, j, k):  # noqa: E741
            start_index = int(l * level_len) + int(i * num_len) + int(j * para_len) + int(k * step_len)
            end_index = start_index + int(step_len)
            return start_index, end_index

        def append_composite_coords_step(dates, tree_values, lat, coords):
            # for date in dates:
            for value in tree_values:
                coords[dates]["composite"].append([lat, value])

        def emit_leaf_step(lat, lon_values, result):
            """Emit one spatial leaf for the step walker (shared by legacy and merged)."""
            lon_values = [float(val) for val in lon_values]
            if all(val is None for val in result):
                fields["dates"] = fields["dates"][:-1]
                for date in fields["dates"]:
                    for level in fields["levels"]:
                        for num in fields["number"]:
                            for para in fields["param"]:
                                for s in fields["step"]:
                                    key = create_composite_key_step(date, level, num, para)
                                    if key in range_dict:
                                        del range_dict[key]
            else:
                result = [float(val) if val is not None else None for val in result]
                date_len = len(result) / len(fields["dates"])
                level_len = date_len / len(fields["levels"])
                para_len = level_len / len(fields["param"])

                for date in fields["dates"]:
                    append_composite_coords_step(date, lon_values, lat, coords)

                for d, date in enumerate(fields["dates"]):
                    for l, level in enumerate(fields["levels"]):  # noqa: E741
                        for i, num in enumerate(fields["number"]):
                            for j, para in enumerate(fields["param"]):
                                key = create_composite_key_step(date, level, num, para)
                                if key not in range_dict:
                                    range_dict[key] = []
                                range_dict[key].append(
                                    result[
                                        int(d * date_len + l * level_len + j * para_len) : int(
                                            d * date_len + l * level_len + j * para_len + len(fields["times"])
                                        )
                                    ]
                                )

        if len(tree.children) != 0:
            for child in tree.children:
                # Bulk leaf: emit each point as a compacted single-point leaf.
                if is_bulk_node(child):
                    for lat, lon, result in bulk_point_results(child):
                        emit_leaf_step(lat, [lon], result)
                    continue
                # Compacted unstructured leaf: values=(lat, lon), own result. Emit directly.
                if is_merged_node(child):
                    emit_leaf_step(child.values[0], [child.values[1]], child.result)
                    continue
                handle_non_leaf_node_step(child)
                result = handle_specific_axes_step(child)
                if result is not None:
                    if child.axis.name == "latitude":
                        fields["lat"] = result
                    elif child.axis.name == "levelist":
                        fields["levels"] = result
                        if "has_level_axis" in fields:
                            fields["has_level_axis"] = True
                        if "l" in fields:
                            fields["l"].extend(result)
                    elif child.axis.name == "param":
                        fields["param"] = result
                    elif child.axis.name in ["date"]:
                        fields["dates"].extend(result)
                    elif child.axis.name == "number":
                        fields["number"] = result
                    elif child.axis.name == "step":
                        fields["step"] = result
                        if "s" in fields:
                            fields["s"].extend(result)
                    elif child.axis.name == "time":
                        fields["times"].extend(result)

                self.walk_tree_step(child, fields, coords, mars_metadata, range_dict)
        else:
            emit_leaf_step(fields["lat"], tree.values, tree.result)

    def walk_tree_month(self, tree, fields, coords, mars_metadata, range_dict, _ctx=None):
        """Walk the result tree for monthly-mean streams (e.g. clmn).

        These streams use ``year`` and ``month`` axes instead of ``date``/``time``/``step``.
        Each unique (year, month) pair is represented as an ISO-8601 date string
        ``"YYYY-MM"`` that plays the same role as ``date`` does in the standard
        step-based tree walker.

        Dates are accumulated in the order they are actually encountered during
        tree traversal, so the ordering correctly reflects the tree structure
        (e.g. month-major when the tree has month as the outer axis).
        """
        if _ctx is None:
            _ctx = {}

        def _year_month_key(year, month):
            return f"{int(year):04d}-{int(month):02d}"

        def _register_date_key(key):
            if key not in fields["dates"]:
                fields["dates"].append(key)
            if key not in coords:
                coords[key] = {"composite": [], "t": [key]}

        def handle_non_leaf_node_month(child):
            non_leaf_axes = ["latitude", "longitude", "param", "year", "month"]
            if child.axis.name not in non_leaf_axes:
                val = child.values[0]
                if isinstance(val, np.datetime64):
                    val = str(val)
                if child.axis.name == "anoffset":
                    val = self._single_anoffset(mars_metadata, child.values)
                mars_metadata[child.axis.name] = val

        def handle_specific_axes_month(child):
            if child.axis.name == "latitude":
                return child.values[0]
            if child.axis.name == "levelist":
                return child.values
            if child.axis.name == "param":
                return child.values
            if child.axis.name == "year":
                return child.values
            if child.axis.name == "month":
                return child.values
            if child.axis.name == "number":
                return child.values
            return None

        def append_composite_coords_month(date_key, tree_values, lat):
            for value in tree_values:
                coords[date_key]["composite"].append([lat, value])

        def emit_leaf_month(lat, lon_values, result):
            """Emit one spatial leaf for the month walker (shared by legacy and merged).

            ``lat`` is the latitude for this leaf, ``lon_values`` the leaf's list of
            longitudes (length 1 for a compacted ``MergedTensorIndexNode``), and
            ``result`` its flat value array.
            """
            # Leaf node — ensure all (year, month) combinations from context are registered.
            ctx_years = _ctx.get("years", fields.get("years", []))
            ctx_months = _ctx.get("months", fields.get("months", []))
            for y in ctx_years:
                for m in ctx_months:
                    _register_date_key(_year_month_key(y, m))

            # Determine the dates in scope for this specific leaf. The loop order
            # must match the actual tree axis order (outermost axis first) so that
            # the flat result array is sliced correctly.
            # _axis_order records axes in the order they were encountered top-down;
            # the first entry is the outer axis at this leaf.
            if ctx_years and ctx_months:
                axis_order = _ctx.get("_axis_order", [])
                # Default: if year was seen before month in the tree, year is outer.
                year_is_outer = (
                    axis_order.index("year") < axis_order.index("month")
                    if ("year" in axis_order and "month" in axis_order)
                    else True
                )
                if year_is_outer:
                    leaf_dates = [_year_month_key(y, m) for y in ctx_years for m in ctx_months]
                else:
                    leaf_dates = [_year_month_key(y, m) for m in ctx_months for y in ctx_years]
            else:
                leaf_dates = fields["dates"]

            lon_values = [float(val) for val in lon_values]
            if all(val is None for val in result):
                # Remove date entries for this leaf that produced no data.
                for key in leaf_dates:
                    if key in fields["dates"]:
                        fields["dates"].remove(key)
                    for level in fields["levels"]:
                        for num in fields["number"]:
                            for para in fields["param"]:
                                rkey = (key, level, num, para)
                                if rkey in range_dict:
                                    del range_dict[rkey]
            else:
                result = [float(val) if val is not None else None for val in result]

                for date in leaf_dates:
                    append_composite_coords_month(date, lon_values, lat)

                # Compressed results follow the full root-to-leaf axis order,
                # not an assumed (date, level, param) order. In particular clmn
                # commonly has levelist outside month/year.
                axes = _ctx.get("_axes", [])
                names = [name for name, _values in axes]
                combinations = itertools.product(*(values for _name, values in axes))
                for index, combination in enumerate(combinations):
                    record = dict(zip(names, combination))
                    date = _year_month_key(record["year"], record["month"])
                    key = (date, record.get("levelist", 0), record.get("number", 0), record["param"])
                    start = index * len(lon_values)
                    range_dict.setdefault(key, []).append(result[start : start + len(lon_values)])

        if len(tree.children) != 0:
            for child in tree.children:
                # Bulk leaf: emit each point as a compacted single-point leaf.
                if is_bulk_node(child):
                    for lat, lon, result in bulk_point_results(child):
                        emit_leaf_month(lat, [lon], result)
                    continue
                # Compacted unstructured leaf: values=(lat, lon), own result. Emit directly.
                if is_merged_node(child):
                    emit_leaf_month(child.values[0], [child.values[1]], child.result)
                    continue
                handle_non_leaf_node_month(child)
                result = handle_specific_axes_month(child)

                # Build a child context that inherits the current year/month
                child_ctx = dict(_ctx)
                if child.axis.name in ("year", "month", "levelist", "number", "param"):
                    child_ctx["_axes"] = _ctx.get("_axes", []) + [(child.axis.name, child.values)]

                if result is not None:
                    if child.axis.name == "latitude":
                        fields["lat"] = result
                    elif child.axis.name == "levelist":
                        fields["levels"] = result
                        if "has_level_axis" in fields:
                            fields["has_level_axis"] = True
                        if "l" in fields:
                            fields["l"].extend(result)
                    elif child.axis.name == "param":
                        fields["param"] = result
                    elif child.axis.name == "year":
                        fields["years"] = list(result) if fields.get("years") == [] else fields["years"]
                        child_ctx["years"] = result
                        child_ctx["_axis_order"] = _ctx.get("_axis_order", []) + ["year"]
                        # If month is already fixed in context, register dates now.
                        if "months" in _ctx:
                            for y in result:
                                for m in _ctx["months"]:
                                    _register_date_key(_year_month_key(y, m))
                    elif child.axis.name == "month":
                        fields["months"] = list(result) if fields.get("months") == [] else fields["months"]
                        child_ctx["months"] = result
                        # If year is already fixed in context, register dates now.
                        if "years" in _ctx:
                            for y in _ctx["years"]:
                                for m in result:
                                    _register_date_key(_year_month_key(y, m))
                        # Track that month is the inner axis relative to year
                        child_ctx["_axis_order"] = _ctx.get("_axis_order", []) + ["month"]
                    elif child.axis.name == "number":
                        fields["number"] = result

                self.walk_tree_month(child, fields, coords, mars_metadata, range_dict, _ctx=child_ctx)
        else:
            emit_leaf_month(fields["lat"], tree.values, tree.result)

    @abstractmethod
    def add_coverage(self, mars_metadata, coords, values):
        pass

    @abstractmethod
    def add_domain(self, coverage, domain):
        pass

    @abstractmethod
    def add_range(self, coverage, range):
        pass

    @abstractmethod
    def add_mars_metadata(self, coverage, metadata):
        pass

    @abstractmethod
    def from_xarray(self, dataset):
        pass

    @abstractmethod
    def from_polytope(self, result, date_key: str = "date") -> dict:
        pass

    @staticmethod
    def _reforecast_stringify(value):
        """Coerce datetime/timedelta-like values to strings for mars:metadata."""
        if isinstance(value, (pd.Timestamp, datetime)):
            # str() renders "YYYY-MM-DD HH:MM:SS"; emit ISO-8601 instead.
            return value.isoformat()
        if isinstance(value, (np.datetime64, np.timedelta64, timedelta)):
            return str(value)
        return value

    def _step_path_valid_time(self, date, time, fields) -> str:
        """Valid time for the date/time ``*_step`` paths: ``date + time + step``.

        Their values are indexed by date and time only, so a step is applied
        when it is single-valued.
        """
        steps = fields.get("step")
        if isinstance(steps, (list, tuple, np.ndarray)) and len(steps) == 1:
            return valid_time(date, steps[0], time)
        return valid_time(date, 0, time)

    @staticmethod
    def _single_anoffset(mars_metadata, values):
        """The request's ``anoffset`` for mars:metadata; only one value is supported."""
        value = anoffset_value(values)
        if mars_metadata.get("anoffset", value) != value:
            raise ValueError(
                f"Only a single anoffset value is supported, got {mars_metadata['anoffset']!r} and {value!r}"
            )
        return value

    @staticmethod
    def _tree_has_axis(tree, axis_name) -> bool:
        stack = [tree]
        while stack:
            node = stack.pop()
            for child in getattr(node, "children", []):
                if is_bulk_node(child) or is_merged_node(child):
                    continue
                if getattr(getattr(child, "axis", None), "name", None) == axis_name:
                    return True
                stack.append(child)
        return False

    def _reforecast_records(self, result):
        """Flatten a reforecast result tree into per-value records.

        Every leaf value is expanded into a dict of ``{axis_name: value}`` for
        the full root-to-leaf path (latitude/longitude included), using the same
        ``itertools.product`` layout the compressed leaf ``result`` array follows.
        Handles both the compacted ``MergedTensorIndexNode`` lat/lon leaves and
        the classic nested latitude/longitude branches.
        """
        import itertools

        records = []

        def emit(full_path, flat_result):
            if not len(flat_result):
                return
            axis_names = [name for name, _ in full_path]
            axis_values = [values for _, values in full_path]
            for idx, combo in enumerate(itertools.product(*axis_values)):
                value = flat_result[idx]
                if value is None:
                    continue
                records.append(dict(zip(axis_names, combo)))
                records[-1]["__value__"] = value

        def recurse(node, path):
            children = node.children
            if len(children) == 0:
                emit(path, node.result)
                return
            for child in children:
                if is_bulk_node(child):
                    # Bulk leaf: expand to one single-point leaf per coordinate.
                    for lat, lon, point_result in bulk_point_results(child):
                        emit(
                            path + [("latitude", (lat,)), ("longitude", (lon,))],
                            point_result,
                        )
                    continue
                if is_merged_node(child):
                    lat, lon = child.values[0], child.values[1]
                    emit(
                        path + [("latitude", (lat,)), ("longitude", (lon,))],
                        child.result,
                    )
                    continue
                recurse(child, path + [(child.axis.name, tuple(child.values))])

        recurse(result, [])
        return records

    def _reforecast_coverages(self, result, by_step=True):
        """Group separate-datetime (``class=ce``) records into coverages.

        Coverages are keyed by ``(reference, number)`` -- plus ``step`` when
        ``by_step`` -- where the reference datetime is ``hdate`` (or ``date``)
        ``+ time``. Each coverage maps ``(valid, lat, lon, level)`` entries, in
        record order, to ``{param: value}``. Coverages are returned in
        reference -> step -> number order with ``"Forecast date"`` applied by
        :func:`set_forecast_date`. For the :data:`ANOFFSET_CLASSES` the valid time is shifted
        back by the request's single ``anoffset`` (:func:`anoffset_timedelta`).

        Returns ``(coverages, param_order)``.
        """
        exclude_meta = {"latitude", "longitude", "hdate", "time", "step", "param", "number", "levelist"}

        coverages = {}
        param_order = []
        anoffsets = {}

        for rec in self._reforecast_records(result):
            level = rec.get("levelist", 0)
            try:
                level = int(level)
            except (TypeError, ValueError):
                pass
            number = rec.get("number", 0)
            try:
                number = int(number)
            except (TypeError, ValueError):
                pass
            para = rec.get("param")
            step = normalize_step_value(rec.get("step", 0))
            ref = reference_datetime(rec.get("hdate", rec.get("date")), rec.get("time"))
            if "anoffset" in rec:
                anoffsets["anoffset"] = self._single_anoffset(anoffsets, rec["anoffset"])
            valid = iso_utc(ref + step_to_timedelta(step) - anoffset_timedelta(rec))

            key = (ref, step_to_timedelta(step), number) if by_step else (ref, number)
            if key not in coverages:
                meta = {}
                for name in rec:
                    if name == "__value__" or name in exclude_meta:
                        continue
                    meta[name] = self._reforecast_stringify(rec[name])
                if "anoffset" in meta:
                    meta["anoffset"] = anoffset_value(rec["anoffset"])
                meta["number"] = number
                if by_step:
                    meta["step"] = step
                set_forecast_date(meta, ref)
                if "Forecast date" not in meta:
                    # Reanalysis (efcl): the valid time on ``t`` replaces date and step.
                    meta.pop("step", None)
                coverages[key] = {"meta": meta, "entries": {}}

            if para not in param_order:
                param_order.append(para)
            entry = (valid, float(rec["latitude"]), float(rec["longitude"]), level)
            coverages[key]["entries"].setdefault(entry, {})[para] = float(rec["__value__"])

        ordered = [coverages[key] for key in sorted(coverages, key=lambda k: k)]
        return ordered, param_order

    def from_polytope_reforecast(self, result) -> dict:
        """Encode reforecast/reanalysis data that uses ``"hdate"`` as the time axis.

        Two representations are supported:

        * **Legacy merged** trees (no independent ``time`` node): ``hdate`` is the
          branching time axis and each hdate/step produces its own coverage. This
          is delegated to :meth:`from_polytope` with ``date_key="hdate"``.
        * **Separate-datetime** trees (``class=ce``) where ``date``, ``hdate`` and
          ``time`` are independent axes: the reforecast reference datetime is
          ``hdate + time`` and one MultiPoint coverage is produced per
          ``(reference-datetime, step, number)`` combination, holding all spatial
          points in its ``composite`` axis and the valid time on ``t``.

        Encoders whose domain is not MultiPoint (Grid, Path, PointSeries,
        VerticalProfile) override this method.
        """
        if not self._tree_has_axis(result, "time"):
            return self.from_polytope(result, date_key="hdate")

        include_z = self._tree_has_axis(result, "levelist")
        self._set_references(include_z)

        coverages, param_order = self._reforecast_coverages(result, by_step=True)
        for para in param_order:
            self.add_parameter(para)

        for cov in coverages:
            entries = dict(sorted(cov["entries"].items(), key=lambda item: (item[0][3], item[0][1], item[0][2])))
            valid = next(iter(entries))[0]
            composite = []
            for _valid, lat, lon, level in entries:
                composite.append([lon, lat, level] if include_z else [lon, lat])
            val_dict = {para: [values.get(para) for values in entries.values()] for para in param_order}
            self.add_coverage(cov["meta"], {"composite": composite, "t": [valid]}, val_dict, include_z)

        return self._finalize_collection()

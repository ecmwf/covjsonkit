"""Turn a decoded CoverageJSON collection into earthkit-compatible field dicts.

``build_fields(covjson)`` reads every coverage generically from its domain axes (``t``, ``x``, ``y``,
``z``, ``composite``) and range ``axisNames``/``shape``, and returns a :class:`FieldSet`:

* ``fields``: earthkit "list-of-dicts" fields, one per (parameter, valid time, level, member[, run]).
  Every field carries ALL point slots as its geography and ``NaN`` where it has no value.
* ``slots``: the ordered point-slot table (``latitude``, ``longitude``, ``label``, ``area_id``,
  ``occurrence``) that every field's geography is made of.

Rules (see ``.ecmwf-multi-agents/plans/xarray-refactor.md``):

* Layouts: a range may be 0-D; domain axes with one value may be missing from ``axisNames`` (broadcast);
  range axes are mapped by name, never by position.
* Levels come ONLY from the domain ``z`` axis or a composite ``z`` component, never from
  ``mars:metadata.levelist``. The vertical component is separated before slots are assigned, so a
  composite that repeats each point once per level (point-major or level-major) still gives one slot
  per horizontal point.
* Valid time is the domain ``t``. Base (run) time is ``mars:metadata["Forecast date"]``, except for
  ``class=ce, stream=efcl`` where it is unknown. ``step`` is ``valid - base`` as a ``timedelta``.
* One field per (parameter, member, level, base, valid): runs are never merged, so every field keeps its
  base (GRIB-like). Coverages of one run that list disjoint cells are merged into one field.
* A *collision* is two fields with the same parameter, member, level and valid time that both list
  the same (point, level) cell (a composite only claims the cells it actually lists). Known,
  different bases: ``FieldSet.time_fallback`` is set (``valid_time`` cannot be a dimension).
  Unknown or identical bases: ``ValueError`` (suggesting ``legacy=True``). Runs with the same valid time
  but disjoint cells are not a collision: they stay separate fields and ``build_dataset`` merges them
  into one cell in the ``valid_time`` layout.
* MultiPointSeries with ``mars:pointCompositeIndices`` is point data. Without the mapping it
  has area semantics: ``area_id`` is the metadata label, or its coverage ordinal within each
  run/member group. This also applies to untagged direct-API point MPS. Repeated unlabelled
  unmapped coverages become separate areas; mapped point and labelled duplicate guards remain.

Pure Python/numpy/pandas; earthkit is not imported.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["FieldSet", "build_fields"]

# mars:metadata keys that describe one field/coverage rather than the whole collection.
_PER_FIELD_METADATA = frozenset({"number", "levelist", "step", "Forecast date", "label"})

# MARS levtype -> earthkit-data predefined level type names.
_LEVEL_TYPES = {
    "pl": "pressure",
    "ml": "hybrid",
    "pt": "potential_temperature",
    "pv": "potential_vorticity",
    "hl": "height_above_ground_level",
    "sol": "depth_below_ground_level",
    "sfc": "surface",
}

# Composite component name (spec and legacy) -> role.
_COMPONENT_ROLES = {
    "x": "lon",
    "longitude": "lon",
    "y": "lat",
    "latitude": "lat",
    "z": "lev",
    "levelist": "lev",
}

_AREA_DOMAIN_TYPES = frozenset({"MultiPoint"})
_LEGACY_HINT = "Use to_xarray(legacy=True) to read this data."


@dataclass
class FieldSet:
    """Result of :func:`build_fields`.

    Attributes:
        fields: earthkit list-of-dicts fields. Keys: ``parameter.variable`` (+ ``units`` when known),
            ``time.valid_datetime`` (naive UTC ``datetime``) and, when the run is known,
            ``time.base_datetime`` (earthkit rejects a time dict holding all of valid_datetime,
            base_datetime and step, so ``step`` is not in the dict and earthkit derives it), ``vertical.level`` +
            ``vertical.level_type`` (only when levels exist), ``ensemble.member`` (only when the
            coverage has ``mars:metadata.number``), ``geography.latitudes``/``longitudes`` (the full slot
            table; the SAME arrays are shared by every field) and ``values`` (float64, ``NaN`` where
            missing).
        steps: ``datetime.timedelta`` (``valid - base``, never int seconds) per field, aligned with
            ``fields``; ``None`` when the base is unknown. It is the EFFECTIVE step: it includes any
            anoffset shift (so it can be negative) and may differ from the MARS ``step``.
        slots: ``pandas.DataFrame``, one row per slot in field order, columns ``latitude``, ``longitude``
            (float64), ``label`` (``mars:metadata.label`` of the coverage, else ``None``), ``area_id``
            (area features: label if any; MultiPoint uses first-seen point sets, unmapped MPS uses
            coverage order per run/member; ``None`` for mapped point MPS and other point features)
            and ``occurrence`` (int, 0 for the first identical horizontal point within a level).
        time_fallback: ``True`` when valid times collide between runs with known, different bases (they list
            the same cells): ``valid_time`` cannot be a Dataset dimension, only ``forecast_reference_time`` +
            ``step`` can.
        domain_type: the ``domainType`` of the collection (or of its first coverage), if any.
        grid_shape: ``(n_latitudes, n_longitudes)`` when every coverage is a ``Grid`` on the same
            ``y``/``x`` axes, else ``None``. Slots are then row-major: latitude outer, longitude inner,
            so ``slots.latitude.to_numpy().reshape(grid_shape)`` is the 2-D latitude array.
        grid_latitudes: the 1-D ``y`` axis values for a grid, else ``None``.
        grid_longitudes: the 1-D ``x`` axis values for a grid, else ``None``.
        parameters: parameter name -> ``{"units": ..., "long_name": ...}`` (keys only when known).
        attrs: ``mars:metadata`` entries with the same value in every coverage (per-field keys such as
            ``number``, ``levelist``, ``step``, ``Forecast date`` and ``label`` are left out).
        mars_types: the distinct ``mars:metadata.type`` values over all coverages (even when they differ, so
            unlike ``attrs`` it tells whether ANY coverage is e.g. ``pf``/``cf``).
    """

    fields: list[dict]
    slots: pd.DataFrame
    steps: list = field(default_factory=list)
    time_fallback: bool = False
    domain_type: str | None = None
    grid_shape: tuple[int, int] | None = None
    grid_latitudes: np.ndarray | None = None
    grid_longitudes: np.ndarray | None = None
    parameters: dict[str, dict] = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)
    mars_types: frozenset = frozenset()

    @property
    def n_slots(self) -> int:
        return len(self.slots)

    @property
    def has_labels(self) -> bool:
        return bool(self.slots["label"].notna().any())

    @property
    def has_areas(self) -> bool:
        return bool(self.slots["area_id"].notna().any())


@dataclass
class _Coverage:
    """One parsed coverage: axes, horizontal point list and values as ``[t, level, horizontal]``."""

    metadata: dict
    domain_type: str | None
    valid_times: list
    levels: list  # [None] without a vertical component
    horizontal: list  # [(lat, lon, occurrence), ...] in first-seen order
    values: dict  # parameter -> float array (n_t, n_levels, n_horizontal)
    present: np.ndarray  # bool (n_levels, n_horizontal): the composite really lists that (level, point)
    grid: tuple | None = None  # (y values, x values) for separate x/y axes
    slot_index: np.ndarray | None = None
    point_labels: list | None = None  # optional request-order labels from an MPS mapping

    @property
    def is_series_area(self):
        """Mapping presence distinguishes point MPS from area MPS (§10).

        Untagged direct-API point MPS also takes area semantics; no new wire
        element is inferred from tuple order, geometry or optional metadata.
        """
        return self.domain_type == "MultiPointSeries" and self.point_labels is None


@dataclass
class _Record:
    key: tuple
    parameter: str
    valid: _dt.datetime
    base: _dt.datetime | None
    level: object
    level_type: str | None
    member: object
    values: np.ndarray
    mask: np.ndarray


def _parse_datetime(text) -> _dt.datetime:
    """ISO-8601 text -> naive UTC ``datetime``."""
    try:
        stamp = pd.Timestamp(text)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Cannot parse datetime {text!r}") from exc
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.to_pydatetime()


def _py(value):
    """numpy scalar -> plain Python scalar."""
    return value.item() if isinstance(value, np.generic) else value


def _axis_values(axis, name):
    """The values of a domain axis (``values`` or the regular ``start``/``stop``/``num`` form)."""
    if "values" in axis:
        return [_py(v) for v in axis["values"]]
    if {"start", "stop", "num"} <= set(axis):
        return [float(v) for v in np.linspace(axis["start"], axis["stop"], int(axis["num"]))]
    raise ValueError(f"Domain axis {name!r} has no values")


def _base_time(metadata):
    """Run time: unknown for ``class=ce, stream=efcl``, else ``Forecast date`` if present."""
    if metadata.get("class") == "ce" and metadata.get("stream") == "efcl":
        return None
    forecast_date = metadata.get("Forecast date")
    return _parse_datetime(forecast_date) if forecast_date else None


def _level_type(metadata):
    levtype = metadata.get("levtype")
    return _LEVEL_TYPES.get(levtype, "unknown") if levtype else "unknown"


def _occurrences(entries):
    """Occurrence index of each ``(level, lat, lon)`` entry among identical ones, in order."""
    counts = {}
    result = []
    for entry in entries:
        counts[entry] = counts.get(entry, -1) + 1
        result.append(counts[entry])
    return result


def _expand_range(rng, parameter, order, lengths):
    """The range as an array over ``order`` axes (missing axes broadcast, mapped by name)."""
    names = list(rng.get("axisNames") or [])
    shape = list(rng.get("shape") or [])
    if len(names) != len(shape):
        raise ValueError(f"Range {parameter!r}: axisNames {names} and shape {shape} differ in length")
    unknown = [n for n in names if n not in order]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"Range {parameter!r}: axisNames {names} do not match the domain axes {order}")
    for name, size in zip(names, shape):
        if size != lengths[name]:
            raise ValueError(f"Range {parameter!r}: axis {name!r} has {size} values, the domain has {lengths[name]}")
    for name in order:
        if name not in names and lengths[name] != 1:
            raise ValueError(
                f"Range {parameter!r}: axis {name!r} is missing from axisNames but has {lengths[name]} values"
            )
    raw = rng.get("values")
    if raw is None:
        raise ValueError(f"Range {parameter!r} has no values")
    try:
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Range {parameter!r} has non-numeric values") from exc
    if array.size != int(np.prod(shape, dtype=np.int64)):
        raise ValueError(f"Range {parameter!r}: {array.size} values do not fit shape {shape}")
    array = array.reshape(shape)
    present = [n for n in order if n in names]
    array = array.transpose([names.index(n) for n in present])
    return array.reshape([lengths[n] if n in names else 1 for n in order])


def _parse_coverage(cov, collection_domain_type):
    domain = cov.get("domain") or {}
    axes = domain.get("axes") or {}
    domain_type = domain.get("domainType") or collection_domain_type
    metadata = dict(cov.get("mars:metadata") or {})

    if "t" not in axes:
        raise ValueError("Coverage domain has no 't' axis")
    valid_times = [_parse_datetime(v) for v in _axis_values(axes["t"], "t")]
    domain_levels = _axis_values(axes["z"], "z") if "z" in axes else None

    composite = axes.get("composite")
    grid = None
    if composite is not None:
        coordinates = list(composite.get("coordinates") or [])
        roles = []
        for name in coordinates:
            if name not in _COMPONENT_ROLES:
                raise ValueError(
                    f"Unsupported composite component {name!r} (coordinates {coordinates}); "
                    "trajectories are not supported."
                )
            roles.append(_COMPONENT_ROLES[name])
        if "lat" not in roles or "lon" not in roles or len(set(roles)) != len(roles):
            raise ValueError(f"Composite coordinates {coordinates} must name a longitude and a latitude once each")
        entries = composite.get("values") or []
        order = ["t", "z", "composite"]
        lengths = {"t": len(valid_times), "z": len(domain_levels or [None]), "composite": len(entries)}
        columns = {role: [_py(e[i]) for e in entries] for i, role in enumerate(roles)}
        lats = [float(v) for v in columns["lat"]]
        lons = [float(v) for v in columns["lon"]]
        if "lev" in columns:
            if domain_levels is not None:
                raise ValueError("Vertical level given both as a domain 'z' axis and a composite component")
            entry_levels = columns["lev"]
        else:
            entry_levels = [None] * len(entries)
    else:
        if "x" not in axes or "y" not in axes:
            raise ValueError("Coverage domain needs 'x' and 'y' axes or a 'composite' axis")
        xs = [float(v) for v in _axis_values(axes["x"], "x")]
        ys = [float(v) for v in _axis_values(axes["y"], "y")]
        order = ["t", "z", "y", "x"]
        lengths = {"t": len(valid_times), "z": len(domain_levels or [None]), "y": len(ys), "x": len(xs)}
        # Row-major: y (latitude) outer, x (longitude) inner.
        lats = [y for y in ys for _ in xs]
        lons = [x for _ in ys for x in xs]
        entry_levels = [None] * len(lats)
        grid = (tuple(ys), tuple(xs))

    # Horizontal points: (lat, lon, occurrence within one level), in order of first appearance.
    occurrence = _occurrences(list(zip(entry_levels, lats, lons)))
    horizontal, h_lookup, h_of_entry = [], {}, []
    for lat, lon, occ in zip(lats, lons, occurrence):
        key = (lat, lon, occ)
        if key not in h_lookup:
            h_lookup[key] = len(horizontal)
            horizontal.append(key)
        h_of_entry.append(h_lookup[key])

    if composite is not None and "lev" in columns:
        levels = []
        for level in entry_levels:
            if level not in levels:
                levels.append(level)
        level_of_entry = np.array([levels.index(level) for level in entry_levels], dtype=int)
    else:
        levels = domain_levels if domain_levels is not None else [None]
        level_of_entry = None

    if level_of_entry is not None:
        # Sparse composites: only the listed (level, point) cells exist; a listed cell with a null
        # value is present (NaN), an unlisted one is absent (also NaN, but free for other coverages).
        present = np.zeros((len(levels), len(horizontal)), dtype=bool)
        present[level_of_entry, np.array(h_of_entry, dtype=int)] = True
    else:
        present = np.ones((len(levels), len(horizontal)), dtype=bool)

    values = {}
    for parameter, rng in (cov.get("ranges") or {}).items():
        array = _expand_range(rng, parameter, order, lengths)
        n_t = lengths["t"]
        if composite is not None:
            array = array.reshape(n_t, array.shape[1], lengths["composite"])
        else:
            array = array.reshape(n_t, array.shape[1], lengths["y"] * lengths["x"])
        if level_of_entry is not None:
            scattered = np.full((n_t, len(levels), len(horizontal)), np.nan)
            scattered[:, level_of_entry, np.array(h_of_entry, dtype=int)] = array[:, 0, :]
            array = scattered
        values[parameter] = array

    coverage = _Coverage(metadata, domain_type, valid_times, levels, horizontal, values, present, grid)
    if "mars:pointCompositeIndices" in cov or "mars:pointLabels" in cov:
        _expand_request_mapping(coverage, cov, h_of_entry, entry_levels)
    return coverage


def _expand_request_mapping(coverage, cov, h_of_entry, entry_levels):
    """Expand unique MPS cells into requested identities, shared across levels and fields."""
    if coverage.domain_type != "MultiPointSeries":
        raise ValueError("Point composite mappings require a MultiPointSeries domain")
    mapping = cov.get("mars:pointCompositeIndices")
    if not isinstance(mapping, list):
        raise ValueError("mars:pointCompositeIndices must be a request-order list")
    labels = cov.get("mars:pointLabels", [None] * len(mapping))
    if not isinstance(labels, list) or len(labels) != len(mapping):
        raise ValueError("mars:pointLabels must have one entry per requested point")
    with_levels = any(level is not None for level in entry_levels)
    indices_by_point = {}
    for i, horizontal_index in enumerate(h_of_entry):
        indices_by_point.setdefault(horizontal_index, set()).add(i)
    sources = []
    horizontal = []
    occurrences = {}
    for entry, label in zip(mapping, labels):
        if label is not None and (isinstance(label, bool) or not isinstance(label, (str, int))):
            raise ValueError("mars:pointLabels must contain strings, integers or null")
        if with_levels:
            if not isinstance(entry, list) or not entry:
                raise ValueError("A z-composite mapping entry must list all levels of one point")
            indices = entry
        else:
            indices = [entry]
        if not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(h_of_entry) for i in indices):
            raise ValueError("Point composite mapping index is not a valid composite position")
        source = h_of_entry[indices[0]]
        if any(h_of_entry[i] != source for i in indices):
            raise ValueError("A point composite mapping entry refers to several horizontal points")
        if with_levels and (len(set(indices)) != len(indices) or set(indices) != indices_by_point[source]):
            raise ValueError("A z-composite mapping entry must list all levels exactly once")
        lat, lon, _ = coverage.horizontal[source]
        identity = (label, lat, lon)
        occurrence = occurrences.get(identity, 0)
        occurrences[identity] = occurrence + 1
        horizontal.append((lat, lon, occurrence))
        sources.append(source)
    coverage.horizontal = horizontal
    coverage.point_labels = labels
    coverage.values = {parameter: array[:, :, sources] for parameter, array in coverage.values.items()}
    coverage.present = coverage.present[:, sources]


def _register_slots(coverages):
    """Assign every coverage's horizontal points to the shared point-slot table."""
    slots = {"latitude": [], "longitude": [], "label": [], "area_id": [], "occurrence": []}
    index = {}
    area_sets = {}
    occurrences = {}

    def occurrence(context, identity):
        key = (context, identity)
        ordinal = occurrences.get(key, 0)
        occurrences[key] = ordinal + 1
        return ordinal

    for cov in coverages:
        label = cov.metadata.get("label")
        is_area = cov.domain_type in _AREA_DOMAIN_TYPES or cov.is_series_area
        area_id = None
        # Match the legacy per-request occurrence convention across member/run/level fields.
        context = (
            tuple(cov.values),
            cov.metadata.get("number"),
            _base_time(cov.metadata),
            tuple(cov.valid_times),
            tuple(cov.levels),
        )
        if is_area:
            if cov.is_series_area:
                # One series per polygon in run/member/polygon order. Reset the
                # ordinal per run/member, not per geometry, parameter or level.
                base = _base_time(cov.metadata)
                run = base if base is not None else tuple(cov.valid_times)
                area_ordinal = occurrence((run, cov.metadata.get("number")), "series-area")
            if label is not None:
                area_id = label
                area_key = ("label", label)
            else:
                if cov.is_series_area:
                    area_id = area_ordinal
                else:
                    point_set = tuple(cov.horizontal)
                    area_occurrence = occurrence(context, ("area", point_set))
                    area_id = area_sets.setdefault((point_set, area_occurrence), len(area_sets))
                area_key = ("set", area_id)
        cov_slots = []
        for h, (lat, lon, occ) in enumerate(cov.horizontal):
            point_label = cov.point_labels[h] if cov.point_labels is not None else label
            if cov.domain_type in ("PointSeries", "VerticalProfile") and point_label is None:
                occ = occurrence(context, ("point", lat, lon))
            key = ("a", area_key, h) if is_area else ("p", point_label, lat, lon, occ)
            slot = index.get(key)
            if slot is None:
                slot = index[key] = len(slots["latitude"])
                slots["latitude"].append(lat)
                slots["longitude"].append(lon)
                slots["label"].append(point_label)
                slots["area_id"].append(area_id)
                slots["occurrence"].append(occ)
            elif is_area and (slots["latitude"][slot], slots["longitude"][slot]) != (lat, lon):
                raise ValueError(
                    f"Area {area_id!r} has different points in different coverages "
                    f"(point {h}: {(lat, lon)} vs {(slots['latitude'][slot], slots['longitude'][slot])}); "
                    + _LEGACY_HINT
                )
            cov_slots.append(slot)
        cov.slot_index = np.array(cov_slots, dtype=int)

    table = pd.DataFrame(
        {
            "latitude": np.array(slots["latitude"], dtype=float),
            "longitude": np.array(slots["longitude"], dtype=float),
            "label": pd.Series(slots["label"], dtype=object),
            "area_id": pd.Series(slots["area_id"], dtype=object),
            "occurrence": np.array(slots["occurrence"], dtype=np.int64),
        }
    )
    return table


def _describe_time(valid):
    return valid.isoformat() + "Z"


def _fill_records(coverages, n_slots):
    """One record per (parameter, member, level, base, valid), merging coverages with disjoint slots."""
    records = {}
    for cov in coverages:
        base = _base_time(cov.metadata)
        member = cov.metadata.get("number")
        member = int(member) if member is not None else None
        level_type = _level_type(cov.metadata)
        for parameter, array in cov.values.items():
            for it, valid in enumerate(cov.valid_times):
                for il, level in enumerate(cov.levels):
                    key = (parameter, member, level, base, valid)
                    record = records.get(key)
                    if record is None:
                        record = records[key] = _Record(
                            key,
                            parameter,
                            valid,
                            base,
                            level,
                            level_type if level is not None else None,
                            member,
                            np.full(n_slots, np.nan),
                            np.zeros(n_slots, dtype=bool),
                        )
                    cells = cov.slot_index[cov.present[il]]  # only the cells this coverage really lists
                    if record.mask[cells].any():
                        what = (
                            "have no known base time"
                            if base is None
                            else f"have the same base time {_describe_time(base)} (a genuine duplicate)"
                        )
                        raise ValueError(
                            f"Two coverages give parameter {parameter!r} (member {member}, level {level}) at "
                            f"valid time {_describe_time(valid)} for the same cells and {what}. " + _LEGACY_HINT
                        )
                    record.values[cells] = array[it, il, cov.present[il]]
                    record.mask[cells] = True
    return list(records.values())


def _resolve_collisions(records):
    """Return ``(records, time_fallback)`` after applying the collision rules.

    Records are one per (parameter, member, level, base, valid) and are returned unchanged. A *collision* is
    two records of one (parameter, member, level, valid) from different runs that list the same cell:
    ``time_fallback`` is set when every such run has a known base, otherwise a ``ValueError`` is raised.
    """
    groups = {}
    for record in records:
        parameter, member, level, _base, valid = record.key
        groups.setdefault((parameter, member, level, valid), []).append(record)

    fallback = False
    for (parameter, member, level, valid), group in groups.items():
        if len(group) < 2:
            continue
        overlap = np.sum([r.mask for r in group], axis=0) > 1
        if not overlap.any():
            continue
        if any(r.base is None for r in group):
            raise ValueError(
                f"Valid time {_describe_time(valid)} occurs in several runs for parameter {parameter!r} "
                f"(member {member}, level {level}) and a run has no known base time, so the runs cannot "
                "be told apart. " + _LEGACY_HINT
            )
        fallback = True

    if fallback:
        unknown = [r for r in records if r.base is None]
        if unknown:
            raise ValueError(
                "Valid times collide between runs, but some fields have no known base time, so "
                "forecast_reference_time + step cannot be used. " + _LEGACY_HINT
            )
    # Records of different runs are never merged here, whether their slots overlap or not (one field per
    # run, as for GRIB). Merging runs with disjoint slots into one valid_time cell is the Dataset's job.
    return records, fallback


def _parameter_info(covjson, coverages_json):
    info = {}
    sources = [covjson.get("parameters") or {}]
    sources += [c.get("parameters") or {} for c in coverages_json]
    for source in sources:
        for name, param in source.items():
            entry = info.setdefault(name, {})
            symbol = ((param.get("unit") or {}).get("symbol")) if isinstance(param, dict) else None
            if isinstance(symbol, dict):
                symbol = symbol.get("value")
            if symbol:
                entry["units"] = symbol
            label = ((param.get("observedProperty") or {}).get("label") or {}) if isinstance(param, dict) else {}
            long_name = label.get("en") if isinstance(label, dict) else None
            if long_name:
                entry["long_name"] = long_name
    return info


def _common_metadata(coverages):
    if not coverages:
        return {}
    first = coverages[0].metadata
    attrs = {}
    for key, value in first.items():
        if key in _PER_FIELD_METADATA:
            continue
        if all(key in c.metadata and c.metadata[key] == value for c in coverages[1:]):
            attrs[key] = value
    return attrs


def _grid_axes(coverages):
    if not coverages or any(c.domain_type != "Grid" or c.grid is None for c in coverages):
        return None
    grids = {c.grid for c in coverages}
    if len(grids) != 1:
        return None
    ys, xs = next(iter(grids))
    return (len(ys), len(xs)), np.array(ys, dtype=float), np.array(xs, dtype=float)


def build_fields(covjson: dict) -> FieldSet:
    """Build earthkit-compatible field dicts and the point-slot table from a CoverageJSON collection.

    Args:
        covjson: a decoded ``CoverageCollection`` (or a single ``Coverage``) as a ``dict``.

    Returns:
        A :class:`FieldSet`.

    Raises:
        ValueError: on a layout that cannot be read, or on valid-time collisions that cannot be resolved
            (unknown or identical base times).
    """
    if covjson.get("type") == "Coverage":
        covjson = {"type": "CoverageCollection", "coverages": [covjson], "domainType": covjson.get("domainType")}
    coverages_json = covjson.get("coverages") or []
    collection_domain_type = covjson.get("domainType")

    coverages = [_parse_coverage(c, collection_domain_type) for c in coverages_json if c.get("ranges")]
    slots = _register_slots(coverages)
    n_slots = len(slots)

    records = _fill_records(coverages, n_slots)
    records, fallback = _resolve_collisions(records)

    parameters = _parameter_info(covjson, coverages_json)
    latitudes = slots["latitude"].to_numpy()
    longitudes = slots["longitude"].to_numpy()

    fields, steps = [], []
    for record in records:
        parameter = {"variable": record.parameter}
        if "units" in parameters.get(record.parameter, {}):
            parameter["units"] = parameters[record.parameter]["units"]
        time = {"valid_datetime": record.valid}
        step = None
        if record.base is not None:
            # earthkit accepts only two of valid_datetime / base_datetime / step; it derives the third.
            time["base_datetime"] = record.base
            step = record.valid - record.base
        steps.append(step)
        entry = {"parameter": parameter, "time": time}
        if record.level is not None:
            entry["vertical"] = {"level": record.level, "level_type": record.level_type}
        if record.member is not None:
            entry["ensemble"] = {"member": record.member}
        entry["geography"] = {"latitudes": latitudes, "longitudes": longitudes}
        entry["values"] = record.values
        fields.append(entry)

    grid = _grid_axes(coverages)
    domain_type = collection_domain_type or (coverages[0].domain_type if coverages else None)
    return FieldSet(
        fields=fields,
        slots=slots,
        steps=steps,
        time_fallback=fallback,
        domain_type=domain_type,
        grid_shape=grid[0] if grid else None,
        grid_latitudes=grid[1] if grid else None,
        grid_longitudes=grid[2] if grid else None,
        parameters=parameters,
        attrs=_common_metadata(coverages),
        mars_types=frozenset(str(c.metadata["type"]) for c in coverages if c.metadata.get("type") is not None),
    )

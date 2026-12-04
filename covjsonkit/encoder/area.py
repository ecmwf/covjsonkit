"""Shared non-streaming area MultiPointSeries assembly (CHANGES_GUIDE §10)."""

import pandas as pd

from .encoder import (
    Encoder,
    add_label,
    anoffset_timedelta,
    anoffset_value,
    expand_tags,
    iso_utc,
    normalize_step_value,
    reference_datetime,
    set_forecast_date,
    tag_sort_key,
    valid_time,
)


def area_coverage_order(key):
    """Run, member, polygon: streaming can finish each run without request-wide spills.

    For the former polygon-major policy the one-line alternative is
    ``return tag_sort_key(polygon), run, member``.
    """
    run, member, polygon = key
    return run, member, tag_sort_key(polygon)


class AreaEncoder(Encoder):
    """Area polytope paths share a level-major, time-outer series assembler.

    Keep the existing MultiPoint API for from_xarray and hand-added coverages.
    Records retain absent fields separately from bitmap NaN until finalization.
    This is intentionally a non-streaming, whole-result implementation.
    """

    def from_polytope(self, result, date_key="date"):
        stack = [result]
        while stack:
            node = stack.pop()
            if getattr(getattr(node, "axis", None), "name", None) == "time" and len(node.values) != 1:
                raise ValueError(
                    "A multi-valued 'time' axis is not supported by from_polytope; "
                    "use from_polytope_step or from_polytope_reforecast."
                )
            stack.extend(node.children)
        return self._area_from_records(result, date_key=date_key)

    def from_polytope_reforecast(self, result):
        date_key = "hdate" if self._tree_has_axis(result, "hdate") else "date"
        return self._area_from_records(result, date_key=date_key, separate_datetime=self._tree_has_axis(result, "time"))

    def from_polytope_step(self, result):
        return self._area_from_records(result, mode="time")

    def from_polytope_month(self, result):
        return self._area_from_records(result, mode="month")

    def _area_from_records(self, result, mode="forecast", date_key="date", separate_datetime=False):
        self.covjson["domainType"] = "MultiPointSeries"
        include_z = self._tree_has_axis(result, "levelist")
        self._set_references(include_z)
        runs = {}
        planned_times = {}
        param_order = []
        offsets = {}
        exclude = {
            "latitude",
            "longitude",
            "param",
            "number",
            "step",
            "time",
            "__value__",
            "__tags__",
            date_key,
        }
        if mode == "month":
            exclude.update(("year", "month"))
        if separate_datetime:
            # Retain the existing reforecast metadata policy. Other polytope
            # paths keep their first-level metadata (the domain is authoritative).
            exclude.add("levelist")

        # Validate before flattening: an invalid multi-offset tree can have fewer
        # returned values than the full product of its requested axes.
        stack = [result]
        while stack:
            node = stack.pop()
            if getattr(getattr(node, "axis", None), "name", None) == "anoffset":
                offsets["anoffset"] = self._single_anoffset(offsets, node.values)
            stack.extend(node.children)

        for rec in self._reforecast_records(result, keep_empty=True):
            if "anoffset" in rec:
                offsets["anoffset"] = self._single_anoffset(offsets, rec["anoffset"])
            if mode == "month":
                ref = pd.Timestamp(year=int(rec["year"]), month=int(rec["month"]), day=1)
                valid = iso_utc(ref)
            else:
                ref = reference_datetime(rec[date_key], None if mode == "time" else rec.get("time"))
                valid = valid_time(
                    rec[date_key],
                    normalize_step_value(rec.get("step", 0)),
                    rec.get("time"),
                    anoffset=anoffset_timedelta(rec),
                )
            planned_times.setdefault(ref, set()).add(valid)
            number = int(rec.get("number", 0))
            parameter = rec["param"]
            if parameter not in param_order:
                param_order.append(parameter)
            lat, lon = float(rec["latitude"]), float(rec["longitude"])
            level = rec.get("levelist", 0)
            if hasattr(level, "item"):
                level = level.item()

            for polygon, label in expand_tags(rec["__tags__"]):
                key = (ref, number, polygon)
                if key not in runs:
                    meta = {
                        name: self._reforecast_stringify(value) for name, value in rec.items() if name not in exclude
                    }
                    if "anoffset" in meta:
                        meta["anoffset"] = anoffset_value(rec["anoffset"])
                    meta["number"] = number
                    if mode != "time":
                        set_forecast_date(meta, ref)
                    add_label(meta, label)
                    runs[key] = {"meta": meta, "points": {}, "levels": {}, "values": {}}
                cov = runs[key]
                point = (lon, lat)
                cov["points"].setdefault(point, len(cov["points"]))
                cov["levels"].setdefault(level, len(cov["levels"]))
                cov["values"].setdefault(parameter, {})[(valid, point, level)] = rec["__value__"]

        for parameter in param_order:
            self.add_parameter(parameter)
        for key in sorted(runs, key=area_coverage_order):
            cov = runs[key]
            # A missing field is None; bitmap NaN still denotes a present field.
            available = [
                p for p in param_order if any(value is not None for value in cov["values"].get(p, {}).values())
            ]
            if not available:
                continue
            times = sorted(planned_times[key[0]])
            entries = [(point, level) for level in cov["levels"] for point in cov["points"]]
            composite = [list(point) + ([level] if include_z else []) for point, level in entries]
            values = {
                p: [cov["values"][p].get((stamp, point, level)) for stamp in times for point, level in entries]
                for p in available
            }
            values = self._present_values(values)
            coverage = {"mars:metadata": cov["meta"], "type": "Coverage", "domain": {}, "ranges": {}}
            self.add_domain(coverage, {"t": times, "composite": composite}, include_z)
            for p, data in values.items():
                coverage["ranges"][self.convert_param_id_to_param(p)] = {
                    "type": "NdArray",
                    "dataType": "float",
                    "shape": [len(times), len(composite)],
                    "axisNames": ["t", "composite"],
                    "values": data,
                }
            self.covjson["coverages"].append(coverage)

        # Preserve the full planned time axis; unlike point series, absent steps are null rows.
        present = {p for cov in self.covjson["coverages"] for p in cov["ranges"]}
        parameters = self.covjson.pop("parameters", {})
        self.covjson["parameters"] = {p: value for p, value in parameters.items() if p in present}
        return self.covjson

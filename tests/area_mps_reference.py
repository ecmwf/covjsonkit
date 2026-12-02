"""Pure-JSON reference for area features as MultiPointSeries (experiment, streaming base).

The streaming base writes an area as one MultiPoint coverage per (run, step, member).  The experiment
writes one MultiPointSeries coverage per (run, member), with every step's valid time on a multi-valued
``t`` axis.  :func:`mps_from_multipoint` re-arranges the first (the base writer's output) into the second,
so that the new writer can be checked against the old one without a decoder::

    expected = mps_from_multipoint(old_collection, planned_t, identity)
    assert json.dumps(expected).encode() == new_writer_bytes

Legacy JSON alone cannot say which coverages form one series (a hindcast run is not recoverable from the
metadata) or which steps are missing altogether, hence the two explicit inputs:

* ``identity``: the coverage identity of each old coverage, i.e. the plan's reference datetime and
  member, ``(ref, member)``: a sequence with one hashable key per old coverage (in the old order), or a
  callable ``identity(index, coverage) -> key``.  Old coverages with equal keys form one series.
* ``planned_t``: the planned, ordered valid times of each series: a mapping ``key -> [t, ...]`` or a
  callable ``planned_t(key) -> [t, ...]``.  Each old coverage must hold exactly one ``t``, one of its
  series' planned times; planned times with no old coverage become null rows.

Output: the old collection with ``domainType`` ``"MultiPointSeries"`` and one coverage per key, in order of
first appearance.  A coverage keeps the ``mars:metadata`` of the first old coverage of its key and its
composite (all old coverages of a key must have the same composite), its ``t`` axis is the planned times,
and each parameter that any old coverage of the key has gets a range with ``axisNames`` ``["t",
"composite"]``, ``shape`` ``[n_t, n_composite]`` and the old single-``t`` values stacked row-major (absent
steps, and a parameter missing from a step, are ``None``).  ``param_order`` (range names, default: first
appearance in the old collection) orders the ranges; the new writer uses the header's parameter order.
Key order inside every dict follows the writer's, so ``json.dumps`` of the result is byte-comparable.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Mapping, Sequence

__all__ = ["mps_from_multipoint"]


def _key_of(identity, index: int, coverage: dict):
    if callable(identity):
        return identity(index, coverage)
    return identity[index]


def _times_of(planned_t, key) -> list:
    times = planned_t(key) if callable(planned_t) else planned_t[key]
    return list(times)


def mps_from_multipoint(
    old: dict,
    planned_t: Mapping[Any, Sequence] | Callable[[Any], Sequence],
    identity: Sequence | Callable[[int, dict], Any],
    param_order: Sequence[str] | None = None,
) -> dict:
    """The MultiPointSeries collection equivalent to the MultiPoint collection ``old`` (see module doc)."""
    if old.get("domainType") != "MultiPoint":
        raise ValueError(f"expected a MultiPoint collection, got {old.get('domainType')!r}")
    if not callable(identity) and len(identity) != len(old["coverages"]):
        raise ValueError(f"{len(identity)} identities for {len(old['coverages'])} coverages")

    groups: dict = {}  # key -> list of (step index, old coverage), in order of first appearance of the key
    for i, cov in enumerate(old["coverages"]):
        key = _key_of(identity, i, cov)
        times = _times_of(planned_t, key)
        t = cov["domain"]["axes"]["t"]["values"]
        if len(t) != 1:
            raise ValueError(f"old coverage {i} has {len(t)} times, expected one")
        if t[0] not in times:
            raise ValueError(f"old coverage {i}: time {t[0]!r} is not in the planned times of {key!r}")
        step = times.index(t[0])
        entries = groups.setdefault(key, [])
        if any(s == step for s, _ in entries):
            raise ValueError(f"two old coverages for {key!r} at time {t[0]!r}")
        entries.append((step, cov))

    names = list(param_order) if param_order is not None else []
    if param_order is None:
        for cov in old["coverages"]:
            names += [n for n in cov["ranges"] if n not in names]

    coverages = []
    for key, entries in groups.items():
        times = _times_of(planned_t, key)
        first = entries[0][1]
        composite = first["domain"]["axes"]["composite"]
        for _, cov in entries:
            if cov["domain"]["axes"]["composite"] != composite:
                raise ValueError(f"coverages of {key!r} have different composites")
        n = len(composite["values"])
        ranges = {}
        for name in names:
            present = {step: cov["ranges"][name] for step, cov in entries if name in cov["ranges"]}
            if not present:
                continue
            values: list = []
            for step in range(len(times)):
                rng = present.get(step)
                row = list(rng["values"]) if rng is not None else [None] * n
                if len(row) != n:
                    raise ValueError(f"{name!r} of {key!r} step {step} has {len(row)} values, expected {n}")
                values.extend(row)
            ranges[name] = {
                "type": "NdArray",
                "dataType": "float",
                "shape": [len(times), n],
                "axisNames": ["t", "composite"],
                "values": values,
            }
        coverages.append(
            {
                "mars:metadata": copy.deepcopy(first["mars:metadata"]),
                "type": "Coverage",
                "domain": {
                    "type": "Domain",
                    "axes": {"t": {"values": times}, "composite": copy.deepcopy(composite)},
                },
                "ranges": ranges,
            }
        )

    out = {k: copy.deepcopy(v) for k, v in old.items() if k != "coverages"}
    out["domainType"] = "MultiPointSeries"
    # same key order as the writer: type, domainType, coverages, referencing, parameters
    return {
        "type": out.pop("type"),
        "domainType": out.pop("domainType"),
        "coverages": coverages,
        **out,
    }

# Xarray decoder design and API

Status: 10 December 2026. Based on the design published in
[covjsonkit #148](https://github.com/ecmwf/covjsonkit/pull/148), now integrated and
superseded by **[#156](https://github.com/ecmwf/covjsonkit/pull/156), merged to
develop**. #156 builds on #154 (merged to develop). These APIs are the develop default
but are not yet in a covjsonkit release.
See [CHANGES_GUIDE.md](CHANGES_GUIDE.md), §9, for the user-facing migration summary.

## Public API

```python
from covjsonkit.api import Covjsonkit

decoded = Covjsonkit().decode(covjson)
ds = decoded.to_xarray(time_dims="auto", legacy=False)
old = decoded.to_xarray(legacy=True)
fields = decoded.to_field_dicts()
fieldlist = decoded.to_fieldlist()  # pip install covjsonkit[earthkit]
```

Default output is one Dataset except Path/trajectory, which retains its old
layout. The field methods reject trajectories. Without earthkit-data,
`to_fieldlist()` raises an ImportError explaining the optional dependency.

## Three layers

1. `decoder/fields.py`: CoverageJSON → field dictionaries plus a shared point-slot
   table. Reads domain axes and range axisNames/shape, not feature-specific array
   positions. Handles scalar ranges, omitted singleton axes, point-/level-major
   composites and sparse per-cell presence. A present null becomes NaN; an absent
   combination stays distinguishable while fields are assembled.
2. `decoder/dataset.py`: fields → canonical Dataset, choosing the time layout,
   squeezing singleton run/step/member/level axes and attaching CF coordinates.
3. `decoder/decoder.py`: public dispatch and optional earthkit FieldList conversion.
   Feature decoders implement `_to_xarray_legacy` for their old output.

This is a decoder change. The hindcast encoder fix formerly inside #148 was split
into #153; #156 keeps #153 plus #154's tag-aware run identity rather than adding a
second implementation.

## Time layouts

Run time is Forecast date, except `class=ce, stream=efcl` has no known run time.
Domain t supplies valid time; effective step is valid − run, including anoffset.

| time_dims | Behavior |
|---|---|
| auto (default) | forecast_reference_time + step if every run is known; otherwise valid_time |
| forecast | force forecast layout; unknown run time raises |
| valid_time | force a valid_time dimension, never squeezed |
| ["forecast_reference_time","step"] (either order) | same as forecast |
| ["valid_time"] | same as valid_time |

Other option values raise. Forecast layout squeezes a singleton run or step to a
scalar coordinate; both can be scalar. Valid_time remains an auxiliary coordinate
over the remaining forecast time axes. In valid-time layout a known uniform run
is retained as an auxiliary forecast_reference_time coordinate when possible.

Sparse run × step combinations are NaN. Different runs with overlapping cells
at one valid time can share a forecast cube, but not a valid_time cell; the latter
raises. Disjoint cells can share one valid_time row. Field methods **never merge
runs**: each field retains its base_datetime when known. Unknown/identical-base
genuine collisions raise with a legacy=True hint.

## Space, members and levels

- Dimension order: time, number, levelist, points; Grid keeps latitude/longitude
  dimensions instead of points. Points is never squeezed.
- Number is absent for non-ensemble data, scalar for one ensemble member and a
  dimension for several. Ensemble means several members, type pf/cf, or non-zero
  number; a default metadata number 0 alone does not make an ensemble.
- Levelist is absent for surface data, otherwise scalar/dimensional by count.
  Values come only from domain z or composite z, not metadata.levelist.
- Shared Dataset attrs contain common metadata; per-field member/level/run keys
  must not be copied as if one coverage described the whole Dataset.

With #154/#156, slots are **logical requested identities**, not only unique
horizontal cells. Point MPS mappings expand request order, duplicate references
and optional labels before field allocation. Slots remain shared across levels,
times, members and runs. Integer and string identifiers remain distinct. The
mapping is implemented but **pending owner review**; its provisionally accepted
shape is in [LABELS_INTERFACE.md](LABELS_INTERFACE.md).

PointSeries/position/profile coverage labels become a label coordinate on points.
Area features (MultiPoint) carry no labels and **no public `area_id`**; the decoder
keeps overlapping and identical areas apart with an internal identity (the label if a
coverage has one, else its point set plus the occurrence of that set within the same
member, run, valid time and levels), retaining overlap duplicates. This identity does
not depend on which parameter ranges a coverage carries. Unlabelled repeated
point/profile or identical area coverages use
the old nth-occurrence convention: their JSON cannot distinguish requests from
malformed repeated coverages. This boundary with genuine-collision detection
remains a review question. MPS without a mapping does not invent request identities.

## Legacy fidelity

legacy=True keeps #154's pre-§9 output, including MPS request mapping expansion,
not pre-labels released output. Old PointSeries-style datasets carry label attrs;
mapped MPS carries a label coordinate. Multiple datasets remain lists where the
old decoder returned them. Snapshots pin values, coords, attrs, dimensions and
dtypes, including both the original #148 cases and added #154 labels/mapping cases.

The legacy decoder API and the server's `encoders.covjson.layout` setting are
different switches. Their release/retirement policies must be confirmed separately.

## Earthkit and limitations

- Fields contain one parameter/run/valid time/member/level and all point slots.
  Dictionaries carry valid_datetime and, when known, base_datetime. Earthkit
  derives the step. No time_dims option is added to field methods.
- Per-point labels do not survive a FieldList. Keep the Dataset or mapping.
- Wrapping a sparse Dataset into a FieldList can enumerate extra all-NaN fields
  for unused run × step combinations; direct field methods do not merge runs.
- With earthkit-data 1.3.1, Dataset wrapping preserves pressure/model/surface
  level types, but hl/pt/pv/sol types become unknown. Direct covjsonkit
  to_fieldlist preserves the type. Level values themselves are not lost.
- Mixed fields with/without ensemble or vertical information may require
  legacy=True; incompatible combinations raise rather than silently merge.
- Absent ranges (omitted by the encoder, #155) and points without data decode as NaN,
  including when the first coverage lacks a parameter.
- The old standalone Coverage with domainType only at the top level can be
  wrapped as Grid; that pre-existing issue is not fixed by this refactor.

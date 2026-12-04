# Changes in polytope-mars and covjsonkit

Status: **4 December 2026**. This guide describes `develop` and work still under
review. **Merged to develop does not mean released or deployed.** Check the table
before relying on a feature in a package or service.

## Availability

| Section | Change | Where | State |
|---|---|---|---|
| 1 | CoverageJSON spec layout | covjsonkit #135, #137 | merged to develop |
| 2 | Valid time and anoffset | covjsonkit #133; hindcast split #153 | #133 merged; #153 open |
| 3 | MultiPointSeries timeseries | covjsonkit #132 | merged to develop, 4 Dec |
| 4 | Labels and requested-point identity | [polytope-mars #105](https://github.com/ecmwf/polytope-mars/pull/105); covjsonkit #154; [polytope-mars tests #125](https://github.com/ecmwf/polytope-mars/pull/125) | request side merged; encoder and tests open |
| 5 | Bounding boxes | [polytope-mars #108](https://github.com/ecmwf/polytope-mars/pull/108) | merged to develop |
| 6 | Polygon holes and validation | [polytope-mars #124](https://github.com/ecmwf/polytope-mars/pull/124) | open |
| 7 | Inclusive step-range end | [polytope-mars #102](https://github.com/ecmwf/polytope-mars/pull/102) | merged and released |
| 8 | Streaming and layout selection | covjsonkit #140; polytope-mars [#118](https://github.com/ecmwf/polytope-mars/pull/118), [#123](https://github.com/ecmwf/polytope-mars/pull/123), [#126](https://github.com/ecmwf/polytope-mars/pull/126) | engine merged; #126 tags open; spec/layout option in progress |
| 9 | Canonical xarray and FieldList APIs | covjsonkit #156, superseding #148 | open; stacked on #154 |
| 10 | Area MultiPointSeries | integration in progress; earlier covjsonkit #149 / [polytope-mars #122](https://github.com/ecmwf/polytope-mars/pull/122) experiments | not merged |
| 1–4 | Shared encoder correctness fixes | covjsonkit #155 | open; stacked on #154 |

The repository names above identify GitHub PRs in `ecmwf/covjsonkit` or
`ecmwf/polytope-mars`. Superseded PRs remain historical references, not extra merge
prerequisites. In particular, #154 supersedes covjsonkit #121.

## Merge order and rollout

1. **covjsonkit #132 is merged.** Next: **#153 → #154**.
2. **#155 and #156 follow #154.** #155 supplies the corrected non-streaming encoder
   reference; #156 supplies the new decoder. They are separate branches stacked on
   #154, not evidence that either one already includes the other.
3. polytope-mars **#124** (polygon requests) and **#125** (label-output tests) target
   develop. #125's label-output checks need covjsonkit #132/#153/#154 and also work
   with #156; tests skip when the installed encoder lacks label support.
4. Streaming spec alignment and area MultiPointSeries integrate against those
   foundations. The old #149/#122 experiments are not the merge-ready final stack.

All integration PRs target **develop**. Releases, version numbers and deployment
dates are separate decisions.

## 1. CoverageJSON spec layout — breaking

**Where/state:** covjsonkit #135/#137, merged to develop. Streaming spec-mode
alignment is in progress (§8).

| Old layout | Spec layout |
|---|---|
| latitude / longitude / levelist axes | x / y / z |
| composite tuples [lat, lon(, level)] | [lon, lat(, level)], coordinates ["x","y"(,"z")] |
| mixed grid-axis order | t, z when present, y, x |
| one combined reference entry | separate CRS84 x/y, TemporalRS t, optional VerticalCRS z |
| one-value 1-D range | shape [] and axisNames [] where the range is scalar |
| mixed date strings | ISO 8601 UTC timestamps ending in Z |

Trajectory tuples use `[t, lon, lat(, level)]`. MultiPointSeries ranges remain
explicitly two-dimensional, including a 1 × 1 series.

## 2. Valid time, run time and anoffset

**Where/state:** covjsonkit #133 merged; hindcast fix #153 open. Streaming alignment
is still in progress.

- Domain `t` is **valid time**, not the forecast reference time.
- For classes `ce`, `ef`, `gf`, valid time is **reference + step − anoffset**.
  The normalized offset is retained in `mars:metadata.anoffset`. Other classes
  are not shifted by this rule.
- `mars:metadata["Forecast date"]` is the **run time**. Step-based coverages
  spanning several dates omit it rather than report one arbitrary date.
- #153 fixes non-EFAS hindcasts, for example `stream=enfh`, in
  `from_polytope_reforecast`: Forecast date is **hdate + time**, and each run gets
  its own coverage. EFAS/EFCL behavior is unchanged by that split. This is not a
  claim that every service's non-CE hindcast route already uses that path.

**Missing data (#154/#155, open):** keep a requested cell with null values when
other cells have data. #155 distinguishes such cells from an entirely absent
field/instant/parameter, prunes wholly absent fields and unused parameters, and
returns an empty collection when nothing is available. Bitmap-missing values
are JSON `null`. Do not assume an absent field is a fabricated all-null field;
area-series handling is described separately in §10.

## 3. MultiPointSeries timeseries — breaking

**Where/state:** covjsonkit #132 merged. Requested-point mappings and same-cell
request counting arrive with #154 (§4). See [multipointseries.md](multipointseries.md).

| Request | Output |
|---|---|
| One requested point | PointSeries; existing per-level splitting retained |
| Several selected spatial cells | One MultiPointSeries coverage per member/run |
| Several requests on one cell, with #154 | MultiPointSeries with one unique cell plus a request mapping |

An API caller can force MPS even for one point:

```python
Covjsonkit().encode("CoverageCollection", domaintype="multipointseries")
```

This is an **encoder option, not a request JSON key**. A MultiPointSeries has
only `t` and `composite` axes. Points are sorted by **latitude, then longitude**;
composite tuples are `[lon, lat]`. All levels are in the **same coverage**,
point-major then level, as `[lon, lat, level]`. Ranges have
`axisNames: ["t","composite"]`, shape `[n_times, n_points × n_levels]`
(`n_levels = 1` without z). Values are time-major. Match request identities with
the mapping below, not the sorted composite order.

## 4. Labels and requested-point identity

**Where/state:** polytope-mars #105 merged; covjsonkit #154 and polytope-mars #125
open. **The MPS mapping is implemented in #154 and pending owner review.** Its
placement/shape is provisionally accepted for integration, not a finalized public
schema. See [LABELS_GUIDE.md](LABELS_GUIDE.md) and [LABELS_INTERFACE.md](LABELS_INTERFACE.md).

```json
{"feature": {"type": "timeseries", "points": [[50.74, 7.11], [51.45, -0.98]],
             "labels": ["bonn", "reading"], "time_axis": "step"}}
```

Labels are optional unique strings or integers (not booleans), one per point or
polygon, in request order. Supported features: timeseries, position, verticalprofile
and polygon. Unsupported features reject labels.

- PointSeries, position/profile and MultiPoint polygon coverages carry an optional
  `mars:metadata.label`. Polygons produce separate coverages per polygon; overlap
  cells belong to each polygon, with or without labels.
- Duplicate requested points keep separate identities, even if they snap to one
  cell. Missing cells retain null values. Point-result order is request order.
- MPS stores each cell once. Its **coverage-level** extension members, beside
  `mars:metadata`, `domain` and `ranges`, are:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

Indices are zero-based positions in `domain.axes.composite.values`, one entry
per requested point, in request order. With z, each entry lists **all** that
point's level positions in composite order:

```json
{"mars:pointCompositeIndices": [[2, 3], [0, 1], [0, 1]],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

Indexed requests without labels still get indices; `mars:pointLabels` is omitted.
Trees without tags get neither member. A missing value does not require a special
mapping sentinel: its known cell remains in the composite with null ranges.

Both decoder layouts in #156 expand mappings into request-order `points`, including
duplicates. Default xarray adds a label coordinate; legacy PointSeries datasets
keep their own label attribute, while legacy mapped MPS has a label coordinate.

## 5. Bounding boxes — breaking request validation

**Where/state:** polytope-mars #108 merged. See [bbox_convention.md](bbox_convention.md).

Corners are **south-west, then north-east**, in the order of `axes` (default
latitude, longitude):

```json
{"feature": {"type": "boundingbox", "points": [[-21, 176], [-12, -178]]}}
```

- South must not exceed north; latitudes must be within −90…90.
- Longitudes run eastward from west to east. Signed **170 → −170 crosses the
  antimeridian** and is split internally. Wrapped 350 → 10 is normalized to a
  prime-meridian crossing; it is not the complementary span. Signed/wrapped
  equivalents such as −10 and 350 are accepted.
- The same longitude in different notation is zero width; a full circle uses
  east = west + 360.
- **North-first boxes are rejected**, not silently reordered. This validation
  also applies when the output uses the legacy layout.

Exact boundary inclusion remains undocumented; do not infer an edge policy from
these format examples. Polygon longitude/antimeridian limitations are not fixed
merely by adopting the bounding-box rules.

## 6. Polygon holes and ring validation

**Where/state:** polytope-mars #124 open. Coordinates follow `axes` (default
`[lat, lon]`). Structure, not an ambiguous depth label, determines the request:

| Structure | Actual list depth | Meaning | Labels |
|---|---|---|---|
| List of points: ring | 2 | One filled polygon | one |
| List of rings: [ring, ring, …] | 3 | Separate filled polygons; not holes | one per ring |
| List of polygons: [[outer, hole, …], [outer], …] | 4 | Each polygon has one outer ring and optional holes | one per polygon |
| Deeper nesting or mixed/ragged forms | ≥5 / invalid | rejected | — |

A single polygon with a hole is `shape: [[outer, hole]]`, **not depth 5**.
A ring is a list of coordinate pairs. The old guide's depth-4 rejection row was
incorrect: it described this same newly supported structure.

Example for #124, one polygon with an outer ring and one hole (default lat/lon):

```json
{"feature": {"type": "polygon", "shape": [[
  [[50, 7], [50, 8], [51, 8], [51, 7]],
  [[50.2, 7.2], [50.8, 7.2], [50.8, 7.8], [50.2, 7.8]]
]], "labels": ["bonn-area"]}}
```

- Rings need at least three distinct vertices and finite numeric coordinate pairs.
  Closing the ring by repeating the first vertex is optional.
- A polygon **with holes** requires an anticlockwise outer and clockwise holes
  in `(longitude, latitude)`, respecting the configured axes. Rings are not silently
  reversed. A polygon without holes remains direction-free, including `[outer]`.
- **Addition beyond the old guide:** holes must lie within their outer polygon;
  a hole extending outside is rejected.
- All rings of a polygon share one label/identity. Vertex limits count all rings,
  including optional repeated closing vertices supplied in the request.
- General topology validation, such as every self-crossing or overlapping-hole
  case, and exact boundary inclusion are not promised by this change.

## 7. Inclusive step ranges

**Where/state:** polytope-mars #102, merged and released. A step range with
`start: 0, end: 24` includes step 24.

## 8. Streaming and the layout transition

**Where/state:** the streaming engine is merged (covjsonkit #140; polytope-mars
#118/#123). polytope-mars #126 is open for per-point tags in the block interface,
without an output change. Full spec alignment/layout selection is in progress;
do not assume develop streaming already emits the new non-streaming layout.

Planned **server configuration**, not a request key:

```yaml
encoders:
  covjson:
    layout: spec  # legacy | spec; default spec
```

`spec` selects the new CoverageJSON contract. `legacy` preserves the existing
streaming layout for migration; it does not restore old request validation.
Legacy is intended to remain for **one release, pending confirmation** of the
retention window. Availability of the option follows the streaming implementation.

**Tensogram is unaffected by the CovJSON layout option and area-MPS grouping.**
Request-side geometry/validation rules still apply whichever output format is
selected. No new Tensogram schema or label-output promise is made here.

Streaming processes blocks to control large-area memory use. Point/series buffering
and any temporary-disk requirements must be checked against the deployment's limits;
this guide makes no unmeasured speed or fixed-memory guarantee.

## 9. Canonical xarray and FieldList APIs — breaking

**Where/state:** covjsonkit #156 open, superseding #148, stacked on #154. The
`legacy=True` keyword and new default below require that refactor; develop without
it still uses the old default and may not accept that keyword. See
[xarray_refactor_design.md](xarray_refactor_design.md).

```python
decoded = Covjsonkit().decode(covjson)
ds = decoded.to_xarray()  # one canonical Dataset, except trajectory
ds = decoded.to_xarray(time_dims="valid_time")
old = decoded.to_xarray(legacy=True)
fields = decoded.to_field_dicts()
fieldlist = decoded.to_fieldlist()  # needs covjsonkit[earthkit]
```

- Default time dimensions are `forecast_reference_time` + `step`, with singleton
  runs/steps squeezed to scalar coordinates. `valid_time` is also present.
- An unknown run time, including `class=ce, stream=efcl`, makes `auto` fall back
  to a `valid_time` dimension. That dimension is never squeezed. Forcing
  `time_dims="forecast"` with unknown run time raises.
- Explicit lists `["forecast_reference_time","step"]` (either order) and
  `["valid_time"]` are accepted. Step is **valid − run**, including anoffset.
- Ensemble data has `number` (dimension for several members, scalar for one);
  non-ensemble data has none. Ensemble means several members, type pf/cf, or a
  non-zero member. Surface data has no `levelist`; otherwise levels come from
  domain z, not metadata, and are scalar or dimensional by count.
- Dimension order is time, number, levelist, points (or latitude/longitude for
  grids). Points are never squeezed. A typical two-step, two-member request gives
  `(step, number, points)` with a scalar run coordinate.
- A **logical requested point**, not necessarily a unique physical cell, occupies
  one points slot shared across levels, times and members. MPS mappings expand
  request order and duplicates. Labels are typed coordinates, so 0 and "0" stay
  distinct. MultiPoint polygons add `area_id` and retain overlap duplicates.
- Sparse runs leave NaN holes. Colliding values from different known runs work in
  forecast layout but raise in valid-time layout. Genuine unmapped MPS duplicates
  raise. Unlabelled PointSeries/profile and identical unlabelled polygon requests
  follow the old nth-occurrence convention: their JSON alone cannot distinguish
  requests from malformed repeated data. That boundary remains a review question.
- Field methods keep one field per parameter/run/valid time/member/level; runs
  are never merged there. Labels do not survive into a FieldList. Wrapping a sparse
  Dataset through earthkit may add all-NaN padding fields for its run × step grid.
- `legacy=True` means the **#154 mapping-aware legacy output**, not pre-labels
  released output. It retains MPS mapping expansion; snapshots cover both the
  original decoder layouts and labelled/mapped outputs.
- Trajectory keeps its old xarray layout; its field methods raise NotImplementedError.

Known limitations: earthkit-data 1.3.1's Dataset wrapper loses non-pressure/model/
surface level *types* (hl/pt/pv/sol); direct covjsonkit `to_fieldlist()` preserves
them. The pre-existing standalone Coverage top-level-only domainType wrapping issue
is not fixed. The lifetime of the legacy decoder API is a release-policy decision.

## 10. Area MultiPointSeries — breaking, in progress

**Where/state:** area integration is in progress, not merged. Earlier experiment
PRs covjsonkit #149 / polytope-mars #122 are references, not a finalized deployment
contract. This section is the target to verify in that integration.

For supported area features with CovJSON output, aggregate steps onto `t` of one
MultiPointSeries coverage per **run, member and polygon/area** instead of one
MultiPoint coverage per step. **Coverage order is run → member → polygon
(decided)**. Each polygon keeps its own cells/identity; overlaps are not deduplicated
across polygons. Timeseries/position/profile/trajectory selection is unchanged.
Tensogram keeps its existing grouping.

Use `t` + composite, `[lon, lat(, level)]`, and ranges shaped
`[n_times, n_points × n_levels]`. The area-series design is **level-major**, unlike
the point-major timeseries MPS (§3). Step-varying metadata is read from t/ranges,
not one scalar metadata step.

The experiments retain planned missing-step rows as null and omit empty runs.
Confirm missing-field/time rules, polygon labels and decoder area identity in the
final area PR. The current #156 decoder treats MPS as point data and supplies no
area_id merely because an MPS originated from an area. Area MPS also uses the
timeseries decoder, so former MultiPoint GeoTIFF conversion is not available.
These changes do not enable otherwise unsupported Frame/shapefile service adapters.

## Unreleased migration notes

- Update raw CoverageJSON readers for x/y/z names, longitude-first composites,
  split references, ISO Z times and scalar ranges (§1).
- Read valid times from t; retain run identity separately. Recheck anoffset and
  non-EFAS hindcast coverage counts/references (§2).
- Do not assume one timeseries coverage per point or per level. Read the shared
  composite/ranges and, once available, the request mapping (§§3–4).
- Expect duplicate requested identities, null cells and request order; label keys
  appear only when supplied. #155 also changes wholly absent results to empty
  collections and prunes unused field metadata/parameters.
- **#108 rejects north-first bounding boxes.** Send SW then NE in axes order;
  west > east is a crossing, not a request for the complementary longitude span.
- #124 adds hole nesting, winding/containment and malformed-ring validation.
  Existing filled-ring requests stay direction-free; a second depth-3 ring is
  still a separate filled polygon, not a hole.
- #156 changes the default xarray return type/dimension names. Request legacy
  explicitly during migration, or adapt to the canonical Dataset/time_dims API.
  Decoder subclasses implement `_to_xarray_legacy` rather than only `to_xarray`.
- The planned server default is `layout: spec`; plan client migration before
  deployment. Legacy retention is one release **pending confirmation**. It is a
  server setting, separate from the Python decoder's legacy flag.
- Area MPS will change coverage count/order and GeoTIFF availability (§10); it is
  not yet merged. No release date or version is promised by this guide.

# Changes in polytope-mars and covjsonkit

Status: **10 December 2026**. covjsonkit PRs #153–#157 and #162 and polytope-mars
#130 were merged to `develop` on 10 December. This guide also includes the approved
single-integer point mapping update (§4).
**Merged to develop does not mean released or deployed.** No new covjsonkit version has
been released with these changes (`develop` still reports 0.2.28; polytope-mars `develop`
expects covjsonkit ≥ 0.2.29). Check the table before relying on a feature in a
package or service.

Companion documents: [LABELS_GUIDE.md](LABELS_GUIDE.md) (labels, for users),
[LABELS_INTERFACE.md](LABELS_INTERFACE.md) (labels, for producers),
[multipointseries.md](multipointseries.md), [multipointseries-labels.md](multipointseries-labels.md),
[xarray_refactor_design.md](xarray_refactor_design.md),
[bbox_convention.md](bbox_convention.md), [TIMESERIES_LABELS.md](TIMESERIES_LABELS.md).

## Availability

Section numbers are kept from the earlier version of this guide so that existing
references stay valid. Sections 6 and 10 are **not part of this release** (see
[Not included](#not-included)).

| Section | Change | Where | State |
|---|---|---|---|
| 1 | CoverageJSON spec layout | covjsonkit #135, #137 | merged to develop |
| 2 | Valid time, anoffset; hindcast Forecast date | covjsonkit #133, #153 | merged to develop |
| 3 | MultiPointSeries for timeseries | covjsonkit #132 | merged to develop |
| 4 | Labels (point features) and requested-point identity | [polytope-mars #105](https://github.com/ecmwf/polytope-mars/pull/105), [#125](https://github.com/ecmwf/polytope-mars/pull/125); covjsonkit #154 | merged to develop |
| 1–4 | Shared encoder fixes (nulls, absent fields, later-date points) | covjsonkit #155 | merged to develop |
| 5 | Bounding boxes | [polytope-mars #108](https://github.com/ecmwf/polytope-mars/pull/108) | merged to develop |
| 7 | Inclusive step-range end | [polytope-mars #102](https://github.com/ecmwf/polytope-mars/pull/102) | merged and released |
| 8 | Streaming encoder, spec and legacy layout | covjsonkit #140, #162; polytope-mars [#118](https://github.com/ecmwf/polytope-mars/pull/118), [#123](https://github.com/ecmwf/polytope-mars/pull/123), [#126](https://github.com/ecmwf/polytope-mars/pull/126) | merged to develop |
| 8 | Layout selection in polytope-mars (`encoders.covjson.layout`, request key `layout`) | polytope-mars #130 | merged to develop |
| 9 | Canonical xarray and FieldList APIs | covjsonkit #156, superseding #148 | merged to develop |

The names above identify GitHub PRs in `ecmwf/covjsonkit` or `ecmwf/polytope-mars`.
Superseded PRs remain historical references, not extra prerequisites. #154 supersedes
covjsonkit #121; #156 supersedes #148.

### Not included

Polygon holes and ring validation ("section 6", polytope-mars #124), polygon/area
labels, and MultiPointSeries for area features ("section 10", covjsonkit #159) are
**not planned for this release**. Area features keep
producing MultiPoint output, one coverage per run/step/member, without labels; a
`labels` key on a polygon, bounding box, circle, frame, shapefile or trajectory
request is rejected by polytope-mars.

## Prerequisites

- **Labels and request identities need per-point tags from polytope-python.** covjsonkit
  reads `tags_of_point(i)` and `point_count` of bulk nodes (and per-value tag tables of
  compressed longitude leaves), which polytope-python releases newer than 2.1.21 provide.
  Polytope-python 2.1.21 bulk nodes expose `point_count` and `point_tags` but no
  `tags_of_point`; covjsonkit reads `point_tags` as a fallback, so bulk-node tags still
  work there. What 2.1.21 cannot give are the per-value tag tables of ordinary compressed
  longitude leaves: those leaves keep the node-wide tags, which cannot say which requested
  point a cell belongs to (see [LABELS_INTERFACE.md](LABELS_INTERFACE.md)). Trees without
  any tags give cell-based output, as before. covjsonkit does not install polytope-python
  for you (`polytope-python` is only in its `tests` extra).
- **The polytope-mars streaming path needs polytope with ecmwf/polytope PR #565**
  (`prepare`, `get_iter`, `prune(select=)`, `BulkMergedTensorIndexNode`). polytope-mars'
  own documentation (`docs/user_guide/streaming.md`) names polytope-python ≥ 2.1.23 as
  the first release with it, and covjsonkit ≥ 0.2.29, which is **not yet released**.
  Until a covjsonkit release exists, install covjsonkit from `develop`.

## Known issues and open items

All integration PRs target **develop**. Releases, version numbers and deployment
dates are separate decisions.

| Open item | State |
|---|---|
| covjsonkit release | no version published with the changes above |
| `from_polytope_step` | the step walker supports only the compressed-date layout (all dates one axis, every spatial leaf shared by all of them) |
| Grid, legacy decoder (`to_xarray(legacy=True)`) | takes the time steps from the first coverage, so the Grid encoder keeps every requested step (see "Encoder fixes"); the default decoder reads each coverage's own times |
| Labels in streamed output | only in the spec layout; the legacy layout does not write them |
| Unlabelled repeated requests in xarray | the nth-occurrence convention stays a review question (§9) |
| Retention of `to_xarray(legacy=True)` | release-policy decision, not made yet |

## 1. CoverageJSON spec layout — breaking

**Where/state:** covjsonkit #135/#137, merged to develop. The non-streaming encoders
(`from_polytope*`) always write the spec layout; the streaming encoder writes either
layout (§8). The decoders in covjsonkit read both layouts: `to_xarray()` auto-detects
the document layout (`legacy=None`); see §9 for explicit overrides. A client that
reads the JSON directly must be updated for the spec layout.

| | Before (legacy layout, 0.2.26) | After (spec layout) |
|---|---|---|
| Spatial axis names | `latitude`, `longitude`, `levelist` | `x` (longitude), `y` (latitude), `z` (level) |
| Point list (`composite`) for areas | `[lat, lon]` or `[lat, lon, level]` | `[lon, lat]` or `[lon, lat, level]`, coordinates `["x","y"(,"z")]` |
| Trajectory tuples | `[t, lat, lon(, level)]` | `[t, lon, lat(, level)]` |
| Grid axes | mixed order | `t`, `z` when present, `y`, `x` |
| Referencing | one combined entry | CRS84 for `["x","y"]`, TemporalRS for `["t"]`, VerticalCRS for `["z"]` |
| Single-valued range | shape `[1]` | 0D array: `shape: []`, `axisNames: []` |
| Timestamps | mixed formats | ISO 8601 UTC ending in `Z` |

MultiPointSeries ranges remain explicitly two-dimensional, including a 1 × 1 series.

**Before (PointSeries domain):**

```json
{"axes": {"latitude": {"values": [50.74]}, "longitude": {"values": [7.11]},
          "levelist": {"values": [0]}, "t": {"values": ["2026-05-30T06:00:00"]}}}
```

**After:**

```json
{"axes": {"x": {"values": [7.11]}, "y": {"values": [50.74]},
          "t": {"values": ["2026-05-30T06:00:00Z", "2026-05-30T12:00:00Z"]}}}
```

## 2. Valid time, run time and anoffset

**Where/state:** covjsonkit #133 and #153, merged to develop.

- **Domain `t` is the valid time**: reference time + step, not the forecast reference
  time.
- **anoffset:** for classes `ce`, `ef`, `gf` the valid time is **reference + step −
  anoffset**. The normalized offset is kept in `mars:metadata.anoffset`. Other classes
  are not shifted by this rule.
- **`mars:metadata["Forecast date"]` is the run time.** Step-based coverages
  (Climate DT, `class=ng`) spanning several dates have no "Forecast date" at all, rather
  than one arbitrary date.
- **Hindcast "Forecast date" fix (#153, an output change).** For hindcasts that are
  not EFAS (for example `stream=enfh`), "Forecast date" used to be the bare `hdate`,
  while `hdate` and `time` are removed from the metadata, so the real run time was lost.
  In `from_polytope_reforecast` it is now **hdate + time**, the rule the other
  reforecast paths use, and **each run (hdate + time) is its own coverage**. EFAS/EFCL
  output is unchanged. Clients that read "Forecast date" or count the coverages of a
  non-EFAS hindcast see different values.
- **Not changed:** the plain `from_polytope(..., date_key="hdate")` path still reports
  the `hdate` as "Forecast date". This guide does not claim that every service's
  non-CE hindcast route uses `from_polytope_reforecast`.

Missing data is described in [Encoder fixes shared by all features](#encoder-fixes-shared-by-all-features-155).

## 3. MultiPointSeries for timeseries — breaking

**Where/state:** covjsonkit #132 merged to develop. Requested-point mappings and
same-cell request counting are in #154 (§4). See [multipointseries.md](multipointseries.md).

| Request | Before | After |
|---|---|---|
| timeseries, 1 point | PointSeries, 1 coverage | unchanged (existing per-level splitting kept) |
| timeseries, N cells | N PointSeries coverages per member/run | **1 MultiPointSeries** coverage per member/run |
| several requests on one cell | merged into one result | one MultiPointSeries with a one-cell composite plus a request mapping (#154) |

An API caller can force MultiPointSeries even for one point:

```python
Covjsonkit().encode("CoverageCollection", domaintype="multipointseries")
```

This is an **encoder option, not a request JSON key**. A MultiPointSeries coverage has
only `t` and `composite` axes:

```json
{"domain": {"type": "Domain", "domainType": "MultiPointSeries", "axes": {
  "t": {"values": ["2026-05-30T06:00:00Z", "2026-05-30T12:00:00Z"]},
  "composite": {"dataType": "tuple", "coordinates": ["x", "y"],
                "values": [[7.11, 50.74], [-0.98, 51.45]]}}}}
```

- **Range:** `axisNames ["t","composite"]`, shape `[n_times, n_points × n_levels]`
  (`n_levels = 1` without z). Values are time-major.
- **Levels** are in the **same** coverage, point-major then level, as
  `[lon, lat, level]`. PointSeries keeps one coverage per level.
- **Point order:** points are sorted by latitude, then longitude, **not** request
  order. Use the request mapping of §4, not the composite order, to match request
  identities.
- **xarray:** `to_xarray()` gives one Dataset (§9). `to_xarray(legacy=True)`
  gives dims `(t, points)`, or `(t, points, levelist)` with levels; several members
  or runs give a list with one Dataset per coverage.

## 4. Labels and requested-point identity

**Where/state:** polytope-mars #105 (request validation and tags), covjsonkit #154
(encoders, decoders) and polytope-mars #125 (tests) are merged to develop. The full
user guide is [LABELS_GUIDE.md](LABELS_GUIDE.md); the producer interface is
[LABELS_INTERFACE.md](LABELS_INTERFACE.md). Prerequisites: see above.

**Old request (no labels):**

```json
{"feature": {"type": "timeseries", "points": [[50.74, 7.11], [51.45, -0.98]],
             "time_axis": "step"}}
```

**New request (with labels):**

```json
{"feature": {"type": "timeseries", "points": [[50.74, 7.11], [51.45, -0.98]],
             "labels": ["bonn", "reading"], "time_axis": "step"}}
```

Everything outside `feature` is unchanged. Labels are optional; without them the
request and, apart from the table below, the output look as before.

- **Rules:** one label per point, in the same order as `points`. Labels are unique
  strings or whole numbers (including 0), not booleans, decimals, `null` or nested
  values. Two requests may share a location if their labels differ.
- **Output:** `mars:metadata.label` on a PointSeries, position or profile coverage; for
  MultiPointSeries the coverage-level mapping below. The `label` key appears only when
  labels were sent.
- **Which features accept labels:**

| Feature | Labels | Output type | Coverages |
|---|---|---|---|
| timeseries, 1 point | yes | PointSeries | 1 per member/run (per level) |
| timeseries, N points | yes, one per point | MultiPointSeries plus request mapping | 1 per member/run |
| position | yes, one per point | PointSeries | one per requested point |
| verticalprofile | yes, one per point | VerticalProfile | one per requested point (per member/run/step) |
| polygon, boundingbox, circle, frame, shapefile | **no, rejected** | MultiPoint | one per member/run/step |
| trajectory | **no, rejected** | Trajectory | – |

A `labels` key on a feature that does not accept labels raises `ValueError: labels are
not supported for <type> features`. Duplicate requested points keep separate
identities even if they snap to one cell.

These changes apply to every point-feature request, labels or not (#154):

| | Before | After |
|---|---|---|
| Two points in one grid cell | merged into one result | one result per requested point |
| Point with no data | left out | kept with `null` values |
| Result order (point features) | data-tree order | request order |

MultiPointSeries stores each cell once, so identities go in a mapping. Its
**coverage-level** extension members, beside `mars:metadata`, `domain` and `ranges`, are:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

Each entry is one zero-based **horizontal location index**, in request order (here
two requests share location 0), whether or not the composite includes z. Without z
it is exactly the position in `domain.axes.composite.values`, unchanged.

With z, the mapping is still `[1, 0, 0]`. All locations have the same ordered levels,
consecutive within each location (point-major). Recover a composite entry using:

```python
composite_index = point_index * n_levels + level_position
```

`level_position` is zero-based in the z-value order of the first location's composite
entries; there is no separate z axis in MultiPointSeries. Null values do not remove
entries or change this order. For two levels, horizontal index 1 selects composite
entries 2 and 3.

Indexed requests without labels still get indices; `mars:pointLabels` is omitted.
Trees without tags get neither member. A point without data stays in the composite with
null ranges. This single-integer mapping was approved by Adam Warde.

**Reading labels in Python.** The default decoder (#156) returns one Dataset with a
`label` coordinate on request-order `points`:

```python
ds = Covjsonkit().decode(covjson).to_xarray()
for label, value in zip(ds.label.values, ds["dis06"].isel(step=0).values):
    print(label, value)
```

Data variables are named by parameter short name (`dis06` for `param` 240023 here), not
by parameter number; `list(ds.data_vars)` lists them. This selects the first `step` of a
run with several steps. With one step, `step` is a scalar coordinate: drop
`.isel(step=0)`. With `time_dims="valid_time"` select `.isel(valid_time=0)`.

With `legacy=True` the result is one Dataset with a `label` coordinate on `points`, and
each variable has shape `(t, points)`, so take a point's time series across the columns:

```python
ds = Covjsonkit().decode(covjson).to_xarray(legacy=True)
for label, series in zip(ds.label.values, ds["dis06"].values.T):
    print(label, series)
```

A single-point request is a PointSeries there: one Dataset whose label is
`ds.attrs["label"]`.

**Errors from polytope-mars:** `Number of labels (X) must match number of points (Y)`,
`<feature> labels must be unique, duplicated: [...]`, `<feature> labels must be strings
or integers`, `<feature> labels must be a list`, `labels are not supported for <type>
features`. A tag/point count mismatch in covjsonkit raises `ValueError`.

**Limitations.** Labels reach streamed CoverageJSON only with the spec layout (§8).
External trees that lost their tags upstream cannot reconstruct identities. Labels do
not survive into a FieldList.

## Encoder fixes shared by all features (#155)

**Where/state:** covjsonkit #155, merged to develop. The streaming encoder's behaviour
is the reference; the non-streaming encoders now agree with it. User-visible changes:

- **NaN is written as `null`.** Bitmap-missing values are JSON `null`, so output is valid
  JSON.
- **A point or cell without data is kept.** When other cells of the run have data, a
  requested point keeps its place, label and mapping, with null values. Area output
  (MultiPoint) keeps cells without data as `null`; before, such cells were dropped.
- **Absent ranges are omitted.** A parameter with no data in a coverage (for point
  features: in none of the coverages of the same run) has no range there, and `parameters` lists
  only the parameters some coverage holds. The decoders
  read an absent range as NaN, including when the first coverage lacks it. A field that is
  present but bitmap-missing everywhere stays as a range of nulls: NaN is not absence.
- **Absent instants are dropped** from `t` when no point has data at that time, and a run
  or date with no data at all has no coverage. **Grid keeps every requested step** (as
  null rows), because the legacy Grid decoder takes the time steps from the first coverage.
- **Empty collections.** When nothing at all is available the result is a collection with
  `"coverages": []` and `"parameters": {}`, not an error.
- **Later-date points are kept.** A requested point that first appears at a later date,
  hdate or month keeps its identity (null at the earlier ones). A timeseries becomes a
  MultiPointSeries as soon as more than one point was requested over all dates.
- **Values stay aligned.** MultiPointSeries runs that share a valid time are aligned by
  run reference, and a missing field no longer shifts the values of the others (a
  bounding box with a missing field keeps its values aligned).

## 5. Bounding boxes — breaking request validation

**Where/state:** polytope-mars #108, merged to develop. See [bbox_convention.md](bbox_convention.md).

Corners are **south-west, then north-east**, in the order of `axes` (default latitude,
longitude):

```json
{"feature": {"type": "boundingbox", "points": [[-21, 176], [-12, -178]]}}
```

- South must not exceed north; latitudes must be within −90…90. Otherwise the request
  is rejected.
- Longitude runs **eastward from west to east**:
  - Signed **170 → −170 crosses the antimeridian** and is split into two boxes
    internally. For example Fiji above is a 6° box, not the rest of the world.
  - A wrapped 350 → 10 is normalized to a prime-meridian crossing, not the
    complementary span. Signed/wrapped equivalents such as −10 and 350 are accepted.
  - A prime-meridian crossing (west −5, east 5) is one ordinary box.
  - The same longitude in different notation is zero width; a full circle needs
    east = west + 360.
- **North-first boxes are rejected**, not silently reordered. This validation also applies
  when the output uses the legacy layout.
- **Before:** a wrapped box such as `[[1, 359.9], [-1, 0.1]]` selected the complement of
  the intended strip: the exploratory proposal behind this change measured about 143,000
  points instead of 84 on O1280. That is a historical figure from the proposal, not a
  property of any current deployment; [bbox_convention.md](bbox_convention.md) does not
  repeat it.

How the convention compares with common ones:

| Convention | Box format | Antimeridian crossing |
|---|---|---|
| polytope-mars, default axes | `[[south, west], [north, east]]` | west > east crosses |
| GeoJSON (RFC 7946 §5) | flat `[west, south, east, north]`, longitude first | west > east crosses |
| OGC API (Features/Coverages) `bbox` | four numbers in CRS axis order; WGS84 default `west,south,east,north` | west > east crosses |
| WMS 1.3.0 `BBOX` | axis order per CRS; EPSG:4326 is `south,west,north,east`, the numbers of the two corners | – |
| WKT `POLYGON((...))` | vertex list in `x,y` = lon,lat | edge interpretation left open |

- The eastward-sweep rule is the GeoJSON/OGC API convention. RFC 7946's example is the
  Fiji archipelago: bbox `[177, -20, -178, -16]` covers 5° of longitude across the
  antimeridian, while the complementary `[-178, -20, 177, -16]` covers 355°.
- GeoJSON §3.1.9 cuts geometries at the antimeridian, as the box is split here.
- Deliberate differences from GeoJSON: two corner *points* in `axes` order instead of a
  flat longitude-first array, and wrapped longitudes (`350` = `-10`) are accepted.

**Limitations.** Exact inclusion of grid points on the box edge is not documented; do
not infer an edge policy from these examples. Polygon longitude/antimeridian limitations
are not fixed by the bounding-box rules.

## 7. Inclusive step ranges

**Where/state:** polytope-mars #102, merged and released. A step range with
`start: 0, end: 24` includes step 24.

## 8. Streaming and layout selection

**Where/state:** the streaming engine and layout selection are merged to develop:
covjsonkit #140 and #162; polytope-mars #118, #123, #126 and #130.

`covjsonkit.stream.CovjsonStreamEncoder` writes a CoverageJSON document in pieces from a
block stream, so large requests are not built as one Python object. It supports both
layouts:

- **`layout="legacy"`** (the library default) writes the covjsonkit 0.2.26 output.
- **`layout="spec"`** writes longitude-first x/y/(z) coordinates, split reference
  systems and spec ranges. The producer supplies ISO UTC valid times and `header.include_z`;
  this writer does not compute forecast times.

In the spec layout:

- **Area features** (bounding box, circle, frame, polygon) stream as `MultiPoint`, one
  coverage per group, as the non-streaming area encoders write them, **without labels**.
  Shapefile headers are not supported by the stream encoder.
- **Point features** are buffered and written at the end: MultiPointSeries for timeseries
  (unique cells, point-major levels, `mars:pointCompositeIndices` and optional
  `mars:pointLabels`), PointSeries/position/profile with request-order tags and typed
  labels. The optional `max_point_buffer_bytes` setting refuses oversize point buffers; it
  is unset (unlimited) by default and does not cap the producer's whole-tree extraction.
- Missing values (NaN) are written as `null`, and the behaviour of the encoder fixes in the
  section above applies.

**Layout selection in polytope-mars (#130, merged to develop).** A server option and
a per-request key:

```yaml
encoders:
  covjson:
    layout: legacy  # legacy | spec; default legacy
```

```json
{"feature": {"type": "boundingbox", "points": [[-21, 176], [-12, -178]], "layout": "spec"}}
```

`layout` in the feature dictionary is `"spec"` or `"legacy"`; when omitted the server
default applies. **Legacy is the default** and is the old 0.2.26 output. It preserves
the existing streaming layout for migration; it does not restore old request validation.
The server layout setting is separate from the Python decoder's `legacy` flag (§9).
**Tensogram output is unaffected** by the layout. Request-side rules (bounding-box
validation, label rejection) apply whichever output format is selected.

**Memory.** Streaming bounds the array text of the streamed area domains to fragments of
at most `max_fragment_bytes` (8 MiB by default); covjsonkit's `tests/test_stream_memory.py`
checks that 5 million points of streamed output (over 300 MB of JSON) grow peak RSS by
less than 100 MB. polytope-mars' `docs/design/measurements.md` measures the whole
pipeline on one request (EFAS Danube bounding box, 634,550 points × 10 steps = 6.3
million values, 10 coverages, 337 MiB of CoverageJSON; AMD Ryzen 9 7950X, fake gribjump,
output discarded; the layout used is not stated there):

| Path | Memory budget | Peak RSS growth | Output |
|---|---|---:|---:|
| streaming | 200 MB | 124 MB | 337 MiB |
| streaming | none | 86 MB | 337 MiB |
| streaming | 20 MB | refused (one field needs about 45 MB) | - |

An earlier measurement of the same request (163 MB with a 200 MB budget, 123 MB with a
20 MB budget) came from an implementation that cut a field into latitude bands when the
budget was too small for it. That is no longer how it works: a field is never split, and
a budget that cannot hold one field refuses the request. For comparison, the buffered
path (`extract()` + `json.dumps`) grew by 2,050 MB, and the pre-streaming release
(polytope 2.1.20, covjsonkit 0.2.26) by 5,242 MB.

Point features and the structural fragments of a coverage are not covered by the
fragment limit, and no wall-clock or fixed-memory guarantee is made for deployments.

## 9. Canonical xarray and FieldList APIs — breaking

**Where/state:** covjsonkit #156 (supersedes #148), merged to develop and not yet
released. The released 0.2.28 has the old default and does not accept the `legacy=True`
keyword. Design and rules:
[xarray_refactor_design.md](xarray_refactor_design.md).

Before, `to_xarray()` used different dimension names per feature and often returned a
list of Datasets. Now `to_xarray(legacy=None)` (the default) **auto-detects the wire
layout**: legacy documents retain the historical decoder structure; spec documents
use the canonical decoder. With spec input every feature except trajectory returns
**one Dataset** with a shared vocabulary, built for earthkit-data FieldLists.

Detection uses geographic referencing first: exactly `x`/`y` identifies the spec
layout, with time and any vertical coordinate referenced separately. Legacy
referencing combines latitude/longitude/levelist (or x/y/z, sometimes including t).
Without geographic referencing, legacy axis names or range `axisNames` that are
not domain axes select legacy; otherwise spec is assumed. Composite names alone
are not enough: legacy area tuples labelled x/y/z still store latitude first.

`legacy=True` explicitly selects the historical decoder for either wire layout.
`legacy=False` explicitly selects the canonical decoder and requires spec input.
`time_dims` only applies to the canonical path. Empty collections, including
streamed empty documents, return an empty Dataset in every mode.

The following comparison describes **spec input**:

| | Historical (`legacy=True`) | Canonical (default for spec input) |
|---|---|---|
| Return type | Dataset, or a list (per point, per member) | always one Dataset |
| Time | `t`; `datetime`+`t`; `datetimes`+`steps`; `datetime`+`time` | `forecast_reference_time` + `step` (as earthkit-data 1.x); `valid_time` on request or when the run time is unknown |
| Points | size-1 `latitude`/`longitude` dims, or a `points` dim | `points` dim with `latitude`/`longitude` coordinates |
| Ensemble members | a dim, or separate Datasets | `number` dim for several members; scalar for one; none for non-ensemble data |
| Levels | dim, scalar, or per-Dataset | `levelist` dim for several levels; scalar for one; none for surface data |
| Labels | `ds.attrs["label"]`, one Dataset per point | `label` coordinate on `points` |
| Missing combinations | split into separate Datasets | NaN |
| Metadata attrs | copied from the first coverage (wrong `levelist` on multi-level output) | correct per field |

```python
decoded = Covjsonkit().decode(covjson)
ds = decoded.to_xarray()  # auto: historical for legacy input, canonical for spec input
ds = decoded.to_xarray(legacy=False, time_dims="valid_time")  # spec input only
old = decoded.to_xarray(legacy=True)  # historical structure, either wire layout
fields = decoded.to_field_dicts()  # spec input
fieldlist = decoded.to_fieldlist()  # spec input; needs covjsonkit[earthkit]
```

**Before** (`legacy=True`), 2 points, 2 times, 2 ensemble members (MultiPointSeries):

```text
list of 2 Datasets, one per member
  Dimensions: (t: 2, points: 2)
  attrs: number: 0 and number: 1  (only in the attributes)
```

**Now** (default, `time_dims="auto"`): one run, so `forecast_reference_time` is a
scalar coordinate; two steps, so `step` is a dimension:

```text
Dimensions:                  (step: 2, number: 2, points: 2)
Coordinates:
  * step                     (step) timedelta64[ns] 00:00:00 06:00:00
    valid_time               (step) datetime64[ns] 2025-01-01 2025-01-01T06:00:00
  * number                   (number) int64 0 1
    latitude                 (points) float64 48.0 50.0
    longitude                (points) float64 11.0 12.0
    forecast_reference_time  datetime64[ns] 2025-01-01
Data variables:
    2t                       (step, number, points) float64 264.9 274.9 265.9 ... 273.8 264.8 274.8
```

**Now, with `to_xarray(time_dims="valid_time")`:**

```text
Dimensions:                  (valid_time: 2, number: 2, points: 2)
Coordinates:
  * valid_time               (valid_time) datetime64[ns] 2025-01-01 2025-01-01T06:00:00
    forecast_reference_time  (valid_time) datetime64[ns] 2025-01-01 2025-01-01
  * number                   (number) int64 0 1
    latitude                 (points) float64 48.0 50.0
    longitude                (points) float64 11.0 12.0
Data variables:
    2t                       (valid_time, number, points) float64 264.9 274.9 265.9 ... 273.8 264.8 274.8
```

Coverages with a point label add a `label` coordinate on `points` (not in this example).
Dimension order is always the time dims, `number`, `levelist`, then `points` (or
`latitude`, `longitude` for a grid): with several members and levels the default dims are
`(step, number, levelist, points)`; with one member and one level `number` and `levelist`
are scalar coordinates.

**Rules.**

- **Members and levels** are decided by meaning, not by the encoder defaults (encoders
  write `number: 0` and `levelist: 0` even for non-ensemble surface data). Data is an
  **ensemble** when it has several members, MARS `type` pf or cf, or a non-zero member
  number. The level comes only from the domain `z` axis (or the `z` part of a composite),
  never from `mars:metadata.levelist`; `levtype=sfc` gives no `levelist`.
- **Time.** Default (`time_dims="auto"`): `forecast_reference_time` + `step`, with a single
  run and/or step squeezed to a scalar coordinate (earthkit's `squeeze=True`). The
  `valid_time` coordinate (domain `t`, anoffset applied) is always present over the
  remaining time dims. `class=ce, stream=efcl` has **no** run time; every other stream uses
  "Forecast date", and a missing one makes the run time unknown. If the run time is unknown
  for any field, `auto` falls back to a `valid_time` dimension, never squeezed, and
  forcing `time_dims="forecast"` raises `ValueError`. Explicit lists
  `["forecast_reference_time","step"]` (either order) and `["valid_time"]` are accepted;
  anything else raises. `step` is **valid − run**, including anoffset, so it can be negative
  and may differ from the MARS `step`. (earthkit-data 0.x called the option
  `time_dim_mode`.)
- **Sparse runs and collisions.** Where a run lacks a step, the cell is NaN. Two runs that
  give the same parameter, member, level and cells at the same valid time (run 00 step 12
  and run 12 step 0) are fine in the forecast layout, but raise `ValueError` with
  `time_dims="valid_time"`. A run time unknown, or identical run times (a real duplicate),
  raises in every layout, suggesting `to_xarray(legacy=True)`.
- **Points.** One slot on `points` per **logical requested point**, shared across levels,
  times and members, not necessarily a unique physical cell. MultiPointSeries mappings
  expand in request order including duplicates; labels are typed coordinates, so 0 and
  "0" stay distinct. Levels never become extra points. Points are never squeezed. A Grid
  keeps `latitude`/`longitude` as dimensions.
- **Area features (MultiPoint)** keep overlap duplicates: the same latitude/longitude can
  appear in several slots, one per area. There is **no public `area_id`** coordinate or
  column. Internally an area is identified by its label when a coverage has one (for
  example from another producer; polytope-mars rejects labels on area features), else by
  its point set plus the occurrence of that set within the same member, run, valid time and
  levels. This identity does not depend on which parameter ranges a coverage carries.
- **Missing data.** Points with no data and ranges that are absent from a coverage are NaN
  (§ "Encoder fixes").
- **Point identity of coverages.** A point coverage is identified by its `label`, else by
  its points plus the occurrence among identical coverages at the same member, run, valid
  time and level, whatever parameters it carries. A producer that splits one point's data
  across several coverages must give them the same label. See
  [multipointseries-labels.md](multipointseries-labels.md). Unlabelled repeated
  PointSeries/profile coverages and identical unlabelled areas follow this
  nth-occurrence convention because their JSON alone cannot distinguish requests from
  malformed repeated data; that boundary remains a review question. Genuine unmapped
  MultiPointSeries duplicates raise.
- **Fields.** `to_field_dicts()` and `to_fieldlist()` keep one field per parameter, run,
  valid time, member and level, holding all points; runs are never merged there. Field
  dicts carry `valid_datetime` and, when known, `base_datetime`; earthkit derives the step.
  `to_fieldlist()` needs `pip install covjsonkit[earthkit]` (earthkit-data ≥ 1.3) and
  raises an `ImportError` that says so without it.
- **`legacy=True`** means the **#154 mapping-aware legacy output**, not pre-labels
  released output: it keeps the old return types and layouts and expands MultiPointSeries
  mappings. Snapshot tests pin both. Decoder subclasses implement `_to_xarray_legacy`
  instead of only `to_xarray`.
- **Trajectory (Path)** keeps its old xarray layout with or without `legacy=True`; its
  field methods raise `NotImplementedError`. `get_coordinates` and `to_geojson` are
  unchanged and describe the unique domain cells, not expanded request identities.

How the default layout compares with earthkit-data's own output for point data (checked by
the author with earthkit-data 1.3.1): time `forecast_reference_time` + `step` and
`time_dims=["valid_time"]` agree (covjsonkit's `valid_time` is never squeezed); the names
differ on purpose, keeping the MARS vocabulary:

| | earthkit `fieldlist.to_xarray()` | covjsonkit `to_xarray()` |
|---|---|---|
| members | `member` | `number` |
| levels | `level` | `levelist` |
| points | `values` | `points` |

**Known limitations.**

- **Labels do not survive into a FieldList.** A field covers all points and earthkit has no
  per-point label. Keep the Dataset if you need labels.
- Wrapping a sparse Dataset through earthkit (`ekd.from_object(ds).to_fieldlist()`) may add
  all-NaN padding fields for its run × step grid; `to_fieldlist()` does not.
- **Level types other than pressure, model and surface are lost when earthkit wraps the
  Dataset.** earthkit-data 1.3.1 reads height (`hl`), potential temperature (`pt`),
  potential vorticity (`pv`) and soil (`sol`) levels from an xarray coordinate as type
  "unknown"; the values are correct. covjsonkit's own `to_fieldlist()` keeps every level
  type.
- Ensemble or level information that only some coverages have cannot share one Dataset;
  the decoder raises `ValueError` suggesting `legacy=True`.
- Not fixed: a standalone Coverage whose `domainType` is only at the top level is wrapped
  into a collection of type "Grid" (this already affected the legacy output).
- Trajectory output is unchanged.
- How long `to_xarray(legacy=True)` is kept is a release-policy decision that is not made.

**Compatibility with released 0.2.28.** Legacy area composites are read by position
(latitude, longitude, optional level), including misleading x/y/z labels. Two
intentional fixes already on develop remain: area `datetimes` uses forecast
reference time rather than valid time when steps are separate, and per-point
Dataset lists group all time axes for each requested point together (rather than
interleaving points). Dataset values are unchanged by that list reordering.
The historical Position decoder still uses set ordering for run datetimes, as
0.2.28 did; order can vary with `PYTHONHASHSEED` and is not a version difference.
Original malformed oracle files can still fail (ragged missing-field ranges and
a trajectory with no time component); auto-detection is not input repair.

## Unreleased migration notes

- Update raw CoverageJSON readers for x/y/z names, longitude-first composites, split
  references, ISO Z times and scalar ranges (§1) when the spec layout is selected.
- Read valid times from `t`; keep run identity separately. Recheck anoffset and non-EFAS
  hindcast coverage counts and references (§2).
- Do not assume one timeseries coverage per point or per level. Read the shared
  composite/ranges and the request mapping (§§3–4).
- Expect duplicate requested identities, null cells and request order; label keys appear
  only when supplied. Expect `null` instead of NaN, omitted absent ranges, empty
  collections and cells without data kept as null in area output (#155).
- **#108 rejects north-first bounding boxes.** Send SW then NE in axes order; west > east
  is a crossing, not a request for the complementary longitude span.
- `to_xarray()` auto-detects legacy versus spec input, including earthkit-data's
  no-argument CoverageJSON reader call. Legacy service output keeps the historical
  structure; spec service output uses #156's canonical Dataset and dimension names.
  Use `legacy=True` to retain the historical structure with spec input, or adapt to
  the canonical Dataset/`time_dims` API. `legacy=False` requires spec input.
- The polytope-mars server default stays `layout: legacy` (the old output). With #130 a
  server or a request can select `spec`; plan client migration before changing a
  deployment's default. The setting is separate from the decoder's `legacy` flag.
- Area features keep MultiPoint output and reject labels; nothing changes for them except
  the spec layout, null cells and the shared fixes above.
- No release date or version is promised by this guide.

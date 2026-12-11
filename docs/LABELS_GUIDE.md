# Labels: identify each requested point

Status: 10 December 2026. Request validation and tags are merged in polytope-mars
#105; output support is merged in covjsonkit #154 and #155; label-output tests are
merged in polytope-mars #125. The canonical decoder is covjsonkit #156 (merged to
develop). Labels in streamed output need the spec layout, selected by polytope-mars
#130 (merged to develop on 10 December, alongside covjsonkit #153–#157 and #162). See
the availability table in [CHANGES_GUIDE.md](CHANGES_GUIDE.md).

Labels need per-point tags from polytope-python (`tags_of_point`, newer than 2.1.21;
2.1.21's `point_tags` is read as a fallback for bulk nodes). See *Prerequisites* in the
change guide.

## What labels are for

A label is your own name for a requested location, for example a station ID. It is
copied into the output, so you can tell which result belongs to which point. This is
still possible when two points fall in the same grid cell, or when a point has no data.

Labels exist for **point features only**: timeseries, position and verticalprofile.
Polygon, bounding box, circle, frame, shapefile and trajectory requests reject them.

## Rules

- `labels` is an optional list inside `feature`.
- There is one label per point, in the same order as `points`.
- Each label is a string or a whole number (0 is valid). Booleans, decimals, `null` and
  lists are rejected.
- Labels must be unique. `["bonn", "bonn"]` is rejected. The same point can still be
  requested twice, as long as the two requests have different labels.
- A wrong count is an error: "Number of labels (2) must match number of points (3)".
- In the output, a PointSeries, position or profile coverage carries the label in
  `mars:metadata.label`; a MultiPointSeries carries a request mapping (below). In
  xarray, legacy PointSeries datasets have `ds.attrs["label"]`; the default decoder has a
  `label` coordinate on `points`.
- The `label` key only appears when you sent labels.

## Changes for everyone, with or without labels

| | Before | Now |
|---|---|---|
| Two points in the same grid cell | merged into one result | one result per requested point |
| Point with no data | silently left out | kept, values are `null` (NaN in xarray) |
| Order of results (point features) | order in the data tree | the order you requested |

Wholly absent fields, runs and empty results follow the shared encoder fixes (#155), not
a blanket "all-null field" rule: see
[CHANGES_GUIDE.md](CHANGES_GUIDE.md#encoder-fixes-shared-by-all-features-155).

## Old request compared with new request

The rest of the request (class, stream, date, param, step and so on) is unchanged. Only
`feature` gains `labels`. Points are `[lat, lon]` unless `axes` says otherwise.

**Old (no labels):**

```json
{
  "class": "ce", "stream": "efas", "type": "fc", "model": "lisflood",
  "date": "20260530", "time": "0000", "levtype": "sfc", "expver": "8888",
  "domain": "g", "origin": "ecmf", "param": "240023", "step": "6/12/18/24",
  "feature": {
    "type": "timeseries",
    "points": [[50.737, 7.108], [51.454, -0.978]],
    "time_axis": "step"
  }
}
```

**New (with labels):**

```json
{"feature": {"type": "timeseries",
             "points": [[50.737, 7.108], [51.454, -0.978]],
             "labels": ["bonn", "reading"],
             "time_axis": "step"}}
```

**Output on a PointSeries, per coverage:**

```json
{"mars:metadata": {"class": "ce", "stream": "efas", "label": "bonn"}}
```

## Each feature

Normal member/run/step/level splits still apply: ensemble members and run times multiply
the coverage count.

### timeseries

```json
{"feature": {"type": "timeseries", "points": [[50.737, 7.108], [51.454, -0.978]],
             "labels": ["bonn", 42], "time_axis": "step"}}
```

| Case | Output type | Coverages | Points per coverage |
|---|---|---|---|
| 1 point, with or without label | PointSeries | 1 per member/run (per level) | 1 |
| N points, with or without labels | MultiPointSeries | 1 per member/run, all points and levels in the `composite` axis | N (× levels) |
| two requests on one cell | MultiPointSeries | 1 per member/run | 1 cell, 2 mapping entries |

A MultiPointSeries stores each grid cell once, sorted by latitude then longitude, so
identities go into a mapping on the coverage:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

Entries are in request order, one integer per requested point, with or without levels.
Each index selects a unique horizontal location in `domain.axes.composite.values`.
Without levels this is the composite entry index. With levels, each location's levels
are consecutive in the same z-value order, including null-valued cells:
`composite_index = point_index * n_levels + level_position` (zero-based).
Read the level order from the first location's composite entries.
`mars:pointLabels` is omitted when no labels were sent; the indices stay. Details:
[LABELS_INTERFACE.md](LABELS_INTERFACE.md).

### position

```json
{"feature": {"type": "position", "points": [[50.737, 7.108], [51.454, -0.978]],
             "labels": ["bonn", "reading"]}}
```

- Output type: PointSeries.
- Coverages: one per requested point (per member/run), each labelled and covering one
  point.

### verticalprofile

```json
{"feature": {"type": "verticalprofile", "points": [[50.737, 7.108]],
             "labels": ["bonn"], "axes": "levelist", "range": {"start": 1000, "end": 500}}}
```

- Output type: VerticalProfile.
- Coverages: one per requested point (per member/run/step), each labelled, with all
  levels on the `z` axis.

### polygon, boundingbox, circle, frame, shapefile, trajectory

`labels` is **not supported** for these. polytope-mars rejects it with
`ValueError: labels are not supported for <type> features` before extraction. Output
without labels is unchanged:

| Feature | Output type |
|---|---|
| polygon, boundingbox, circle, frame, shapefile | MultiPoint |
| trajectory | Trajectory |

Polygon requests are not changed by this release: holes and per-polygon labels are not
part of it. covjsonkit's area encoders ignore any tags they are given.

## Errors you may see

| Message | Cause |
|---|---|
| `Number of labels (X) must match number of points (Y)` | the lists have different lengths |
| `<feature> labels must be unique, duplicated: [...]` | the same label is used twice |
| `<feature> labels must be strings or integers, got ...` | a boolean, decimal, `null` or list was given |
| `<feature> labels must be a list` | a single value was given instead of a list |
| `labels are not supported for <type> features` | labels on a feature without label support |
| `ValueError` about tag/point count in covjsonkit | an internal mismatch; please report it |

## Reading labels in Python

The default decoder (covjsonkit #156) returns one Dataset with a `label`
coordinate on request-order `points`, including mapping expansion for duplicates:

```python
from covjsonkit.api import Covjsonkit

ds = Covjsonkit().decode(covjson).to_xarray()
for label, value in zip(ds.label.values, ds["dis06"].isel(step=0).values):
    print(label, value)
```

Data variables are named by parameter short name (`dis06` for `param` 240023).

`isel(step=0)` selects the first step of a run with several steps; with one step, `step`
is a scalar coordinate and there is nothing to select. The legacy output (`legacy=True`;
it is the only layout in releases before #156) is #154's layout: a mapped MultiPointSeries
is one Dataset with a `label` coordinate on `points` and variables of shape `(t, points)`:

```python
ds = Covjsonkit().decode(covjson).to_xarray(legacy=True)
for label, series in zip(ds.label.values, ds["dis06"].values.T):
    print(label, series)
```

A single-point request gives a PointSeries Dataset there, one per coverage, with the
label in `ds.attrs["label"]`.

Labels do not survive into an earthkit FieldList. Keep the Dataset or the request
mapping if per-point identifiers matter.

## Not available

- Labels on polygon and other area features, and polygon holes: not planned for this
  release.
- Labels in streamed output with the legacy layout (they need the spec layout).
- Recovering identities from trees whose tags were lost upstream.
- Labels in Tensogram output: no schema is defined.

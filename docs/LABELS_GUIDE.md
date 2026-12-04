# Labels: identify each requested point or polygon

Status: 4 December 2026. Request validation/tags are merged in polytope-mars #105.
Output support is in **covjsonkit #154 (open)**; label-output tests are polytope-mars
#125 (open). Streaming output alignment is in progress. See the availability table
in [CHANGES_GUIDE.md](CHANGES_GUIDE.md).

## Request

```json
{"feature": {"type": "timeseries",
             "points": [[50.74, 7.11], [51.45, -0.98]],
             "labels": ["bonn", "reading"], "time_axis": "step"}}
```

Everything outside `feature` is unchanged. Points follow `axes`, default
`[latitude, longitude]`. Labels are:

- optional, inside `feature`;
- one per point, or one per polygon, in the same order;
- **unique strings or integers**, including 0; booleans, decimals, null and nested
  values are rejected;
- not a reason to reject duplicate locations: two requests may share a location
  if their supplied labels differ.

A wrong count, duplicate label or unsupported label type is an error. Features
that do not support labels reject the key rather than silently ignore it.

## Features and results

| Feature | Labels | Output with the new encoder stack |
|---|---|---|
| timeseries, one requested point | one | PointSeries |
| timeseries, multiple requested points | one per request | MultiPointSeries plus request mapping |
| position | one per point | PointSeries, one logical result per requested point |
| verticalprofile | one per point | VerticalProfile, all levels of that profile |
| polygon | one per polygon | Separate MultiPoint coverage per polygon/field; area MPS remains in progress |
| boundingbox, circle, trajectory, frame, shapefile | not accepted by these request features | No label support added here |

Normal member/run/step/level splits still apply. Timeseries MPS combines levels
in one coverage; single-point PointSeries retains per-level splitting.

With or without user labels, indexed point requests keep duplicate requested
identities, preserve request order and retain a missing cell with null values.
#155 (open) separately handles wholly absent fields/runs and empty collections.
External trees without request tags cannot reconstruct identities lost upstream.

## Where the label appears

For PointSeries, position/profile and MultiPoint polygon coverages:

```json
{"mars:metadata": {"label": "bonn"}}
```

That key appears only when a label was supplied. For MPS, one coverage contains
unique cells, so labels cannot be a single metadata value:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

These are **coverage-level members**, beside metadata/domain/ranges. Indices point
into `domain.axes.composite.values`, in **request order**, while the unique cells
are sorted latitude then longitude. Two requests can reference the same index.
With z, an entry is an array of all that point's level indices, for example
`[[2,3],[0,1],[0,1]]` for two levels. Indices remain for indexed requests without
labels, but pointLabels is omitted. Trees without tags get neither extension.

**Implemented in #154; pending owner review.** Placement and the scalar-surface/
array-with-z shape are provisionally accepted for integration, not finalized.
See [LABELS_INTERFACE.md](LABELS_INTERFACE.md) for the exact interface.

## Polygons and holes

Current depth-3 `shape: [ring, ring]` means two filled polygons, not a hole.
Each polygon gets one label and its own result; shared cells appear in each.

polytope-mars #124 (open) adds `shape: [[outer, hole, ...], [outer], ...]`,
one label per polygon, not per ring. A polygon with holes requires an anticlockwise
outer and clockwise holes in lon/lat coordinates; holes must lie inside the outer.
Polygons without holes stay direction-free. Deeper nesting is rejected. See
[CHANGES_GUIDE.md](CHANGES_GUIDE.md), §6, for the corrected structure table.

## Reading in Python

With **#156 (open)** the default decoder returns one Dataset with an optional
`label` coordinate on request-order `points`, including MPS duplicate expansion:

```python
ds = Covjsonkit().decode(covjson).to_xarray()
labels = ds.coords.get("label")
```

`to_xarray(legacy=True)` retains #154's old layout: PointSeries-style datasets
have `attrs["label"]`; mapped MPS has a label coordinate on `points`. Before #156
the default is already that old layout and the legacy keyword is not available.
Labels do not survive into an earthkit FieldList. Keep the Dataset or the request
mapping if per-point identifiers matter.

The CovJSON server layout setting is separate from this decoder API. Neither
labels nor this guide promise new Tensogram label/schema behavior.

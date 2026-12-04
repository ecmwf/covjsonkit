# Labels and requested points in MultiPointSeries

This implements CHANGES_GUIDE sections 3–4 in the non-streaming encoders.
The labels branch is stacked on covjsonkit #132 and supersedes #121.

## Coverage-level mapping

A MultiPointSeries domain contains each grid cell once, sorted by latitude then
longitude. All levels stay in the same coverage, point-major then level.
Duplicate requested points are not duplicate domain tuples.

For tagged point requests, each coverage has these extension members beside
`mars:metadata`, `domain` and `ranges`:

```json
"mars:pointCompositeIndices": [1, 0, 0],
"mars:pointLabels": ["Reading", "Bonn-South", "Bonn-North"]
```

Entries are in request order. Each index is zero-based into
`domain.axes.composite.values`. Multiple requests may reference the same cell.
A cell with missing data remains in the composite, with `null` range values.
Only a date/run with no data anywhere is dropped, as in #121.

When the composite includes z, each mapping entry is instead an array listing
the composite indices of **all** levels of that requested point, in composite
level order. For two levels, the example becomes:

```json
"mars:pointCompositeIndices": [[2, 3], [0, 1], [0, 1]],
"mars:pointLabels": ["Reading", "Bonn-South", "Bonn-North"]
```

The mapping is present even when tags carry `(index, None)` (unlabelled
requests), preserving duplicates and request order. `mars:pointLabels` is omitted
when no labels were supplied. For mixed tagged/untagged trees the untagged cells
follow the tagged requests, as in #121; absent labels in a mixed label array are
`null`. Trees without tags get no extension members.

Single-request PointSeries, position, vertical profile and polygon outputs use
`mars:metadata.label` only when supplied. Polygons remain one coverage per
polygon per field, including duplicated overlap cells, with or without labels.

The auto-switch uses the **requested-point count**, so two requests on one cell
still produce MultiPointSeries with a one-cell composite and mapping `[0, 0]`.

## Decoder

Both `to_xarray()` and `to_xarray(legacy=True)` expand mappings into request-order
`points`, duplicate referenced values, preserve nulls as NaN and add an optional
`label` coordinate on `points`. Multi-level data retains the levelist dimension.
The default returns one canonical Dataset with forecast_reference_time/step
(or valid_time when the run is unknown), optional number/levelist, then points.
`legacy=True` keeps the pre-refactor layouts, including the list of datasets
for several member/run coverages. Its mapping expansion is unchanged from #154.
GeoJSON/get_coordinates continue describing the unique domain cells; clients
requiring request identities should read the extension members or use xarray.

## Tree interface

Read leaf `(index, label)` tags, not latitude-node tags. For bulk nodes, use
`tags_of_point(i)`, never the union in `node.tags`. Newer normal longitude leaves
also carry per-value tag tables: split their values/results and read
`tags_of_point(i)` for each. Older leaves without per-value tables retain the
node-tag fallback; compressed multi-cell leaves with only a union of tags cannot
unambiguously describe request identity.

## Review question

The guide specified the two member names, but not exact placement or the
multi-level JSON shape. Are coverage-level members, scalar indices for surface
data and arrays of composite indices for z data acceptable? This avoids another
level-count convention and refers directly to actual composite positions.

## Tests inherited from #121

The old per-PointSeries label tests use an explicit test-only projection from
MPS to logical requested-point coverages so their value/order/null/metadata
assertions remain intact. Dedicated raw MPS tests separately verify the actual
JSON layout, unique cells, request mapping and xarray decoder round trips.
No encoder mode is added to force legacy PointSeries output.
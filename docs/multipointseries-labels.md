# Labels and requested points in MultiPointSeries

This implements CHANGES_GUIDE sections 3–4 in the non-streaming encoders (covjsonkit
#154, merged to develop; it supersedes #121 and is stacked on #132). The streaming
encoder writes the same mapping in the spec layout.

## Coverage-level mapping

A MultiPointSeries domain contains each grid cell once, sorted by latitude then
longitude. All levels stay in the same coverage, point-major then level.
Duplicate requested points are not duplicate domain tuples.

For tagged point requests, each coverage has these extension members beside
`mars:metadata`, `domain` and `ranges`:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["Reading", "Bonn-South", "Bonn-North"]}
```

Entries are in request order. Each integer is the zero-based index of a horizontal
location among the unique locations in `domain.axes.composite.values`. Multiple
requests may reference the same location. Without z this is the composite entry
index, unchanged.

With z the mapping is still `[1, 0, 0]`, not a list of level indices per request.
Every location has the same ordered levels, consecutive in the composite. For
zero-based `level_position` in the first location's z-value order:

```python
composite_index = point_index * n_levels + level_position
```

For two levels, point index 1 selects composite entries 2 and 3. MultiPointSeries
has no separate z axis: read the level order from the composite's z components.
Missing data remains `null` in the full point × level cross product; it never
removes entries or changes the index formula. Only a date/run with no data
anywhere is dropped.

The mapping is present even when tags carry `(index, None)` (unlabelled
requests), preserving duplicates and request order. `mars:pointLabels` is omitted
when no labels were supplied. For mixed tagged/untagged trees the untagged cells
follow the tagged requests, as in #121; absent labels in a mixed label array are
`null`. Trees without tags get no extension members.

Single-request PointSeries, position and vertical profile outputs use
`mars:metadata.label` only when supplied.

Labels apply to point features only (timeseries, position, vertical profile);
polytope-mars rejects a `labels` key on every other feature. Area features (polygon,
bounding box, circle, frame, shapefile) and trajectories ignore any tags in covjsonkit
and produce the same output as without labels.

Compatibility note for area features: the tree walkers they share with the point
encoders now keep cells that have no data, with `null` values (so coordinates and
values stay aligned), and leave out dates or runs that have no data at all.
Before this change such cells were dropped from area output.

The auto-switch uses the **requested-point count**, so two requests on one cell
still produce MultiPointSeries with a one-cell composite and mapping `[0, 0]`.

## Decoder

Both `to_xarray()` and `to_xarray(legacy=True)` expand mappings into request-order
`points`, duplicate referenced values, preserve nulls as NaN and add an optional
`label` coordinate on `points`. Multi-level data retains the levelist dimension.
The default returns one canonical Dataset with forecast_reference_time/step
(or valid_time when the run is unknown), optional number/levelist, then points.
`legacy=True` keeps the pre-refactor layouts, including the list of datasets
for several member/run coverages. Both mapping readers use horizontal indices.

Point identity in the default decoder: a coverage is identified by its `label`,
else by its points plus the occurrence among identical coverages at the same
member, run, valid time and level. The parameters a coverage carries do not
matter, so identical unlabelled coverages are separate occurrences (separate
points, values kept) even when their parameter sets are disjoint. A producer
that splits one point's data across several coverages (for example one coverage
per parameter) must give those coverages the same label, and they then share one
point. The same occurrence rule keeps separate unlabelled areas apart internally;
no area identifier is exposed.

GeoJSON/get_coordinates continue describing the unique domain cells; clients
requiring request identities should read the extension members or use xarray.

## Tree interface

Read leaf `(index, label)` tags, not latitude-node tags. For bulk nodes, use
`tags_of_point(i)` (or, on polytope 2.1.21, the per-point `point_tags` list),
never the union in `node.tags`. Newer normal longitude leaves
also carry per-value tag tables: split their values/results and read
`tags_of_point(i)` for each. Older leaves without per-value tables retain the
node-tag fallback; compressed multi-cell leaves with only a union of tags cannot
unambiguously describe request identity.

## Mapping decision

Adam Warde approved one integer per requested point, with or without levels.
This replaces the unreleased list-of-level-indices form; no-level output is unchanged.

## Tests inherited from #121

The old per-PointSeries label tests use an explicit test-only projection from
MPS to logical requested-point coverages so their value/order/null/metadata
assertions remain intact. Dedicated raw MPS tests separately verify the actual
JSON layout, unique cells, request mapping and xarray decoder round trips.
No encoder mode is added to force legacy PointSeries output.

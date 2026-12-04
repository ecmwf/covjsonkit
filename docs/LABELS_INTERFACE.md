# Labels interface: request identities to CoverageJSON

Status: 4 December 2026. polytope-mars #105 request support is merged. covjsonkit
#154 output support and polytope-mars #125 tests are open; #156 adds the canonical
decoder. The MPS extension below is **pending owner review**, provisionally accepted
for integration. Read [CHANGES_GUIDE.md](CHANGES_GUIDE.md) for availability.

## Request contract

`feature.labels` is optional on timeseries, position, verticalprofile and polygon.
It is a list of unique strings/integers (not booleans), one per requested point
or polygon, in request order. Duplicate locations are allowed; duplicate labels
are not. For polygons, the supported structures and open holes work are in §6
of the guide. Other request features reject labels.

polytope-mars tags each unit `(request_index, label)`, with a zero-based index
and label `None` when the user omitted labels. Each polygon, including all its
hole rings in polytope-mars #124, is one unit.

## PointSeries, profile and MultiPoint polygons

Emit a logical result per requested point, not merely one per selected cell.
Preserve request order; a known cell without data retains null ranges. Normal
member/run/step/level splits still apply. A MultiPoint polygon coverage contains
only that polygon's cells; overlapping cells are repeated in each polygon.
The optional coverage metadata key is `mars:metadata.label`. Never add it solely
because a request index exists.

Wholly absent fields/parameters/runs and empty collections follow covjsonkit #155
(open), not an invented sentinel location or a blanket all-null-field rule.

## Point MultiPointSeries mapping — pending owner review

An MPS coverage stores each unique grid cell once, latitude then longitude sorted.
Its axes are `t` and composite; tuples are `[lon, lat(, level)]`. Each coverage
has its own mapping, beside `mars:metadata`, `domain` and `ranges`:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

- Entries are in **request order**, not cell order. Indices are zero-based into
  `domain.axes.composite.values`. Repeated indices retain duplicate requests.
- For z-bearing composites, an entry is an array of all that request's level
  indices in composite order. For two levels: `[[2,3],[0,1],[0,1]]`. Levels remain
  in the same coverage, point-major then level.
- Indexed requests without labels still get indices; omit pointLabels when no
  labels were supplied. A tree with no tags gets neither extension.
- The arrays have one entry per logical requested point, not one per time/member
  or per level. They apply to every range in that coverage.
- A missing cell stays in the domain with null range values; no special mapping
  index is used for it. The encoder cannot invent a snapped cell absent upstream.
- Forced single-point MPS also uses this mapping, rather than a scalar metadata
  label. Two requested identities on one cell auto-select MPS once #154 is present.

Mixed tagged/untagged external trees put tagged entries first and untagged entries
after them; an absent label in a mixed pointLabels array can be null. This does
**not** make null a valid label in a polytope-mars request.

## Producer/consumer boundary

Read the selected leaf's tags, not a latitude row's tag union. Bulk nodes expose
`tags_of_point(i)`; newer ordinary compressed-longitude nodes also carry per-value
tables. Do not assign every node tag to every coordinate. Node-wide fallback is
only unambiguous for a single cell or uniformly tagged data.

covjsonkit checks tag/point counts rather than silently discarding mismatched
identity arrays. Untagged external trees retain cell-based output; missing tags
cannot reconstruct requests that have already collapsed upstream.

## Decoder boundary

With #156, default xarray expands mappings into request-order points and an
optional typed label coordinate, sharing each logical point across times, members
and levels. MultiPoint polygons add area_id. `legacy=True` keeps #154's mapping
expansion and old return layouts; PointSeries labels are dataset attributes,
mapped MPS labels are a points coordinate. The current area-MPS decoder does not
infer area_id from an MPS domain; its final area contract remains in progress.

FieldLists do not carry per-point labels. GeoJSON/get_coordinates continue to
describe unique MPS domain cells, not expanded requested identities. See
[xarray_refactor_design.md](xarray_refactor_design.md) and
[TIMESERIES_LABELS.md](TIMESERIES_LABELS.md).

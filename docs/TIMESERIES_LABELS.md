# Timeseries labels and duplicate points

Status: 10 December 2026. polytope-mars #105 and #125, and covjsonkit #132, #154,
#155 and #156 are merged to develop. This replaces the old
exploratory notes: repeated user labels are **not** accepted, and MPS has an implemented
mapping (#154), pending owner review. Labels exist for point features only. See
[LABELS_GUIDE.md](LABELS_GUIDE.md) for the request interface.

## One identity per request

polytope-mars builds a union of single-point nearest-neighbour selections using
`tagged_point_union`. Request i carries `(i, label_i)`; when labels were omitted
it carries `(i, None)`. The index distinguishes duplicate requests even without
user labels. A label alone is not a request identity.

The union is an implementation detail, not an extra request key. Historical
multi-point-Point benchmarks are not a current performance guarantee. Producers
must preserve tags of the cells actually selected, not cells merely examined by
nearest-neighbour search.

## A cell is not a request

Suppose three requests are Reading, Bonn South and Bonn North, with both Bonn
points snapping to one cell. The unique composite is ordered Bonn, Reading:

```json
{"composite": {"dataType": "tuple", "coordinates": ["x", "y"],
               "values": [[7.11, 50.74], [-0.98, 51.45]]}}
```

The coverage-level mapping is:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

With levels, the mapping is still `[1, 0, 0]`: one integer per requested horizontal
location, as approved by Adam Warde. Composite entries are point-major, with the
same consecutive z values at every location, including null-valued cells.
`composite_index = point_index * n_levels + level_position`, with zero-based
positions in the first location's z-value order. Without levels the index is the
composite entry position, unchanged. The domain stores values once; a consumer
expands request identities using the indices. Two requested points on one cell
therefore still select MPS. Single-request PointSeries retains its old coverage
layout; explicitly forced single-point MPS uses a mapping.

## Missing data and order

- Indexed point results follow request order, not grid/tree order. MPS's unique
  composite remains latitude/longitude sorted; its mapping restores request order.
- A known selected cell without values stays with null ranges when other cells
  have data. Its label and mapping are not shifted to another cell.
- covjsonkit #155 handles wholly absent fields/instants/parameters and an
  entirely absent result separately, including empty collections.
- PointSeries/position/profile duplicate requests have separate coverages as
  required by their normal field splits. MPS duplicates have separate mapping
  entries, not duplicate domain tuples.

## Tags must stay aligned with values

Consumers read per-point tags from bulk or compressed-longitude nodes via
`tags_of_point(i)` when available (polytope-python 2.1.21 bulk nodes expose a
`point_tags` list instead, which covjsonkit reads as a fallback). A node's union of
tags is not a per-value map.
Old node-only compressed leaves can be ambiguous; no decoder can recover request
identity once an upstream producer has lost it. Latitude-node tags must not be
used as if they belonged to every longitude in the row.

## Decoding and tests

#156 expands MPS mappings into canonical request-order points and optional
labels shared across times, members and levels. `legacy=True` preserves #154's
old decoder output, including mapped MPS expansion. FieldLists do not retain
per-point labels. See [xarray_refactor_design.md](xarray_refactor_design.md).

polytope-mars #125 tests real in-memory slicing, duplicates, null cells, order
and MPS member/run/level behavior for point features. Its capability probe skips
output assertions with an encoder that does not read tags; setting
`POLYTOPE_MARS_REQUIRE_LABEL_OUTPUT=1` makes absent support an error instead.
These tests are not a real-FDB or performance claim.

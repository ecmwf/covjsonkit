# Labels interface: request identities to CoverageJSON

Status: 10 December 2026. polytope-mars #105 request support, #125 tests and #126 block
tags, and covjsonkit #154/#155/#156 (output support and the canonical decoder), are
merged to develop. Adam Warde approved the single-integer MultiPointSeries mapping
below, with or without levels. Read [CHANGES_GUIDE.md](CHANGES_GUIDE.md) for
availability and prerequisites.

## 1. Request contract

- A request has *units*: points. `feature.labels` is optional on **timeseries, position
  and verticalprofile only**. It is a list of unique strings/integers (not booleans), one
  per requested point, in request order. Duplicate locations are allowed; duplicate labels
  are not.
- Every other feature (polygon, boundingbox, circle, frame, shapefile, trajectory) rejects
  `labels` with `ValueError: labels are not supported for <type> features`. Polygon and
  other area labels, and polygon holes, are not part of this release.
- polytope-mars tags each requested point `(request_index, label)`, with a zero-based
  index and label `None` when the user omitted labels. Labels never change the output
  beyond adding the label.
- covjsonkit emits one coverage per tag for PointSeries-style output, in request order
  (MultiPointSeries writes one coverage with a request-order mapping). Its area
  encoders ignore tags and give the same output as without them.

## 2. Per feature: request and result

| Feature | `labels` | Domain type | Coverages | Label location |
|---|---|---|---|---|
| timeseries, 1 requested point | one | `PointSeries` | 1 per member/run (per level) | `mars:metadata.label` |
| timeseries, N requested points | one per point | `MultiPointSeries` | 1 per member/run | `mars:pointLabels` + `mars:pointCompositeIndices` |
| position | one per point | `PointSeries` | 1 per requested point (× member/run/level) | `mars:metadata.label` |
| verticalprofile | one per point | `VerticalProfile` | 1 per requested point (× member/run/step), all levels on `z` | `mars:metadata.label` |
| polygon, boundingbox, circle, frame, shapefile, trajectory | **rejected** | `MultiPoint` / `Trajectory` | unchanged | – |

For a PointSeries, profile or position, emit a logical result per requested point, not
merely one per selected cell. Preserve request order; a known cell without data retains
null ranges. Normal member/run/step/level splits still apply. The optional coverage
metadata key is `mars:metadata.label`. Never add it solely because a request index exists.

Wholly absent fields/parameters/runs and empty collections follow the shared encoder
fixes (#155), not an invented sentinel or a blanket all-null-field rule.

## 3. Point MultiPointSeries mapping

An MPS coverage stores each unique grid cell once, latitude then longitude sorted. Its
axes are `t` and composite; tuples are `[lon, lat(, level)]`. Each coverage has its own
mapping, beside `mars:metadata`, `domain` and `ranges`:

```json
{"mars:pointCompositeIndices": [1, 0, 0],
 "mars:pointLabels": ["reading", "bonn-south", "bonn-north"]}
```

- Entries are in **request order**, not cell order. Each is one zero-based integer
  indexing the unique horizontal locations in `domain.axes.composite.values`.
  Repeated indices retain duplicate requests.
- With z the mapping remains `[1, 0, 0]`. Every location has the same consecutive
  levels in the composite's z-value order:
  `composite_index = point_index * n_levels + level_position` (zero-based).
  Read the level order from the first location's entries; null cells keep their entries.
  Without z the index is the composite entry position, unchanged.
- Indexed requests without labels still get indices; omit `mars:pointLabels` when no
  labels were supplied. A tree with no tags gets neither member.
- The arrays have one entry per logical requested point, not one per time/member or per
  level. They apply to every range in that coverage.
- A missing cell stays in the domain with null range values; no special index is used for
  it. The encoder cannot invent a snapped cell absent upstream.
- A forced single-point MPS also uses this mapping. Two requested identities on one cell
  select MPS automatically.

Mixed tagged/untagged external trees put tagged entries first and untagged entries after
them; an absent label in a mixed `mars:pointLabels` array can be `null`. This does **not**
make null a valid label in a polytope-mars request.

## 4. Edge cases

These hold for the PointSeries-style outputs (position, profile, single-point timeseries);
for MPS the same identities are mapping entries on one cell.

| Case | Result |
|---|---|
| Two points snapping to the same grid cell, labelled `A`, `B` | 2 results, identical domain and data, labels `A` and `B` |
| Same, unlabelled | 2 results (it was 1 before), no `label` |
| Same cell, one labelled one not | 2 results, the first has `label: "A"`, the second has none |
| A point with no data (all values missing) | result **kept**, range values `null`, label preserved; other points are not shifted |
| A date/run with no data for any point | dropped; nothing available at all gives an empty collection (`"coverages": []`) |
| Tree without tags (older polytope / another producer) | unchanged cell-based output, no label |
| Some points tagged, some not | tagged first in request order, untagged after, `logging.warning` |
| Tag count differs from point count | `ValueError: Found X tag entries for Y points; labels must be 1:1 with points, so the tag count must equal the point count` |

A tag-count mismatch raises instead of dropping labels. It is a defensive check: the
tree walkers add one tag entry per composite point, so it is not reachable through a normal
polytope tree.

### Validation errors (polytope-mars)

| Input (2 points) | Error |
|---|---|
| `"labels": "Lisbon"` | `ValueError: <feature> labels must be a list` |
| `["a"]` or `[]` | `ValueError: Number of labels (1) must match number of points (2)` |
| `["a", null]`, `["a", 1.5]`, `["a", true]`, `["a", ["b"]]` | `ValueError: <feature> labels must be strings or integers, got ...` |
| `["a", "a"]` | `ValueError: <feature> labels must be unique, duplicated: ['a']` |
| `labels` on a polygon, boundingbox, circle, frame, shapefile or trajectory | `ValueError: labels are not supported for <type> features` |

## 5. Known limitations

1. **Compressed longitude leaves.** Polytope stamps tags on nodes, not values. A
   compressed longitude leaf that holds the cells of two requested points and carries only
   node-wide tags cannot say which cell belongs to which label: covjsonkit emits every tag
   for every cell (2 requested points give 4 results), without an error. This is pinned by
   `test_compressed_longitude_leaf_mislabels`. Newer polytope-python carries per-value
   tag tables, which covjsonkit splits and reads with `tags_of_point(i)`; polytope-python
   2.1.21 does not, so such leaves are ambiguous there. The polytope-mars streaming path
   uses prepared bulk nodes with per-point tags instead.
2. **Lost upstream.** Untagged external trees cannot reconstruct identities lost
   upstream, and covjsonkit cannot invent a snapped cell that was never selected.
3. **Area features** carry no labels (§1).
4. **Streaming** writes labels only in the spec layout (selected in polytope-mars with
   #130, merged to develop).
5. **Tensogram** output defines no label schema.

## 6. What changed vs before

| Situation | Before | Now |
|---|---|---|
| Requested points snapping to the same grid cell, no labels | 1 result per cell (duplicates collapsed) | 1 result per requested point, in request order |
| Requested points, no labels | tree (grid) order | request order |
| Labelled points | n/a | `mars:metadata.label` or the MPS mapping |
| Point with no data | dropped (later points shift, label lost) | kept, null values |
| Tag count ≠ point count | labels silently ignored (warning) | `ValueError` |
| Date with no data for any point | dropped | dropped; nothing at all gives an empty collection |
| Tree without tags | one result per tree point | unchanged |
| Decoders | de-duplicated by (x, y, z, t) | one slot per requested point (see below) |

## 7. Producer/consumer boundary

Read the selected leaf's tags, not a latitude row's tag union. Bulk nodes expose
`tags_of_point(i)` (or, on polytope-python 2.1.21, a `point_tags` list with one tag set per
point); newer ordinary compressed-longitude nodes also carry per-value tables. Do not
assign every node tag to every coordinate. Node-wide fallback is only unambiguous for a
single cell or uniformly tagged data.

covjsonkit checks tag/point counts rather than silently discarding mismatched identity
arrays.

## 8. Decoder boundary

With #156, default xarray expands mappings into request-order points and an optional
typed label coordinate, sharing each logical point across times, members and levels.
`legacy=True` keeps #154's mapping expansion and old return layouts: PointSeries labels
are dataset attributes, mapped MPS labels are a points coordinate. MultiPoint (area)
coverages carry no labels; the decoder keeps separate areas apart with an internal
identity and exposes no `area_id`.

FieldLists do not carry per-point labels. GeoJSON/`get_coordinates` continue to describe
unique MPS domain cells, not expanded requested identities. See
[xarray_refactor_design.md](xarray_refactor_design.md) and
[TIMESERIES_LABELS.md](TIMESERIES_LABELS.md).

## 9. Tests

- polytope-mars: `tests/test_labels.py` (validation, tags, label rejection on area
  features, label output), `tests/test_stream_tags.py` (per-point tags in streamed blocks).
- covjsonkit: `tests/test_encoder_labels.py`, `test_multipointseries_labels.py`,
  `test_encoder_bulk_tags.py`, `test_encoder_presence_labels.py`,
  `test_encoder_no_data_points.py`, `test_encoder_area_unlabelled.py` (area encoders ignore
  tags), `test_decoder_stack_labels.py`.

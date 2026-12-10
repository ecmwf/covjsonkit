# MultiPointSeries for timeseries

Status: 10 December 2026. **covjsonkit #132 is merged to develop**, as are the
labels/request mapping (#154) and the shared encoder fixes (#155). The canonical xarray
refactor (#156) is merged too. MultiPointSeries applies to **timeseries features only**: area
features (bounding box, polygon, circle, frame, shapefile) keep MultiPoint output. See
[CHANGES_GUIDE.md](CHANGES_GUIDE.md) for availability.

## Choosing the domain

```python
from covjsonkit.api import Covjsonkit

automatic = Covjsonkit().encode("CoverageCollection", "timeseries")
forced = Covjsonkit().encode("CoverageCollection", domaintype="multipointseries")
```

`timeseries` / `PointSeries` auto-select MPS for several spatial cells; one point
keeps PointSeries. `MultiPointSeries` / `multipointseries` force MPS even for one
point. This is an encoder option, **not** a polytope-mars request key.

#154 extends the count to **requested identities**: two requests snapping to one
cell still get MPS, a one-cell composite and two mapping entries. It does not
emit duplicate domain tuples.

The behavior applies to the TimeSeries `from_polytope`,
`from_polytope_reforecast`, `from_polytope_month` and `from_polytope_step` paths.
It does not add MPS output to `from_xarray`.

## Domain and values

An MPS domain has only `t` and `composite` axes:

- each tuple is `[lon, lat]`, with coordinates `["x","y"]`;
- with levels, each tuple is `[lon, lat, level]`, coordinates `["x","y","z"]`;
- all levels stay in the **same coverage**, point-major then level; there is
  **no separate z axis** and no coverage split per level;
- horizontal points are ordered latitude then longitude;
- timestamps are ISO 8601 UTC with Z; spatial, temporal and optional vertical
  references remain separate.

Ranges are row-major over `[t, composite]`: time outer, then point, then level.
Shape is `[n_times, n_points × n_levels]`, with n_levels = 1 without z. This shape
is retained even for a 1 × 1 MPS. Layout excerpt:

```json
{"domainType": "MultiPointSeries", "coverages": [{
  "domain": {"type": "Domain", "axes": {
    "t": {"values": ["2026-05-30T06:00:00Z", "2026-05-30T12:00:00Z"]},
    "composite": {"dataType": "tuple", "coordinates": ["x", "y"],
                  "values": [[7.11, 50.74], [-0.98, 51.45]]}}},
  "ranges": {"2t": {"type": "NdArray", "dataType": "float",
                    "axisNames": ["t", "composite"], "shape": [2, 2],
                    "values": [264.9, 274.9, 263.8, 273.8]}}}]}
```

Ordinary forecasts/hindcasts have one MPS coverage per **member/run**, not per
level. EFCL collapse joins its hdates on a continuous valid-time axis per member
and omits a scalar Forecast date. Month and step paths use their shared time
axis; a step coverage spanning multiple dates has no scalar Forecast date.
Single-point PointSeries retains the normal one-coverage-per-level split.

Missing selected cells stay as null entries (#154). Wholly absent fields and instants
follow the shared encoder fixes (#155, see
[CHANGES_GUIDE.md](CHANGES_GUIDE.md#encoder-fixes-shared-by-all-features-155)): an
absent range is omitted and decodes as NaN, so do not infer field availability from
null alone.

The streaming encoder (`covjsonkit.stream`) writes the same point MultiPointSeries in
the spec layout; see §8 of the change guide.

## Request identity / labels

The composite is grid-sorted, not request-sorted. #154 adds coverage-level
`mars:pointCompositeIndices` in request order and optional `mars:pointLabels`.
Each entry is a single horizontal location index, with or without z. With levels,
`composite_index = point_index * n_levels + level_position` (zero-based), using
the first location's composite z-value order, shared by all locations.
Null-valued cells remain in this point-major cross product. Without z, the index
is the composite entry position, unchanged.
See [LABELS_INTERFACE.md](LABELS_INTERFACE.md) for exact examples and omission rules.

## Decoding

#132 adds the MPS registry/decoder route. With `legacy=True` (#156; the only layout
before it), `to_xarray()` is the old
layout: `(t, points)` or `(t, points, levelist)` for several levels; multiple
member/run coverages return a list. One level can be a scalar coordinate.

By default (#156), xarray returns one Dataset, normally `(step, number when
needed, levelist when needed, points)` for one run, with a scalar run coordinate.
Unknown run time uses valid_time. `legacy=True` keeps the old layout, including
#154's request-mapping expansion. Both layouts expand logical requests, including
duplicate cells, when a mapping exists. See
[xarray_refactor_design.md](xarray_refactor_design.md).

GeoJSON and get_coordinates describe the unique domain entries, not expanded
request identities. Read the extension members or use xarray for request-order
results. MPS is not the MultiPoint GeoTIFF conversion path.

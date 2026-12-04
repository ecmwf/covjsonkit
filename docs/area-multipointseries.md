# Area MultiPointSeries (§10)

The non-streaming `from_polytope*` methods of BoundingBox, Wkt (polygon), Circle,
Frame and Shapefile write MultiPointSeries. `from_xarray` and hand-added coverages
retain their MultiPoint API. This change does not alter `stream.py` or tensogram.

## Output contract

- Forecasts: one coverage per run (`date + time`) and member, with every planned
  valid time on `t`. Class-ce reforecasts use `hdate + time` (or `date + time`).
- Time-axis / Climate DT paths: one coverage per date and member; all times of
  that date share `t`. They have no scalar `Forecast date`.
- Monthly `clmn`: one coverage per month and member, with month-start UTC on `t`,
  including Frame and Shapefile (not a concatenation of months).
- The composite is **level-major**: every horizontal point at the first level,
  then every point at the next level. This differs from point MPS's point-major
  composite. Horizontal points and levels retain first-appearance order.
- Composite tuples are `[lon, lat]` or `[lon, lat, z]`, with coordinates
  `["x", "y"]` or `["x", "y", "z"]`; presence of the vertical tree axis follows
  the existing spec encoders. There is no fabricated surface z=0.
- Ranges always have `axisNames: ["t", "composite"]` and shape `[n_t, n_composite]`,
  including 1×1. `t` uses ISO UTC with `Z`, including class ce/ef/gf's anoffset
  subtraction. Metadata keeps the normalized anoffset, but never `step`.
- `Forecast date` is the unshifted run. Existing EFCL behavior is retained:
  class-ce EFCL has no `Forecast date`, because its run time is unknown to §9.
- Missing steps remain null rows. Missing parameters at one step are padded
  independently. Parameters absent from a whole coverage are omitted. Bitmap
  NaN is a present field encoded as null; a wholly absent run/member/polygon
  produces no coverage. Empty collections have `parameters: {}`.
- CRS84, TemporalRS and optional VerticalCRS are separate collection references.
  Only the collection carries `domainType: "MultiPointSeries"`.

## Polygon labels and coverage order

Each tagged polygon gets its own coverage per run/member. Shared cells are
duplicated into each polygon, including all their levels and times. User labels
are preserved, with their string/integer type, in `mars:metadata.label`. No point
MPS request mapping is attached to area coverages.

**Order is run, then member, then polygon**, superseding #154's polygon-major
MultiPoint ordering for CovJSON area requests. Streaming emits one run at a time;
polygon-first would require deferring later polygons' data, potentially spilling
a whole request to disk. `encoder.area.area_coverage_order` is the single ordering
policy. Its docstring gives the one-line polygon-first alternative; callers do
not independently sort by tags.

## Decoder behavior and limitations

All area-MPS documents dispatch to the TimeSeries decoder, not the old area
decoders. The default xarray API and field methods read level-major composites:

- `to_xarray()` returns one canonical Dataset with time, member, level and points
  axes as specified in §9. There is **no `area_id`**. Labelled polygons retain
  separate overlapping point slots and a `label` coordinate.
- `to_xarray(legacy=True)` returns one Dataset per coverage (run/member/polygon),
  or a single Dataset for one coverage; dims are `(t, points)` or
  `(t, points, levelist)` for multiple levels. Missing values become NaN.
- `to_field_dicts()` and `to_fieldlist()` retain geography and values; FieldLists
  do not carry per-point labels. The latter needs earthkit-data.
- `get_coordinates()` and `to_geojson()` traverse the actual composite/time rows.
  GeoJSON has one Point feature per composite entry and valid time per coverage.
- `to_geotiff()` raises `TypeError: Timeseries domain cannot be converted to GeoTIFF.`
- **Unlabelled overlapping polygons remain ambiguous**: unmapped MPS has no area
  identity, so canonical xarray / field methods reject shared cells as genuine
  duplicates. `legacy=True`, coordinates and GeoJSON remain usable. This is a
  gap in the guide's broad decoder claim, not a newly invented identity protocol.
  Labels avoid the ambiguity. No collision guard is relaxed by this change.

Tests retain an explicitly named `multipoint_field_view` for the old MultiPoint
decoder fixtures (including their area_id behavior). Raw MPS grouping, ordering,
coordinates, null rows and public decoder routes are independently asserted in
`tests/test_area_mps_encoders.py`; the projection is not a streaming byte oracle.
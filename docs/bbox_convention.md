# Bounding-box conventions

Status: 10 December 2026. **polytope-mars #108 is merged to develop.** This document
replaces the earlier signed-longitude-only proposal. The actual request interface
accepts wrapped longitudes and meridian crossings; it does **not** reject every
west > east input. See [CHANGES_GUIDE.md](CHANGES_GUIDE.md), §§5 and migration notes.

## Corner order

A boundingbox feature takes **south-west, then north-east**, with each point in
the configured axes order (default latitude, longitude):

```json
{"feature": {"type": "boundingbox",
             "points": [[44.9, 10.1], [45.1, 10.3]]}}
```

Require −90 ≤ south ≤ north ≤ 90. North-first input is rejected with an error,
not silently reordered. The same validation applies with legacy CovJSON output
or Tensogram; a format switch does not restore the old request interpretation.

| Interface | Coordinate structure |
|---|---|
| polytope-mars, default axes | [[south, west], [north, east]] |
| MARS area notation | north / west / south / east |
| Common longitude-first flat bbox | [west, south, east, north] |

Reshape by meaning and axes; do not copy MARS's north-first order directly into
the two-corner feature. This is a notation comparison, not a new MARS-area request
key or a general promise of identical grid-edge selection.

## Eastward longitude sweep

Longitude runs eastward from west to east. Signed and wrapped representations
such as −10 and 350 denote the same longitude. Explicit east = west + 360 asks
for a full circle; equal endpoints denote zero width.

| West → east | Meaning |
|---|---|
| −0.1 → 0.1 | narrow prime-meridian crossing |
| 359.9 → 0.1 | equivalent wrapped prime-meridian crossing; accepted |
| 170 → −170 | antimeridian crossing; split internally |
| 350 → −10 | one longitude written two ways; zero width |
| 10 → 370 | explicit 360-degree sweep |

For west > east the implementation normalizes/splits as needed; the raw numeric
comparison alone does not say whether a wrapped input crosses longitude 0 or 180.
For west ≤ east the explicit interval is retained, including deliberately wide
boxes and full sweeps. Do not reinterpret every request as the shorter arc.

Example crossing the antimeridian:

```json
{"feature": {"type": "boundingbox", "points": [[-21, 176], [-12, -178]]}}
```

The caller does not need to split this into two requests. Do not use a north-first
form such as `[[1, -0.1], [-1, 0.1]]`; the valid form is
`[[-1, -0.1], [1, 0.1]]`, or its equivalent wrapped-longitude version.

## Limits and open points

- Exact inclusion of points on box edges is not pinned down by this guide.
- Output longitudes can use the grid's wrapped convention; compare coordinates
  modulo 360 when matching physical locations.
- These rules are for bounding boxes. Polygon cyclic-longitude/antimeridian
  limitations remain; a polygon is not a documented workaround for every crossing.
- No historical point-count, performance or byte-identity measurement from the
  exploratory proposal is asserted as a property of the current deployment.

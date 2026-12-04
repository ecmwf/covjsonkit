<!-- | :warning: This project is BETA and will be experimental for the foreseeable future. Interfaces and functionality are likely to change. DO NOT use this software in any project/software that is operational. |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -->

<h3 align="center">
<img src="./docs/images/ECMWF_logo.svg.png" width=60%>
</br>

# covjsonkit

<p align="center">
  <a href="https://github.com/ecmwf/covjsonkit/actions/workflows/ci.yaml">
  <img src="https://github.com/ecmwf/covjsonkit/actions/workflows/ci.yaml/badge.svg" alt="ci">
</a>
  <a href="https://codecov.io/gh/ecmwf/covjsonkit"><img src="https://codecov.io/gh/ecmwf/covjsonkit/branch/develop/graph/badge.svg"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>
  <a href="https://github.com/ecmwf/covjsonkit/releases"><img src="https://img.shields.io/github/v/release/ecmwf/covjsonkit?color=blue&label=Release&style=flat-square"></a>
  <a href="https://github.com/ecmwf/codex/raw/refs/heads/main/Project%20Maturity">
    <img src="https://github.com/ecmwf/codex/raw/refs/heads/main/Project%20Maturity/incubating_badge.svg" alt="Project Maturity">
  </a>
</p>
<p align="center">
  <a href="#concept">Concept</a> •
  <a href="#installation">Installation</a> •
  <a href="#example">Example</a> •
  <a href="#testing">Testing</a>
</p>

## Concept

Covjsonkit is an ECMWF library for encoding and decoding coverageJSON files/objects of meteorlogical features such as vertical profiles and time series.

* Encodes and decodes CoverageJSON objects
* Convert CoverageJSON files to and from xarray
* Works in conjunction with ECMWFs Polytope feature extraction library

Current features implemented:

* Time Series
* Vertical Profile
* Bounding Box
* Frame
* Path
* Wkt Polygons
* Shapefiles

> \[!IMPORTANT\]
> This software is **Incubating** and subject to ECMWF's guidelines on [Software Maturity](https://github.com/ecmwf/codex/raw/refs/heads/main/Project%20Maturity).

## Installation

Install the covjsonkit with Python 3 (>=3.7) from GitHub directly with the command

    python3 -m pip install git+ssh://git@github.com/ecmwf/covjsonkit.git@develop

or from PyPI with the command

    python3 -m pip install covjsonkit

## Example

The library consists of an encoder and a decoder element. The decoder can be used to decode valid coverageJSON files that can be then be edited and accessed via the api. It can also be used to convert to ther formats such as xarray.

### Decoder

```Python
from covjsonkit.api import Covjsonkit

decoder = Covjsonkit().decode(coverage.covjson)

print(decoder.type)
print(decoder.parameters)
print(decoder.get_referencing())

ds = decoder.to_xarray()
```


### Encoder

The following example encodes data output from the polytope feature extraction library assuming polytope_output is a valid output from polytope.

```Python
from covjsonkit.api import Covjsonkit

encoder = Covjsonkit().encode("CoverageCollection", "BoundingBox")
res = encoder.from_polytope(polytope_output)
```

### Streaming encoder

`covjsonkit.stream.CovjsonStreamEncoder` writes a CoverageJSON document piece by piece from a stream of blocks (a header, then per field group its coordinates, values and an end marker). Use it when the result can be too large to build as one Python object; it is the encoder [polytope-mars](https://github.com/ecmwf/polytope-mars) uses for its `covjson` output format. It needs no polytope dependency: the blocks are read by their attributes only (see [Blocks](#blocks)).

What is bounded, and what is not:

* The array text (coordinates and values) of the streamed domains (`MultiPoint`, and `Trajectory` with `time_axis == "hdate"`) is sliced into fragments of at most `max_fragment_bytes` (8 MiB by default), each holding at least one point. The encoder never holds the text of a whole streamed block.
* Structural fragments (the collection's opening, a coverage's opening with its metadata and `t` axis, range headers and closers, the closing `referencing` and `parameters`) are written whole and are **not** capped by `max_fragment_bytes`.
* A streamed group with several levels keeps the coordinates of the whole group until its values start.
* The buffered domains (`PointSeries`, `VerticalProfile`, `Trajectory` other than `hdate`) keep all their groups, arrays included, and serialise all their coverages in `end()`; they are expected to be small.
* The arrays of the blocks themselves are held by the caller.

> \[!NOTE\]
> The default remains the **legacy covjsonkit 0.2.26 layout** for existing block producers. Explicit `layout="spec"` (or `config["layout"]`) selects longitude-first x/y/(z) coordinates, split reference systems and spec ranges. Producers must supply spec valid times and `header.include_z`; this writer does not calculate forecast times.

#### Protocol

```Python
from covjsonkit.stream import CovjsonStreamEncoder

encoder = CovjsonStreamEncoder()                    # one instance per document
try:
    with open("result.covjson", "wb") as out:
        out.write(encoder.begin(header))
        for block in blocks:
            for fragment in encoder.encode_iter(block):
                out.write(fragment)
        for fragment in encoder.end_iter():         # fragmented final coverage + collection tail
            out.write(fragment)
finally:
    encoder.close()                                # also on errors / consumer cancellation
```

* `begin(header)` returns the opening bytes and must be called first.
* `encode_iter(block)` returns a generator of the block's fragments (`bytes`). The fragments of a block must be consumed **completely and in order** before the next block is passed to the encoder, because the encoder's state advances as they are produced. `encode(block)` is the buffered equivalent (`b"".join(encode_iter(block))`) and returns one `bytes` per block.
* Finalization with `end_iter()` (or the joining convenience `end()`) is **mandatory**: without it the output is not valid JSON. For buffered domains it also writes all coverages.
* `end_iter()` is the fragmented equivalent of `end()` and must be used for large area series. `end()` remains a joining convenience. `close()` is idempotent and releases temporary files without finishing the document; callers must use it in `finally` when consumption can stop early.
* The document is the concatenation of everything returned, in order. It is served as `content_type = "application/prs.coverage+json"`; `file_extension = "covjson"`. Both are attributes of the encoder.
* Missing values (NaN) are written as `null`.

#### `max_fragment_bytes`

The largest size of a fragment of array text from `encode_iter` (see above for what it does not cover). It defaults to 8 MiB (`covjsonkit.stream.DEFAULT_MAX_FRAGMENT_BYTES`) and can be given in two places:

* as the constructor argument: `CovjsonStreamEncoder(max_fragment_bytes=1_000_000)`;
* in the `config` dictionary: `CovjsonStreamEncoder({"max_fragment_bytes": 1_000_000})`. A truthy config value **overrides** the constructor argument; a falsy value (`None`, `0`, `""`, `False`) is ignored and the argument is used. polytope-mars forwards its validated `encoders.covjson` section as this dictionary.

The chosen value (the config value if truthy, else the argument) is converted with `int()` and the result must be positive, otherwise the constructor raises:

* accepted: integers; floats are truncated (`1.5` becomes 1); integer strings (`"7"`); `True` (as 1);
* `ValueError`: values `int()` cannot convert (`"1.5"`, `"x"`, `nan`, `None` or another non-number given as the argument), and a result of 0 or less (`0.5` becomes 0 and is rejected);
* `OverflowError`: `inf` (raised by `int()` as it is).

The limit is met by slicing the arrays of a block, and a fragment always holds at least one point, so a single point can exceed a limit smaller than its text.

#### Spec area MultiPointSeries

Select `layout="spec"`, `header.domain_type="MultiPointSeries"` and
`header.extra["series_kind"]="area"`. Each physical group is still one instant:
`group.coverage_key` identifies the run/member, `group.series_times` is its shared
planned time axis and `group.time_index` locates the instant. Groups of a series
must be consecutive; coordinates, tags and levels must stay identical. The writer
validates coordinate/value lengths and rejects changes rather than misaligning values.

One union run/member spill supplies all its polygons. `header.request_inventory`
contains `(polygon index, optional label)`, `header.tag_sets` is an append-only
table of sets of those pairs, and `block.tag_ids` maps each coordinate to a table
entry. Uniform and overlapping membership are supported; overlaps are replayed for
each polygon in request order. Coverage order is run, member, polygon, avoiding
request-wide polygon-major storage. Composite order is level-major. Missing
planned rows are null; wholly absent series/parameters are omitted.

`config["spill_memory_limit"]` is a strict non-negative integer byte count, default
**0 (disk-only)**. It caps all retained values together, not each parameter; on
overflow the whole spill moves to a system temporary file. Disk reads/writes and
JSON arrays are fragmented; no mmap or composite text cache can grow with steps.
Provision disk for `8 × union points × levels × times × present parameters` for
one active run/member. Disk errors propagate; success, errors and explicit
`close()` release files. `spill_bytes` and `spill_bytes_max` expose disk writes.
`memory_reservation()` returns fixed RAM and per-point live-storage allowances
for a caller's extraction budget (in addition to twice `max_fragment_bytes`).
Spill-row descriptors must also be budgeted, as polytope-mars does.


#### Spec point identity and optional buffer bound

Spec point `MultiPointSeries` is distinct from area MPS. Producers use
`feature_type="timeseries"`, canonical request inventory/tags, and `group.series_key`
for raw run/member identity. PM marks these headers with `extra["series_kind"]="point"`;
only the explicit `"area"` marker selects area spill/extraction semantics.

Point MPS writes unique cells sorted latitude then longitude, **point-major** levels,
`mars:pointCompositeIndices` in request order (including duplicates), and optional
`mars:pointLabels`. PointSeries/position/VerticalProfile expand tags in request
order with typed labels and null cells. Area MPS has no point mapping extension.

Point writers buffer their groups and assemble output in `end()`/`end_iter()`.
`config["max_point_buffer_bytes"]` is optional: **None by default (unlimited)**,
or a strict positive integer enabling a conservative retained-array/output-model
refusal bound. It does not cap the producer's prior whole-tree get or process RSS.
Oversize configured buffers raise `ValueError` before output. The estimate is
reported as `point_buffer_estimated_bytes_max` even without a cap. This setting
does not affect legacy output, areas or Tensogram. `close()` releases both point
buffers and area spill files; cancellable consumers must own it in `finally`.


#### Domain types

| `header.domain_type` | Written |
| --- | --- |
| `MultiPoint` | streamed as the blocks arrive |
| spec `MultiPointSeries` with `extra["series_kind"] == "area"` | bounded RAM/disk spill per run/member, fragmented polygons on series completion and `end_iter()` |
| spec point `MultiPointSeries` (no area marker) | buffered point-major assembly, mappings/labels, optional point-buffer refusal bound |
| `Trajectory` with `time_axis == "hdate"` | streamed as the blocks arrive |
| `PointSeries`, `VerticalProfile`, other `Trajectory` | buffered and written by `end()` (expected to be small; their coverages cut across field groups: PointSeries is point-major by default (or series-major), Trajectory writes one coverage per series) |
| anything else, including `shapefile` | not supported: `end()` raises `ValueError("Unsupported domain type ...")` once the stream held a *completed* group (one with its group end; an unfinished group is filtered out, and a stream without completed groups ends as an empty collection) |

A header with `domain_type` `"shapefile"` is announced as `MultiPoint` by `begin()` but is nevertheless not supported.

#### Errors

* `RuntimeError`: `end()` called before `begin()`; in a streamed domain, a values block before the coordinates of its group.
* `ValueError` (`OverflowError` for `inf`): invalid `max_fragment_bytes` (when the encoder is created); unsupported domain type (from `end()`, only once a completed group was buffered).
* `encode_iter` is lazy: the checks of a block run when its fragments are consumed, not when `encode_iter` is called.

#### Blocks

The authoritative definitions are the dataclasses in polytope-mars' `polytope_mars/blocks.py`; the encoder only needs these attributes:

| Object | Attributes |
| --- | --- |
| header | `feature_type`, `domain_type`, `time_axis`, `parameters` (each with `id`, `shortname`, `name`, `unit`, `description`), `referencing_coordinates`, `extra` |
| group (`block.group`) | `index`, `t`, `params`, `levels`, `n_points`, `mars_metadata` |
| coordinates block | `group`, `lat`, `lon` (float arrays) |
| values block | `group`, `param`, `level`, `values` (float array, NaN = missing) |
| group end | `group` only |

Per group the order is: coordinates, then the values of every parameter at every level, then the group end. A block is recognised by its attributes: with `lat` it is a coordinates block, with `values` and `param` a values block, anything else ends its group. Further rules:

* an empty `group.levels` means the single level 0;
* `group.n_points` is the number of horizontal points of the group: the total length of `lat` over its coordinates blocks (the points per parameter and level). Only the streamed domains use it: they write `[n_points * max(1, len(levels))]` as the `shape` of each range before its values are known, and do not check it against the values actually sent, so a wrong `n_points` gives a wrong `shape`. The buffered domains ignore it and derive their range shapes from the layout of the domain;
* a group is identified by the *object* identity of `block.group` (not `group.index`): a block whose `group` is a different object from the previous block's starts a new group. In the streamed domains a group is one coverage; the buffered domains build coverages from the groups in `end()`, combining consecutive groups with equal `mars_metadata` and `levels` into one series (`PointSeries`, `Trajectory`) and expanding one group into several coverages (one per point, and per level for `PointSeries`; `VerticalProfile` one per point and group). A group without its group end is not written by the buffered domains;
* a values block's `param` must be the `id` of one of the header's `parameters`.

See the docstring of `covjsonkit/stream.py` for the details.

### Config

Covjsonkit uses a config to determine what parameter metadata to use, an example can be found in [example_config.json](example_config.json). This will automatically be loaded at runtime to point to the correct parameter metadata files.

The example config has to be stored in one of the following places:

1. System-wide configuration in /etc/covjsonkit/config.json (and yaml)
2. User configuration in ~/.covjsonkit.json (and yaml)

Users can add their own parameter metadata in the [data directory](covjsonkit/data/) by add ing a new directory containing a param.json, param_id.json, and units.json in a format the same as can be found in [ecmwf directory](covjsonkit/data/ecmwf/). Then edit the config to point to your newly named directory.

If users want to pass in their own config tehy can do this as a python dictioanry in the following way:

```Python
encoder = Covjsonkit(cf).encode("CoverageCollection", "BoundingBox")
```

Where `cf` is a valid covjsonkit config.
## Testing

Python unit tests can be run with pytest:

    python -m pytest

When a pull request is merged into develop or main a github actions CI pipeline is triggered to test formatting and unit tests.

## Acknowledgements

Past and current funding and support is listed in the adjoining [Acknowledgements](./ACKNOWLEDGEMENTS.rst).

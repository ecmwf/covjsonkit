"""Peak RSS of streaming one large MultiPoint coverage, as a subprocess probe.

Run it directly to measure; it prints one JSON line::

    python tests/stream_memory_probe.py [n_points]
    python tests/stream_memory_probe.py [n_points] --series N_STEPS [--params P] [--levels L] [--spill-limit B]

``--series`` streams one MultiPointSeries coverage (``P`` parameters x ``N_STEPS`` steps x ``L`` levels
of ``n_points`` points each; the blocks are made one group at a time, inside the measured region, so
the probe itself holds one block of values) to check that the writer's memory does not follow the
number of steps.  ``--spill-limit`` sets the encoder's ``spill_memory_limit`` (0: values wait in spill files on
disk; default: the encoder's, values of a small coverage wait in memory).

The blocks are duck-typed stand-ins for polytope-mars' ``CoordsBlock`` / ``ValuesBlock`` / ``GroupEnd``.
The process' peak RSS is reset once the arrays are allocated (``/proc/self/clear_refs``, so the peak a
parent process left behind does not mask the measurement), hence the reported growth is what encoding
costs on top of the data itself.  ``test_stream_memory.py`` asserts the bounds.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
from types import SimpleNamespace

import numpy as np

from covjsonkit.stream import CovjsonStreamEncoder


def peak_rss_bytes() -> int:
    """Peak resident set size of this process since the last :func:`reset_peak_rss`."""
    try:
        with open("/proc/self/status", "r") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    # ru_maxrss is in bytes on macOS, in KiB elsewhere
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def reset_peak_rss() -> bool:
    """Forget the peak RSS so far (Linux >= 4.0); ``False`` when the kernel does not allow it."""
    try:
        with open("/proc/self/clear_refs", "w") as clear_refs:
            clear_refs.write("5")
    except OSError:
        return False
    return True


def one_coverage(n_points: int):
    """Header and blocks of one coverage of ``n_points`` points with one parameter."""
    param = SimpleNamespace(id="167", shortname="2t", name="2 metre temperature", unit="K", description="")
    header = SimpleNamespace(
        feature_type="boundingbox",
        domain_type="MultiPoint",
        time_axis="date",
        parameters=(param,),
        mars_metadata={},
        referencing_coordinates=("latitude", "longitude", "levelist"),
        extra={},
    )
    group = SimpleNamespace(
        index=0,
        path={},
        t=("2024-01-01T00:00:00Z",),
        params=("167",),
        levels=(),
        n_points=n_points,
        mars_metadata={"class": "od", "stream": "oper", "number": 0, "step": 0},
    )
    coords = SimpleNamespace(
        group=group,
        lat=np.linspace(-90.0, 90.0, n_points),
        lon=np.linspace(0.0, 359.9, n_points),
    )
    values = SimpleNamespace(
        group=group,
        param="167",
        level=None,
        values=np.linspace(200.0, 320.0, n_points),
    )
    return header, [coords, values, SimpleNamespace(group=group)]


def measure(n_points: int) -> dict:
    header, blocks = one_coverage(n_points)
    encoder = CovjsonStreamEncoder()
    gc.collect()
    peak_reset = reset_peak_rss()
    baseline = peak_rss_bytes()

    total = len(encoder.begin(header))
    n_fragments = 0
    largest = 0
    for block in blocks:
        for fragment in encoder.encode_iter(block):
            n_fragments += 1
            largest = max(largest, len(fragment))
            total += len(fragment)
    total += len(encoder.end())

    peak = peak_rss_bytes()
    return {
        "n_points": n_points,
        "document_bytes": total,
        "n_fragments": n_fragments,
        "largest_fragment_bytes": largest,
        "max_fragment_bytes": encoder.max_fragment_bytes,
        "peak_was_reset": peak_reset,
        "baseline_rss_bytes": baseline,
        "peak_rss_bytes": peak,
        "peak_rss_growth_bytes": peak - baseline,
    }


def series_blocks(n_points: int, n_steps: int, n_params: int, n_levels: int, lat, lon):
    """Header and a lazy iterator over the blocks of one MultiPointSeries coverage."""
    params = tuple(
        SimpleNamespace(id=str(100 + i), shortname=f"p{i}", name=f"parameter {i}", unit="K", description="")
        for i in range(n_params)
    )
    header = SimpleNamespace(
        feature_type="boundingbox",
        domain_type="MultiPointSeries",
        time_axis="date",
        parameters=params,
        mars_metadata={},
        referencing_coordinates=("latitude", "longitude", "levelist"),
        extra={},
    )
    times = tuple(f"2024-01-01T{h:02d}:00:00Z" for h in range(n_steps))
    levels = tuple(str(500 + 100 * i) for i in range(n_levels)) if n_levels > 1 else ()

    def blocks():
        for step in range(n_steps):
            group = SimpleNamespace(
                index=step,
                path={},
                t=times,
                params=tuple(p.id for p in params),
                levels=levels,
                n_points=n_points,
                mars_metadata={"class": "od", "number": 0},
                coverage_key=("2024-01-01T00:00:00Z", 0),
                step_index=step,
            )
            yield SimpleNamespace(group=group, lat=lat, lon=lon)
            for p in params:
                for level in levels or (None,):
                    yield SimpleNamespace(
                        group=group, param=p.id, level=level, values=np.full(n_points, 200.0 + step + 0.5)
                    )
            yield SimpleNamespace(group=group)

    return header, blocks()


def measure_series(
    n_points: int, n_steps: int, n_params: int = 3, n_levels: int = 2, spill_memory_limit: int | None = None
) -> dict:
    lat = np.linspace(-90.0, 90.0, n_points)
    lon = np.linspace(0.0, 359.9, n_points)
    header, blocks = series_blocks(n_points, n_steps, n_params, n_levels, lat, lon)
    kwargs = {} if spill_memory_limit is None else {"spill_memory_limit": spill_memory_limit}
    encoder = CovjsonStreamEncoder(**kwargs)
    gc.collect()
    peak_reset = reset_peak_rss()
    baseline = peak_rss_bytes()

    total = len(encoder.begin(header))
    largest = 0
    for block in blocks:
        for fragment in encoder.encode_iter(block):
            largest = max(largest, len(fragment))
            total += len(fragment)
    for fragment in encoder.end_iter():
        largest = max(largest, len(fragment))
        total += len(fragment)

    peak = peak_rss_bytes()
    return {
        "n_points": n_points,
        "n_steps": n_steps,
        "n_params": n_params,
        "n_levels": n_levels,
        "spilled_bytes": n_points * max(1, n_levels) * n_steps * n_params * 8,
        "document_bytes": total,
        "largest_fragment_bytes": largest,
        "max_fragment_bytes": encoder.max_fragment_bytes,
        "spill_memory_limit": encoder.spill_memory_limit,
        "peak_was_reset": peak_reset,
        # the probe allocates nothing big before the baseline, so the unreset peak is the encoding's too
        "peak_is_valid": True,
        "baseline_rss_bytes": baseline,
        "peak_rss_bytes": peak,
        "peak_rss_growth_bytes": peak - baseline,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the peak RSS of streaming one large coverage.")
    parser.add_argument("n_points", nargs="?", type=int, default=5_000_000)
    parser.add_argument("--series", type=int, metavar="N_STEPS", help="stream a MultiPointSeries coverage")
    parser.add_argument("--params", type=int, default=3)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--spill-limit", type=int, default=None, help="spill_memory_limit in bytes (0: files)")
    args = parser.parse_args()
    if args.series:
        print(json.dumps(measure_series(args.n_points, args.series, args.params, args.levels, args.spill_limit)))
    else:
        print(json.dumps(measure(args.n_points)))

"""The streaming encoder's memory bound: peak RSS must not follow the size of a block.

The measurement runs in a subprocess (``stream_memory_probe.py``) so the peak RSS it reports is only
this encoding; run that module directly to see the numbers.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from covjsonkit.stream import DEFAULT_MAX_FRAGMENT_BYTES

PROBE = str(Path(__file__).with_name("stream_memory_probe.py"))
MB = 1024 * 1024


def _probe(n_points: int) -> dict:
    run = subprocess.run([sys.executable, PROBE, str(n_points)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    last = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else ""
    try:
        return json.loads(last)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"probe printed no measurement: {last!r}\n{run.stderr}") from exc


def test_peak_rss_growth_is_bounded_and_independent_of_the_block_size():
    small = _probe(1_000_000)
    big = _probe(5_000_000)
    if not (small["peak_was_reset"] and big["peak_was_reset"]):
        pytest.skip("this kernel does not support resetting the peak RSS via /proc/self/clear_refs")
    assert big["document_bytes"] > 300 * MB  # ~320 MB of JSON text out of 5M points
    assert big["largest_fragment_bytes"] <= DEFAULT_MAX_FRAGMENT_BYTES
    assert small["largest_fragment_bytes"] <= DEFAULT_MAX_FRAGMENT_BYTES
    assert big["peak_rss_growth_bytes"] < 100 * MB, big
    # five times the points for 5 times the text, but not for more memory
    assert big["peak_rss_growth_bytes"] < small["peak_rss_growth_bytes"] + 32 * MB, f"{small} vs {big}"


def _series_probe(n_points: int, n_steps: int, n_params: int = 3, n_levels: int = 2) -> dict:
    args = [str(n_points), "--series", str(n_steps), "--params", str(n_params), "--levels", str(n_levels)]
    run = subprocess.run([sys.executable, PROBE, *args], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_multipointseries_peak_rss_does_not_grow_with_the_number_of_steps():
    """One MultiPointSeries coverage of 3 parameters x 2 levels: the values wait in spill files on disk.

    Buffering them would add n_steps x n_composite x 3 x 8 bytes (115 MB more for 24 steps than for 4 at
    these sizes); the growth must instead stay within the MultiPoint writer's and not follow the steps.
    """
    few = _series_probe(100_000, 4)
    many = _series_probe(100_000, 24)
    assert many["document_bytes"] > 5 * few["document_bytes"] // 2  # six times the steps, six times the text
    assert many["spilled_bytes"] > 100 * MB
    assert many["largest_fragment_bytes"] <= DEFAULT_MAX_FRAGMENT_BYTES
    assert many["peak_rss_growth_bytes"] < 100 * MB, many
    assert many["peak_rss_growth_bytes"] < few["peak_rss_growth_bytes"] + 32 * MB, f"{few} vs {many}"
    # and within what the MultiPoint writer needs for a coverage of the same composite size
    flat = _probe(200_000)
    assert many["peak_rss_growth_bytes"] < flat["peak_rss_growth_bytes"] + 100 * MB, f"{flat} vs {many}"

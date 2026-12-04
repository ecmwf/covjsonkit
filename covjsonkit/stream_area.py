"""Budgeted spec area-series writer, isolated from the point-feature writers.

Only one run/member union is retained. Polygon partitions replay that same spill
in request order, duplicating overlaps without duplicating stored values. Disk
rows are read in bounded fragments (not mmap: mapped resident pages would escape
the RAM cap). Unnamed temporary files are closed on completion/error/cancellation.
"""

import tempfile

import numpy as np

from .stream import _FLOAT_CHARS, _dumps, _fragment_slices, float_list_bytes, spec_composite_tuples


def spill_limit(value):
    """Strict non-negative byte count; zero means disk-only."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("spill_memory_limit must be a non-negative integer number of bytes")
    return value


class _Spill:
    """Append-only field store with one cap across all parameters and levels."""

    def __init__(self, limit, fragment_bytes):
        self.limit = limit
        self.fragment_bytes = fragment_bytes
        self.rows = {}
        self.memory_bytes = 0
        self.file = None
        self.disk_bytes = 0

    def _write(self, values):
        offset = self.file.tell()
        for a, b in _fragment_slices(len(values), 8, self.fragment_bytes):
            self.file.write(values[a:b].tobytes())
        self.disk_bytes += values.nbytes
        return offset

    def put(self, key, values):
        if key in self.rows:
            raise ValueError("Duplicate area series field")
        if self.file is None and self.memory_bytes + values.nbytes <= self.limit:
            self.rows[key] = values.copy()
            self.memory_bytes += values.nbytes
            return
        if self.file is None:
            self.file = tempfile.TemporaryFile(prefix="covjson-area-")
            for old_key, old_values in self.rows.items():
                self.rows[old_key] = self._write(old_values)
            self.memory_bytes = 0
        self.rows[key] = self._write(values)

    def read(self, key, a, b):
        row = self.rows.get(key)
        if row is None:
            return np.full(b - a, np.nan)
        if self.file is None:
            return row[a:b]
        self.file.seek(row + 8 * a)
        raw = self.file.read(8 * (b - a))
        if len(raw) != 8 * (b - a):
            raise IOError("Truncated area series spill")
        return np.frombuffer(raw, dtype=np.float64)

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
        self.rows.clear()
        self.memory_bytes = 0


class AreaSeriesWriter:
    """Consumes structural area IR; never reads a polytope tree or unions tags."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.current = None
        self.spill = None
        self.spill_bytes = 0
        self.spill_bytes_max = 0

    def close(self):
        if self.spill is not None:
            self.spill.close()
            self.spill = None
        self.current = None
        self.lat = self.lon = self.tag_ids = None

    def encode_iter(self, block):
        try:
            if hasattr(block, "lat"):
                yield from self._coords(block)
            elif hasattr(block, "values") and hasattr(block, "param"):
                self._values(block)
            elif self.current is not None and self.group is not block.group:
                raise ValueError("Area GroupEnd does not match coordinates")
            elif self.current is not None and self.group.time_index == len(self.group.series_times) - 1:
                # Final planned instant: release before the next extraction unit is fetched.
                yield from self.finish()
        except BaseException:
            self.close()
            raise

    def _coords(self, block):
        g = block.group
        if g.coverage_key is None or not g.series_times:
            raise ValueError("Area series requires a planned identity and time axis")
        lat, lon = np.asarray(block.lat), np.asarray(block.lon)
        if lat.ndim != 1 or lon.shape != lat.shape or len(lat) != g.n_points:
            raise ValueError("Area coordinates must match group.n_points")
        if self.current is not None and g.coverage_key != self.current.coverage_key:
            yield from self.finish()
        if self.current is None:
            self.current = g
            self.lat, self.lon = lat.copy(), lon.copy()
            ids = getattr(block, "tag_ids", None)
            self.tag_ids = None if ids is None else np.asarray(ids).copy()
            self.spill = _Spill(self.encoder.spill_memory_limit, self.encoder.max_fragment_bytes)
            self.params = set()
        elif (
            tuple(g.series_times) != tuple(self.current.series_times)
            or tuple(g.levels) != tuple(self.current.levels)
            or not np.array_equal(lat, self.lat)
            or not np.array_equal(lon, self.lon)
            or not self._same_tags(getattr(block, "tag_ids", None))
        ):
            raise ValueError("Area series coordinates, tags, levels or planned times changed")
        if not 0 <= g.time_index < len(g.series_times):
            raise ValueError("Area time_index outside planned time axis")
        self.group = g

    def _same_tags(self, ids):
        if self.tag_ids is None or ids is None:
            return self.tag_ids is None and ids is None
        return np.array_equal(ids, self.tag_ids)

    def _values(self, block):
        if self.current is None or block.group is not self.group:
            raise ValueError("Area values before coordinates of their group")
        values = np.asarray(block.values, dtype=np.float64)
        if values.ndim != 1 or len(values) != len(self.lat):
            raise ValueError("Area values must match coordinates")
        levels = tuple(self.current.levels) or (None,)
        if block.level not in levels:
            raise ValueError("Area value level outside planned levels")
        self.spill.put((block.param, self.group.time_index, block.level), values)
        self.params.add(block.param)
        self.spill_bytes_max = max(self.spill_bytes_max, self.spill.disk_bytes)

    def _partitions(self):
        header = self.encoder.header
        if header.feature_type != "polygon":
            yield None, None
            return
        if self.tag_ids is None:
            raise ValueError("Polygon series requires per-point tags")
        table = getattr(header, "tag_sets", ())
        if self.tag_ids.shape != self.lat.shape or np.any(self.tag_ids < 0) or np.any(self.tag_ids >= len(table)):
            raise ValueError("Polygon tag ids outside request table")
        for index, label in header.request_inventory:
            membership = np.asarray([any(tag[0] == index for tag in tags) for tags in table], dtype=bool)
            mask = membership[self.tag_ids]
            if np.any(mask):
                yield label, mask

    def finish(self):
        if self.current is None:
            return
        try:
            if self.params:
                for label, mask in self._partitions():
                    yield from self._coverage(label, mask)
            self.spill_bytes += self.spill.disk_bytes
        finally:
            self.close()

    def _coverage(self, label, mask):
        enc, g = self.encoder, self.current
        n_points = len(self.lat) if mask is None else int(np.count_nonzero(mask))
        levels = tuple(g.levels) or (None,)
        n_composite = n_points * len(levels)
        meta = dict(g.mars_metadata)
        if label is not None:
            meta["label"] = label
        head = (b", " if enc.n_coverages else b"") + b'{"mars:metadata": ' + _dumps(meta)
        head += b', "type": "Coverage", "domain": {"type": "Domain", "axes": {"t": {"values": '
        head += _dumps(list(g.series_times)) + b'}, "composite": {"dataType": "tuple", "coordinates": '
        head += _dumps(enc._coordinates) + b', "values": ['
        enc.n_coverages += 1
        yield head
        first = True
        item = 2 * _FLOAT_CHARS + 32
        for level in levels:
            for a, b in _fragment_slices(len(self.lat), item, enc.max_fragment_bytes):
                lat, lon = self.lat[a:b], self.lon[a:b]
                if mask is not None:
                    lat, lon = lat[mask[a:b]], lon[mask[a:b]]
                body = spec_composite_tuples(lat, lon, level, enc._include_z)
                if body:
                    yield (b"" if first else b", ") + body
                    first = False
        yield b']}}}, "ranges": {'
        first_param = True
        for param in enc.header.parameters:
            if param.id not in self.params:
                continue
            enc._present.add(param.id)
            head = (b"" if first_param else b", ") + _dumps(param.shortname)
            head += b': {"type": "NdArray", "dataType": "float", "shape": '
            head += _dumps([len(g.series_times), n_composite])
            head += b', "axisNames": ["t", "composite"], "values": ['
            yield head
            first_param = False
            first = True
            for time_index in range(len(g.series_times)):
                for level in levels:
                    for a, b in _fragment_slices(len(self.lat), _FLOAT_CHARS + 2, enc.max_fragment_bytes):
                        values = self.spill.read((param.id, time_index, level), a, b)
                        if mask is not None:
                            values = values[mask[a:b]]
                        body = float_list_bytes(values)
                        if body:
                            yield (b"" if first else b", ") + body
                            first = False
            yield b"]}"
        yield b"}}"

import logging
import time

from .encoder import (
    Encoder,
    add_label,
    anoffset_timedelta,
    expand_points_by_tags,
    is_reanalysis,
    range_shape,
    tag_sort_key,
    valid_time,
)


class Position(Encoder):
    def __init__(self, type, domaintype):
        super().__init__(type, domaintype)
        self.covjson["domainType"] = "PointSeries"
        self.covjson["coverages"] = []

    def add_coverage(self, mars_metadata, coords, values, include_z=False):
        new_coverage = {}
        new_coverage["mars:metadata"] = {}
        new_coverage["type"] = "Coverage"
        new_coverage["domain"] = {}
        new_coverage["ranges"] = {}
        self.add_mars_metadata(new_coverage, mars_metadata)
        self.add_domain(new_coverage, coords, include_z)
        self.add_range(new_coverage, values)
        self.covjson["coverages"].append(new_coverage)
        # cov = Coverage.model_validate_json(json.dumps(new_coverage))
        # self.pydantic_coverage.coverages.append(cov)

    def add_domain(self, coverage, coords, include_z=False):
        coverage["domain"]["type"] = "Domain"
        axes = {}
        axes["x"] = {"values": coords["longitude"]}
        axes["y"] = {"values": coords["latitude"]}
        if include_z:
            axes["z"] = {"values": coords["levelist"]}
        axes["t"] = {"values": coords["t"]}
        coverage["domain"]["axes"] = axes

    def add_range(self, coverage, values):
        values = self._present_values(values)
        for parameter in values.keys():
            param = self.convert_param_id_to_param(parameter)
            coverage["ranges"][param] = {}
            coverage["ranges"][param]["type"] = "NdArray"
            coverage["ranges"][param]["dataType"] = "float"
            shape, axis_names = range_shape(values[parameter], "t")
            coverage["ranges"][param]["shape"] = shape
            coverage["ranges"][param]["axisNames"] = axis_names
            coverage["ranges"][param]["values"] = values[
                parameter
            ]  # [values[parameter][val][0] for val in values[parameter].keys()]

    def add_mars_metadata(self, coverage, metadata):
        coverage["mars:metadata"] = metadata

    def _set_references(self, include_z):
        refs = [
            {
                "coordinates": ["x", "y"],
                "system": {
                    "type": "GeographicCRS",
                    "id": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                },
            },
            {
                "coordinates": ["t"],
                "system": {"type": "TemporalRS", "calendar": "Gregorian"},
            },
        ]
        if include_z:
            refs.append(
                {
                    "coordinates": ["z"],
                    "system": {"type": "VerticalCRS"},
                }
            )
        self.covjson["referencing"] = refs

    def from_xarray(self, datasets):
        """
        Converts an xarray dataset or a list of xarray datasets into an OGC CoverageJSON
        coverageCollection of type PointSeries.

        Args:
            datasets (Union[xarray.Dataset, List[xarray.Dataset]]): An xarray dataset or a list of xarray datasets.

        Returns:
            dict: The CoverageJSON representation of the coverage collection.
        """
        if not isinstance(datasets, list):
            datasets = [datasets]

        self.covjson["type"] = "CoverageCollection"
        self.covjson["domainType"] = "PointSeries"
        self.covjson["coverages"] = []

        include_z = "levelist" in datasets[0].coords

        # Add reference system
        self._set_references(include_z)

        for data_var in datasets[0].data_vars:
            data_var = self.convert_param_to_param_id(data_var)
            self.add_parameter(data_var)

        for dataset in datasets:
            # Process each "number" in the dataset
            for num in dataset["number"].values:
                dv_dict = {}
                for dv in dataset.data_vars:
                    dv_dict[dv] = dataset[dv].sel(number=num).values[0][0][0][0].tolist()

                mars_metadata = {}
                for metadata in dataset.attrs:
                    mars_metadata[metadata] = dataset.attrs[metadata]
                mars_metadata["number"] = int(num)

                self.add_coverage(
                    mars_metadata,
                    {
                        "latitude": [float(x) for x in dataset["latitude"].values],
                        "longitude": [float(x) for x in dataset["longitude"].values],
                        "levelist": [float(x) for x in dataset["levelist"].values] if include_z else None,
                        "t": [str(x) for x in dataset["t"].values],
                    },
                    dv_dict,
                    include_z=include_z,
                )

        return self._finalize_collection()

    def from_polytope(self, result, date_key: str = "date") -> dict:
        """Encode a polytope ``TensorIndexTree`` result into a PointSeries (Position) CoverageJSON collection.

        A requested point whose values are all ``None`` is not dropped: it is emitted, in request
        order, with its label and ``null`` range values. Only a date with no data for any point is
        omitted (``ValueError`` if there is none left). See ``docs/TIMESERIES_LABELS.md``.

        Args:
            result: The polytope ``TensorIndexTree`` containing the data to be converted.
            date_key: Tree axis name to treat as the time dimension
                (``"date"`` for forecasts, ``"hdate"`` for hindcast/reforecast).
        Returns:
            dict: The CoverageJSON representation of the coverage collection.
        """
        coords = {}
        mars_metadata = {}
        range_dict = {}
        fields = {}
        fields["lat"] = 0
        fields["param"] = 0
        fields["number"] = [0]
        fields["step"] = [0]
        fields["dates"] = []
        fields["levels"] = [0]
        fields["has_level_axis"] = False

        start = time.time()
        logging.debug("Tree walking starts at: %s", start)  # noqa: E501
        self.walk_tree(result, fields, coords, mars_metadata, range_dict, date_key=date_key)
        end = time.time()
        delta = end - start
        logging.debug("Tree walking ends at: %s", end)  # noqa: E501
        logging.debug("Tree walking takes: %s", delta)  # noqa: E501

        start = time.time()
        logging.debug("Coords creation: %s", start)  # noqa: E501

        include_z = fields["has_level_axis"]
        self._set_references(include_z)

        coordinates = {}

        levels = fields["levels"]
        if fields["param"] == 0 or not fields["dates"]:
            return self._finalize_collection()
        for para in fields["param"]:
            self.add_parameter(para)

        logging.debug("The parameters added were: %s", self.parameters)  # noqa: E501

        # The points can differ from date to date: a requested point that first appears at a later
        # date is a point of that date's coverages (not dropped), as in the streaming encoder.
        for date in fields["dates"]:
            coordinates[date] = []
            for i in range(len(coords[date]["composite"])):
                coordinates[date].append(
                    {
                        "latitude": [coords[date]["composite"][i][0]],
                        "longitude": [coords[date]["composite"][i][1]],
                        "levelist": [levels[0]],
                    }
                )
                coordinates[date][i]["t"] = []
                for level in fields["levels"]:
                    for num in fields["number"]:
                        for para in fields["param"]:
                            for step in fields["step"]:
                                coordinates[date][i]["t"].append(
                                    valid_time(date, step, anoffset=anoffset_timedelta(mars_metadata))
                                )
                            break
                        break
                    break

        logging.debug("Coordinates created: %s", coordinates)  # noqa: E501

        end = time.time()
        delta = end - start
        logging.debug("Coords creation: %s", end)  # noqa: E501
        logging.debug("Coords creation: %s", delta)  # noqa: E501

        start = time.time()
        logging.debug("Coverage creation: %s", start)  # noqa: E501

        logging.debug("The fields retrieved were: %s", fields)  # noqa: E501
        logging.debug("The range_dict created was: %s", range_dict)  # noqa: E501

        date_entries = {
            date: expand_points_by_tags(coords[date].get("tags"), len(coords[date]["composite"]))
            for date in fields["dates"]
        }

        # Request order: the n-th requested point of every date, then the next one.
        for index in range(max(len(entries) for entries in date_entries.values())):
            for date in fields["dates"]:
                if index >= len(date_entries[date]):
                    continue
                i, label = date_entries[date][index]
                for num in fields["number"]:
                    for level in fields["levels"]:
                        val_dict = {}
                        for para in fields["param"]:
                            val_dict[para] = []
                            for step in fields["step"]:
                                key = (date, level, num, para, step)
                                try:
                                    val_dict[para].append(range_dict[key][i])
                                except IndexError:
                                    logging.debug(
                                        f"Index {i} out of range for key {key} in range_dict. "
                                        f"Available keys: {list(range_dict.keys())}"
                                    )
                                    raise IndexError(
                                        f"Key {key} not found in range_dict. "
                                        f"Please ensure all axes are compressed in config"
                                    )
                        mm = mars_metadata.copy()
                        mm["number"] = num
                        mm["levelist"] = level
                        coordinates[date][i]["levelist"] = [level]
                        mm.pop("step", None)
                        if is_reanalysis(mars_metadata, date_key):
                            # Reanalysis (class=ce, stream=efcl): expose only the
                            # valid-time; drop the scalar forecast-date metadata.
                            mm.pop("Forecast date", None)
                        else:
                            mm["Forecast date"] = date
                        add_label(mm, label)
                        self.add_coverage(mm, coordinates[date][i], val_dict, include_z)

        end = time.time()
        delta = end - start
        logging.debug("Coverage creation: %s", end)  # noqa: E501
        logging.debug("Coverage creation: %s", delta)  # noqa: E501

        return self._finalize_collection()

    def from_polytope_reforecast(self, result) -> dict:
        """Encode reforecast/reanalysis data into a PointSeries (Position) collection.

        For legacy merged trees (no independent ``time`` axis) this delegates to
        :meth:`from_polytope` with ``date_key="hdate"``. For separate-datetime
        (``class=ce``) trees where ``date``, ``hdate`` and ``time`` are independent
        axes, the reference datetime is ``hdate + time`` and one coverage is
        produced per ``(point, levelist, number, reference)`` with a ``t`` axis
        spanning ``reference + step`` across all steps.
        """
        if not self._tree_has_axis(result, "time"):
            return self.from_polytope(result, date_key="hdate")

        include_z = self._tree_has_axis(result, "levelist")
        self._set_references(include_z)

        coverages, param_order = self._reforecast_coverages(result, by_step=False, by_tag=True)
        for para in param_order:
            self.add_parameter(para)

        tag_indices = {}
        for cov in coverages:
            series_by_point = {}
            for (valid, lat, lon, level), values in cov["entries"].items():
                series_by_point.setdefault((lat, lon, level), {})[valid] = values
            for (lat, lon, level), series in series_by_point.items():
                times = sorted(series)
                coords = {"latitude": [lat], "longitude": [lon], "levelist": [level], "t": times}
                val_dict = {para: [series[t].get(para) for t in times] for para in param_order}
                self.add_coverage(dict(cov["meta"]), coords, val_dict, include_z)
                tag_indices[id(self.covjson["coverages"][-1])] = cov["tag_index"]

        self.covjson["coverages"].sort(
            key=lambda coverage: (
                tag_sort_key(tag_indices.get(id(coverage))),
                coverage["domain"]["axes"]["y"]["values"][0],
                coverage["domain"]["axes"]["x"]["values"][0],
                coverage["mars:metadata"].get("Forecast date", coverage["domain"]["axes"]["t"]["values"][0]),
                coverage["mars:metadata"].get("number", 0),
                coverage["domain"]["axes"].get("z", {"values": [0]})["values"][0],
            )
        )
        return self._finalize_collection()

    def from_polytope_month(self, result):
        coords = {}
        mars_metadata = {}
        range_dict = {}
        fields = {}
        fields["lat"] = 0
        fields["param"] = 0
        fields["number"] = [0]
        fields["years"] = []
        fields["months"] = []
        fields["dates"] = []
        fields["levels"] = [0]
        fields["has_level_axis"] = False

        start = time.time()
        logging.debug("Tree walking starts at: %s", start)  # noqa: E501
        self.walk_tree_month(result, fields, coords, mars_metadata, range_dict)
        end = time.time()
        logging.debug("Tree walking ends at: %s", end)  # noqa: E501
        logging.debug("Tree walking takes: %s", end - start)  # noqa: E501

        start = time.time()
        logging.debug("Coords creation: %s", start)  # noqa: E501

        include_z = fields["has_level_axis"]
        self._set_references(include_z)

        if fields["param"] == 0 or not fields["dates"]:
            return self._finalize_collection()
        for para in fields["param"]:
            self.add_parameter(para)

        logging.debug("The parameters added were: %s", self.parameters)  # noqa: E501

        if not fields["dates"]:
            raise ValueError("No year/month data was found in the result tree.")

        # The months form one series: a point that first appears at a later month is a point of the
        # whole series, with null values at the months it lacks.
        self._union_series_points(coords, range_dict, fields["dates"], empty=[None])
        points = len(coords[fields["dates"][0]]["composite"])

        # Build one coordinate entry per point per level; the t axis is all months.
        entries = expand_points_by_tags(coords[fields["dates"][0]].get("tags"), points)

        coordinates = []
        for i, label in entries:
            for level in fields["levels"]:
                coord_entry = {
                    "latitude": [coords[fields["dates"][0]]["composite"][i][0]],
                    "longitude": [coords[fields["dates"][0]]["composite"][i][1]],
                    "levelist": [level],
                    "t": [f"{date}-01T00:00:00Z" for date in fields["dates"]],
                }
                coordinates.append((i, label, level, coord_entry))

        end = time.time()
        logging.debug("Coords creation: %s", end)  # noqa: E501
        logging.debug("Coords creation takes: %s", end - start)  # noqa: E501

        start = time.time()
        logging.debug("Coverage creation: %s", start)  # noqa: E501

        logging.debug("The points found were: %s", points)  # noqa: E501
        logging.debug("The fields retrieved were: %s", fields)  # noqa: E501
        logging.debug("The range_dict created was: %s", range_dict)  # noqa: E501

        for i, label, level, coord_entry in coordinates:
            for num in fields["number"]:
                val_dict = {}
                for para in fields["param"]:
                    val_dict[para] = []
                    for date in fields["dates"]:
                        key = (date, level, num, para)
                        try:
                            val_dict[para].extend(range_dict[key][i])
                        except (KeyError, IndexError) as exc:
                            logging.debug(
                                "Key %s not found or index %s out of range in range_dict: %s",
                                key,
                                i,
                                exc,
                            )
                            raise
                mm = mars_metadata.copy()
                mm["number"] = num
                mm["levelist"] = level
                add_label(mm, label)
                self.add_coverage(mm, coord_entry, val_dict, include_z)

        end = time.time()
        logging.debug("Coverage creation: %s", end)  # noqa: E501
        logging.debug("Coverage creation takes: %s", end - start)  # noqa: E501

        return self._finalize_collection()

    def from_polytope_step(self, result):
        coords = {}
        mars_metadata = {}
        range_dict = {}
        fields = {}
        fields["lat"] = 0
        fields["param"] = 0
        fields["number"] = [0]
        fields["step"] = [0]
        fields["dates"] = []
        fields["levels"] = [0]
        fields["times"] = []
        fields["has_level_axis"] = False

        start = time.time()
        logging.debug("Tree walking starts at: %s", start)  # noqa: E501
        self.walk_tree_step(result, fields, coords, mars_metadata, range_dict)
        end = time.time()
        delta = end - start
        logging.debug("Tree walking ends at: %s", end)  # noqa: E501
        logging.debug("Tree walking takes: %s", delta)  # noqa: E501

        start = time.time()
        logging.debug("Coords creation: %s", start)  # noqa: E501

        include_z = fields["has_level_axis"]
        self._set_references(include_z)

        coordinates = {}

        if fields["param"] == 0 or not fields["dates"]:
            return self._finalize_collection()
        for para in fields["param"]:
            self.add_parameter(para)

        logging.debug("The parameters added were: %s", self.parameters)  # noqa: E501

        points = len(coords[fields["dates"][0]]["composite"])

        for step in fields["step"]:
            coordinates[fields["dates"][0]] = []
            for i, point in enumerate(range(points)):
                for j, level in enumerate(fields["levels"]):
                    coordinates[fields["dates"][0]].append(
                        {
                            "latitude": [coords[fields["dates"][0]]["composite"][i][0]],
                            "longitude": [coords[fields["dates"][0]]["composite"][i][1]],
                            "levelist": [level],
                        }
                    )
                    coordinates[fields["dates"][0]][(i * len(fields["levels"]) + j)]["t"] = []
                    for num in fields["number"]:
                        for para in fields["param"]:
                            for date in fields["dates"]:
                                for times in fields["times"]:
                                    coordinates[fields["dates"][0]][(i * len(fields["levels"]) + j)]["t"].append(
                                        self._step_path_valid_time(date, times, fields)
                                    )
                            break
                        break

        end = time.time()
        delta = end - start
        logging.debug("Coords creation: %s", end)  # noqa: E501
        logging.debug("Coords creation: %s", delta)  # noqa: E501

        start = time.time()
        logging.debug("Coverage creation: %s", start)  # noqa: E501

        entries = expand_points_by_tags(coords[fields["dates"][0]].get("tags"), points)

        for i, label in entries:
            for j, level in enumerate(fields["levels"]):
                for num in fields["number"]:
                    val_dict = {}
                    for para in fields["param"]:
                        val_dict[para] = []
                        for date in fields["dates"]:
                            key = (date, level, num, para)
                            val_dict[para].extend(range_dict[key][i])
                    mm = mars_metadata.copy()
                    mm["number"] = num
                    mm["Forecast date"] = date
                    add_label(mm, label)
                    self.add_coverage(
                        mm,
                        coordinates[fields["dates"][0]][(i * len(fields["levels"]) + j)],
                        val_dict,
                        include_z,
                    )

        end = time.time()
        delta = end - start
        logging.debug("Coverage creation: %s", end)  # noqa: E501
        logging.debug("Coverage creation: %s", delta)  # noqa: E501

        return self._finalize_collection()

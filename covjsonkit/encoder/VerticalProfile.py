import logging
import time

from .encoder import (
    Encoder,
    add_label,
    anoffset_timedelta,
    expand_points_by_tags,
    is_reanalysis,
    normalize_step_value,
    range_shape,
    valid_time,
)


class VerticalProfile(Encoder):
    def __init__(self, type, domaintype):
        super().__init__(type, domaintype)
        self.covjson["domainType"] = "VerticalProfile"
        self.covjson["coverages"] = []

    def add_coverage(self, mars_metadata, coords, values):
        new_coverage = {}
        new_coverage["mars:metadata"] = {}
        new_coverage["type"] = "Coverage"
        new_coverage["domain"] = {}
        new_coverage["ranges"] = {}
        self.add_mars_metadata(new_coverage, mars_metadata)
        self.add_domain(new_coverage, coords)
        self.add_range(new_coverage, values)
        self.covjson["coverages"].append(new_coverage)

    def add_domain(self, coverage, coords):
        # OGC-compliant VerticalProfile domain: x == longitude, y == latitude,
        # z == the vertical (levelist) profile axis, t == a single time value.
        coverage["domain"]["type"] = "Domain"
        coverage["domain"]["axes"] = {
            "x": {"values": coords["longitude"]},
            "y": {"values": coords["latitude"]},
            "z": {"values": coords["levelist"]},
            "t": {"values": coords["t"]},
        }

    def add_range(self, coverage, values):
        values = self._present_values(values)
        for parameter in values.keys():
            param = self.convert_param_id_to_param(parameter)
            coverage["ranges"][param] = {}
            coverage["ranges"][param]["type"] = "NdArray"
            coverage["ranges"][param]["dataType"] = "float"
            shape, axis_names = range_shape(values[parameter], "z")
            coverage["ranges"][param]["shape"] = shape
            coverage["ranges"][param]["axisNames"] = axis_names
            coverage["ranges"][param]["values"] = values[parameter]

    def add_mars_metadata(self, coverage, metadata):
        coverage["mars:metadata"] = metadata

    def _set_references(self):
        # VerticalProfile always carries a vertical (z) axis, so referencing is
        # split into GeographicCRS (x, y), VerticalCRS (z) and TemporalRS (t).
        self.covjson["referencing"] = [
            {
                "coordinates": ["x", "y"],
                "system": {
                    "type": "GeographicCRS",
                    "id": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                },
            },
            {
                "coordinates": ["z"],
                "system": {"type": "VerticalCRS"},
            },
            {
                "coordinates": ["t"],
                "system": {"type": "TemporalRS", "calendar": "Gregorian"},
            },
        ]

    def from_xarray(self, datasets):
        """
        Converts an xarray dataset or a list of xarray datasets into an OGC CoverageJSON
        coverageCollection of type Vertical Profile.

        Args:
            datasets (Union[xarray.Dataset, List[xarray.Dataset]]): An xarray dataset or a list of xarray datasets.

        Returns:
            dict: The CoverageJSON representation of the coverageCollection.
        """
        if not isinstance(datasets, list):
            datasets = [datasets]

        self.covjson["type"] = "CoverageCollection"
        self.covjson["domainType"] = "VerticalProfile"
        self.covjson["coverages"] = []

        # Add reference system
        self._set_references()

        for data_var in datasets[0].data_vars:
            data_var = self.convert_param_to_param_id(data_var)
            self.add_parameter(data_var)

        for dataset in datasets:
            # Process each "number" in the dataset
            for num in dataset["number"].values:
                for step in dataset["time"].values:
                    dv_dict = {}
                    for dv in dataset.data_vars:
                        dv_dict[dv] = dataset[dv].sel(number=num, time=step).values[0][0][0].tolist()

                    mars_metadata = {}
                    for metadata in dataset.attrs:
                        mars_metadata[metadata] = dataset.attrs[metadata]
                    mars_metadata["number"] = int(num)
                    mars_metadata["step"] = normalize_step_value(step)

                    self.add_coverage(
                        mars_metadata,
                        {
                            "latitude": [float(x) for x in dataset["latitude"].values],
                            "longitude": [float(x) for x in dataset["longitude"].values],
                            "levelist": [float(x) for x in dataset["levelist"].values],
                            "t": [
                                valid_time(x, step, anoffset=anoffset_timedelta(mars_metadata))
                                for x in dataset["datetime"].values
                            ],
                        },
                        dv_dict,
                    )

        return self._finalize_collection()

    def from_polytope(self, result, date_key: str = "date") -> dict:
        """Encode a polytope ``TensorIndexTree`` result into a VerticalProfile CoverageJSON collection.

        A requested point whose values are all ``None`` is not dropped: it is emitted, in request
        order, with its label and ``null`` range values. Only a date with no data for any point is
        omitted (``ValueError`` if there is none left). See ``docs/TIMESERIES_LABELS.md``.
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

        start = time.time()
        logging.debug("Tree walking starts at: %s", start)  # noqa: E501
        self.walk_tree(result, fields, coords, mars_metadata, range_dict, date_key=date_key)
        end = time.time()
        delta = end - start
        logging.debug("Tree walking ends at: %s", end)  # noqa: E501
        logging.debug("Tree walking takes: %s", delta)  # noqa: E501

        start = time.time()
        logging.debug("Coords creation: %s", start)  # noqa: E501

        self._set_references()

        coordinates = {}

        levels = fields["levels"]
        if fields["param"] == 0 or not fields["dates"]:
            return self._finalize_collection()
        for para in fields["param"]:
            self.add_parameter(para)

        logging.debug("The parameters added were: %s", self.parameters)  # noqa: E501

        points = len(coords[fields["dates"][0]]["composite"])

        for date in fields["dates"]:
            coordinates[date] = {}
            for i, point in enumerate(range(points)):
                coordinates[date][i] = []
                for step in fields["step"]:
                    coordinates[date][i].append(
                        {
                            "latitude": [coords[date]["composite"][i][0]],
                            "longitude": [coords[date]["composite"][i][1]],
                            "levelist": list(levels),
                            "t": [valid_time(date, step, anoffset=anoffset_timedelta(mars_metadata))],
                        }
                    )

        end = time.time()
        delta = end - start
        logging.debug("Coords creation: %s", end)  # noqa: E501
        logging.debug("Coords creation: %s", delta)  # noqa: E501

        start = time.time()
        logging.debug("Coverage creation: %s", start)  # noqa: E501

        logging.debug("The points found were: %s", points)  # noqa: E501
        logging.debug("The fields retrieved were: %s", fields)  # noqa: E501
        logging.debug("The range_dict created was: %s", range_dict)  # noqa: E501

        entries = expand_points_by_tags(coords[fields["dates"][0]].get("tags"), points)

        for i, label in entries:
            for date in fields["dates"]:
                for num in fields["number"]:
                    val_dict = {}
                    for s, step in enumerate(fields["step"]):
                        val_dict[step] = {}
                        for para in fields["param"]:
                            val_dict[step][para] = []
                            for level in fields["levels"]:
                                key = (date, level, num, para, step)
                                try:
                                    val_dict[step][para].append(range_dict[key][i])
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
                        if is_reanalysis(mars_metadata, date_key):
                            # Reanalysis (class=ce, stream=efcl): expose only the
                            # valid-time; drop the scalar forecast-date metadata.
                            mm.pop("Forecast date", None)
                            mm.pop("step", None)
                        else:
                            mm["Forecast date"] = date
                            mm["step"] = normalize_step_value(step)
                        add_label(mm, label)
                        self.add_coverage(mm, coordinates[date][i][s], val_dict[step])

        end = time.time()
        delta = end - start
        logging.debug("Coverage creation: %s", end)  # noqa: E501
        logging.debug("Coverage creation: %s", delta)  # noqa: E501

        return self._finalize_collection()

    def from_polytope_reforecast(self, result) -> dict:
        """Encode reforecast/reanalysis data into a VerticalProfile collection.

        For legacy merged trees (no independent ``time`` axis) this delegates to
        :meth:`from_polytope` with ``date_key="hdate"``. For separate-datetime
        (``class=ce``) trees where ``date``, ``hdate`` and ``time`` are independent
        axes, the reference datetime is ``hdate + time`` and one coverage is
        produced per ``(point, number, reference, step)`` holding all levels in
        its ``z`` axis and a single valid time ``reference + step``.
        """
        if not self._tree_has_axis(result, "time"):
            return self.from_polytope(result, date_key="hdate")

        self._set_references()

        coverages, param_order = self._reforecast_coverages(result, by_step=True, by_tag=True)
        for para in param_order:
            self.add_parameter(para)

        for cov in coverages:
            profile_by_point = {}
            for (valid, lat, lon, level), values in cov["entries"].items():
                profile = profile_by_point.setdefault((lat, lon), {"t": valid, "levels": {}})
                profile["levels"][level] = values
            for (lat, lon), profile in profile_by_point.items():
                levels = sorted(profile["levels"])
                coords = {"latitude": [lat], "longitude": [lon], "levelist": levels, "t": [profile["t"]]}
                val_dict = {para: [profile["levels"][lev].get(para) for lev in levels] for para in param_order}
                self.add_coverage(dict(cov["meta"]), coords, val_dict)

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

        start = time.time()
        logging.debug("Tree walking starts at: %s", start)  # noqa: E501
        self.walk_tree_month(result, fields, coords, mars_metadata, range_dict)
        end = time.time()
        logging.debug("Tree walking ends at: %s", end)  # noqa: E501
        logging.debug("Tree walking takes: %s", end - start)  # noqa: E501

        start = time.time()
        logging.debug("Coords creation: %s", start)  # noqa: E501

        self._set_references()

        levels = fields["levels"]
        if fields["param"] == 0 or not fields["dates"]:
            return self._finalize_collection()
        for para in fields["param"]:
            self.add_parameter(para)

        logging.debug("The parameters added were: %s", self.parameters)  # noqa: E501

        if not fields["dates"]:
            raise ValueError("No year/month data was found in the result tree.")

        points = len(coords[fields["dates"][0]]["composite"])

        # One coordinate entry per (point, date): named axes with all levels and single t.
        coordinates = {}
        for date in fields["dates"]:
            coordinates[date] = []
            for i in range(points):
                coord_entry = {
                    "latitude": [coords[date]["composite"][i][0]],
                    "longitude": [coords[date]["composite"][i][1]],
                    "levelist": list(levels),
                    "t": [f"{date}-01T00:00:00Z"],
                }
                coordinates[date].append(coord_entry)

        end = time.time()
        logging.debug("Coords creation: %s", end)  # noqa: E501
        logging.debug("Coords creation takes: %s", end - start)  # noqa: E501

        start = time.time()
        logging.debug("Coverage creation: %s", start)  # noqa: E501

        logging.debug("The points found were: %s", points)  # noqa: E501
        logging.debug("The fields retrieved were: %s", fields)  # noqa: E501
        logging.debug("The range_dict created was: %s", range_dict)  # noqa: E501

        entries = expand_points_by_tags(coords[fields["dates"][0]].get("tags"), points)

        for i, label in entries:
            for date in fields["dates"]:
                for num in fields["number"]:
                    val_dict = {}
                    for para in fields["param"]:
                        val_dict[para] = []
                        for level in fields["levels"]:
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
                    mm["Forecast date"] = f"{date}-01T00:00:00Z"
                    add_label(mm, label)
                    self.add_coverage(mm, coordinates[date][i], val_dict)

        end = time.time()
        logging.debug("Coverage creation: %s", end)  # noqa: E501
        logging.debug("Coverage creation takes: %s", end - start)  # noqa: E501

        return self._finalize_collection()

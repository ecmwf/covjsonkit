from .area import AreaEncoder
from .encoder import anoffset_timedelta, normalize_step_value, range_shape, valid_time


class BoundingBox(AreaEncoder):
    def __init__(self, type, domaintype):
        super().__init__(type, domaintype)
        self.covjson["domainType"] = "MultiPoint"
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

    def add_domain(self, coverage, coords, include_z=False):
        # OGC-compliant MultiPoint domain: a single ``composite`` axis whose
        # tuples are ordered [x, y] (== [longitude, latitude]) at the surface,
        # or [x, y, z] (== [longitude, latitude, level]) when a vertical axis
        # is present. ``t`` carries a single time value per coverage.
        coverage["domain"]["type"] = "Domain"
        coverage["domain"]["axes"] = {}
        coverage["domain"]["axes"]["t"] = {"values": coords["t"]}
        coverage["domain"]["axes"]["composite"] = {
            "dataType": "tuple",
            "coordinates": ["x", "y", "z"] if include_z else ["x", "y"],
            "values": coords["composite"],
        }

    def add_range(self, coverage, values):
        values = self._present_values(values)
        for parameter in values.keys():
            param = self.convert_param_id_to_param(parameter)
            coverage["ranges"][param] = {}
            coverage["ranges"][param]["type"] = "NdArray"
            coverage["ranges"][param]["dataType"] = "float"
            shape, axis_names = range_shape(values[parameter], "composite")
            coverage["ranges"][param]["shape"] = shape
            coverage["ranges"][param]["axisNames"] = axis_names
            coverage["ranges"][param]["values"] = values[parameter]

    def add_mars_metadata(self, coverage, metadata):
        coverage["mars:metadata"] = metadata

    def _set_references(self, include_z):
        # MultiPoint referencing is split into GeographicCRS (x, y), an optional
        # VerticalCRS (z) and a TemporalRS (t) so each coordinate carries the
        # correct coordinate reference system.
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

    def from_xarray(self, dataset):
        """
        Converts an xarray dataset into a MultiPoint CoverageJSON collection.
        """

        self.covjson["type"] = "CoverageCollection"
        self.covjson["domainType"] = "MultiPoint"
        self.covjson["coverages"] = []

        include_z = "levelist" in dataset.coords

        # Add reference system (split GeographicCRS / TemporalRS / VerticalCRS)
        self._set_references(include_z)

        for data_var in dataset.data_vars:
            data_var = self.convert_param_to_param_id(data_var)
            self.add_parameter(data_var)

        # Prepare coordinates: composite tuples ordered [x, y(, z)].
        coords = {
            "composite": [],
            "t": [str(x) for x in dataset["datetimes"].values],
        }

        for point in dataset["points"].values:
            lon = float(dataset.isel(points=point).longitude.values)
            lat = float(dataset.isel(points=point).latitude.values)
            if include_z:
                level = float(dataset.isel(points=point).levelist.values)
                coords["composite"].append([lon, lat, level])
            else:
                coords["composite"].append([lon, lat])

        for datetime in dataset["datetimes"].values:
            for num in dataset["number"].values:
                for step in dataset["steps"].values:
                    dv_dict = {}
                    mars_metadata = {metadata: dataset.attrs[metadata] for metadata in dataset.attrs}
                    mars_metadata["number"] = int(num)
                    mars_metadata["step"] = normalize_step_value(step)
                    mars_metadata["Forecast date"] = str(datetime)
                    for dv in dataset.data_vars:
                        dv_dict[dv] = dataset[dv].sel(number=num, steps=step, datetimes=datetime).values.tolist()

                    cov_coords = dict(coords)
                    cov_coords["t"] = [valid_time(datetime, step, anoffset=anoffset_timedelta(mars_metadata))]
                    self.add_coverage(mars_metadata, cov_coords, dv_dict, include_z)

        # Return the generated CoverageJSON
        self.sort_coverages_by_tag()
        return self._finalize_collection()

import xarray as xr

from ..encoder.encoder import anoffset_timedelta, sort_step_values, valid_time
from .decoder import Decoder, nulls_as_nan


class VerticalProfile(Decoder):
    def __init__(self, covjson):
        super().__init__(covjson)
        self.domains = self.get_domains()
        self.ranges = self.get_ranges()
        if not self.coverages:
            return
        # Backwards-compatible axis-name detection: read both spec-compliant
        # coverages (x/y/z) and legacy coverages (longitude/latitude/levelist).
        # Semantics are preserved: x == longitude, y == latitude.
        first_axes = self.covjson["coverages"][0]["domain"]["axes"]
        self.x_name = "x" if "x" in first_axes else "longitude"
        self.y_name = "y" if "y" in first_axes else "latitude"
        self.z_name = "z" if "z" in first_axes else "levelist"

    def get_domains(self):
        domains = []
        for coverage in self.coverage.coverages:
            domains.append(coverage["domain"])
        return domains

    def get_ranges(self):
        ranges = []
        for coverage in self.coverage.coverages:
            ranges.append(coverage["ranges"])
        return ranges

    def get_coordinates(self):
        coord_dict = {}
        for param in self.parameters:
            coord_dict[param] = []
        # Get x,y,z coords and unpack z coords and match to x,y coords
        for ind, domain in enumerate(self.domains):
            x = domain["axes"][self.x_name]["values"][0]
            y = domain["axes"][self.y_name]["values"][0]
            t = domain["axes"]["t"]["values"]
            zs = domain["axes"][self.z_name]["values"]
            num = self.mars_metadata[ind]["number"]
            for param in self.parameters:
                coords = []
                for z in zs:
                    # Have to replicate these coords for each parameter
                    # coordinates.append([x, y, z, t])
                    coords.append([x, y, z, num, t])
                coord_dict[param].append(coords)
        return coord_dict

    def get_values(self):
        values = {}
        for parameter in self.parameters:
            values[parameter] = []
            for range in self.ranges:
                values[parameter].append(self.range_values(range, parameter))
        return values

    def to_geopandas(self):
        pass

    def to_geotiff(self):
        raise TypeError("Vertical Profile domain cannot be converted to GeoTIFF.")

    def to_geojson(self):
        features = []
        for coverage in self.covjson["coverages"]:
            lon = coverage["domain"]["axes"][self.x_name]["values"][0]
            lat = coverage["domain"]["axes"][self.y_name]["values"][0]
            levels = coverage["domain"]["axes"][self.z_name]["values"]
            datetimes = coverage["domain"]["axes"]["t"]["values"]
            if "mars:metadata" in coverage:
                mars_metadata = coverage["mars:metadata"]
            values = {}
            for key in coverage["ranges"]:
                values[key] = coverage["ranges"][key]["values"]

            for idx, level in enumerate(levels):
                param_vals = {}
                for key in values.keys():
                    param_vals[key] = values[key][idx]
                param_vals["datetime"] = datetimes[0]
                if "mars:metadata" in coverage:
                    param_vals["mars:metadata"] = mars_metadata
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [lon, lat, level]},
                        "properties": param_vals,
                    }
                )
        geojson = {"type": "FeatureCollection", "features": features}
        return geojson

    @nulls_as_nan
    def _to_xarray_legacy(self):
        dims = [
            "latitude",
            "longitude",
            "number",
            "datetime",
            "time",
            "levelist",
        ]
        ds = []

        # One dataset per requested point: coverages are grouped by domain and label,
        # and points that snapped to the same grid point are kept apart.
        def domain_key(coverage):
            axes = coverage["domain"]["axes"]
            return (
                axes[self.x_name]["values"][0],
                axes[self.y_name]["values"][0],
                axes[self.z_name]["values"][0],
            )

        def slot_key(coverage):
            meta = coverage["mars:metadata"]
            return (meta["number"], self.forecast_reference(coverage), meta.get("step", 0))

        groups = self._point_groups(domain_key, slot_key)
        param_values = {}

        # Initialize parameter values for all parameters
        for parameter in self.parameters:
            param_values[parameter] = []

        for domain_idx, group in enumerate(groups):
            coords = group[0]["domain"]
            dataarraydict = {}

            # Get coordinates
            longitude = coords["axes"][self.x_name]["values"]
            latitude = coords["axes"][self.y_name]["values"]
            levelist = coords["axes"][self.z_name]["values"]
            steps = coords["axes"]["t"]["values"]

            num = []
            datetime = []
            steps = []
            for coverage in self.covjson["coverages"]:
                num.append(coverage["mars:metadata"]["number"])
                datetime.append(self.forecast_reference(coverage))
                steps.append(coverage["mars:metadata"].get("step", 0))

            nums = list(set(num))
            datetime = list(set(datetime))
            steps = sort_step_values(list(set(steps)))

            for parameter in self.parameters:
                if len(param_values[parameter]) <= domain_idx:
                    param_values[parameter].append([])

                for i, num in enumerate(nums):
                    if len(param_values[parameter][domain_idx]) <= i:
                        param_values[parameter][domain_idx].append([])

                    for j, date in enumerate(datetime):
                        if len(param_values[parameter][domain_idx][i]) <= j:
                            param_values[parameter][domain_idx][i].append([])

                        for k, step in enumerate(steps):
                            if len(param_values[parameter][domain_idx][i][j]) <= k:
                                param_values[parameter][domain_idx][i][j].append([])
                            for coverage in group:
                                new_step = valid_time(
                                    date, step, anoffset=anoffset_timedelta(coverage["mars:metadata"])
                                )
                                if (
                                    coverage["mars:metadata"]["number"] == num
                                    and self.forecast_reference(coverage) == date
                                    and coverage["domain"]["axes"][self.x_name]["values"][0] == longitude[0]
                                    and coverage["domain"]["axes"][self.y_name]["values"][0] == latitude[0]
                                    and coverage["domain"]["axes"]["t"]["values"][0] == new_step
                                ):
                                    param_values[parameter][domain_idx][i][j][k] = self.range_values(
                                        coverage["ranges"], parameter
                                    )

            for parameter in self.parameters:
                param_coords = {
                    "latitude": latitude,
                    "longitude": longitude,
                    "number": nums,
                    "datetime": datetime,
                    "time": steps,
                    "levelist": list(levelist),
                }
                dataarray = xr.DataArray(
                    [[param_values[parameter][domain_idx]]],
                    dims=dims,
                    coords=param_coords,
                    name=f"{parameter}_domain_{domain_idx}",
                )

                dataarray.attrs["type"] = self.get_parameter_metadata(parameter)["type"]
                dataarray.attrs["units"] = self.get_parameter_metadata(parameter)["unit"]["symbol"]
                dataarray.attrs["long_name"] = self.get_parameter_metadata(parameter)["observedProperty"]["id"]
                dataarraydict[dataarray.attrs["long_name"]] = dataarray

            dss = xr.Dataset(dataarraydict)
            dss.attrs.update(self._point_dataset_attrs(group))
            ds.append(dss)

        if len(ds) == 1:
            return ds[0]

        return ds

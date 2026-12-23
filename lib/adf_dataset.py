"""Data-access layer: locate and load ADF time series, climo, and regridded files."""

import warnings  # use to warn user about missing files
from itertools import chain
from pathlib import Path

import numpy as np
import xarray as xr
import uxarray as ux

import adf_utils as utils
from adf_units import units_equivalent

warnings.formatwarning = utils.my_formatwarning

# "reference data"
# It is often just a "baseline case",
# but could be some totally external data (reanalysis or observation or other model)
# When it is another simulation, it gets treated like another "case"
# When it is external data expect:
# - "climo" files (12 monthly climos in the file)
# - one variable per "climo"
# - source can differ for each variable, requires label
# - resolution can differ for each variable, requires regridded file(s)
# - the variable name and units in the file may differ from CAM;
#   use defaults.yaml to set conversion
# - there could be multiple instances of a variable from different sources
#   (e.g. different observations)

# NOTE: the last item (multiple instances of a variable) is not allowed in AdfObs.var_obs_dict
#       Since ADF is not able to handle this case, for now it is excluded the AdfData class.

# NOTE: To make the "baseline case" vs "external data" cases as similar as possible,
#       below construct the "baseline case" version to be similar to "external data".
#       - provide a dictionary of (variable: file-path)
#         + For external data, that dictionay is from AdfObs.var_obs_dict,
#           which provides a dict of all the available variables.
#         + For reference simulation, look for files that match the diag_var_list

# NOTE: There is currently a "base_nickname" allowed from AdfInfo.
#       Set AdfData.ref_nickname to that.
#       Could be altered from "Obs" to be the data source label.

# NOTE: Standard ADF workflow creates time series files with NCO.
#       Climo files are then generated with create_climo_files.py
#       Since neither of these apply units conversions (add_offset, scale_factor),
#       the methods here default to applying them when loading
#       time series and climo files, using the kwarg apply_scaling.
#       Regridded files are made with regrid_and_vert_interp[_2].py,
#       which uses this module for loading climo files, so will apply
#       scaling.
#       Therefore the default on loading regridded files is to NOT
#       apply scaling.


class AdfData:  # pylint: disable=too-many-public-methods
    """A class instantiated with an AdfDiag object.
    Methods provide means to load data.
    This class does not interact with plotting,
    just provides access to data locations and loading data.

    A future need is to add some kind of frequency/sampling
    parameters to allow for non-h0 files.

    """

    def __init__(self, adfobj):
        self.adf = adfobj  # provides quick access to the AdfDiag object
        # timeseries_dir's per-variable choice of native or gridded files:
        self._gridded_ts_choice = {}
        # native_header_field's monthly native fields, by (case, var, lev):
        self._native_fields = {}
        # paths
        self.model_rgrid_loc = adfobj.get_basic_info("cam_regrid_loc", required=True)

        # variables (and info for unit transform)
        # use self.adf.diag_var_list and self.adf.self.adf.variable_defaults

        # case names and nicknames
        self.case_names = adfobj.get_cam_info("cam_case_name", required=True)
        self.test_nicknames = adfobj.case_nicknames["test_nicknames"]
        self.base_nickname = adfobj.case_nicknames["base_nickname"]
        self.ref_nickname = self.base_nickname

        # define reference data
        # set_reference specifies "ref_labels" (called "data_list" in zonal_mean,
        # i.e. the name of the data source)
        self.set_reference()

    def set_reference(self):
        """Set attributes for reference (aka baseline) data location, names, and variables."""
        if self.adf.compare_obs:
            obs = self.adf.var_obs_dict
            self.ref_var_loc = {v: obs[v]["obs_file"] for v in obs}
            self.ref_labels = {v: obs[v]["obs_name"] for v in obs}
            self.ref_var_nam = {v: obs[v]["obs_var"] for v in obs}
            self.ref_case_label = "Obs"
            if not self.adf.var_obs_dict:
                warnings.warn(
                    "\t    WARNING: reference is observations, but no "
                    "observations found to plot against."
                )
        else:
            self.ref_var_loc = {}
            self.ref_var_nam = {}
            self.ref_labels = {}
            # when using a reference simulation, allow a "special" attribute with the case name:
            self.ref_case_label = self.adf.get_baseline_info(
                "cam_case_name", required=True
            )
            for v in self.adf.diag_var_list:
                self.ref_var_nam[v] = v
                self.ref_labels[v] = self.adf.get_baseline_info(
                    "cam_case_name", required=True
                )
                f = self.get_reference_climo_file(v)
                if f:
                    self.ref_var_loc[v] = f

    def _ref_source(self, field):
        """Name of the reference data source for `field`.

        The observation set for that variable when comparing against
        observations, otherwise the baseline case.  It is what decides which
        converters :meth:`get_value_converters` hands back, so the reference
        loaders work it out here rather than asking every caller for it.
        """
        return self.ref_labels.get(field, self.ref_case_label)

    def set_ref_var_loc(self):
        """Set reference climo file locations"""
        for v in self.adf.diag_var_list:
            f = self.get_reference_climo_file(v)
            self.ref_var_loc[v] = f

    # History stream helpers
    # ------------------
    @staticmethod
    def _as_hist_str_list(hist_strs):
        """Coerce a hist_str entry (str, list, None, or empty) to a clean list of streams."""
        if not hist_strs:
            return []
        if isinstance(hist_strs, str):
            return [hist_strs]
        return [h for h in hist_strs if h]

    def _case_index(self, case):
        """Index of test `case` in the case list, ignoring stray whitespace."""
        try:
            return self.case_names.index(case)
        except ValueError:
            stripped_names = [c.strip() for c in self.case_names]
            if case.strip() in stripped_names:
                return stripped_names.index(case.strip())
            raise

    def _hist_strs_for_case(self, case):
        """Ordered history streams configured for a test case (priority order)."""
        test_hist_strs = self.adf.hist_string["test_hist_str"]
        caseindex = (self.case_names).index(case)
        if caseindex < len(test_hist_strs):
            return self._as_hist_str_list(test_hist_strs[caseindex])
        return []

    def _hist_strs_for_reference(self):
        """Ordered history streams configured for the reference/baseline case."""
        return self._as_hist_str_list(self.adf.hist_string["base_hist_str"])

    # Observations on a pressure surface
    # ------------------
    # Dimension names a reanalysis uses for its vertical coordinate.  CAM's own
    # names come first; 'level' and 'plev' are what MERRA-2 and CMIP-style files
    # call it.
    OBS_LEVEL_DIMS = ("lev", "ilev", "level", "plev", "pressure", "pfull")

    def _at_obs_level(self, da, field):
        """Take one pressure surface out of a three-dimensional observation.

        A field CAM writes on a surface -- U200 -- has to be compared against
        the same surface of a reanalysis, and reanalyses are distributed as
        whole columns.  The ``obs_lev`` variable default (hPa) names the surface
        to take, so one file can serve every level a run asks for rather than
        one file per level being staged.

        Parameters
        ----------
        da : xarray.DataArray or None
            The observation as loaded.
        field : str
            ADF name of the variable, which is how the defaults are keyed.

        Returns
        -------
        xarray.DataArray or None
            The chosen surface, with the vertical dimension dropped; ``da``
            unchanged when no level was asked for, when the reference is a
            baseline simulation, or when there is no vertical dimension.
        """
        if da is None:
            return None
        if not self.adf.compare_obs:
            # A baseline simulation's own field is already on the surface, made
            # the same way the test case's was.
            return da
        level = (self.adf.variable_defaults.get(field, {}) or {}).get("obs_lev")
        if level is None:
            return da
        dim = next((d for d in self.OBS_LEVEL_DIMS if d in da.dims), None)
        if dim is None:
            if da.ndim > 3:
                # Something vertical, under a name not in OBS_LEVEL_DIMS: the
                # reference would reach the plotting scripts with a dimension
                # the model field does not have.
                wmsg = f"\t    WARNING: '{field}' asks for {level} hPa of the "
                wmsg += f"observations, whose dimensions are {da.dims} -- none of "
                wmsg += f"them a vertical one this knows ({self.OBS_LEVEL_DIMS}). "
                wmsg += "Add the name there, or stage the level as its own file."
                warnings.warn(wmsg)
            # End if
            # Already a single surface -- a file staged for this level, say.
            return da
        coord = da[dim]
        wanted = float(level)
        # hPa in the defaults; a coordinate in Pa is an order of magnitude out.
        if float(coord.max()) > 2000.0:
            wanted *= 100.0
        chosen = da.sel({dim: wanted}, method="nearest")
        actual = float(chosen[dim])
        if abs(actual - wanted) > 0.01 * wanted:
            wmsg = f"\t    WARNING: '{field}' asks for {level} hPa in the "
            wmsg += f"observations, and the nearest level is {actual}; using it."
            warnings.warn(wmsg)
        # End if
        return chosen.drop_vars(dim)

    # Time series files
    # ------------------
    # Test case(s)
    def _select_ts_files(self, fils, syr, eyr, field):
        """Narrow time series files to the years wanted, saying so in the log.

        Files are only narrowed when they could not be opened together, so a
        message here means the directory held more than one set for `field`.
        """
        chosen = utils.select_ts_files(fils, syr, eyr)
        if len(chosen) != len(fils):
            msg = f"\t    INFO: '{field}' has {len(fils)} time series files that "
            msg += "cannot be used together, so the "
            msg += f"{len(chosen)} needed for years {syr}-{eyr} were used."
            # Say it on screen as well as in the log: the numbers a user sees
            # change when this happens, and that should not be silent.
            print(msg)
            self.adf.debug_log(
                msg + "  Files used: " + ", ".join(str(Path(f).name) for f in chosen)
            )
        # End if
        return chosen

    def timeseries_dir(
        self, case, ts_loc, var, baseline=False, skip_gridded_copy=False
    ):
        """The directory to read `case`'s time series of `var` from.

        When native-grid data is plotted on lat/lon ('unstructured_plotting' not
        set for `case`), the ADF grids the time series it makes into a
        "gridded" sub-directory.
        Those copies are read only when they are up to date for `var`: every
        native file needed for the case's time series years has a copy that is
        not older than it and was made with the settings this run would use
        (see :meth:`AdfDiag.gridding_settings`).  Otherwise -- no copy for this
        variable or these years, a stale copy, or other gridding settings --
        the native files are read, and the climatology is gridded later in the
        regridding step.  Nothing is written here: with pre-made time series,
        `ts_loc` may be someone else's folder.

        Parameters
        ----------
        case : str
            A test case, or the baseline's name.
        ts_loc : str or pathlib.Path
            The case's 'cam_ts_loc'.
        var : str
            The variable to be read.
        baseline : bool, optional
            Whether `case` is the baseline.
        skip_gridded_copy : bool, optional
            Read the native time series even when an up-to-date gridded copy
            exists: for statistics (tables, global means), which are taken on
            the model's own grid with its cell areas.

        Returns
        -------
        pathlib.Path
            `ts_loc` or its "gridded" sub-directory.
        """
        ts_loc = Path(ts_loc)
        gridded = ts_loc / "gridded"
        if (
            not self.adf.native_grid.get(case, False)
            or self.adf.plot_on_mesh(case)
            or not gridded.is_dir()
        ):
            return ts_loc
        # End if
        if skip_gridded_copy:
            return ts_loc
        # End if

        # One decision (and at most one message) per case and variable:
        key = (case, str(ts_loc), var, baseline)
        cache = self._gridded_ts_choice
        if key in cache:
            return cache[key]
        # End if

        ts_yrs = self.adf.ts_yrs
        if baseline:
            case_idx = None
            syr, eyr = ts_yrs["syear_baseline"], ts_yrs["eyear_baseline"]
        else:
            case_idx = self._case_index(case)
            syr, eyr = ts_yrs["syears"][case_idx], ts_yrs["eyears"][case_idx]
        # End if
        native_files = utils.select_ts_files(
            sorted(ts_loc.glob(f"{case}.*.{var}.*nc")), syr, eyr
        )
        signature = utils.gridding_signature(
            *self.adf.gridding_settings(case_idx, var, baseline=baseline)
        )
        problem = "it has no native time series files here"
        for native_file in native_files:
            problem = utils.gridded_copy_problem(
                native_file, utils.gridded_ts_name(native_file), signature
            )
            if problem:
                problem = f"{native_file.name}: {problem}"
                break
            # End if
        # End for

        if problem is None:
            cache[key] = gridded
        else:
            cache[key] = ts_loc
            if native_files:
                msg = f"\t    INFO: '{var}' of '{case}' is read from its native time"
                msg += f" series, not the 'gridded' copy ({problem})."
                print(msg)
                self.adf.debug_log(msg)
            # End if
        # End if
        return cache[key]

    def _native_monthly(self, case, var, lev=None, baseline=False):
        """A native case's monthly climatology of `var` on its own grid, or None.

        Parameters
        ----------
        case : str
            A test case, or the baseline's name (with `baseline`).
        var : str
            The variable, converted with the variable defaults.
        lev : float, optional
            A pressure level (hPa) to interpolate a 3-D field onto, with the
            model's pressure field when its climo is there (as the regridding
            step does), else PS and the hybrid coefficients.
        baseline : bool, optional
            Whether `case` is the baseline.

        Returns
        -------
        dict or None
            ``field`` (time, cells), ``weights`` (normalized cell areas, times
            the land fraction for land), ``lat`` and ``lon`` of the cells; None
            when the climo is not on a native grid or `lev` cannot be reached.
        """
        if baseline:
            fils = self.get_reference_climo_file(var)
            dset = self.load_reference_climo_dataset(var) if fils else None
        else:
            fils = self.get_climo_file(case, var)
            dset = self.load_climo_dataset(case, var) if fils else None
        # End if
        if dset is None or var not in dset:
            return None
        # End if
        field = dset[var]
        if not any(dim in field.dims for dim in utils.NATIVE_DIMS):
            return None  # e.g. pre-made climo that is already on lat/lon
        # End if
        if lev is not None:
            if "lev" not in field.dims:
                return None
            # End if
            field = self._native_on_level(
                case, var, dset, field, lev=lev, baseline=baseline
            )
            if field is None:
                return None
            # End if
        # End if
        first = dset.isel(time=0) if "time" in dset.dims else dset
        return {
            "field": field,
            "weights": np.asarray(
                utils.cell_weights(dset, self.adf.model_component), dtype=float
            ),
            "lat": np.asarray(first["lat"], dtype=float),
            "lon": np.asarray(first["lon"], dtype=float),
        }

    def _native_on_level(self, case, var, dset, field, *, lev, baseline):
        """`field` (native, on model levels) interpolated onto `lev` hPa, or None."""
        levels_pa = np.array([float(lev) * 100.0])
        names = self.adf.get_basic_info("pressure_field_names")
        pres_name = utils.find_pressure_field(dset, "lev", names)
        pres = dset[pres_name] if pres_name else None
        if pres is None:
            name = utils.pressure_field_name("lev", names)
            if name and name != var:
                if baseline:
                    pfils = self.get_reference_climo_file(name)
                    pres_ds = self.load_dataset(pfils) if pfils else None
                else:
                    pfils = self.get_climo_file(case, name)
                    pres_ds = (
                        self.load_climo_dataset(case, name, apply_scaling=False)
                        if pfils
                        else None
                    )
                # End if
                if pres_ds is not None and name in pres_ds:
                    pres = pres_ds[name]
                # End if
            # End if
        # End if
        if pres is not None:
            # The model's own pressure, as in the regridding step; masked where
            # the level is below ground or above the model top:
            pres = pres.broadcast_like(field).transpose(*field.dims)
            out = utils.pmid_to_plev(
                field, pres, new_levels=levels_pa, convert_to_mb=True
            )
            in_range = (float(lev) * 100.0 >= pres.min(dim="lev")) & (
                float(lev) * 100.0 <= pres.max(dim="lev")
            )
            return out.sel(lev=float(lev)).where(in_range)
        # End if
        if not all(name in dset for name in ("PS", "hyam", "hybm")):
            return None
        # End if
        first = dset.isel(time=0) if "time" in dset["hyam"].dims else dset
        p0 = float(dset["P0"]) if "P0" in dset else 100000.0
        out = utils.lev_to_plev(
            field,
            dset["PS"],
            first["hyam"],
            first["hybm"],
            P0=p0,
            new_levels=levels_pa,
            convert_to_mb=True,
        )
        return out.sel(lev=float(lev))

    def native_header_field(self, case, var, season, lev=None, baseline=False):
        """A native case's seasonal mean of `var` on its own grid, for a map header.

        For plots made on a lat/lon grid from a native case (one without
        'unstructured_plotting', which plots the native data itself), so that
        the header's numbers are the model's own, weighted by its cell areas,
        rather than those of the interpolated field drawn.

        Parameters
        ----------
        case : str
            A test case, or the baseline's name (with `baseline`).
        var : str
            The variable.
        season : str
            "ANN", "DJF", "MAM", "JJA" or "SON".
        lev : float, optional
            Pressure level (hPa) for a 3-D field.
        baseline : bool, optional
            Whether `case` is the baseline.

        Returns
        -------
        dict or None
            ``values`` (1-D, one per cell), ``weights``, ``lat`` and ``lon``;
            None when `case` is not on a native grid, is plotted natively, or
            has no native climo for `var` (and `lev`).
        """
        if self.adf.plot_on_mesh(case) or not self.adf.native_grid.get(case, False):
            return None
        # End if
        key = (case, var, lev, baseline)
        if key not in self._native_fields:
            if len(self._native_fields) > 8:
                self._native_fields.clear()  # one variable's levels at a time
            # End if
            self._native_fields[key] = self._native_monthly(case, var, lev, baseline)
        # End if
        monthly = self._native_fields[key]
        if monthly is None:
            return None
        # End if
        values = utils.seasonal_mean(monthly["field"], season=season, is_climo=True)
        return {
            "values": np.asarray(values, dtype=float).ravel(),
            "weights": monthly["weights"].ravel(),
            "lat": monthly["lat"].ravel(),
            "lon": monthly["lon"].ravel(),
        }

    def header_stats(self, case, var, season, test, ref, *, lev=None, domain=None):
        """Mean, max and min for the test and reference map headers.

        Both are taken over the cells where both plotted fields have data, so
        that the two means are over the same area (observations with gaps,
        below-ground levels, an ocean mask).  A side on a native grid plotted
        on lat/lon is taken from its native climo, with its own cell areas,
        over its cells whose nearest plotted cell is in that overlap.

        Parameters
        ----------
        case : str
            The test case.
        var : str
            The variable.
        season : str
            The season.
        test, ref : xarray.DataArray
            The test and reference fields as plotted, on one lat/lon grid.
        lev : float, optional
            Pressure level (hPa) of a 3-D field.
        domain : list, optional
            ``[west, east, south, north]``: only the latitudes from `south` to
            `north` are used (the polar maps' caps).

        Returns
        -------
        dict
            ``{0: (mean, max, min, native), 1: (...)}`` for the test (0) and
            reference (1) panels, `native` saying whether the numbers are from
            the native grid.
        """
        keep = utils.overlap_mask(test, ref)
        if domain is not None:
            keep = keep & (keep["lat"] >= domain[2]) & (keep["lat"] <= domain[3])
        # End if
        sides = {0: (test, case, False), 1: (ref, self.ref_case_label, True)}
        stats = {}
        for idx, (field, name, is_ref) in sides.items():
            native = None
            if not (is_ref and self.adf.compare_obs):
                native = self.native_header_field(
                    name, var, season, lev=lev, baseline=is_ref
                )
            # End if
            if native is not None:
                ilat, ilon = utils.nearest_cells(
                    native["lat"], native["lon"], keep["lat"], keep["lon"]
                )
                use = np.asarray(keep.transpose("lat", "lon"))[ilat, ilon]
                stats[idx] = utils.overlap_stats(
                    native["values"], native["weights"], use
                ) + (True,)
            else:
                field = field.sel(lat=keep["lat"], lon=keep["lon"]).transpose(
                    "lat", "lon"
                )
                wgt = np.cos(np.deg2rad(field["lat"])).broadcast_like(field)
                stats[idx] = utils.overlap_stats(
                    field, wgt, keep.transpose("lat", "lon")
                ) + (False,)
            # End if
        # End for
        return stats

    def timeseries_available(self, script_name, any_case=False):
        """Whether the cases (and a model baseline) have time series to read.

        A case run on pre-made climatologies alone has none: no 'cam_ts_loc',
        or no time series files in it.  Scripts that read time series straight
        from 'cam_ts_loc' call this first and skip themselves when it is False,
        rather than failing on the missing location.

        Parameters
        ----------
        script_name : str
            The calling script, for the message.
        any_case : bool, optional
            For a script that leaves out the cases without time series and
            plots the rest: True when at least one case has them.  By default
            every case must.

        Returns
        -------
        bool
            Whether the script can run; the cases with no time series are
            named either way.
        """
        cases = list(self.case_names)
        locs = list(self.adf.get_cam_info("cam_ts_loc") or [None] * len(cases))
        if not self.adf.compare_obs:
            cases.append(self.ref_case_label)
            locs.append(self.adf.get_baseline_info("cam_ts_loc"))
        # End if
        missing = [
            case
            for case, loc in zip(cases, locs)
            if not loc or not any(Path(loc).glob(f"{case}.*.nc"))
        ]
        if not missing:
            return True
        # End if
        if any_case and (len(missing) < len(cases)):
            msg = f"\t WARNING: {script_name}: {missing} have no time series"
            msg += " (no 'cam_ts_loc', or no files in it), so they are left out."
            print(msg)
            self.adf.debug_log(msg)
            return True
        # End if
        msg = f"\t WARNING: {script_name} needs time series, and {missing}"
        msg += " have none (no 'cam_ts_loc', or no files in it), so it is skipped."
        print(msg)
        self.adf.debug_log(msg)
        return False

    def get_timeseries_file(self, case, field, hist_str=None, skip_gridded_copy=False):
        """Return list of test time series files.

        If hist_str is given, restrict the search to that history stream
        (time series files are named {case}.{hist_str}.{field}.*.nc).

        The files are narrowed to those needed for the case's time series
        years, so that a directory holding more than one set for the same
        variable (years 1-20 alongside years 1-40, say) does not produce a
        combined time axis with duplicate times.
        """
        # list of paths (could be multiple cases); a case run on pre-made
        # climatologies alone may have none:
        ts_locs = self.adf.get_cam_info("cam_ts_loc") or [None] * len(self.case_names)
        caseindex = self._case_index(case)
        if not ts_locs[caseindex]:
            return []
        ts_loc = self.timeseries_dir(
            case, ts_locs[caseindex], field, skip_gridded_copy=skip_gridded_copy
        )
        if hist_str:
            ts_filenames = f"{case}.{hist_str}.{field}.*nc"
        else:
            ts_filenames = f"{case}.*.{field}.*nc"
        fils = utils.find_ts_files(ts_loc, ts_filenames)
        ts_yrs = self.adf.ts_yrs
        return self._select_ts_files(
            fils, ts_yrs["syears"][caseindex], ts_yrs["eyears"][caseindex], field
        )

    # Reference case (baseline/obs)
    def get_ref_timeseries_file(self, field, hist_str=None, skip_gridded_copy=False):
        """Return list of reference time series files.

        If hist_str is given, restrict the search to that history stream.
        Narrowed to the baseline's time series years, as for the test cases.
        """
        if self.adf.compare_obs:
            warnings.warn(
                "\t    WARNING: ADF does not currently expect "
                "observational time series files."
            )
            return None
        if not self.adf.get_baseline_info("cam_ts_loc"):
            # A baseline run on pre-made climatologies alone has none:
            return []
        ts_loc = self.timeseries_dir(
            self.ref_case_label,
            self.adf.get_baseline_info("cam_ts_loc"),
            field,
            baseline=True,
            skip_gridded_copy=skip_gridded_copy,
        )
        if hist_str:
            ts_filenames = f"{self.ref_case_label}.{hist_str}.{field}.*nc"
        else:
            ts_filenames = f"{self.ref_case_label}.*.{field}.*nc"
        fils = utils.find_ts_files(ts_loc, ts_filenames)
        ts_yrs = self.adf.ts_yrs
        return self._select_ts_files(
            fils, ts_yrs["syear_baseline"], ts_yrs["eyear_baseline"], field
        )

    def load_timeseries_files(self, fils):
        """Return DataSet from time series file(s) and assign time to midpoint of interval.

        For a script that chooses its own files (see tape_recorder.py);
        otherwise use :meth:`load_timeseries_dataset` or
        :meth:`load_reference_timeseries_dataset`, which find them.
        """
        if len(fils) == 0:
            warnings.warn("\t    WARNING: Input file list is empty.")
            return None
        if len(fils) > 1:
            ds = xr.open_mfdataset(fils, decode_times=False)
        else:
            sfil = str(fils[0])
            if not Path(sfil).is_file():
                warnings.warn(f"\t    WARNING: Expecting to find file: {sfil}")
                return None
            ds = xr.open_dataset(sfil, decode_times=False)
        if ds is None:
            warnings.warn("\t    WARNING: invalid data on load_dataset")
            return ds
        # Assign time to the midpoint of the interval each step covers.  The
        # shared helper reads the bounds the file names for itself, so a file
        # calling them something other than 'time_bnds' is handled too, and it
        # hands back the dataset it was given when the file records no bounds:
        fixed = utils.use_time_bounds_midpoint(ds)
        if fixed is ds:
            warnings.warn("\t    INFO: Timeseries file does not have time bounds info.")
        # End if
        return xr.decode_cf(fixed)

    def _timeseries_dataset(self, fils, case, field, apply_scaling):
        """Open time series `fils`, converting `field` for `case` when asked."""
        ds = self.load_timeseries_files(fils)
        if ds is None or field not in ds:
            return ds
        if apply_scaling:
            ds[field] = self.apply_conversion(ds[field], field, case)
        return ds

    def load_timeseries_dataset(self, case, field, hist_str=None, apply_scaling=True):
        """Return a Dataset from the time series file(s) of `field` for a test case.

        The whole Dataset is returned, for scripts that need the coordinates
        or other variables alongside `field` (a native grid's 'area', say).
        `field` itself is converted with the variable defaults, as
        :meth:`load_timeseries_da` does, unless `apply_scaling` is False.
        """
        fils = self.get_timeseries_file(case, field, hist_str=hist_str)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find case time series file(s), "
                f"case: {case}, variable: {field}"
            )
            return None
        return self._timeseries_dataset(fils, case, field, apply_scaling)

    def load_reference_timeseries_dataset(
        self, field, hist_str=None, apply_scaling=True
    ):
        """Return a Dataset from the reference (baseline) time series file(s) of `field`.

        See :meth:`load_timeseries_dataset`.  Observations have no time
        series, so this returns None when comparing against them.
        """
        fils = self.get_ref_timeseries_file(field, hist_str=hist_str)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find reference time series file(s), "
                f"variable: {field}"
            )
            return None
        return self._timeseries_dataset(fils, self.ref_case_label, field, apply_scaling)

    def load_timeseries_da(self, case, variablename, skip_gridded_copy=False):
        """Return DataArray from time series file(s).
        Uses defaults file to convert units.  ``skip_gridded_copy=True`` reads a native
        case's native time series rather than its gridded copy (see
        :meth:`timeseries_dir`).
        """
        add_offset, scale_factor = self.get_value_converters(case, variablename)
        fils = self.get_timeseries_file(
            case, variablename, skip_gridded_copy=skip_gridded_copy
        )
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find case time series file(s), "
                f"variable: {variablename}"
            )
            return None
        return self.load_da(
            fils,
            variablename,
            use_time_bounds=True,
            add_offset=add_offset,
            scale_factor=scale_factor,
        )

    def load_reference_timeseries_da(
        self, field, apply_scaling=True, skip_gridded_copy=False
    ):
        """Return a DataArray time series to be used as reference
        (aka baseline) for variable field.

        apply_scaling: bool
          If True, apply add_offset and scale_factor to data (if present).
        skip_gridded_copy: bool
          If True, read a native baseline's native time series rather than its
          gridded copy (see :meth:`timeseries_dir`).
        """
        fils = self.get_ref_timeseries_file(field, skip_gridded_copy=skip_gridded_copy)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find reference time series file(s), "
                f"variable: {field}"
            )
            return None
        # Change the variable name from CAM standard to what is
        # listed in variable defaults for this observation field.  The ADF name
        # is kept: the variable defaults are keyed by it, which is what decides
        # whether a level has to be taken out of the file.
        file_field = field
        if self.adf.compare_obs:
            file_field = self.ref_var_nam[field]
            add_offset = 0
            scale_factor = 1
        else:
            add_offset, scale_factor = self.get_value_converters(
                self.ref_case_label, field
            )

        if not apply_scaling:
            add_offset = 0
            scale_factor = 1

        return self.load_da(
            fils,
            file_field,
            field=field,
            use_time_bounds=True,
            add_offset=add_offset,
            scale_factor=scale_factor,
            obs_level=True,
        )

    # ------------------

    # Climatology files
    # ------------------

    # Test case(s)
    def load_climo_dataset(self, case, field, apply_scaling=True, **kwargs):
        """Return a Dataset from a test case's climo file of `field`.

        `field` is converted with the variable defaults (see
        :meth:`apply_conversion`) unless `apply_scaling` is False; a file
        already holding converted values is not converted again.  Extra
        keyword arguments (e.g. ``unstructured_plotting``, ``mesh_file``) are
        passed on to :meth:`load_dataset`.
        """
        fils = self.get_climo_file(case, field)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find climo file for case: "
                f"{case}, variable: {field}"
            )
            return None
        ds = self.load_dataset(fils, **kwargs)
        if ds is None or not apply_scaling:
            return ds
        ds[field] = self.apply_conversion(ds[field], field, case)
        return ds

    def load_climo_da(self, case, variablename, apply_scaling=True):
        """Return DataArray from climo file"""
        if not apply_scaling:
            add_offset = 0
            scale_factor = 1
        else:
            add_offset, scale_factor = self.get_value_converters(case, variablename)
        fils = self.get_climo_file(case, variablename)
        return self.load_da(
            fils, variablename, add_offset=add_offset, scale_factor=scale_factor
        )

    @staticmethod
    def _first_file(loc, stems, years):
        """The first existing file among `stems`, each with its years, then without.

        Climo and regridded files are named after their climatology years
        ({stem}_{YYYY-YYYY}.nc); files written before that ({stem}.nc) are the
        fallback.  Returns a one-element list, or an empty one.
        """
        for stem in stems:
            for name in utils.year_tagged_names(stem, *years):
                fil = Path(loc) / name
                if fil.is_file():
                    return [fil]
        return []

    def _case_climo_years(self, case):
        """The climatology (first, last) years of a test case, or (None, None)."""
        climo_yrs = getattr(self.adf, "climo_yrs", None) or {}
        try:
            idx = self.case_names.index(case)
            return climo_yrs["syears"][idx], climo_yrs["eyears"][idx]
        except (ValueError, KeyError, IndexError, TypeError):
            return None, None

    def _ref_climo_years(self):
        """The climatology (first, last) years of the baseline, or (None, None)."""
        climo_yrs = getattr(self.adf, "climo_yrs", None) or {}
        return climo_yrs.get("syear_baseline"), climo_yrs.get("eyear_baseline")

    def get_climo_file(self, case, variablename):
        """Retrieve the climo file path(s) for variablename for a specific case.

        Climo files are named {case}_{hist_str}_{var}_climo_{YYYY-YYYY}.nc,
        with the history stream and the climatology years.  They are searched
        for in the case's configured hist_str priority order, each with its
        years and then without (files from before the years were in the names),
        then under the older stream-less name ({case}_{var}_climo), so that
        pre-existing climo files still work.
        """
        # list of paths (could be multiple cases)
        a = self.adf.get_cam_info("cam_climo_loc", required=True)
        caseindex = (self.case_names).index(case)  # the entry for specified case
        stems = [
            f"{case}_{hist_str}_{variablename}_climo"
            for hist_str in self._hist_strs_for_case(case)
        ]
        stems.append(f"{case}_{variablename}_climo")
        return self._first_file(
            a[caseindex], stems, self._case_climo_years(self.case_names[caseindex])
        )

    # Reference case (baseline/obs)
    def load_reference_climo_dataset(self, field, *, apply_scaling=True, **kwargs):
        """Return a Dataset from the reference (aka baseline) climo file of `field`.

        As :meth:`load_climo_dataset`.  The variable is converted under its
        name in the reference file, which for observations need not be `field`,
        with the observation converters when the reference is observations.
        """
        fils = self.get_reference_climo_file(field)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find reference climo file for "
                f"variable: {field}"
            )
            return None
        ds = self.load_dataset(fils, **kwargs)
        if ds is None or not apply_scaling:
            return ds
        vname = self.ref_var_nam[field]  # name of variable in the reference data
        ds[vname] = self.apply_conversion(ds[vname], field, self._ref_source(field))
        return ds

    def load_reference_climo_da(self, variablename, *, apply_scaling=True, **kwargs):
        """Return DataArray from reference (aka baseline) climo file.

        Extra keyword arguments (e.g. ``unstructured_plotting``, ``mesh_file``)
        are passed on to :meth:`load_dataset`.  Any ``scale_factor`` or
        ``add_offset`` among them (a caller passing its whole variable-defaults
        entry, say) is ignored: the conversion is decided here, and
        :meth:`load_da` will not apply it twice.
        """
        kwargs.pop("scale_factor", None)
        kwargs.pop("add_offset", None)
        fils = self.get_reference_climo_file(variablename)
        vname = self.ref_var_nam[variablename]
        if not apply_scaling:
            add_offset = 0
            scale_factor = 1
        else:
            add_offset, scale_factor = self.get_value_converters(
                self._ref_source(variablename), variablename
            )
        return self.load_da(
            fils,
            vname,
            field=variablename,
            add_offset=add_offset,
            scale_factor=scale_factor,
            obs_level=True,
            **kwargs,
        )

    def get_reference_climo_file(self, var):
        """Return a list of files to be used as reference (aka baseline) for variable var."""
        if self.adf.compare_obs:
            fils = self.ref_var_loc.get(var, None)
            return [fils] if fils is not None else []
        ref_loc = self.adf.get_baseline_info("cam_climo_loc")
        if not ref_loc:
            # A baseline with no climo location has no climo files to find:
            return []
        # Prefer stream-aware naming (in priority order), then fall back to the
        # older convention so pre-existing baseline climo files still work;
        # each with the climatology years first, as in get_climo_file:
        stems = [
            f"{self.ref_case_label}_{hist_str}_{var}_climo"
            for hist_str in self._hist_strs_for_reference()
        ]
        stems.append(f"{self.ref_case_label}_{var}_climo")
        return self._first_file(ref_loc, stems, self._ref_climo_years())

    # ------------------

    # Regridded files
    # ------------------

    # Test case(s)
    def get_regrid_file(self, case, field):
        """Return list of test regridded files"""
        model_rg_loc = Path(self.model_rgrid_loc)
        # rlbl = "reference label" = name of the reference data that defines the target grid
        rlbl = self.ref_labels.get(field)
        if rlbl is None:
            # No reference for this variable (e.g. no observations of it), so
            # the regridding stage made no file for it:
            return []
        # Named after the case's climatology years, as its climo file is:
        return self._first_file(
            model_rg_loc,
            [f"{rlbl}_{case}_{field}_regridded"],
            self._case_climo_years(case),
        )

    def _regrid_files(self, case, field, kwargs):
        """The test case's regridded file(s) for `field`, updating `kwargs` to match.

        A test case compared on the baseline's mesh (the baseline plotted on
        its mesh, the case not; see AdfInfo.comparison_mesh) is put onto that
        mesh by the regridding stage, so its regridded file is on that mesh
        although the case's own grid is lat/lon (or gridded to it): such a
        file is opened on the baseline's mesh.  Otherwise the regridded file,
        or the native climo (:meth:`_native_climo_fallback`).
        """
        comparison = self.adf.comparison_mesh(case)
        fils = self.get_regrid_file(case, field)
        if not fils:
            fils = self._native_climo_fallback(
                case, field, self.get_climo_file(case, field), comparison
            )
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find regrid file(s) for case: "
                f"{case}, variable: {field}"
            )
            return fils
        if comparison == "baseline":
            base_mesh = self.adf.mesh_files.get("baseline_mesh_file")
            if base_mesh and self._on_native_dim(fils[0]):
                kwargs["mesh_file"] = base_mesh
        return fils

    @staticmethod
    def _on_native_dim(fil):
        """Whether the file holds data on a native grid ("ncol" or "lndgrid")."""
        with xr.open_dataset(fil, decode_times=False) as dset:
            return any(dim in dset.dims for dim in ("ncol", "lndgrid"))

    def load_regrid_dataset(self, case, field, **kwargs):
        """Return a data set of regridded data for case and variable field.

        Extra keyword arguments (e.g. ``unstructured_plotting``, ``mesh_file``)
        are passed on to :meth:`load_dataset` (see :meth:`_regrid_files` for
        the mesh of a lat/lon case put onto the reference's mesh).
        """
        fils = self._regrid_files(case, field, kwargs)
        if not fils:
            return None
        return self.load_dataset(fils, **kwargs)

    def load_regrid_da(self, case, field, apply_scaling=None, **kwargs):
        """Return a data array of regridded data for case and variable field.

        Parameters
        ----------
        case : str
            Name of the test case.
        field : str
            ADF name of the variable to load.
        apply_scaling : bool, optional
            Whether to apply ``add_offset``/``scale_factor``. The default,
            ``None``, decides from the file itself -- see
            :meth:`_regrid_converters`.
        **kwargs
            Passed on to :meth:`load_dataset` (e.g. ``unstructured_plotting``,
            ``mesh_file``).  Any ``scale_factor`` or ``add_offset`` among them
            (a caller passing its whole variable-defaults entry, say) is
            ignored, so that the conversion is only ever decided here.
        """
        kwargs.pop("scale_factor", None)
        kwargs.pop("add_offset", None)
        fils = self._regrid_files(case, field, kwargs)
        if not fils:
            return None
        add_offset, scale_factor = self._regrid_converters(
            fils, field, case, field, apply_scaling
        )
        return self.load_da(
            fils, field, add_offset=add_offset, scale_factor=scale_factor, **kwargs
        )

    # Reference case (baseline/obs)
    def get_ref_regrid_file(self, field):
        """Return list of reference regridded files"""
        if self.adf.compare_obs:
            obs_loc = self.ref_var_loc.get(field, None)
            if obs_loc:
                fils = [str(obs_loc)]
            else:
                fils = []
        else:
            # Named after the baseline's climatology years:
            fils = self._first_file(
                self.model_rgrid_loc,
                [f"{self.ref_case_label}_{field}_baseline"],
                self._ref_climo_years(),
            )
        return fils

    def mesh_kwargs(self, case):
        """Loader keyword arguments for `case`'s regridded files on a mesh, else empty.

        For a test case, by the mesh it is compared with the reference on (see
        AdfInfo.comparison_mesh): its own (its mesh file), the baseline's (the
        loader picks the baseline's mesh file, see :meth:`_regrid_files`), or
        none (lat/lon).  For the baseline, its own mesh when it is plotted on
        it.

        Parameters
        ----------
        case : str
            A test case, or the baseline's name.

        Returns
        -------
        dict
            ``unstructured_plotting`` (and ``mesh_file``), or empty.
        """
        if case == self.ref_case_label:
            if self.adf.plot_on_mesh(case):
                return {
                    "unstructured_plotting": True,
                    "mesh_file": self.adf.mesh_files["baseline_mesh_file"],
                }
            return {}
        side = self.adf.comparison_mesh(case)
        if side == "test":
            idx = self.case_names.index(case)
            return {
                "unstructured_plotting": True,
                "mesh_file": self.adf.mesh_files["test_mesh_file"][idx],
            }
        if side == "baseline":
            return {"unstructured_plotting": True}
        return {}

    def get_ref_on_mesh_file(self, test_case, field):
        """Return the reference for `field` on a test case's mesh, as a list.

        For each native test case plotted on its mesh, the regridding stage
        writes a lat/lon reference (a lat/lon baseline, a native baseline
        gridded to lat/lon, or observations) onto the case's mesh, as
        {ref}_{case}_{field}_reference_on_mesh_YYYY-YYYY.nc, named after the
        case's climatology years.  Empty when there is none.
        """
        rlbl = self.ref_labels.get(field)
        if rlbl is None or test_case is None:
            return []
        return self._first_file(
            self.model_rgrid_loc,
            [f"{rlbl}_{test_case}_{field}_reference_on_mesh"],
            self._case_climo_years(test_case),
        )

    def get_ref_on_case_grid_file(self, test_case, field):
        """Return the reference for `field` on a coarser test case's grid, as a list.

        Fields are compared on the coarser grid of the two.  When a test
        case's lat/lon grid is clearly coarser than the reference's, the
        regridding stage writes the reference onto the case's grid, as
        {ref}_{case}_{field}_reference_on_case_grid_YYYY-YYYY.nc, named after
        the case's climatology years.  Empty when there is none.
        """
        rlbl = self.ref_labels.get(field)
        if rlbl is None or test_case is None:
            return []
        return self._first_file(
            self.model_rgrid_loc,
            [f"{rlbl}_{test_case}_{field}_reference_on_case_grid"],
            self._case_climo_years(test_case),
        )

    def log_regrid_note(self, plot_type, case, field, unstructured_plotting=False):
        """Write to the debug log the grid `case` and its reference are compared on.

        The regridding stage writes into each file it makes how that side got
        onto the grid the two are compared on (the "adf_regrid" global
        attribute: the case's weights file and method, a lat/lon regrid, or a
        remap onto the mesh).  This puts the two sides together in one line of
        the debug log, so a reader knows which grid a plot's statistics are
        computed on (a UXarray run and a gridded run of the same pair differ
        for that reason).

        One line per plot type and case: a variable is logged only when its
        note differs from those already logged for that plot type and case
        (e.g. a flux variable gridded with the conservative map).

        Parameters
        ----------
        plot_type : str
            The plotting script, e.g. "global_latlon_map".
        case : str
            The test case.
        field : str
            The variable.
        unstructured_plotting : bool, optional
            Whether the plot is on the native mesh, which decides which
            reference file is read.

        Returns
        -------
        str
            The note, e.g. "Compared on the 192x288 lat/lon grid.  Test:
            gridded from its native grid with map.nc (bilinear).  Baseline:
            not regridded."  Empty when the test case has no file.
        """
        notes = self.__dict__.setdefault("_regrid_notes", {})
        key = (case, field, bool(unstructured_plotting))
        if key not in notes:
            notes[key] = self._make_regrid_note(case, field, unstructured_plotting)
        note = notes[key]
        logged = self.__dict__.setdefault("_regrid_notes_logged", set())
        if note and (plot_type, case, note) not in logged:
            logged.add((plot_type, case, note))
            self.adf.debug_log(f"regrid: {plot_type}, {case} ({field}): {note}")
        return note

    def _make_regrid_note(self, case, field, unstructured_plotting):
        """Build :meth:`log_regrid_note`'s note from the files' attributes."""
        kwargs = {"unstructured_plotting": unstructured_plotting}
        # The files were found (and any warning given) when the data was loaded:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            test_fils = self._regrid_files(case, field, dict(kwargs))
            ref_fils = self._reference_files(field, dict(kwargs, test_case=case))
        if not test_fils:
            return ""

        def _read(fil):
            with xr.open_dataset(fil, decode_times=False) as dset:
                grid = utils.grid_label(dset[field] if field in dset else dset)
                return grid, dset.attrs.get("adf_regrid", "")

        grid, test_note = _read(test_fils[0])
        ref_note = _read(ref_fils[0])[1] if ref_fils else ""
        return (
            f"Compared on the {grid}.  Test: {test_note or 'not regridded'}.  "
            f"Baseline: {ref_note or 'not regridded'}."
        )

    def _reference_files(self, field, kwargs):
        """The reference file(s) to load for `field`, updating `kwargs` to match.

        A ``test_case`` in `kwargs` (removed from it) asks for the reference as
        that test case sees it: when plotting natively and the regridding stage
        put the reference onto the case's mesh, that file is used, opened on
        the case's mesh; when the case's grid is coarser than the reference's,
        the reference regridded onto the case's grid
        (:meth:`get_ref_on_case_grid_file`).  Otherwise the usual reference
        regridded file, or for a comparison on a mesh the native climo
        (:meth:`_native_climo_fallback`).
        """
        test_case = kwargs.pop("test_case", None)
        if test_case:
            comparison = self.adf.comparison_mesh(test_case)
        elif self.adf.plot_on_mesh(self.ref_case_label):
            comparison = "baseline"
        elif kwargs.get("unstructured_plotting", False):
            # A caller plotting on a mesh without naming the test case:
            comparison = "test"
        else:
            comparison = None
        if comparison == "test":
            fils = self.get_ref_on_mesh_file(test_case, field)
            if fils:
                idx = self.case_names.index(test_case)
                kwargs["mesh_file"] = self.adf.mesh_files["test_mesh_file"][idx]
                return fils
        fils = self.get_ref_on_case_grid_file(test_case, field)
        if fils:
            return fils
        fils = self.get_ref_regrid_file(field)
        if (
            fils
            and kwargs.get("unstructured_plotting", False)
            and not self._on_native_dim(fils[0])
        ):
            # A lat/lon reference (observations, say) cannot be opened on a
            # mesh; only its copy on the test case's mesh, above, can be used:
            self._latlon_warning(self._ref_source(field), field)
            return []
        if not fils:
            fils = self._native_climo_fallback(
                self._ref_source(field),
                field,
                self.get_reference_climo_file(field),
                comparison,
            )
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find regridded file(s) for case: "
                f"{self._ref_source(field)}, variable: {field}"
            )
        return fils

    def load_reference_regrid_dataset(self, field, **kwargs):
        """Return a data set to be used as reference (aka baseline) for variable field.

        Extra keyword arguments (e.g. ``unstructured_plotting``, ``mesh_file``)
        are passed on to :meth:`load_dataset`; ``test_case`` picks the
        reference on that test case's mesh (see :meth:`_reference_files`).
        """
        fils = self._reference_files(field, kwargs)
        if not fils:
            return None
        return self.load_dataset(fils, **kwargs)

    def load_reference_regrid_da(self, field, *, apply_scaling=None, **kwargs):
        """Return a data array to be used as reference (aka baseline) for variable field.

        Parameters
        ----------
        field : str
            ADF name of the variable to load.
        apply_scaling : bool, optional
            Whether to apply ``add_offset``/``scale_factor``. The default,
            ``None``, decides from the file itself -- see
            :meth:`_regrid_converters`. Observation files are never written by
            the regridding stage, so they are always converted here.
        **kwargs
            Passed on to :meth:`load_dataset` (e.g. ``unstructured_plotting``,
            ``mesh_file``).  Any ``scale_factor`` or ``add_offset`` among them
            is ignored, as in :meth:`load_regrid_da`.  ``test_case`` picks the
            reference on that test case's mesh (see :meth:`_reference_files`).
        """
        kwargs.pop("scale_factor", None)
        kwargs.pop("add_offset", None)
        fils = self._reference_files(field, kwargs)
        if not fils:
            return None
        # Change the variable name from CAM standard to what is
        # listed in variable defaults for this observation field
        file_field = self.ref_var_nam[field] if self.adf.compare_obs else field
        add_offset, scale_factor = self._regrid_converters(
            fils, file_field, self._ref_source(field), field, apply_scaling
        )
        # field, not file_field: an observation file names the variable its own
        # way, and the variable defaults are keyed by the ADF name
        return self.load_da(
            fils,
            file_field,
            field=field,
            add_offset=add_offset,
            scale_factor=scale_factor,
            obs_level=True,
            **kwargs,
        )

    def _native_climo_fallback(self, case, field, climo_fils, comparison=None):
        """Native climo file(s) to plot natively when there is no regridded file.

        A case plotted on its mesh ('unstructured_plotting' set for it) reads
        the files the regridding stage leaves on that grid, but a config may
        leave that stage out (the CLM uxarray setup does), and then the native
        climo is already what is wanted.  Otherwise there is no fallback: a
        native climo is no stand-in for a lat/lon regridded file.  `comparison`
        is the side whose mesh the comparison is on (see
        AdfInfo.comparison_mesh), None for a lat/lon comparison.  Its values are
        converted as a regridded file left by an older ADF would be (see
        :meth:`_regrid_converters`).

        Only files on a native grid are handed back: a lat/lon climo (a lat/lon
        case or observations) has to be put onto the mesh by the regridding
        stage first.  Without a regridding script, the two things that stage
        would have done are named in a warning, once per variable: putting a
        lat/lon side onto the mesh, and interpolating to pressure levels.
        """
        if comparison is None or not climo_fils:
            return []
        if not self._on_native_dim(climo_fils[0]):
            self._latlon_warning(case, field)
            return []
        if not self.adf.plot_on_mesh(case):
            # A native case gridded to lat/lon for this comparison: its native
            # climo is on the wrong grid for the other side's mesh.
            return []
        if not self._regrid_step_configured() and self._has_levels(
            climo_fils[0], field
        ):
            self._warn_once(
                ("levels", field),
                f"\t    WARNING: '{field}' has vertical levels, and with no "
                "regridding script (such as 'regrid_and_vert_interp' in "
                "'regridding_scripts') it is not interpolated to pressure "
                "levels, so its pressure-level plots are skipped.",
            )
        self.adf.debug_log(
            f"No regridded file for case '{case}', variable '{field}'; "
            "plotting its native climo file(s) instead."
        )
        return climo_fils

    @staticmethod
    def _has_levels(fil, field):
        """Whether `field` in the file has a vertical dimension ("lev" or "ilev")."""
        with xr.open_dataset(fil, decode_times=False) as dset:
            return field in dset and any(
                dim in dset[field].dims for dim in utils.VERTICAL_DIMS
            )

    def _latlon_warning(self, label, field):
        """Say, once, that `label`'s lat/lon `field` needs the regrid step to go on the mesh.

        Only when no regridding script is configured: with one, the regridding
        stage is what puts a lat/lon side onto the mesh, and says so itself
        when it cannot.
        """
        if not self._regrid_step_configured():
            self._warn_once(
                ("latlon", label, field),
                f"\t    WARNING: '{label}' data for '{field}' is on a lat/lon "
                "grid, and with no regridding script (such as "
                "'regrid_and_vert_interp' in 'regridding_scripts') it is not "
                "put onto the native mesh, so it cannot be compared there.",
            )

    def _regrid_step_configured(self):
        """Whether the config lists any regridding script."""
        return bool(self.adf.read_config_var("regridding_scripts"))

    def _warn_once(self, key, msg):
        """Warn with `msg`, unless the warning for `key` was given already."""
        given = self.__dict__.setdefault("_warnings_given", set())
        if key not in given:
            given.add(key)
            warnings.warn(msg)

    def _regrid_converters(self, fils, file_field, case, field, apply_scaling):
        """Return the (add_offset, scale_factor) to use for a regridded file.

        The regridding stage applies the variable-defaults conversion when it
        writes, and :meth:`load_da` stamps ``transformed`` on what it wrote, so
        a file this ADF produced needs no further conversion. Two kinds of file
        carry no stamp and still do: observation files, which the regridder
        never touches, and regridded files left in ``cam_regrid_loc`` by an
        older ADF, where the conversion happened at plot time instead. The
        shipped default is ``cam_overwrite_regrid: false``, so those older
        files are reused rather than rewritten -- converting unconditionally
        would double-scale the new ones, and not converting at all would plot
        the old ones in raw units with no error anywhere.
        """
        if apply_scaling is False:
            return 0, 1
        add_offset, scale_factor = self.get_value_converters(case, field)
        if apply_scaling or (scale_factor == 1 and add_offset == 0):
            return add_offset, scale_factor
        ds = self.load_dataset(fils)
        if ds is not None and self.already_converted(ds[file_field].attrs, field):
            return 0, 1
        return add_offset, scale_factor

    # History files
    # ------------------
    # Raw CAM history files, for diagnostics that read a stream the time
    # series step does not process (the TEM stream, say).  A history file holds
    # every variable of its stream, so they are found by stream, not variable.
    # Test case(s)
    def get_history_files(self, case, hist_str=None, syr=None, eyr=None):
        """Return list of a test case's history files for one stream.

        Parameters
        ----------
        case : str
            Name of the test case.
        hist_str : str, optional
            History stream, e.g. 'cam.h0a' or 'h4'.  Defaults to the first
            stream configured for the case.
        syr, eyr : int, optional
            First and last years wanted.  Default to the case's climatology
            years; files are matched on the year in their names.

        Returns
        -------
        list of pathlib.Path
            Empty when the case has no 'cam_hist_loc' or no matching files.
        """
        caseindex = self._case_index(case)
        hist_locs = self.adf.get_cam_info("cam_hist_loc")
        if not isinstance(hist_locs, list):
            hist_locs = [hist_locs] * len(self.case_names)
        if caseindex >= len(hist_locs):
            return []
        if hist_str is None:
            hist_str = next(iter(self._hist_strs_for_case(case)), None)
        case_syr, case_eyr = self._case_climo_years(case)
        return self._history_files(
            hist_locs[caseindex],
            hist_str,
            case_syr if syr is None else syr,
            case_eyr if eyr is None else eyr,
        )

    def load_history_dataset(
        self, case, hist_str=None, syr=None, eyr=None, use_time_bounds=False
    ):
        """Return a Dataset from a test case's history files for one stream.

        See :meth:`get_history_files` for the arguments.  `use_time_bounds`
        moves time to the midpoint of each averaging interval (see
        :meth:`load_dataset`); it is off by default, because an instantaneous
        stream has no interval.
        """
        fils = self.get_history_files(case, hist_str, syr, eyr)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find history file(s) for case: "
                f"{case}, stream: {hist_str}"
            )
            return None
        return self.load_dataset(fils, use_time_bounds=use_time_bounds)

    def load_history_da(
        self,
        case,
        field,
        hist_str=None,
        *,
        syr=None,
        eyr=None,
        apply_scaling=True,
        use_time_bounds=False,
    ):
        """Return a DataArray of `field` from a test case's history files.

        Converted with the variable defaults, as the time series and climo
        loaders do, unless `apply_scaling` is False.  See
        :meth:`load_history_dataset` for the other arguments.
        """
        fils = self.get_history_files(case, hist_str, syr, eyr)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find history file(s) for case: "
                f"{case}, variable: {field}"
            )
            return None
        add_offset, scale_factor = 0, 1
        if apply_scaling:
            add_offset, scale_factor = self.get_value_converters(case, field)
        return self.load_da(
            fils,
            field,
            use_time_bounds=use_time_bounds,
            add_offset=add_offset,
            scale_factor=scale_factor,
        )

    # Reference case (baseline)
    def get_ref_history_files(self, hist_str=None, syr=None, eyr=None):
        """Return list of the baseline's history files for one stream.

        As :meth:`get_history_files`, with the baseline's configured stream
        and climatology years as the defaults.  Observations have no history
        files, so this returns None when comparing against them.
        """
        if self.adf.compare_obs:
            warnings.warn(
                "\t    WARNING: ADF does not expect observational history files."
            )
            return None
        if hist_str is None:
            hist_str = next(iter(self._hist_strs_for_reference()), None)
        base_syr, base_eyr = self._ref_climo_years()
        return self._history_files(
            self.adf.get_baseline_info("cam_hist_loc"),
            hist_str,
            base_syr if syr is None else syr,
            base_eyr if eyr is None else eyr,
        )

    def load_reference_history_dataset(
        self, hist_str=None, syr=None, eyr=None, use_time_bounds=False
    ):
        """Return a Dataset from the baseline's history files for one stream.

        See :meth:`load_history_dataset`.
        """
        fils = self.get_ref_history_files(hist_str, syr, eyr)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find reference history file(s), "
                f"stream: {hist_str}"
            )
            return None
        return self.load_dataset(fils, use_time_bounds=use_time_bounds)

    def load_reference_history_da(
        self,
        field,
        hist_str=None,
        *,
        syr=None,
        eyr=None,
        apply_scaling=True,
        use_time_bounds=False,
    ):
        """Return a DataArray of `field` from the baseline's history files.

        See :meth:`load_history_da`.
        """
        fils = self.get_ref_history_files(hist_str, syr, eyr)
        if not fils:
            warnings.warn(
                "\t    WARNING: Did not find reference history file(s), "
                f"variable: {field}"
            )
            return None
        add_offset, scale_factor = 0, 1
        if apply_scaling:
            add_offset, scale_factor = self.get_value_converters(
                self.ref_case_label, field
            )
        return self.load_da(
            fils,
            field,
            use_time_bounds=use_time_bounds,
            add_offset=add_offset,
            scale_factor=scale_factor,
        )

    @staticmethod
    def _history_files(hist_loc, hist_str, syr, eyr):
        """History files of stream `hist_str` in `hist_loc` for years `syr`-`eyr`.

        CAM names them {case}.{hist_str}.{YYYY}-{MM}[...].nc; all years are
        returned when either year is None.
        """
        if not hist_loc or not hist_str or not Path(hist_loc).is_dir():
            return []
        hist_loc = Path(hist_loc)
        if syr is None or eyr is None:
            return sorted(hist_loc.glob(f"*{hist_str}.*.nc"))
        # leading zeros on the year, as CAM writes it
        return sorted(
            chain.from_iterable(
                hist_loc.glob(f"*{hist_str}.{yr:04d}*.nc")
                for yr in range(int(syr), int(eyr) + 1)
            )
        )

    # ------------------

    # TEM files
    # ------------------
    # Transformed Eulerian Mean diagnostics, written by create_TEM_files.py
    # from a history stream: one file per case holding every TEM field (and
    # the zonal mean pressure 'PZM') on the zonal mean grid, named after the
    # climatology years.  Observations come as a single 'Obs.TEMdiag.nc'.
    @staticmethod
    def tem_file_name(case, syr, eyr):
        """Name of the TEM file create_TEM_files.py writes for `case`."""
        return f"{case}.TEMdiag_{syr}-{eyr}.nc"

    # Test case(s)
    def get_tem_file(self, case):
        """Return list holding a test case's TEM file, or an empty list."""
        tem_locs = self.adf.get_cam_info("cam_tem_loc")
        if not tem_locs:
            return []
        if not isinstance(tem_locs, list):
            tem_locs = [tem_locs] * len(self.case_names)
        caseindex = self._case_index(case)
        if caseindex >= len(tem_locs) or not tem_locs[caseindex]:
            return []
        fil = Path(tem_locs[caseindex]) / self.tem_file_name(
            case, *self._case_climo_years(case)
        )
        return [fil] if fil.is_file() else []

    def load_tem_dataset(self, case):
        """Return a Dataset from a test case's TEM file, time at each interval's midpoint."""
        fils = self.get_tem_file(case)
        if not fils:
            warnings.warn(f"\t    WARNING: Did not find TEM file for case: {case}")
            return None
        return self.load_timeseries_files(fils)

    def load_tem_da(self, case, field, apply_scaling=True):
        """Return a DataArray of `field` from a test case's TEM file.

        Converted with the variable defaults unless `apply_scaling` is False;
        a file already holding converted values is not converted again.
        """
        ds = self.load_tem_dataset(case)
        da = self._tem_field(ds, field, case)
        if da is None or not apply_scaling:
            return da
        return self.apply_conversion(
            da, field, case, converters=self._tem_converters(field)
        )

    # Reference case (baseline/obs)
    def get_ref_tem_file(self):
        """Return list holding the baseline's (or observations') TEM file, or an empty list.

        The observation file is written next to the first test case's TEM
        files, since there is no baseline 'cam_tem_loc' to put it in.
        """
        if self.adf.compare_obs:
            tem_locs = self.adf.get_cam_info("cam_tem_loc")
            if isinstance(tem_locs, list):
                tem_locs = tem_locs[0] if tem_locs else None
            name = "Obs.TEMdiag.nc"
        else:
            tem_locs = self.adf.get_baseline_info("cam_tem_loc")
            name = self.tem_file_name(self.ref_case_label, *self._ref_climo_years())
        if not tem_locs:
            return []
        fil = Path(tem_locs) / name
        return [fil] if fil.is_file() else []

    def load_reference_tem_dataset(self):
        """Return a Dataset from the baseline's (or observations') TEM file."""
        fils = self.get_ref_tem_file()
        if not fils:
            warnings.warn("\t    WARNING: Did not find reference TEM file.")
            return None
        return self.load_timeseries_files(fils)

    def load_reference_tem_da(self, field, apply_scaling=True):
        """Return a DataArray of `field` from the baseline's (or observations') TEM file.

        A baseline simulation is converted as the test cases are.  Observations
        use the 'obs_scale_factor' and 'obs_add_offset' variable defaults, which
        are taken to bring them to the model's units, so their unit string is
        left as it is.
        """
        ds = self.load_reference_tem_dataset()
        da = self._tem_field(ds, field, self.ref_case_label)
        if da is None or not apply_scaling:
            return da
        if self.adf.compare_obs:
            add_offset, scale_factor = self._tem_converters(field, obs=True)
            attrs = da.attrs.copy()
            da = da * scale_factor + add_offset
            da.attrs = attrs
            return da
        return self.apply_conversion(
            da, field, self.ref_case_label, converters=self._tem_converters(field)
        )

    def _tem_converters(self, field, obs=False):
        """``(add_offset, scale_factor)`` for a TEM field, from the variable defaults.

        Read directly rather than through :meth:`get_value_converters`: the
        observation TEM file has no entry in the observation lists, so
        whether these are observations is said with `obs` instead.
        """
        vres = self.adf.variable_defaults.get(field, {})
        prefix = "obs_" if obs else ""
        return vres.get(f"{prefix}add_offset", 0), vres.get(f"{prefix}scale_factor", 1)

    @staticmethod
    def _tem_field(ds, field, label):
        """`field` from TEM Dataset `ds`, or None (with a note) when it is not there."""
        if ds is None:
            return None
        if field not in ds:
            warnings.warn(f"\t    INFO: '{field}' not in {label} TEM file.")
            return None
        return ds[field].squeeze()

    # ------------------

    # ---------------------------
    # DataSet and DataArray load
    # ---------------------------
    def load_dataset(self, fils, use_time_bounds=False, **kwargs):
        """Return xarray DataSet from file(s).

        `use_time_bounds` moves the time coordinate to the midpoint of the
        interval each step covers, which is what a time series wants.  It is
        off by default: climatology and regridded files carry a time
        coordinate of month numbers, and turning that into dates would change
        the files the ADF writes and reads back.

        When ``unstructured_plotting=True`` is given, a single file is opened
        with uxarray on the grid in ``mesh_file``, for plotting on the native
        unstructured grid.  Other keyword arguments are ignored, so callers
        may pass their whole variable-defaults entry.
        """
        if len(fils) == 0:
            warnings.warn("\t    WARNING: Input file list is empty.")
            return None
        if len(fils) > 1:
            ds = xr.open_mfdataset(fils, combine="by_coords")
        else:
            sfil = str(fils[0])
            if not Path(sfil).is_file():
                warnings.warn(f"\t    WARNING: Expecting to find file: {sfil}")
                return None
            if kwargs.get("unstructured_plotting", False):
                mesh_file = kwargs.get("mesh_file")
                if not mesh_file:
                    msg = "\t   WARNING: Unstructured plotting is requested, "
                    msg += "but no available mesh file."
                    msg += " Please make sure 'mesh_file' is declared in the"
                    msg += " config yaml file"
                    msg += "\n\t   NOTE: many mesh files can be found at "
                    msg += "/glade/campaign/cesm/cesmdata/inputdata/share/meshes/"
                    print(msg)
                    return None
                ds = ux.open_dataset(mesh_file, sfil)
            else:
                ds = xr.open_dataset(sfil)
        if ds is None:
            warnings.warn("\t    WARNING: invalid data on load_dataset")
            return ds
        if use_time_bounds:
            # Time stamps that name one end of an averaging interval put steps
            # in the wrong year, so use what the file records about it:
            ds = utils.use_time_bounds_midpoint(ds)
        # End if
        return ds

    def already_converted(self, attrs, field):
        """Report whether the conversion for `field` has already been applied.

        Parameters
        ----------
        attrs : dict
            attributes of the variable as it was read from the file
        field : str
            ADF name of the variable, i.e. the key into the variable defaults

        Returns
        -------
        bool
            ``True`` when the file already holds converted values.

        Notes
        -----
        Two things say so.  A file the ADF wrote carries ``transformed``,
        stamped by whichever load applied the conversion.  A file it did not
        write -- an observation file, or a regridded file from an older ADF --
        carries no stamp, and then the only evidence is that its units are
        already the units the defaults are converting to.  That comparison is
        made with :func:`units_equivalent`, because the two strings come from
        different hands: CAM writes ``W/m2`` where the defaults say
        ``Wm$^{-2}$``, and comparing them literally answers the wrong
        question.
        """
        if attrs.get("transformed", False):
            return True
        # End if
        new_unit = self.adf.variable_defaults.get(field, {}).get("new_unit")
        return units_equivalent(attrs.get("units"), new_unit)

    def apply_conversion(self, data, field, case=None, converters=None):
        """Apply the variable-defaults conversion to `data`, once.

        For a script that opens a file itself rather than through one of the
        loaders here -- regional_climatology.py does -- so that it makes the
        same decision they do.

        Parameters
        ----------
        data : xarray.DataArray
            the variable as it was read from the file
        field : str
            ADF name of the variable, i.e. the key into the variable defaults
        case : str, optional
            case the data belongs to, which decides whether the observation
            converters are used.  Defaults to `field`'s test-case converters.
        converters : tuple, optional
            ``(add_offset, scale_factor)`` to use instead of
            :meth:`get_value_converters` (the TEM loaders pass their own).

        Returns
        -------
        xarray.DataArray
            The converted data, carrying its attributes, with ``units`` set
            to the defaults' ``new_unit`` and ``transformed`` stamped on when
            a conversion was applied.  Returned unchanged when the file
            already holds converted values.
        """
        if data is None:
            return None
        # End if
        if converters is None:
            converters = self.get_value_converters(
                case if case is not None else field, field
            )
        add_offset, scale_factor = converters
        if scale_factor == 1 and add_offset == 0:
            return data
        # End if
        if self.already_converted(data.attrs, field):
            dmsg = f"\t    INFO: '{field}' is already in converted units in the"
            dmsg += " file, so the conversion is not applied again."
            self.adf.debug_log(dmsg)
            return data
        # End if
        attrs = data.attrs.copy()
        converted = data * scale_factor + add_offset
        converted.attrs = attrs
        new_unit = self.adf.variable_defaults.get(field, {}).get("new_unit")
        if new_unit:
            converted.attrs["units"] = new_unit
        # End if
        # int, not bool: netCDF4 cannot store a Python bool as an attribute
        converted.attrs["transformed"] = 1
        return converted

    def load_da(
        self,
        fils,
        variablename,
        use_time_bounds=False,
        field=None,
        obs_level=False,
        **kwargs,
    ):
        """Return xarray DataArray from file(s) w/ optional scale factor, offset, new units.

        `use_time_bounds` is passed to `load_dataset`; see there.

        `field` is the ADF name of the variable when it differs from its name
        in the file, which is the case for observations.  The variable
        defaults are keyed by the ADF name.

        `obs_level` applies the ``obs_lev`` variable default -- only the
        reference loaders ask for it.  It is done here, before the unit
        conversion below, because that arithmetic reads the whole array in:
        taking one level out of the 0.25 degree ERA5 files afterwards would
        mean loading gigabytes to keep megabytes.

        A conversion that has already been applied to the file is not applied
        again; see :meth:`already_converted`.
        """
        ds = self.load_dataset(fils, use_time_bounds=use_time_bounds, **kwargs)
        if ds is None:
            warnings.warn(f"\t    WARNING: Load failed for {variablename}")
            return None
        da = ds[variablename].squeeze()
        if obs_level:
            da = self._at_obs_level(da, field if field is not None else variablename)
        # End if
        scale_factor = kwargs.get("scale_factor", 1)
        add_offset = kwargs.get("add_offset", 0)

        if (scale_factor != 1 or add_offset != 0) and self.already_converted(
            da.attrs, field if field is not None else variablename
        ):
            dmsg = f"\t    INFO: '{variablename}' is already in converted units"
            dmsg += " in the file, so the conversion is not applied again."
            self.adf.debug_log(dmsg)
            scale_factor = 1
            add_offset = 0
        # End if

        attrs = da.attrs.copy()
        da = da * scale_factor + add_offset
        da.attrs = attrs

        if scale_factor != 1 or add_offset != 0:
            new_unit = self.adf.variable_defaults.get(
                field if field is not None else variablename, {}
            ).get("new_unit")
            if new_unit:
                da.attrs["units"] = new_unit
            # Stamp on any conversion, not only one that renames the units:
            # TAUX/TAUY are scaled by -1 with no "new_unit", and an unstamped
            # file is indistinguishable from one that was never converted.
            # int, not bool: netCDF4 cannot store a Python bool as an attribute
            da.attrs["transformed"] = 1
        return da

    # Get variable conversion defaults, if applicable
    def get_value_converters(self, case, variablename):
        """Return the variable-defaults conversion of `variablename` for `case`.

        Parameters
        ----------
        case : str
            Name of the case the data belongs to: a test case, the baseline,
            or the observation source (see :meth:`_ref_source`).
        variablename : str
            ADF name of the variable, i.e. the key into the variable defaults.

        Returns
        -------
        tuple
            ``(add_offset, scale_factor)``; ``(0, 1)`` when the variable has
            no entry in the variable defaults.

        Notes
        -----
        Observations use ``obs_add_offset``/``obs_scale_factor``; every model
        case uses ``add_offset``/``scale_factor``.  Which one `case` is comes
        from the case alone, not from whether `variablename` has an
        observation file: deciding by that dropped the model's own conversion
        for every variable without observations when comparing against them.
        A caller that needs raw model units (surface pressure for vertical
        interpolation, say) loads with ``apply_scaling=False``.
        """
        vres = self.adf.variable_defaults.get(variablename)
        if not isinstance(vres, dict):
            return 0, 1
        prefix = "obs_" if self._is_obs_source(case, variablename) else ""
        add_offset = vres.get(f"{prefix}add_offset", 0)
        scale_factor = vres.get(f"{prefix}scale_factor", 1)
        return add_offset, scale_factor

    def _is_obs_source(self, case, variablename):
        """Whether `case` names the observations `variablename` is compared to."""
        if not self.adf.compare_obs or case is None:
            return False
        return case in (self.ref_labels.get(variablename), self.ref_case_label)

    def _ensure_scaling_kwargs(self, case, variablename, kwargs):
        """Ensure scale_factor/add_offset are present without overwriting or double counting explicit values."""
        if ("scale_factor" not in kwargs) or ("add_offset" not in kwargs):
            add_offset, scale_factor = self.get_value_converters(case, variablename)
            kwargs.setdefault("scale_factor", scale_factor)
            kwargs.setdefault("add_offset", add_offset)
        return kwargs

    # ------------------

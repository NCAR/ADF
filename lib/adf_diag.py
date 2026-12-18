"""
Location of the "AdfDiag" object, which
is used to store all relevant data and
info needed for generating CAM/ADF
diagnostics, including info
on the averaging, regridding, and
plotting methods themselves.
"""

# ++++++++++++++++++++++++++++++
# Import standard python modules
# ++++++++++++++++++++++++++++++

import sys
import os
import os.path
import glob
import subprocess
import multiprocessing as mp
import copy
import functools

import importlib
import shutil
import json

from pathlib import Path
from typing import Optional

import adf_utils as utils

# Check if "PyYAML" is present in python path:
# pylint: disable=unused-import
try:
    import yaml
except ImportError:
    print("PyYAML module does not exist in python path.")
    print("Please install module, e.g. 'pip install pyyaml'.")
    sys.exit(1)

# Check if "xarray" is present in python path:
try:
    import xarray as xr
except ImportError:
    print("Xarray module does not exist in python path.")
    print("Please install module, e.g. 'pip install xarray'.")
    sys.exit(1)

# Check if "dask" is present in python path:
try:
    import dask
except ImportError:
    print("Dask module does not exist in python path.")
    print("Please install module, e.g. 'pip install dask'.")
    sys.exit(1)

# Check if "numpy" is present in python path:
try:
    import numpy as np
except ImportError:
    print("Numpy module does not exist in python path.")
    print("Please install module, e.g. 'pip install numpy'.")
    sys.exit(1)

# Check if "matplolib" is present in python path:
try:
    import matplotlib as mpl
except ImportError:
    print("Matplotlib module does not exist in python path.")
    print("Please install module, e.g. 'pip install matplotlib'.")
    sys.exit(1)

# Check if "cartopy" is present in python path:
try:
    import cartopy.crs as ccrs
except ImportError:
    print("Cartopy module does not exist in python path.")
    print("Please install module, e.g. 'pip install Cartopy'.")
    sys.exit(1)

# Check if "uxarray" is present in python path:
# try:
#    import uxarray as ux
# except ImportError:
#    print("uxarray module does not exist in python path.")
#    print("Please install module, e.g. 'pip install uxarray'.")
#    sys.exit(1)

# Check if "esmpy" is present in python path:
try:
    import esmpy
except ImportError:
    print("xesmf module does not exist in python path.")
    print("Please install module, e.g. 'pip install esmpy'.")
    sys.exit(1)

# Check if "xesmf" is present in python path:
try:
    import xesmf
except ImportError:
    print("xesmf module does not exist in python path.")
    print("Please install module, e.g. 'pip install xesmf'.")
    sys.exit(1)

# pylint: enable=unused-import

# +++++++++++++++++++++++++++++
# Add ADF diagnostics 'scripts'
# directories to Python path
# +++++++++++++++++++++++++++++

# Determine local directory path:
_LOCAL_PATH = os.path.dirname(os.path.abspath(__file__))

# Add "scripts" directory to path:
_DIAG_SCRIPTS_PATH = os.path.join(_LOCAL_PATH, os.pardir, "scripts")

# Scripts that have been renamed, by their old name, so that config files
# listing the old name keep working:
_RENAMED_SCRIPTS = {
    "amwg_table": "statistics_table",
    "lmwg_table": "statistics_table",
}

# Check that "scripts" directory actually exists:
if not os.path.isdir(_DIAG_SCRIPTS_PATH):
    # If not, then raise error:
    ermsg = f"'{_DIAG_SCRIPTS_PATH}' directory not found. Has 'AdfDiag.py' been moved?"
    raise FileNotFoundError(ermsg)

# Walk through all sub-directories in "scripts" directory:
for root, dirs, files in os.walk(_DIAG_SCRIPTS_PATH):
    # Add all sub-directories to python path:
    for dirname in dirs:
        sys.path.append(os.path.join(root, dirname))

# +++++++++++++++++++++++++++++

# Finally, import needed ADF modules:
from adf_file_utils import (
    as_hist_str_list,
    describe_dir_problem,
    missing_year_ranges,
    select_ts_files,
    ts_files_need_combining,
    ts_years_covered,
)
from adf_web import AdfWeb
from adf_dataset import AdfData
from adf_derive import check_derive, derive_variable, find_constit
from adf_utils import request_pressure_field, request_pressure_field_from_ts

#################
# Helper functions
#################


def _hist_file_year(hist_file, hist_str):
    """The model year of a history file named $CASE.<hist_str>.YYYY<more date>.nc."""
    return int(str(hist_file).partition(f"{hist_str}.")[2][0:4])


def _ts_time_string(hist_files):
    """The "start-end" date string for a time series made from `hist_files`.

    Taken from the first and last (sorted) history file names, so that
    $CASE.cam.h0a.0001-01.nc ... $CASE.cam.h0a.0005-12.nc gives "000101-000512".
    """
    first_file_split = str(hist_files[0]).split(".")
    if first_file_split[-1] == "nc":
        time_string_start = first_file_split[-2].replace("-", "")
    else:
        time_string_start = first_file_split[-1].replace("-", "")
    last_file_split = str(hist_files[-1]).split(".")
    if last_file_split[-1] == "nc":
        time_string_finish = last_file_split[-2].replace("-", "")
    else:
        time_string_finish = last_file_split[-1].replace("-", "")
    return "-".join([time_string_start, time_string_finish])


def construct_index_info(page_dict, fnam, opf):
    """
    Helper function for generating web pages.
    d : dictionary for the index page information
    fnam : the image filename, img.stem  --> then decompose the img file's parts.
    opf: outputfile for the image
    """
    vname, plot_desc = fnam[0 : fnam.index("_")], fnam[fnam.index("_") + 1 :]
    if "ANN" in plot_desc:
        temporal = "ANN"
    elif "DJF" in plot_desc:
        temporal = "DJF"
    elif "JJA" in plot_desc:
        temporal = "JJA"
    elif "MAM" in plot_desc:
        temporal = "MAM"
    elif "SON" in plot_desc:
        temporal = "SON"
    else:
        temporal = "NoInfo"
    plot_type = plot_desc.replace(temporal + "_", "")
    if vname not in page_dict:
        page_dict[vname] = {}
    if plot_type not in page_dict[vname]:
        page_dict[vname][plot_type] = {}
    page_dict[vname][plot_type][temporal] = opf


######################################
# Main ADF diagnostics class (AdfDiag)
######################################


class AdfDiag(AdfWeb):
    """
    Main ADF diagnostics object.

    This object is initalized using
    an ADF diagnostics configure (YAML) file,
    which specifies various user inputs,
    including CAM history file names and
    locations, years being analyzed,
    types of averaging, regridding,
    and other post-processing options being
    used, and the type of plots that will
    be created.

    This object also contains various methods
    used to actually generate the plots and
    post-processed data.
    """

    def __init__(self, config_file, debug=False):
        """
        Initalize ADF diagnostics object.
        """

        # Initialize Config/Base attributes:
        super().__init__(config_file, debug=debug)

        # Add averaging script names:
        self.__time_averaging_scripts = self.read_config_var("time_averaging_scripts")

        # Add regridding script names:
        self.__regridding_scripts = self.read_config_var("regridding_scripts")

        # Add analysis script names:
        self.__analysis_scripts = self.read_config_var("analysis_scripts")

        # Add plotting script names:
        self.__plotting_scripts = self.read_config_var("plotting_scripts")

        # Provide convenience functions for data handling:
        self.data = AdfData(self)

    # Create property needed to return "plotting_scripts" variable to user:
    @property
    def plotting_scripts(self):
        """Return a copy of the '__plotting_scripts' string list to user if requested."""
        # Note that a copy is needed in order to avoid having a script mistakenly
        # modify this variable:
        return copy.copy(self.__plotting_scripts)

    #########
    # Script-running functions
    #########

    def __diag_scripts_caller(
        self,
        scripts_dir: str,
        func_names: list,
        default_kwargs: Optional[dict] = None,
        log_section: Optional[str] = None,
    ):
        """
        Parse a list of scripts as provided by the config file,
        and call them as functions while passing in the correct inputs.

        scripts_dir    : string, sub-directory under "scripts" where scripts are located
        func_names     : list of function/scripts (either string or dictionary):
        default_kwargs : optional list of default keyword arguments for the scripts if
                         none are specified by the config file
        log_section    : optional variable that specifies where the log entries are coming from.
                         Note:  Is it better to just make a child log instead?
        """

        # Loop over all averaging script names:
        for func_name in func_names:
            # Check if func_name is a dictonary,
            # this implies that the function has user-defined inputs:
            if isinstance(func_name, dict):
                emsg = "Function dictionary must be of the form: "
                emsg += "{function_name : {kwargs:{...}, module:'xxxx'}}"
                assert len(func_name) == 1, emsg
                has_opt = True
                opt = func_name[list(func_name.keys())[0]]  # un-nests the dictionary
                # not ideal, but change to a str representation; iteration will continue ok:
                func_name = list(func_name.keys())[0]
            elif isinstance(func_name, str):
                has_opt = False
                opt = ""
            else:
                raise TypeError(
                    "Provided script must either be a string or a dictionary."
                )

            if func_name in _RENAMED_SCRIPTS:
                new_name = _RENAMED_SCRIPTS[func_name]
                print(
                    f"\t NOTE: '{func_name}' is now called '{new_name}'; "
                    "please update the config file."
                )
                func_name = new_name

            func_script = (
                func_name + ".py"
            )  # default behavior: Add file suffix to script name
            if has_opt:
                if "module" in opt:
                    func_script = opt["module"]

            # Create full path to function script:
            func_script_path = os.path.join(
                os.path.join(_DIAG_SCRIPTS_PATH, scripts_dir), func_script
            )

            # Check that file exists in specified directory:
            if not os.path.exists(func_script_path):
                emsg = f"Script file '{func_script_path}' is missing. Diagnostics are ending here."
                self.end_diag_fail(emsg)

            if func_script_path not in sys.path:
                # Add script path to debug log if requested:
                if log_section:
                    dmsg = f"{log_section}: Inserting to sys.path: {func_script_path}"
                    self.debug_log(dmsg)
                else:
                    dmsg = f"diag_scripts_caller: Inserting to sys.path: {func_script_path}"
                    self.debug_log(dmsg)

                # Add script to python path:
                sys.path.insert(0, func_script_path)

            # NOTE: when we move to making this into a proper package,
            #       this path-checking stuff should be removed and dealt with on the package-level.

            # Arguments; check if user has specified custom arguments
            func_kwargs = default_kwargs
            if has_opt:
                if "kwargs" in opt:
                    func_kwargs = opt["kwargs"]

            # Add function calls debug log if requested:
            if log_section:
                dmsg = f"{log_section}: \n \t func_name = {func_name}\n "
                dmsg += f"\t func_kwargs = {func_kwargs}"
                self.debug_log(dmsg)
            else:
                dmsg = f"diag_scripts_caller: \n \t func_name = {func_name}\n "
                dmsg += f"\t func_kwargs = {func_kwargs}"
                self.debug_log(dmsg)

            # Call function
            self.__function_caller(
                func_name, func_kwargs=func_kwargs, module_name=func_name
            )

    #########

    def __function_caller(
        self, func_name: str, func_kwargs: Optional[dict] = None, module_name=None
    ):
        """
        Call a function with given arguments.

        func_name : string, name of the function to call
        func_kwargs : [optional] dict, the keyword arguments to pass to the function
        module_name : [optional] string, the name of the module where func_name is defined;
                      if not provided, assume func_name.py

        return : the output of func_name(self, **func_kwargs)
        """

        if module_name is None:
            module_name = func_name  # +'.py'

        # note: when we use importlib, specify the module name without the ".py" extension.
        module = importlib.import_module(module_name)
        if hasattr(module, func_name) and callable(getattr(module, func_name)):
            func = getattr(module, func_name)
        else:
            emsg = (
                f"Function '{func_name}' cannot be found in module '{module_name}.py'."
            )
            func = None
            self.end_diag_fail(emsg)

        # If kwargs are present, then run function with kwargs and return result:
        if func_kwargs:
            return func(self, **func_kwargs)

        # Otherwise just run function as-is, and return result:
        return func(self)

    #########

    def get_ts_case_config(self, baseline=False):
        """
        Return the per-case configuration used by the time series step.

        Gathered in one place so that the built-in ("adf") and the GenTS back
        ends cannot drift apart in how they read the config file.

        Parameters
        ----------
        baseline : bool, optional
            If ``True``, read the baseline case's settings; otherwise read the
            test cases'.  Default is ``False``.

        Returns
        -------
        dict
            Keys ``case_names``, ``calc_ts``, ``cam_hist_locs``,
            ``ts_dirs``, ``overwrite_ts``, ``start_years``, ``end_years`` and
            ``hist_str_list``, each a list with one entry per case, plus
            ``case_type_string``, a str used in messages ("case" or
            "baseline").
        """

        # Check if baseline time-series files are being created:
        if baseline:
            # Use baseline settings, while converting them all to lists:
            return {
                "case_names": [self.get_baseline_info("cam_case_name", required=True)],
                "calc_ts": [self.calc_ts["baseline_calc_ts"]],
                "cam_hist_locs": [self.get_baseline_info("cam_hist_loc")],
                "ts_dirs": [self.get_baseline_info("cam_ts_loc")],
                "overwrite_ts": [bool(self.get_baseline_info("cam_overwrite_ts"))],
                "start_years": [self.ts_yrs["syear_baseline"]],
                "end_years": [self.ts_yrs["eyear_baseline"]],
                "case_type_string": "baseline",
                "hist_str_list": [self.hist_string["base_hist_str"]],
            }
        # End if

        # Use test case settings, which are already lists:
        return {
            "case_names": self.get_cam_info("cam_case_name", required=True),
            "calc_ts": self.calc_ts["test_calc_ts"],
            "cam_hist_locs": self.get_cam_info("cam_hist_loc"),
            # Not needed by a case run on pre-made climatologies alone:
            "ts_dirs": self.get_cam_info("cam_ts_loc")
            or [None] * len(self.get_cam_info("cam_case_name", required=True)),
            # Not overwriting when not given:
            "overwrite_ts": self.get_cam_info("cam_overwrite_ts")
            or [False] * len(self.get_cam_info("cam_case_name", required=True)),
            "start_years": self.ts_yrs["syears"],
            "end_years": self.ts_yrs["eyears"],
            "case_type_string": "case",
            "hist_str_list": self.hist_string["test_hist_str"],
        }

    #########

    def derive_from_premade_ts(
        self, case_name, ts_dir, res, hist_strs, *, syr=None, eyr=None
    ):
        """
        Derive variables that a set of pre-made time series does not contain.

        A run configured with ``calc_cam_ts: false`` skips the time series
        step, and derivation used to happen only inside that step, decided by
        looking for constituents in a history file.  A pre-made set therefore
        never gained its derived variables: with ``FSNT`` and ``FLNT`` present
        and ``RESTOM`` requested, the climatology step reported ``RESTOM`` as
        having no time series files and the run still ended "successfully".
        This derives from the time series that are there instead, so the
        constituents alone are enough.

        Nothing is written when the directory belongs to someone else, since
        the derived file is written alongside its constituents.  That case is
        reported rather than attempted, because the alternative is a
        ``PermissionError`` traceback partway through a run.

        Parameters
        ----------
        case_name : str
            name of the case being processed
        ts_dir : str or Path
            directory holding the pre-made time series files
        res : dict
            variable defaults, used for the ``derivable_from`` lists
        hist_strs : list
            configured history stream(s) for this case
        syr, eyr : int, optional
            first and last year being processed

        Returns
        -------
        None
            Writes a time series file for each variable it can derive.

        Notes
        -----
        Uses ``self.diag_var_list`` and :func:`derive_variable`.
        """
        # Which variables could be derived at all.  A variable can declare
        # both a CAM-CHEM constituent list and a plain CAM one:
        derivable = []
        for var in self.diag_var_list:
            vres = res.get(var, {})
            if vres.get("derivable_from") or vres.get("derivable_from_cam_chem"):
                derivable.append(var)
            # End if
        # End for
        if not derivable:
            return
        # End if

        # An unset stream is legal here: with pre-made time series there are no
        # history files to name one, and the searches are then meant to match
        # any stream, which find_constit does when given None.
        streams = as_hist_str_list(hist_strs) or [None]

        # Work out what is actually missing before writing anything, so that a
        # directory the ADF cannot write in is only reported when there is
        # something it would have had to write:
        todo = []
        for hist_str in streams:
            for var in derivable:
                # Already there, from a previous run or from whoever made them:
                if find_constit(ts_dir, case_name, var, hist_str, syr=syr, eyr=eyr):
                    continue
                # End if
                todo.append(
                    (
                        hist_str,
                        var,
                        self._premade_constits(
                            res[var], ts_dir, case_name, hist_str, syr=syr, eyr=eyr
                        ),
                    )
                )
            # End for
        # End for
        if not todo:
            return
        # End if

        # The derived file lands next to its constituents, so a directory this
        # user cannot write in cannot gain one:
        ts_problem = describe_dir_problem(ts_dir, need_write=True)
        if ts_problem:
            wmsg = f"\t WARNING: {sorted({var for _, var, _ in todo})} would have"
            wmsg += f" to be derived, but {ts_problem}."
            wmsg += "\n\t     ** Those variables will be missing. **\n"
            wmsg += "\t     Set 'calc_cam_ts: true' with 'cam_hist_loc' pointing at"
            wmsg += " the history files and 'cam_ts_loc' at a directory you own, to"
            wmsg += " have the ADF make the time series itself."
            print(wmsg)
            self.debug_log(wmsg)
            return
        # End if

        for hist_str, var, constit_list in todo:
            derive_variable(
                self,
                case_name,
                var,
                res,
                ts_dir,
                constit_list,
                hist_str=hist_str,
                syr=syr,
                eyr=eyr,
            )
        # End for

    #########

    def _premade_constits(
        self, vres, ts_dir, case_name, hist_str, *, syr=None, eyr=None
    ):
        """
        Choose which constituent list to derive a variable from.

        A variable can declare both ``derivable_from_cam_chem`` and
        ``derivable_from``, and :func:`check_derive` takes the CAM-CHEM list
        only when every one of its constituents is present, falling back to the
        plain CAM list otherwise.  The same choice has to be made here, from
        the time series files rather than from a history file: ``SO4`` and
        ``SOA`` both carry two lists, so preferring the CAM-CHEM one outright
        would ask an ordinary CAM run for constituents it never wrote.

        Parameters
        ----------
        vres : dict
            variable defaults for the one variable being derived
        ts_dir : str or Path
            directory holding the pre-made time series files
        case_name : str
            name of the case being processed
        hist_str : str or None
            history stream being processed; ``None`` matches any stream
        syr, eyr : int, optional
            first and last year being processed

        Returns
        -------
        list
            The constituent names to derive from.  The plain CAM list is
            returned when neither list is complete, so that
            :func:`derive_variable` reports what is missing against the more
            likely intent.
        """
        cam_chem = vres.get("derivable_from_cam_chem")
        if cam_chem and all(
            find_constit(ts_dir, case_name, constit, hist_str, syr=syr, eyr=eyr)
            for constit in cam_chem
        ):
            return cam_chem
        # End if
        return vres.get("derivable_from") or cam_chem or []

    #########

    def gridding_settings(self, case_idx, var, baseline=False):
        """The settings a native-grid case's time series of `var` are gridded with.

        Parameters
        ----------
        case_idx : int or None
            The test case's position among the test cases (unused for the
            baseline).
        var : str
            The variable.
        baseline : bool, optional
            Whether this is the baseline.

        Returns
        -------
        tuple
            ``(weights_file, method, latlon_file, keep_precision)``: the weights
            file and method chosen for `var` by :func:`choose_regrid_weights`
            (a variable marked ``regrid_conservative`` uses the case's
            ``conservative_weights_file``), the CLM ``latlon_file`` and
            ``gridded_keep_precision``.
        """
        if baseline:
            wgts_file = self.latlon_wgt_files["baseline_wgts_file"]
            cons_wgts_file = self.latlon_wgt_files["baseline_cons_wgts_file"]
            method = self.latlon_regrid_method["baseline_regrid_method"]
            latlon_file = self.latlon_files["baseline_latlon_file"]
        else:
            wgts_file = self.latlon_wgt_files["test_wgts_file"][case_idx]
            cons_wgts_file = self.latlon_wgt_files["test_cons_wgts_file"][case_idx]
            method = self.latlon_regrid_method["test_regrid_method"][case_idx]
            latlon_file = self.latlon_files["test_latlon_file"][case_idx]
        # End if
        var_wgts, var_method = choose_regrid_weights(
            (self.variable_defaults or {}).get(var),
            (wgts_file, method),
            cons_wgts_file,
        )
        # Write gridded fields in the native files' precision (e.g. 32-bit)
        # instead of xesmf's 64-bit floats?  Off by default:
        keep_precision = bool(self.get_basic_info("gridded_keep_precision"))
        return var_wgts, var_method, latlon_file, keep_precision

    def grid_native_time_series(
        self,
        case_name,
        case_idx,
        ts_dir,
        hist_strs,
        overwrite,
        baseline=False,
        variables=None,
    ):
        """
        Grid a native-grid case's time series to lat/lon, into "gridded".

        Only for a case on a native (unstructured) grid that is not being
        plotted natively: the diagnostics then read the lat/lon copies, which
        are made with the case's weights file.  Used after either time series
        back end, which both name their files ``$case.$hist_str.$var.$dates.nc``.

        Parameters
        ----------
        case_name : str
            The case (or baseline) name.
        case_idx : int
            The case's position among the test cases (unused for the baseline).
        ts_dir : str or pathlib.Path
            The case's time series directory.
        hist_strs : list of str
            The case's history streams.
        overwrite : bool
            Re-grid files that already have a gridded copy.
        baseline : bool, optional
            Whether `case_name` is the baseline.
        variables : collection of str, optional
            Grid only these variables' time series.  By default every time
            series of the case and stream in `ts_dir` is gridded; a list keeps
            ADF runs that share a time series directory (e.g. jobs split by
            variable) from gridding each other's files, possibly while they are
            still being written.
        """
        if not self.native_grid.get(case_name, False) or self.unstructured_plotting:
            return
        # End if

        if baseline:
            wgts_file = self.latlon_wgt_files["baseline_wgts_file"]
        else:
            wgts_file = self.latlon_wgt_files["test_wgts_file"][case_idx]
        # End if
        if not wgts_file:
            # Every variable of the case would fail the same way, so stop here:
            emsg = f"'{case_name}' is on a native grid, but has no 'weights_file' to"
            emsg += (
                " grid it to lat/lon.  Add one, or set 'unstructured_plotting: true'."
            )
            self.end_diag_fail(emsg)
        # End if

        gridded_loc = Path(ts_dir) / "gridded"
        gridded_loc.mkdir(parents=True, exist_ok=True)
        print(f"\n    Gridding native time series for '{case_name}' to {gridded_loc}")

        warned = False
        for hist_str in hist_strs or []:
            # This case's files for this stream only: the directory may hold
            # other streams or other cases.
            for fil in sorted(Path(ts_dir).glob(f"{case_name}.{hist_str}.*.nc")):
                var = fil.name[len(f"{case_name}.{hist_str}.") :].split(".")[0]
                if variables is not None and var not in variables:
                    continue
                # End if
                gridded_file = utils.gridded_ts_name(fil)
                settings = self.gridding_settings(case_idx, var, baseline=baseline)
                signature = utils.gridding_signature(*settings)
                # A copy is kept only when it is up to date: made from this
                # native file (not older than it) with the same settings.
                # Anything else is gridded again, whatever 'overwrite' says:
                problem = utils.gridded_copy_problem(fil, gridded_file, signature)
                if problem is None and not overwrite:
                    print(
                        f"\t    INFO: {gridded_file.name} is up to date and overwrite is False."
                    )
                    continue
                # End if
                if problem and gridded_file.is_file():
                    print(f"\t    INFO: gridding '{fil.name}' again: {problem}.")
                # End if
                var_wgts, var_method, latlon_file, keep_precision = settings
                with xr.open_dataset(fil) as ts_ds:
                    # Grid and write a block of time steps at a time, so that
                    # big files (TBs for multi-year hourly 3-D fields) are
                    # never read into memory whole:
                    ts_ds = utils.chunk_native_in_time(ts_ds, var)
                    print(
                        f"\t    INFO: gridding '{var}' with {var_wgts}"
                        f" (method '{var_method or 'conservative'}')"
                    )
                    gridded = utils.grid_to_latlon(
                        ts_ds,
                        var,
                        wgt_file=var_wgts,
                        method=var_method,
                        comp=self.model_component,
                        latlon_file=latlon_file,
                        keep_dtype=keep_precision,
                    )
                    # Record how the copy was made, for the check above and
                    # for AdfData.timeseries_dir on later runs:
                    gridded.attrs.update(signature)
                    write_netcdf_synchronous(
                        functools.partial(save_to_nc, gridded), gridded_file
                    )
                    if not warned and utils.coarser_grid(ts_ds, gridded) == "test":
                        # Comparisons should be made on the coarser grid; the
                        # weights file is the user's choice, so only say so.
                        warned = True
                        print(
                            f"\t    WARNING: The 'weights_file' of '{case_name}' grids"
                            " it to a finer lat/lon grid"
                            f" ({gridded.sizes['lat']}x{gridded.sizes['lon']}) than"
                            " its native grid, which interpolates it to a"
                            " resolution it does not have.  A map to a grid at"
                            " least as coarse as the native one is better."
                        )
                    # End if
                # End with
            # End for
        # End for

    def _ts_files_to_make(self, names, hist_files, years, overwrite):
        """
        Decide which time series files to write for one variable.

        Time series already in the directory are used rather than remade:
        only the years they do not cover are made from the history files, each
        stretch of missing years into a file of its own beside the existing
        ones (the readers combine consecutive files).  So a variable with no
        files is made in full, one whose files cover every year is skipped,
        and a run extended with new history files gets just the new years.

        Parameters
        ----------
        names : dict
            ``case``, ``hist_str``, ``var`` and ``ts_dir`` of the time series.
        hist_files : list of pathlib.Path
            The history files for the requested years, sorted.
        years : tuple of int
            (start, end), the requested time series years.
        overwrite : bool
            'cam_overwrite_ts': remake the time series from all of
            `hist_files`, as before, whatever is there already.

        Returns
        -------
        list of tuple
            ``(files, outfile)`` for each time series file to write, the
            history files it is made from and its path; empty when nothing
            needs making.
        """
        case, hist_str, var = names["case"], names["hist_str"], names["var"]
        ts_dir = Path(names["ts_dir"])

        def outfile(files):
            # $cam_case_name.$hist_str.$variable.YYYYMM-YYYYMM.nc
            return str(
                ts_dir / ".".join([case, hist_str, var, _ts_time_string(files), "nc"])
            )

        # End def

        full = outfile(hist_files)
        if overwrite:
            if Path(full).is_file():
                Path(full).unlink()
            # End if
            return [(hist_files, full)]
        # End if
        if Path(full).is_file():
            print(
                f"\t    INFO: '{var}' file was found and overwrite is False."
                " Will use existing file."
            )
            return []
        # End if

        # No files at all covers no years, so the whole range is "missing" and
        # gets made -- with a warning for any years the history files lack:
        existing = sorted(ts_dir.glob(f"{case}.{hist_str}.{var}.*.nc"))
        covered = ts_years_covered(existing)
        if covered is None:
            # Names whose dates cannot be read: make it all, as before.
            return [(hist_files, full)]
        # End if

        missing = missing_year_ranges(covered, years[0], years[1])
        if not missing:
            print(
                f"\t    INFO: existing '{var}' time series cover years"
                f" {years[0]}-{years[1]}; will use them."
            )
            return []
        # End if

        # Only years with history files can be made, and each stretch of them
        # goes in a file of its own, so that no file's name claims a gap:
        all_years = set(range(years[0], years[1] + 1))
        hist_years = {_hist_file_year(f, hist_str) for f in hist_files}
        unavailable = missing_year_ranges(covered | hist_years, years[0], years[1])
        if unavailable:
            wmsg = f"\t    WARNING: '{var}' has no time series or history files for"
            wmsg += f" years {', '.join(f'{a}-{b}' for a, b in unavailable)}, so its"
            wmsg += " time series will not cover them."
            print(wmsg)
            self.debug_log(wmsg)
        # End if
        makeable = missing_year_ranges(
            covered | (all_years - hist_years), years[0], years[1]
        )

        to_make = []
        for first, last in makeable:
            files = [
                f for f in hist_files if first <= _hist_file_year(f, hist_str) <= last
            ]
            if existing:
                print(
                    f"\t    INFO: '{var}' time series exist for some years; making"
                    f" years {first}-{last} from the history files."
                )
            # End if
            to_make.append((files, outfile(files)))
        # End for
        return to_make

    def create_time_series(self, baseline=False):
        """
        Generate time series versions of the CAM history file data.

        The 'ts_tool' config variable selects which back end does the work:
        'adf' (the default) uses the ncrcat path below, 'gents' hands off to
        the GenTS package via lib/adf_gents.py.
        """

        # Hand off to GenTS if that back end was requested:
        ts_tool = self.get_basic_info("ts_tool") or "adf"
        if str(ts_tool).lower() == "gents":
            from adf_gents import create_time_series_gents

            result = create_time_series_gents(self, baseline=baseline)
            # GenTS writes the same file names, so the native-grid step that
            # follows the built-in back end applies unchanged:
            cfg = self.get_ts_case_config(baseline=baseline)
            for case_idx, case_name in enumerate(cfg["case_names"]):
                if not cfg["calc_ts"][case_idx]:
                    continue
                self.grid_native_time_series(
                    case_name,
                    case_idx,
                    cfg["ts_dirs"][case_idx],
                    cfg["hist_str_list"][case_idx],
                    cfg["overwrite_ts"][case_idx],
                    baseline=baseline,
                )
            return result
        # End if
        if str(ts_tool).lower() != "adf":
            emsg = f"Unknown 'ts_tool' value '{ts_tool}'."
            emsg += " Please use either 'adf' or 'gents'."
            self.end_diag_fail(emsg)
        # End if

        # Notify user that script has started:
        msg = "\n  Calculating CAM time series..."
        print(f"{msg}\n  {'-' * (len(msg)-3)}")

        global call_ncrcat

        def call_ncrcat(cmd):
            """this is an internal function to `create_time_series`
            It just wraps the subprocess.call() function, so it can be
            used with the multiprocessing Pool that is constructed below.
            It is declared as global to avoid AttributeError.
            """
            return subprocess.run(cmd, shell=False)

        # End def

        def run_pool(commands, label):
            """Run NCO commands in parallel, reporting each one as it finishes.

            Results are consumed with ``imap_unordered`` rather than ``map`` so
            that the progress lines appear while the commands are still running.
            Without them the terminal sits silent for the whole batch, long
            enough for an ssh session to time out on a large ``diag_var_list``.

            Parameters
            ----------
            commands : list
                NCO commands, each an argument list for :func:`call_ncrcat`.
            label : str
                Name of this batch of commands, used in the progress output.

            Returns
            -------
            None
                Writes the files produced by ``commands``.
            """
            ntot = len(commands)
            with mp.Pool(processes=self.num_procs) as mpool:
                for num, _ in enumerate(mpool.imap_unordered(call_ncrcat, commands), 1):
                    print(f"\t     {label}: {num} of {ntot} done", flush=True)
                # End for
            # End with

        # End def

        # Gather the per-case configuration (shared with the GenTS back end):
        cfg = self.get_ts_case_config(baseline=baseline)
        case_names = cfg["case_names"]
        calc_ts = cfg["calc_ts"]
        cam_hist_locs = cfg["cam_hist_locs"]
        ts_dirs = cfg["ts_dirs"]
        overwrite_ts = cfg["overwrite_ts"]
        start_years = cfg["start_years"]
        end_years = cfg["end_years"]
        case_type_string = cfg["case_type_string"]
        hist_str_list = cfg["hist_str_list"]

        # Read hist_str (component.hist_num) from the yaml file, or set to default
        dmsg = f"reading from {hist_str_list} files"
        self.debug_log(dmsg)

        # get info about variable defaults
        res = self.variable_defaults

        # Loop over cases:
        for case_idx, case_name in enumerate(case_names):
            # Extract time series file location
            ts_dir = ts_dirs[case_idx]

            # Notify user that script has started:
            print(f"\n  Generating CAM time series files for '{case_name}'...")
            print(f"\n    Writing time series files to {ts_dir}")

            # Extract start and end year values:
            start_year = start_years[case_idx]
            end_year = end_years[case_idx]

            # Check if particular case should be processed:
            if not calc_ts[case_idx]:
                if not ts_dir or not any(Path(ts_dir).glob(f"{case_name}.*.nc")):
                    # Pre-made climatologies only (checked by AdfInfo): there
                    # are no time series to derive from or search.
                    print(f"\tNOTE: No time series for '{case_name}'; nothing to do.")
                    continue
                # End if
                emsg = (
                    "\tNOTE: Configuration file indicates time series files have been "
                )
                emsg += f"pre-computed for case '{case_name}'.  Will rely on those files directly."
                print(emsg)
                # Derived variables are normally made as part of writing the
                # time series, which is exactly the step being skipped here, so
                # without this nothing would ever create them and the variable
                # would go quietly missing (issue #431):
                self.derive_from_premade_ts(
                    case_name,
                    ts_dir,
                    res,
                    hist_str_list[case_idx],
                    syr=start_year,
                    eyr=end_year,
                )
                # The history-file scan below is skipped along with everything
                # else, so look for the pressure field among the time series
                # themselves.  Without this a run on pre-made time series
                # always falls back to PS and the hybrid coefficients, even
                # when the model wrote its own pressure.
                request_pressure_field_from_ts(
                    self, ts_dir, case_name, hist_str_list[case_idx]
                )
                continue
            # End if

            if not ts_dir:
                emsg = f"{case_type_string.capitalize()} '{case_name}' makes its time"
                emsg += " series ('calc_cam_ts: true'), so it needs 'cam_ts_loc' to"
                emsg += " write them to."
                self.end_diag_fail(emsg)
            # End if

            # Create path object for the CAM history file(s) location:
            starting_location = Path(cam_hist_locs[case_idx])

            # Check that the path exists and can be read:
            hist_problem = describe_dir_problem(starting_location)
            if hist_problem:
                emsg = f"Provided {case_type_string} 'cam_hist_loc' directory"
                emsg += f" {hist_problem}.  Script is ending here."
                self.end_diag_fail(emsg)
            # End if

            # The variables this run makes or uses time series of, so that
            # only their files are gridded (see grid_native_time_series).  The
            # requested ones, plus any the variable loop below adds (derived
            # variables' constituents, the pressure field):
            case_ts_vars = set(self.diag_var_list)

            # Check if history files actually exist. If not then kill script:
            hist_str_case = hist_str_list[case_idx]
            for hist_str in hist_str_case:

                print(
                    f"\t Processing time series for {case_type_string} {case_name},"
                    f" {hist_str} files:"
                )
                if not list(starting_location.glob("*" + hist_str + ".*.nc")):
                    emsg = f"No history *{hist_str}.*.nc files found in '{starting_location}'."
                    emsg += " Script is ending here."
                    self.end_diag_fail(emsg)
                # End if

                # Notify user that script has started:
                print(f"\n\t Writing time series files to:\n\t{ts_dir}")

                # Create empty list:
                files_list = []

                # Loop over start and end years:
                for year in range(start_year, end_year + 1):
                    # Add files to main file list:
                    for fname in starting_location.glob(
                        f"*{hist_str}.*{str(year).zfill(4)}*.nc"
                    ):
                        files_list.append(fname)
                    # End for
                # End for

                # Create ordered list of CAM history files:
                hist_files = sorted(files_list)

                # The requested years may all be in time series made earlier
                # (AdfInfo counts those years too), leaving no history files:
                if not hist_files:
                    wmsg = f"\t    WARNING: No {hist_str} history files for years"
                    wmsg += f" {start_year}-{end_year} in '{starting_location}'; only"
                    wmsg += f" the time series already in '{ts_dir}' will be used."
                    print(wmsg)
                    self.debug_log(wmsg)
                    continue
                # End if

                # Open an xarray dataset from the first model history file:
                hist_file_ds = xr.open_dataset(
                    hist_files[0], decode_cf=False, decode_times=False
                )

                # Get a list of data variables in the 1st hist file:
                hist_file_var_list = list(hist_file_ds.data_vars)
                # Note: could use `open_mfdataset`, but that can become very slow;
                #      This approach effectively assumes that all files contain the same variables.

                # Check what kind of vertical coordinate (if any) is being used for this model run:
                # ------------------------
                if "lev" in hist_file_ds:
                    # Extract vertical level attributes:
                    lev_attrs = hist_file_ds["lev"].attrs

                    # First check if there is a "vert_coord" attribute:
                    if "vert_coord" in lev_attrs:
                        vert_coord_type = lev_attrs["vert_coord"]
                    else:
                        # Next check that the "long_name" attribute exists:
                        if "long_name" in lev_attrs:
                            # Extract long name:
                            lev_long_name = lev_attrs["long_name"]

                            # Check for "keywords" in the long name:
                            if "hybrid level" in lev_long_name:
                                # Set model to hybrid vertical levels:
                                vert_coord_type = "hybrid"
                            elif "zeta level" in lev_long_name:
                                # Set model to height (z) vertical levels:
                                vert_coord_type = "height"
                            else:
                                # Print a warning, and assume that no vertical
                                # level information is needed.
                                wmsg = "WARNING! Unable to determine the vertical coordinate"
                                wmsg = " type from the 'lev' long name,"
                                wmsg += f" which is:\n'{lev_long_name}'."
                                wmsg += "\nNo additional vertical coordinate information will be"
                                wmsg += (
                                    " transferred beyond the 'lev' dimension itself."
                                )
                                print(wmsg)

                                vert_coord_type = None
                            # End if
                        else:
                            # Print a warning, and assume hybrid levels (for now):
                            wmsg = (
                                "WARNING!  No long name found for the 'lev' dimension,"
                            )
                            wmsg += " so no additional vertical coordinate information will be"
                            wmsg += " transferred beyond the 'lev' dimension itself."
                            print(wmsg)

                            vert_coord_type = None
                    # End if (long name)
                # End if (vert_coord)
                else:
                    # No level dimension found, so assume there is no vertical coordinate:
                    vert_coord_type = None
                # End if (lev existence)
                # ------------------------

                # Check if time series directory exists, and if not, then create it:
                # Use pathlib to create parent directories, if necessary.
                Path(ts_dir).mkdir(parents=True, exist_ok=True)

                # Intitialize list for NCO commands
                list_of_commands = []
                list_of_ncatted_commands = []
                list_of_hist_commands = []

                # Create copy of var list that can be modified for derivable variables
                diag_var_list = self.diag_var_list

                # The model's own 3-D pressure field is the preferred source for
                # vertical interpolation (see regrid_and_vert_interp), so give it
                # a time series of its own when the model writes one -- once per
                # case, rather than a copy inside every 3-D variable's file.  A
                # model that writes no pressure field is unaffected: the
                # regridder falls back to PS and the hybrid coefficients.
                # No vert_coord_type gate here: request_pressure_field checks
                # that some requested variable is actually on a model level,
                # which is the question that matters, and checking it there
                # keeps the two time series back ends in agreement.
                if request_pressure_field(self, hist_file_ds):
                    diag_var_list = self.diag_var_list
                # End if

                # Intitialize dictionary for derived variables, if appplicable
                constit_dict = {}

                # Loop over CAM history variables:
                for var in diag_var_list:
                    # Notify user of new time series file:
                    print(f"\t - time series for {var}")
                    # (constituents of derived variables are appended to
                    # diag_var_list, so they are recorded here too)
                    case_ts_vars.add(var)

                    # The time series file(s) to write: none when existing
                    # files already cover the years, only the missing years
                    # when they cover some (see _ts_files_to_make):
                    to_make = self._ts_files_to_make(
                        {
                            "case": case_name,
                            "hist_str": hist_str,
                            "var": var,
                            "ts_dir": ts_dir,
                        },
                        hist_files,
                        (start_year, end_year),
                        overwrite_ts[case_idx],
                    )
                    if not to_make:
                        continue
                    # End if

                    # Check if current variable is not in history file(s)
                    if var not in hist_file_var_list:
                        # Let user know variable is not
                        print(
                            f"\t     {var} not in history file, will try to derive if possible"
                        )

                        # Check if variable can be derived
                        diag_var_list, constit_dict = check_derive(
                            self,
                            res,
                            var,
                            case_name,
                            diag_var_list,
                            constit_dict,
                            hist_file_ds,
                            hist_files[0],
                        )
                        # Move to the next variable
                        continue
                    # End if

                    # Check if variable has a "lev" dimension according to first file:
                    has_lev = bool(
                        "lev" in hist_file_ds[var].dims
                        or "ilev" in hist_file_ds[var].dims
                    )

                    # Variable list starts with just the variable
                    ncrcat_var_list = f"{var}"

                    # On a native grid the cell centres and areas are separate
                    # variables, not coordinates, so ncrcat has to be asked for
                    # them (the GenTS back end copies them by itself):
                    if {"ncol", "lndgrid"} & set(hist_file_ds[var].dims):
                        for extra in ("lat", "lon", "area"):
                            if extra in hist_file_var_list:
                                ncrcat_var_list += f",{extra}"

                    # CLM: the land diagnostics weight by the grid cell area and
                    # land fraction, and the PFT (h1) output needs its weights
                    # and indices to be mapped back to the grid:
                    if "clm" in hist_str:
                        extras = ["area", "landfrac", "landmask"]
                        if "h1" in hist_str:
                            extras += [
                                f"pfts1d_{name}"
                                for name in (
                                    "wtgcell",
                                    "wtlunit",
                                    "wtcol",
                                    "ixy",
                                    "jxy",
                                    "gi",
                                    "li",
                                    "ci",
                                    "itype_veg",
                                    "itype_col",
                                    "itype_lunit",
                                    "active",
                                )
                            ]
                        for extra in extras:
                            if (
                                extra in hist_file_var_list
                                and extra not in ncrcat_var_list.split(",")
                            ):
                                ncrcat_var_list += f",{extra}"

                    # Determine "ncrcat" command to generate time series file.
                    # "date" and "datesec" are variables of their own (on the
                    # time dimension), never dimensions of `var`:
                    if "date" in hist_file_var_list:
                        ncrcat_var_list = ncrcat_var_list + ",date"
                    if "datesec" in hist_file_var_list:
                        ncrcat_var_list = ncrcat_var_list + ",datesec"

                    if has_lev and vert_coord_type:
                        # For now, only add these variables if using CAM:
                        if "cam" in hist_str:
                            # PS might be in a different history file. If so, continue w/o error.
                            ncrcat_var_list = ncrcat_var_list + ",hyam,hybm,hyai,hybi"

                            if "PS" in hist_file_var_list:
                                ncrcat_var_list = ncrcat_var_list + ",PS"
                                print(f"\t    INFO: Adding PS to file for '{var}'")
                            else:
                                wmsg = "WARNING: PS not found in history file."
                                wmsg += " It might be needed at some point."
                                print(wmsg)
                            # End if

                        # End if cam
                    # End if has_lev

                    # One file per stretch of years being made.  Each is
                    # chunked one time step per chunk, holding the whole field
                    # (--cnk_map=rd1): NCO's default chunk sizes do not divide
                    # a native grid evenly, and the padded edge chunks made
                    # ne30pg3 files ~1.6 times the size of their data.  One
                    # step per chunk is also how the files are read, a time
                    # step or a block of them at a time:
                    for chunk_files, ts_outfil_str in to_make:
                        cmd = (
                            [
                                "ncrcat",
                                "-O",
                                "-4",
                                "-h",
                                "--no_cll_mth",
                                "--cnk_map=rd1",
                                "-v",
                                ncrcat_var_list,
                            ]
                            + chunk_files
                            + ["-o", ts_outfil_str]
                        )

                        # Convert Path objects to strings and concatenate the list of
                        # historical files into a single string
                        hist_files_str = ", ".join(str(f.name) for f in chunk_files)
                        # Linux limits any one argument to 128 KiB, which a long
                        # run's file list exceeds (~2000 monthly files), so then
                        # record just the first and last files and the count:
                        if len(hist_files_str) > 100_000:
                            hist_files_str = (
                                f"{chunk_files[0].name}, ..., {chunk_files[-1].name}"
                                f" ({len(chunk_files)} files)"
                            )
                        # End if
                        hist_locs_str = ", ".join(str(loc) for loc in cam_hist_locs)
                        # The years this file covers, "YYYY-YYYY" (as the climo
                        # files' 'climo_yrs'), so they survive a renamed file:
                        span = _ts_time_string(chunk_files).split("-")
                        ts_yrs_str = f"{span[0][:4]}-{span[-1][:4]}"

                        # Create the ncatted command to add the global attributes
                        cmd_ncatted = [
                            "ncatted",
                            "-O",
                            "-a",
                            "adf_user,global,a,c," + f"{self.user}",
                            "-a",
                            "hist_file_locs,global,a,c," + f"{hist_locs_str}",
                            "-a",
                            "hist_file_list,global,a,c," + f"{hist_files_str}",
                            "-a",
                            "ts_yrs,global,o,c," + ts_yrs_str,
                            ts_outfil_str,
                        ]

                        # Create the ncatted command to remove the history attribute
                        cmd_remove_history = [
                            "ncatted",
                            "-O",
                            "-h",
                            "-a",
                            "history,global,d,,",
                            ts_outfil_str,
                        ]

                        # Add to command list for use in multi-processing pool:
                        # -----------------------------------------------------
                        # generate time series files
                        list_of_commands.append(cmd)
                        # Add global attributes: user, original hist file loc(s) and all filenames
                        list_of_ncatted_commands.append(cmd_ncatted)
                        # Remove the `history` attr that gets tacked on (for clean up)
                        # NOTE: this may not be best practice, but if the history attr repeats
                        #       the files attrs so the global attrs become obtrusive...
                        list_of_hist_commands.append(cmd_remove_history)
                    # End for
                # End variable loop

                # Only now is a write actually required.  Checking earlier
                # would fail a run that writes nothing because every file is
                # already there and 'cam_overwrite_ts' is false -- which is how
                # a read-only directory of finished time series works today.
                # "ncrcat" would otherwise fail once per variable, and those
                # failures are not inspected, so the run would carry on and
                # only report the files as missing much later:
                if list_of_commands:
                    ts_problem = describe_dir_problem(ts_dir, need_write=True)
                    if ts_problem:
                        emsg = f"Provided {case_type_string} 'cam_ts_loc' directory"
                        emsg += f" {ts_problem}.\n\tSet 'cam_ts_loc' to a directory"
                        emsg += " you own, or set 'calc_cam_ts: false' to read the"
                        emsg += " time series that are already there."
                        self.end_diag_fail(emsg)
                    # End if
                # End if

                # Now run the "ncrcat" subprocesses in parallel:
                run_pool(list_of_commands, "ncrcat")

                # Run ncatted commands after ncrcat is done
                run_pool(list_of_ncatted_commands, "global attributes")

                # Run ncatted command to remove history attribute
                # after the global attributes are set
                run_pool(list_of_hist_commands, "history attribute")

                # Finally, run through the derived variables if applicable
                if constit_dict:
                    for der_var, constit_list in constit_dict.items():
                        derive_variable(
                            self,
                            case_name,
                            der_var,
                            res,
                            ts_dir,
                            constit_list,
                            hist_str=hist_str,
                            syr=start_year,
                            eyr=end_year,
                        )

            # End for hist_str

            # Native-grid data plotted on lat/lon reads gridded copies of the
            # time series:
            self.grid_native_time_series(
                case_name,
                case_idx,
                ts_dir,
                hist_str_case,
                overwrite_ts[case_idx],
                baseline=baseline,
                variables=case_ts_vars,
            )
        # End cases loop

        # Notify user that script has ended:
        print("  ...CAM time series file generation has finished successfully.")

    #########

    def create_climo(self):
        """
        Temporally average CAM time series data
        in order to generate CAM climatologies.

        The actual averaging is done using the
        scripts listed under "time_averaging_scripts"
        as specified in the config file.  This is done
        so that the user can specify the precise kinds
        of averaging that are done (e.g. weighted vs.
        non-weighted averaging).
        """

        # Extract climatology calculation config options:
        calc_climo = self.get_cam_info("calc_cam_climo")

        # Check if climo calculation config option is a list:
        if isinstance(calc_climo, list):
            # If so, then check if any of the entries are "True":
            calc_climo = any(calc_climo)
        # End if

        # Next check if a baseline simulation is being used
        # and no other model cases need climatologies calculated:
        if not self.compare_obs and not calc_climo:
            calc_bl_climo = self.get_baseline_info("calc_cam_climo")

            # Check if baseline climo calculation config option is a list,
            # although it really never should be:
            if isinstance(calc_bl_climo, list):
                # If so, then check if any of the entries are "True":
                calc_bl_climo = any(calc_bl_climo)
            # End if
        else:
            # Just set to False:
            calc_bl_climo = False
        # End if

        # Check if a user wants any climatologies to be calculated:
        if calc_climo or calc_bl_climo:
            # If so, then extract names of time-averaging scripts:
            avg_func_names = (
                self.__time_averaging_scripts
            )  # this is a list of script names
            # _OR_
            # a **list** of dictionaries with
            # script names as keys that hold
            # args(list), kwargs(dict), and
            # module(str)

            if not avg_func_names:
                emsg = "No time_averaging_scripts provided for calculating"
                emsg += " climatologies, but climatologies were requested.\n"
                emsg += "Please either provide a valid averaging script,"
                emsg += " or skip the calculation of climatologies."
                self.end_diag_fail(emsg)

            # Run the listed scripts:
            self.__diag_scripts_caller(
                "averaging", avg_func_names, log_section="create_climo"
            )

        else:
            # If not, then notify user that climo file generation is skipped.
            print(
                "\n  No climatology files were requested by user, so averaging will be skipped."
            )

    #########

    def regrid_climo(self):
        """
        Re-grid CAM climatology files to observations
        or baseline climatologies, in order to allow
        for direct comparisons.

        The actual regridding is done using the
        scripts listed under "regridding_scripts"
        as specified in the config file.  This is done
        so that the user can specify the precise kinds
        of re-gridding that are done (e.g. bilinear vs.
        nearest-neighbor regridding).
        """

        # Extract names of re-gridding scripts:
        regrid_func_names = self.__regridding_scripts  # this is a list of script names
        # _OR_
        # a **list** of dictionaries with
        # script names as keys that hold
        # kwargs(dict) and module(str)

        if not regrid_func_names or all(
            func_names is None for func_names in regrid_func_names
        ):
            print("\n  No regridding options provided, continue.")
            return
            # NOTE: if no regridding options provided, we should skip it, but
            #       do we need to still copy (symlink?) files into the regrid directory?

        # Run the listed scripts:
        self.__diag_scripts_caller(
            "regridding", regrid_func_names, log_section="regrid_climo"
        )

    #########

    def regrid_tem(self):
        """
        Re-grid CAM climatology files to observations
        or baseline climatologies, in order to allow
        for direct comparisons.

        The actual regridding is done using the
        scripts listed under "regridding_scripts"
        as specified in the config file.  This is done
        so that the user can specify the precise kinds
        of re-gridding that are done (e.g. bilinear vs.
        nearest-neighbor regridding).
        """

        # Extract names of re-gridding scripts:
        regrid_func_names = self.__regridding_scripts  # this is a list of script names
        # _OR_
        # a **list** of dictionaries with
        # script names as keys that hold
        # kwargs(dict) and module(str)

        if not regrid_func_names or all(
            func_names is None for func_names in regrid_func_names
        ):
            print("\n  No regridding options provided, continue.")
            return
            # NOTE: if no regridding options provided, we should skip it, but
            #       do we need to still copy (symlink?) files into the regrid directory?

        # Run the listed scripts:
        self.__diag_scripts_caller(
            "regridding", regrid_func_names, log_section="regrid_tem"
        )

    #########

    def perform_analyses(self):
        """
        Performs statistical and other analyses as specified by the
        user.  This currently only includes the AMWG table generation.

        This method also assumes that the analysis scripts require model
        inputs in a time series format.
        """

        # Extract names of plotting scripts:
        anly_func_names = self.__analysis_scripts  # this is a list of script names
        # _OR_
        # a **list** of dictionaries with
        # script names as keys that hold
        # args(list), kwargs(dict), and module(str)

        # If no scripts are listed, then exit routine:
        if not anly_func_names:
            print(
                "\n  Nothing listed under 'analysis_scripts', exiting 'perform_analyses' method."
            )
            return
        # End if

        # Set "data_name" variable, which depends on "compare_obs":
        if self.compare_obs:
            data_name = "obs"
        else:
            # Set data_name to basline case:
            data_name = self.get_baseline_info("cam_case_name", required=True)

            # Attempt to grab baseline start_years (not currently required):
            syear_baseline = self.ts_yrs["syear_baseline"]
            eyear_baseline = self.ts_yrs["eyear_baseline"]

            # If years exist, then add them to the data_name string:
            if syear_baseline and eyear_baseline:
                data_name += f"_{syear_baseline}_{eyear_baseline}"
            # End if
        # End if

        # Run the listed scripts:
        self.__diag_scripts_caller(
            "analysis", anly_func_names, log_section="perform_analyses"
        )

    #########

    def create_plots(self):
        """
        Generate ADF diagnostic plots.
        The actual plotting is done using the
        scripts listed under "plotting_scripts"
        as specified in the config file.  This is done
        so that the user can add their own plotting
        script(s) without having to modify the
        main ADF diagnostics routines.
        """

        # Extract names of plotting scripts:
        plot_func_names = self.__plotting_scripts  # this is a list of script names
        # _OR_
        # a **list** of dictionaries with
        # script names as keys that hold
        # args(list), kwargs(dict), and module(str)

        # If no scripts are listed, then exit routine:
        if not plot_func_names:
            print(
                "\n  Nothing listed under 'plotting_scripts', so no plots will be made."
            )
            return
        # End if

        # Set "data_name" variable, which depends on "compare_obs":
        if self.compare_obs:
            data_name = "obs"
        else:
            # Set data_name to basline case:
            data_name = self.get_baseline_info("cam_case_name", required=True)

            # Attempt to grab baseline start_years (not currently required):
            syear_baseline = self.ts_yrs["syear_baseline"]
            eyear_baseline = self.ts_yrs["eyear_baseline"]

            # If years exist, then add them to the data_name string:
            if syear_baseline and eyear_baseline:
                data_name += f"_{syear_baseline}_{eyear_baseline}"
            # End if
        # End if

        # Run the listed scripts:
        self.__diag_scripts_caller(
            "plotting", plot_func_names, log_section="create_plots"
        )

    #########

    def setup_run_cvdp(self):
        """
        Create CVDP directory tree, generate namelist file and
        edit driver.ncl needed to run CVDP. Submit CVDP diagnostics.

        """

        # Case names:
        case_names = self.get_cam_info("cam_case_name", required=True)

        # Start years (not currently required):
        syears = self.ts_yrs["syears"]

        # End year (not currently rquired):
        eyears = self.ts_yrs["eyears"]

        # Timeseries locations:
        cam_ts_loc = self.get_cam_info("cam_ts_loc")

        # set CVDP directory, recursively copy cvdp codebase to the CVDP directory
        if len(case_names) > 1:
            cvdp_dir = (
                self.get_cvdp_info("cvdp_loc", required=True)
                + case_names[0]
                + "_multi_case"
            )
        else:
            cvdp_dir = self.get_cvdp_info("cvdp_loc", required=True) + case_names[0]
        # end if

        cvdp_dir = os.path.abspath(cvdp_dir)
        if not os.path.isdir(cvdp_dir):
            shutil.copytree(self.get_cvdp_info("cvdp_codebase_loc"), cvdp_dir)
        # End if

        # intialize objects that might not be declared later
        case_name_baseline = None
        baseline_ts_loc = None
        syears_baseline = None
        eyears_baseline = None

        # check to see if there is a CAM baseline case. If there is, read in relevant information.
        if not self.get_basic_info("compare_obs"):
            case_name_baseline = self.get_baseline_info("cam_case_name")
            syears_baseline = self.ts_yrs["syear_baseline"]
            eyears_baseline = self.ts_yrs["eyear_baseline"]
            baseline_ts_loc = self.get_baseline_info("cam_ts_loc")
        else:
            case_name_baseline = ""
            syears_baseline = 0
            eyears_baseline = 0
            baseline_ts_loc = ""
        # End if

        # Loop over cases to create individual text array to be written to namelist file.
        row_list = []
        for case_idx, case_name in enumerate(case_names):
            row = [
                case_name,
                " | ",
                str(cam_ts_loc[case_idx]),
                os.sep,
                " | ",
                str(syears[case_idx]),
                " | ",
                str(eyears[case_idx]),
            ]
            row_list.append("".join(row))
        # End for

        # Create new namelist file. If CAM baseline case present add it to list,
        # namelist file must end in a blank line.
        with open(os.path.join(cvdp_dir, "namelist"), "w", encoding="utf-8") as fnml:
            for rowtext in row_list:
                fnml.write(rowtext)
            # End for
            fnml.write("\n\n")
            if baseline_ts_loc:
                rowb = [
                    case_name_baseline,
                    " | ",
                    str(baseline_ts_loc),
                    os.sep,
                    " | ",
                    str(syears_baseline),
                    " | ",
                    str(eyears_baseline),
                ]
                rowtextb = "".join(rowb)
                fnml.write(rowtextb)
                fnml.write("\n\n")
            # End if
        # End with

        # modify driver.ncl to set the proper output directory, webpage title, and location
        # of CVDP NCL scripts, set modular = True (to run multiple CVDP scripts at once),
        # and modify the modular_list to exclude all scripts focused solely on non-atmospheric
        # variables, and set tar_output to True if cvdp_tar: true
        with open(
            os.path.join(cvdp_dir, "driver.ncl"), "r", encoding="utf-8"
        ) as f_in, open(
            os.path.join(cvdp_dir, f"driver.{case_names[0]}.ncl"), "w", encoding="utf-8"
        ) as f_out:
            for line in f_in:
                if "  outdir  " in line:
                    line = '  outdir = "' + cvdp_dir + '/output/"'
                if "  webpage_title  " in line:
                    line = '  webpage_title = "ADF/CVDP Comparison"'
                if "directory path of CVDP NCL scripts" in line:
                    line = '  zp = "' + cvdp_dir + '/ncl_scripts/"'
                if "  modular = " in line:
                    line = '  modular = "True"'
                if "  modular_list = " in line:
                    line = '  modular_list = "'
                    line += "psl.nam_nao,psl.pna_npo,tas.trends_timeseries,snd.trends,"
                    line += "psl.trends,amo,pdo,sst.indices,pr.trends_timeseries,"
                    line += "psl.sam_psa,sst.mean_stddev,"
                    line += "psl.mean_stddev,pr.mean_stddev,sst.trends_timeseries,"
                    line += 'tas.mean_stddev,ipo"'
                if self.get_cvdp_info("cvdp_tar"):
                    if "  tar_output  " in line:
                        line = '  tar_output = "True"'
                    # End if
                # End if
                f_out.write(line)
            # End for
        # End with

        # Submit the CVDP driver script in background mode, send output to cvdp.out file
        with open(os.path.join(cvdp_dir, "cvdp.out"), "w", encoding="utf-8") as subout:
            _ = subprocess.Popen(
                [
                    f"cd {cvdp_dir}; ncl -Q "
                    + os.path.join(cvdp_dir, f"driver.{case_names[0]}.ncl")
                ],
                shell=True,
                stdout=subout,
                close_fds=True,
            )
        # End with

        print("   ")
        print("CVDP is running in background. ADF continuing.")
        print(f"CVDP terminal output is located in {cvdp_dir}/cvdp.out")
        if self.get_cvdp_info("cvdp_tar"):
            print(
                "CVDP graphical and netCDF file output can be found here:"
                + f" {cvdp_dir}/output/cvdp.tar"
            )
            print(
                "Open index.html (within cvdp.tar file) in web browser to view CVDP results."
            )
        else:
            print(
                f"CVDP graphical and netCDF file output can be found here: {cvdp_dir}/output/"
            )
            print(
                f"Open {cvdp_dir}/output/index.html file in web browser to view CVDP results."
            )
        # End if
        print(
            "For CVDP information visit: https://www.cesm.ucar.edu/working_groups/CVC/cvdp/"
        )
        print("   ")

    #########

    ######### MDTF functions #########
    def setup_run_mdtf(self):
        """
        Create MDTF directory tree, generate input settings jsonc file
        Submit MDTF diagnostics.
        Returns mdtf_proc for sub-process control (waits for it to finish in run_adf_diag)

        """

        copy_files_only = (
            False  # True (copy files but don't run), False (copy files and run MDTF)
        )
        # Note that the MDTF variable test_mode (set in the mdtf_info of the yaml file)
        # has a different meaning: Data is fetched but PODs are not run.

        print("\n  Setting up MDTF...")
        # We want access to the entire dict of mdtf_info
        mdtf_info = self.get_mdtf_info("ALL")
        verbose = mdtf_info["verbose"]

        #
        # Create a dict with all the case info needed for MDTF case_list
        #   Note that model and convention are hard-coded to CESM because that's all we expect here
        #     - This could be changed by inputing them into ADF with other MDTF-specific variables
        #
        case_list_keys = ["CASENAME", "FIRSTYR", "LASTYR", "model", "convention"]

        # Casenames, paths and start/end years come through the ADF
        case_names = self.get_cam_info("cam_case_name", required=True)
        start_years = self.ts_yrs["syears"]
        end_years = self.ts_yrs["eyears"]

        case_list_all = []
        for icase, case in enumerate(case_names):
            case_list_values = [
                case,
                start_years[icase],
                end_years[icase],
                "CESM",
                "CESM",
            ]
            case_list_all.append(dict(zip(case_list_keys, case_list_values)))
        mdtf_info["case_list"] = (
            case_list_all  # this list of dicts is the format wanted by MDTF
        )

        # The plot_path is given by case in ADF but MDTF needs one top dir, so use case 0
        # Working dir and output dir can be different. These could be set in config.yaml
        # but then we don't get the nicely formated plot_location
        case_idx = 0
        plot_path = os.path.join(self.plot_location[case_idx], "mdtf")
        for var in ["WORKING_DIR", "OUTPUT_DIR"]:
            mdtf_info[var] = plot_path

        #
        # Write the input settings json file
        #
        mdtf_input_settings_filename = self.get_mdtf_info(
            "mdtf_input_settings_filename", required=True
        )

        with open(
            mdtf_input_settings_filename,
            "w",
            encoding="utf-8",
        ) as out_file:
            json.dump(mdtf_info, out_file, sort_keys=True, indent=4, ensure_ascii=False)
        mdtf_codebase = self.get_mdtf_info("mdtf_codebase_loc")
        print(f"\t Using MDTF code base {mdtf_codebase}")

        #
        # Move the data to the dir structure and file names expected by the MDTF
        #    model_input_data/case/freq/case.VAR.freq.nc

        self.move_tsfiles_for_mdtf(verbose)

        #
        # Submit the MDTF script in background mode, send output to mdtf.out file
        #
        mdtf_log = "mdtf.out"
        # maybe set this to cam_diag_plot_loc: /glade/scratch/${user}/ADF/plots

        mdtf_exe = mdtf_codebase + os.sep + "mdtf -f " + mdtf_input_settings_filename
        if copy_files_only:
            print("\t ...Copy files only. NOT Running MDTF")
            print(f"\t    Command: {mdtf_exe} Log: {mdtf_log}")
            return 0
        else:
            print(
                f"\t ...Running MDTF in background. Command: {mdtf_exe} Log: {mdtf_log}"
            )
            print(f"Running MDTF in background. Command: {mdtf_exe} Log: {mdtf_log}")
            with open(mdtf_log, "w", encoding="utf-8") as subout:
                mdtf_proc_var = subprocess.Popen(
                    [mdtf_exe],
                    shell=True,
                    stdout=subout,
                    stderr=subout,
                    close_fds=True,
                )
            return mdtf_proc_var

    def move_tsfiles_for_mdtf(self, verbose):
        """
        Move ts files to the directory structure and names required by MDTF
        Should change with data catalogues
        """
        cam_ts_loc = self.get_cam_info("cam_ts_loc", required=True)
        self.expand_references({"cam_ts_loc": cam_ts_loc})
        if verbose > 1:
            print(f"\t Using timeseries files from {cam_ts_loc[0]}")

        mdtf_model_data_root = self.get_mdtf_info("MODEL_DATA_ROOT")

        # These MDTF words for day & month .But CESM will have hour_6 and hour_3, etc.
        # Going to need a dict to translate.
        # Use cesm_freq_strings = freq_string_options.keys
        # and then freq = freq_string_option(freq_string_found)
        freq_string_cesm = ["month", "day", "hour_6", "hour_3", "hour_1"]  # keys
        freq_string_options = ["month", "day", "6hr", "3hr", "1hr"]  # values
        freq_string_dict = dict(zip(freq_string_cesm, freq_string_options))  # make dict

        hist_str_list = self.get_cam_info("hist_str")
        case_names = self.get_cam_info("cam_case_name", required=True)
        var_list = self.diag_var_list

        for case_idx, case_name in enumerate(case_names):

            hist_str_case = hist_str_list[case_idx]
            for hist_str in hist_str_case:
                if verbose > 1:
                    print(f"\t looking for {hist_str} in {cam_ts_loc[0]}")
                for var in var_list:

                    #
                    # Source file is ADF time series file
                    #
                    adf_file_str = (
                        cam_ts_loc[case_idx]
                        + os.sep
                        + ".".join([case_name, hist_str, var, "*"])
                    )  # * to match timestamp: could be multiples
                    adf_file_list = glob.glob(adf_file_str)

                    # Keep only the files needed for this case's years, so that
                    # a directory holding more than one set for the same
                    # variable does not come down to a guess:
                    adf_file_list = select_ts_files(
                        adf_file_list,
                        self.ts_yrs["syears"][case_idx],
                        self.ts_yrs["eyears"][case_idx],
                    )

                    # Consecutive files, which is what GenTS writes when
                    # 'gents_slice_years' is set, are combined below, since
                    # MDTF wants one file per variable.  Files that overlap
                    # cannot be combined -- select_ts_files hands back a set it
                    # could not resolve -- so those keep the older behavior of
                    # copying the first and saying so.
                    combine_files = ts_files_need_combining(adf_file_list)

                    if len(adf_file_list) == 1:
                        if verbose > 1:
                            print(f"Copying ts file: {adf_file_list} to MDTF dir")
                    elif combine_files:
                        if verbose > 1:
                            print(
                                f"Combining {len(adf_file_list)} ts files into "
                                "one file for the MDTF dir"
                            )
                    elif len(adf_file_list) > 1:
                        if verbose > 0:
                            print(
                                f"""WARNING: found multiple timeseries files {adf_file_list}
                                 covering overlapping periods. Continuing with the first;
                                    suggest cleaning up multiple dates in ts dir"""
                            )
                    else:
                        if verbose > 1:
                            print(
                                f"""WARNING: No files matching {case_name}.{hist_str}.{var}
                                     found in {adf_file_str}. Skipping"""
                            )
                        continue  # skip this case/hist_str/var file
                    adf_file_list = sorted(adf_file_list)
                    adf_file = adf_file_list[0]

                    # If freq is not set, it means we just started this hist_str.
                    # So check the first ADF file to find it
                    hist_file_ds = xr.open_dataset(
                        adf_file, decode_cf=False, decode_times=False
                    )
                    if "time_period_freq" in hist_file_ds.attrs:
                        dataset_freq = hist_file_ds.attrs["time_period_freq"]
                        if verbose > 2:
                            print(f"time_period_freq attribute found: {dataset_freq}")
                    else:
                        if verbose > 0:
                            print(
                                f"""WARNING: Necessary 'time_period_freq' attribute missing
                                 from {adf_file}. Skipping file."""
                            )
                        continue

                    found_strings = [
                        word for word in freq_string_cesm if word in dataset_freq
                    ]
                    if len(found_strings) == 1:
                        if verbose > 2:
                            print(
                                f"Found dataset_freq {dataset_freq} matches {found_strings}"
                            )
                    elif len(found_strings) > 1:
                        if verbose > 0:
                            print(
                                f"""WARNING: Found dataset_freq {dataset_freq} matches multiple
                                 string possibilities:{', '.join(found_strings)}"""
                            )
                    else:
                        if verbose > 0:
                            print(
                                f"""WARNING: None of the frequency options {freq_string_cesm} are
                                 present in the time_period_freq attribute {dataset_freq}"""
                            )
                            print(f"Skipping {adf_file}")
                            freq = "frequency_missing"
                        continue
                    freq = freq_string_dict.get(found_strings[0])
                    print(f"Translated {found_strings[0]} to {freq}")

                    #
                    # Destination file is MDTF directory and name structure
                    #
                    mdtf_dir = os.path.join(mdtf_model_data_root, case_name, freq)

                    os.makedirs(mdtf_dir, exist_ok=True)
                    mdtf_file = (
                        mdtf_dir + os.sep + ".".join([case_name, var, freq, "nc"])
                    )
                    mdtf_file_list = glob.glob(
                        mdtf_file
                    )  # Check if file already exists in MDTF directory
                    if mdtf_file_list:  # If file exists, don't overwrite:
                        # To do in the future: add logic that says to over-write or not
                        if verbose > 1:
                            print(
                                f"\t   INFO: not clobbering existing mdtf file {mdtf_file_list}"
                            )
                        continue  # simply skip file copy for this variable:

                    if combine_files:
                        # Write the consecutive files out as the single file
                        # MDTF expects instead of copying just the first.  If
                        # combining fails for any reason, copying one file is
                        # still better than ending the whole ADF run:
                        if verbose > 1:
                            print(f"writing {adf_file_list} to {mdtf_file}")
                        try:
                            with xr.open_mfdataset(
                                adf_file_list, decode_times=False, combine="by_coords"
                            ) as mdtf_ds:
                                mdtf_ds.to_netcdf(mdtf_file)
                            # End with
                            continue
                        except (ValueError, OSError) as err:
                            if verbose > 0:
                                print(
                                    f"""WARNING: could not combine {adf_file_list}
                                     into one file ({err}). Continuing with the first."""
                                )
                        # End try
                    # End if

                    if verbose > 1:
                        print(f"copying {adf_file} to {mdtf_file}")
                    shutil.copyfile(adf_file, mdtf_file)
                # end for hist_str
            # end for var
        # end for case


########

# Helper Function(s)


def save_to_nc(tosave, outname, attrs=None, proc=None):
    """Saves xarray variable to new netCDF file"""

    xo = tosave  # used to have more stuff here.

    # deal with getting non-nan fill values.  An encoding given to to_netcdf
    # replaces the variable's own, so keep any time units it had: otherwise
    # xarray picks units for time and its bounds separately, and readers
    # that take the bounds' numbers in time's units misplace every step.
    def _enc(xname):
        kept = {
            key: val
            for key, val in xo[xname].encoding.items()
            if key in ("units", "calendar")
        }
        return {"_FillValue": None, **kept}

    if isinstance(xo, xr.Dataset):
        enc_dv = {xname: _enc(xname) for xname in xo.data_vars}
    else:
        enc_dv = {}
    # End if
    enc_c = {xname: _enc(xname) for xname in xo.coords}
    enc = {**enc_c, **enc_dv}
    if attrs is not None:
        xo.attrs = attrs
    if proc is not None:
        # The file(s) this data came from, as recorded when it was made:
        origname = tosave.attrs.get(
            "time_series_files", tosave.attrs.get("climatology_files", "unknown")
        )
        xo.attrs["Processing_info"] = f"Start from file {origname}. " + proc
    xo.to_netcdf(outname, format="NETCDF4", encoding=enc)


def choose_regrid_weights(var_default, default_weights, cons_wgts_file):
    """Weights file and method to grid one variable's native time series with.

    A variable marked ``regrid_conservative: true`` in the variable defaults
    (fluxes such as precipitation and radiation, whose area means should be
    kept) is gridded with the case's ``conservative_weights_file``, if it has
    one.  Every other variable, and every variable of a case without a
    conservative weights file, uses the case's ``weights_file`` and
    ``regrid_method``.

    Parameters
    ----------
    var_default : dict or None
        The variable's entry in the variable defaults file.
    default_weights : tuple
        ``(weights_file, regrid_method)``, the case's defaults.
    cons_wgts_file : str or None
        The case's ``conservative_weights_file``.

    Returns
    -------
    tuple
        ``(weights_file, regrid_method)`` to grid the variable with.
    """
    if cons_wgts_file and (var_default or {}).get("regrid_conservative", False):
        return cons_wgts_file, "conservative"
    # End if
    return default_weights


def write_netcdf_synchronous(writer, outname):
    """Write a netCDF file with dask's synchronous scheduler, via a temporary file.

    ``writer(path)`` writes the file.  It is called with ``outname + ".tmp"``,
    which is renamed to `outname` only once the write has succeeded, so a job
    killed mid-write (e.g. at its walltime) never leaves a partial file that a
    rerun would take as finished, and a failed write removes its temporary file.

    The synchronous (single-threaded) scheduler is used because threaded
    ``to_netcdf`` writes of large dask-backed datasets hung intermittently.  It
    also holds only one chunk in memory at a time.

    Parameters
    ----------
    writer : callable
        Called with the path to write, e.g. ``functools.partial(save_to_nc, ds)``.
    outname : str or pathlib.Path
        The file to write.
    """
    temp_name = str(outname) + ".tmp"
    try:
        with dask.config.set(scheduler="synchronous"):
            writer(temp_name)
        # End with
    except BaseException:
        if os.path.exists(temp_name):
            os.remove(temp_name)
        # End if
        raise
    # End try
    os.replace(temp_name, outname)


#####
########

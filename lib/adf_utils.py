""".
Generic computation helper functions

Functions
---------
describe_dir_problem(), find_ts_files(), select_ts_files(), ts_files_overlap(),
ts_file_span(), ts_var_from_filename(),
as_hist_str_list(), pick_hist_str()
    re-exported from adf_file_utils; time series file discovery
normalize_units(), units_equivalent()
    re-exported from adf_units; compare unit strings that are spelled
    differently but mean the same thing
plain_text_units()
    render a unit string from the variable defaults as plain text
use_time_bounds_midpoint()
    set the time coordinate to the midpoint of the interval each step covers
load_dataset()
    generalized load dataset method used for plotting/analysis functions
mask_land_or_ocean(arr, msk, use_nan=False)
    Apply a land or ocean mask to provided variable.
global_average(fld, wgt, verbose=False)
    pure numpy global average.
spatial_average(indata, weights=None, spatial_dims=None)
    Compute spatial average
normalize_weights(wgt)
    normalize weights to sum to 1, error if they sum to zero
cell_weights(dset, comp="atm")
    normalized native-grid cell weights: area, or area * landfrac for land
spatial_average_lnd(indata, weights, spatial_dims=None)
    Compute a land spatial average with normalized (area * landfrac) weights
pct_change(case, base, min_frac=PCT_MIN_BASE_FRAC)
    percent change, blank where the baseline is ~zero
pct_change_of_means(case, base, weights=None)
    percent change of the area means, for the header of a percent panel
wgt_rmse(fld1, fld2, wgt):
    Calculate the area-weighted RMSE.
annual_mean(data, whole_years=False, time_name='time'):
    Calculate annual averages from time series data.
seasonal_mean(data, season=None, is_climo=None):
    Calculates the time-weighted seasonal average (or average over all time).
seasonal_diffs(test_data, ref_data, season):
    Seasonal means of two climatologies, their difference and percent difference.
domain_stats(data, domain):
    Provides statistics in specified region.
nearest_cells(cell_lat, cell_lon, grid_lat, grid_lon)
    nearest lat/lon grid cell to each of a set of points (native cell centres)
overlap_mask(test, ref), overlap_stats(values, weights, keep=None)
    where both fields have data, and a map header's mean/max/min over it
pres_from_hybrid(psfc, hya, hyb, p0=100000.):
    Converts a hybrid level to a pressure
vert_remap(x_mdl, p_mdl, plev)
    Interpolates to specified pressure levels.
lev_to_plev(data, ps, hyam, hybm, P0=100000., new_levels=None, convert_to_mb=False)
    Interpolate model hybrid levels to specified pressure levels.
pmid_to_plev(data, pmid, new_levels=None, convert_to_mb=False)
    Interpolate `data` from hybrid-sigma levels to isobaric levels using provided
    mid-level pressures.
plev_to_plev(data, new_levels=None, convert_to_mb=False)
    Interpolate `data` from isobaric levels to new isobaric levels.
zonal_mean_xr(fld)
    Average over all dimensions except `lev` and `lat`.
validate_dims(fld, list_of_dims)
    Checks if specified dimensions are in a DataArray
lat_lon_validate_dims(fld)
    Check if input field has lat and lon.
zm_validate_dims(fld)
    Check for dimensions for zonal average.
latlon_to_mesh(data, mesh, method="bilinear")
    Put a lat/lon field onto a native mesh (uxarray remap, no weights file).
write_latlon_scrip(lat, lon, path), make_mesh_weights(...), apply_mesh_weights(...)
    Make and apply conservative lat/lon-to-mesh weights with ESMF.

Notes
-----

"""

# This module collects many small helpers, so allow it to be long:
# pylint: disable=too-many-lines

# ++++++++++++++++++++++++++++++
# Import standard python modules
# ++++++++++++++++++++++++++++++

import warnings  # use to warn user about missing files.

# +++++++++++++++++++++++++++++++++++++++++++++++++
# import non-standard python modules, including ADF
# +++++++++++++++++++++++++++++++++++++++++++++++++

# import statements:
from pathlib import Path

import numpy as np
import xarray as xr
import uxarray as ux  # pylint: disable=import-error
import pandas as pd
import geocat.comp as gcomp
import xesmf  # pylint: disable=import-error

from adf_base import AdfError

# Time series file discovery lives in its own module so that it can be unit
# tested without importing the scientific stack (see adf_file_utils).  Re-export
# here so `utils.find_ts_files(...)` keeps working for every existing caller:
# pylint: disable=unused-import
from adf_units import normalize_units, units_equivalent
from adf_file_utils import (
    as_hist_str_list,
    describe_dir_problem,
    find_ts_files,
    missing_year_ranges,
    newer_inputs,
    pick_hist_str,
    stale_note,
    select_ts_files,
    ts_files_overlap,
    ts_file_span,
    ts_var_from_filename,
    ts_years_covered,
    year_tagged_names,
    years_tag,
)


# Format warning messages:
def my_formatwarning(msg, *_args, **_kwargs):
    """Issue `msg` as warning."""
    return str(msg) + "\n"


warnings.formatwarning = my_formatwarning

# Set seasonal ranges:
seasons = {
    "ANN": np.arange(1, 13, 1),
    "DJF": [12, 1, 2],
    "JJA": [6, 7, 8],
    "MAM": [3, 4, 5],
    "SON": [9, 10, 11],
}


#################
# HELPER FUNCTIONS
#################

# Simple LaTeX seen in the units of the variable defaults, and what each means
# as plain text.  The defaults were written for plot labels, where matplotlib
# renders them; a table written as text or HTML shows them as they are.
_LATEX_UNIT_REPLACEMENTS = (
    ("\\mu", "u"),
    ("^{", "^"),
    ("}", ""),
    ("$", ""),
    ("\\,", " "),
    ("\\", ""),
)


def plain_text_units(unit):
    """
    Render a unit string as plain text.

    The units in the variable defaults are written for plot labels, where
    matplotlib renders the LaTeX in them, so ``mm d$^{-1}$`` appears as mm
    d^-1 with a proper superscript.  Written into a table -- a csv file, or a
    web page -- the same string appears exactly as it is typed, which is not
    something to put in front of a reader.

    Parameters
    ----------
    unit : str
        the unit as the variable defaults give it

    Returns
    -------
    str
        the same unit with its markup resolved: ``mm d$^{-1}$`` becomes
        ``mm d^-1``.  A unit with no markup is returned unchanged, so this is
        safe to apply to anything and does nothing to units that are already
        plain.
    """
    if not isinstance(unit, str) or ("$" not in unit and "\\" not in unit):
        return unit
    # End if
    for markup, plain in _LATEX_UNIT_REPLACEMENTS:
        unit = unit.replace(markup, plain)
    # End for
    return unit.strip()


def use_time_bounds_midpoint(ds, time_name="time"):
    """
    Set the time coordinate to the midpoint of the interval each step covers.

    CAM stamps a monthly average with one end of the interval it covers, and
    which end depends on the model version: an older CAM h0 file stamps January
    with February 1st.  Anything that then asks which year a step belongs to --
    selecting years, averaging by year, grouping by month -- puts that step in
    the wrong place, which silently drops a year from an annual mean and shifts
    a seasonal cycle by a month.  The interval itself is not in doubt: the file
    records it, so the midpoint of the recorded interval is used instead.

    Parameters
    ----------
    ds : xr.Dataset
        dataset to correct
    time_name : str, optional
        name of the time coordinate; defaults to ``"time"``

    Returns
    -------
    xr.Dataset
        a dataset whose time coordinate is the midpoint of its bounds, or the
        dataset unchanged when the file does not say what its bounds are.

    Notes
    -----
    The bounds variable is taken from the ``bounds`` attribute of the time
    coordinate, which is where CF says it belongs and is authoritative when it
    is there.  Only if that attribute is missing, or names something the file
    does not contain, are the conventional names ``time_bnds`` and
    ``time_bounds`` tried.  Files that record no bounds are returned untouched
    -- there is then nothing better to go on than the stamp itself.

    Doing this where files are opened, rather than in each script, is
    deliberate: a script that does not know about the stamping convention
    should not have to.
    """
    if time_name not in ds.variables:
        return ds
    # End if

    # What the file itself says its bounds are, then the conventional names:
    candidates = [ds[time_name].attrs.get("bounds"), "time_bnds", "time_bounds"]
    bounds_name = next(
        (name for name in candidates if name and name in ds.variables), None
    )
    if bounds_name is None:
        return ds
    # End if

    bounds = ds[bounds_name]
    # The bounds are (time, 2), but the second dimension is called 'nbnd' by
    # CAM and other names elsewhere, so take whichever one is not time:
    other_dims = [dim for dim in bounds.dims if dim != time_name]
    if len(other_dims) != 1:
        # Not a shape this can make sense of, so leave the file alone:
        return ds
    # End if

    # load() first: averaging cftime under dask raises NotImplementedError.
    midpoint = bounds.load().mean(dim=other_dims[0])
    attrs = dict(ds[time_name].attrs)
    # Undecoded (decode_times=False), the midpoints are numbers in the units
    # of the bounds, which need not be the time coordinate's (a file written
    # by xarray can encode the two differently), so label them with those:
    for key in ("units", "calendar"):
        if key in bounds.attrs:
            attrs[key] = bounds.attrs[key]
        # End if
    # End for
    ds = ds.assign_coords({time_name: midpoint})
    ds[time_name].attrs = attrs
    return ds


def load_dataset(fils, use_time_bounds=False):
    """
    This method exists to get an xarray Dataset from input file information that
    can be passed into the plotting methods.

    Parameters
    ----------
    fils : list
        strings or paths to input file(s)

    Returns
    -------
    xr.Dataset

    Notes
    -----
    When just one entry is provided, use `open_dataset`, otherwise `open_mfdatset`

    Pass ``use_time_bounds=True`` for time series files, so that steps stamped
    at one end of their averaging interval are counted in the right month and
    year.  See `use_time_bounds_midpoint`.
    """
    if len(fils) == 0:
        warnings.warn("\t    WARNING: Input file list is empty.")
        return None
    if len(fils) > 1:
        ds = xr.open_mfdataset(fils, combine="by_coords")
    else:
        ds = xr.open_dataset(fils[0])
    # End if
    if use_time_bounds:
        # Time stamps that name one end of an averaging interval put steps in
        # the wrong year, so use what the file records about it instead.  Off
        # by default: this function also reads climatology files, whose time
        # coordinate is month numbers and should stay that way.
        ds = use_time_bounds_midpoint(ds)
    # End if
    return ds


# End def


# CAM writes fields either on layer midpoints or on layer interfaces, and which
# one a given field uses is not always predictable -- the WACCM zonal-mean stream
# has used both. These are the dimension names for the two.
VERTICAL_DIMS = ("lev", "ilev")


def pressure_levels_pa(levels, default_hpa):
    """Validate a set of interpolation pressure levels and return them in Pa.

    Parameters
    ----------
    levels : sequence of float, float, or None
        The levels asked for, in hPa -- the ``interp_press_levels`` config
        entry.  ``None`` or empty means "use the default"; a bare number is
        taken as a single level.
    default_hpa : sequence of float
        The levels to fall back on, in hPa.

    Returns
    -------
    numpy.ndarray
        The levels in Pa, without duplicates, ordered from the largest pressure
        down, which is how the ADF's default set is ordered.

    Raises
    ------
    ValueError
        If `levels` is not a sequence of positive numbers.  Interpolating onto
        a level that is zero, negative, or not a number would quietly produce a
        field of NaN, so this is worth stopping for.
    """
    if levels is None or (hasattr(levels, "__len__") and len(levels) == 0):
        levels = default_hpa
    if isinstance(levels, (int, float)) and not isinstance(levels, bool):
        # A single level is a reasonable thing to write without brackets:
        levels = [levels]
    if isinstance(levels, (str, bytes)):
        raise ValueError(f"expected a list of pressure levels in hPa, got {levels!r}")
    try:
        arr = np.array([float(lev) for lev in levels], dtype=float)
    except TypeError as err:
        raise ValueError(
            f"expected a list of pressure levels in hPa, got {levels!r}"
        ) from err
    except ValueError as err:
        raise ValueError(
            f"expected a list of numbers (pressure levels in hPa), got {levels!r}"
        ) from err
    if arr.size == 0:
        raise ValueError("no pressure levels given")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(
            "pressure levels must all be finite and greater than zero, got "
            f"{list(arr)}"
        )
    # np.unique sorts and drops duplicates: a level given twice would be
    # interpolated and written twice.
    return np.unique(arr)[::-1] * 100.0


def vertical_dim(data):
    """Return the name of `data`'s vertical dimension, or None if it has none.

    Only tells you which of 'lev' (layer midpoints) and 'ilev' (interfaces) the
    field is on; use pressure_field_name to get the matching pressure variable.
    """
    for dim in data.dims:
        if dim in VERTICAL_DIMS:
            return dim
    return None


# CAM's names for the 3-D pressure field, by vertical dimension.  Other models
# write it under other names; see pressure_field_name and find_pressure_field.
DEFAULT_PRESSURE_FIELDS = {"lev": "PMID", "ilev": "PINT"}


def pressure_in_pa(pres_da, name="PS"):
    """Return a pressure field in Pascals.

    The interpolation routines need Pa, but a pressure field does not always
    arrive in them: a pressure read back from a "*_regridded.nc" file has had
    the variable defaults applied, and those convert pressures to hPa.  Feeding
    hPa in silently squeezes the whole model column into a few hPa, so every
    target level below it comes out NaN -- the troposphere disappears without an
    error anywhere.

    Parameters
    ----------
    pres_da : xarray.DataArray
        A pressure field, in Pa or hPa.
    name : str, optional
        What to call the field in a warning, when its units have to be guessed.

    Returns
    -------
    xarray.DataArray
        The same field in Pa, with its units attribute set.
    """
    units = str(pres_da.attrs.get("units", "")).strip().lower()
    if units in ("hpa", "mb", "millibar", "millibars"):
        scaled = pres_da * 100.0
    elif units in ("pa", "pascal", "pascals"):
        return pres_da
    else:
        # No usable units attribute: tropospheric pressure in Pa is ~1e4-1e5,
        # in hPa ~1e2-1e3.
        if float(pres_da.max()) > 2000.0:
            return pres_da
        print(
            f"\t    WARNING: {name} has no units attribute and looks like hPa; "
            "converting to Pa for vertical interpolation."
        )
        scaled = pres_da * 100.0
    # End if
    scaled.attrs = dict(pres_da.attrs)
    scaled.attrs["units"] = "Pa"
    return scaled


def pressure_field_name(level_dim, names=None):
    """The model's own 3-D pressure for a vertical dimension.

    CAM writes PMID on layer midpoints and PINT on interfaces, and those are the
    defaults.  Either is preferred over reconstructing pressure from PS and the
    hybrid coefficients: it is what the model actually used, and it is the only
    correct option for the dry-mass vertical coordinate in recent CAM/WACCM,
    where the hybrid coefficients do not give pressure.

    Parameters
    ----------
    level_dim : str
        The vertical dimension the field sits on, ``'lev'`` or ``'ilev'``.
    names : dict or bool, optional
        The ``pressure_field_names`` config entry: a mapping of vertical
        dimension to variable name for a model that does not use CAM's names,
        or ``False`` to ignore the model's pressure field entirely.

    Returns
    -------
    str or None
        The variable name to look for, or ``None`` when there is none to look
        for -- an unrecognized ``level_dim``, or ``names`` set to ``False``.
    """
    if names is False:
        return None
    if isinstance(names, dict) and names.get(level_dim):
        return names[level_dim]
    return DEFAULT_PRESSURE_FIELDS.get(level_dim)


def find_pressure_field(dset, level_dim, names=None):
    """The name under which `dset` carries its 3-D pressure field, or ``None``.

    The configured name (CAM's by default) is used when the dataset has it.
    Failing that the dataset is searched for a variable on `level_dim` that
    declares itself a pressure through CF metadata, so a model writing, say,
    ``pfull`` is found without anyone having to name it.

    Parameters
    ----------
    dset : xarray.Dataset
        The dataset to search.
    level_dim : str
        The vertical dimension the pressure field must be on.
    names : dict or bool, optional
        See :func:`pressure_field_name`.

    Returns
    -------
    str or None
        Name of the pressure field in `dset`, or ``None`` if it has none.
    """
    if names is False:
        return None
    name = pressure_field_name(level_dim, names)
    if name and name in dset:
        return name
    for candidate, var in dset.variables.items():
        if level_dim not in var.dims or var.ndim < 2:
            # A 1-D variable on the vertical dimension is the coordinate itself,
            # not a pressure field.  CF-compliant pressure-level output labels
            # that coordinate 'air_pressure' too, and interpolating a column
            # against it would be circular.
            continue
        if str(var.attrs.get("standard_name", "")).strip() == "air_pressure":
            return str(candidate)
    return None


def request_pressure_field(adf, dset, variables=None):
    """Add the model's 3-D pressure field to ``diag_var_list``, once.

    Vertical interpolation prefers the pressure the model wrote over
    reconstructing it from PS and the hybrid coefficients, but that field only
    exists downstream if the ADF asks for it.  Adding it to ``diag_var_list``
    gives it one time series and one climatology per case, rather than a copy
    inside every 3-D variable's file.  It is a support variable -- the variable
    defaults mark it ``plot_diagnostics: False``, so it stays off the website.

    Only the vertical dimensions the requested variables actually sit on are
    considered, so a run of midpoint fields does not also make interface
    pressure. Does nothing when the model writes no pressure field, or when the
    ``pressure_field_names`` config entry is ``False``; the regridder then falls
    back to PS and the hybrid coefficients as before.

    Parameters
    ----------
    adf : AdfDiag
        The ADF object whose variable list is being added to.
    dset : xarray.Dataset
        A history file to look in, opened by the caller.
    variables : sequence of str, optional
        The variables to judge "does this run use model levels?" by.  The
        default is the ADF's own list; a caller that is about to add a
        model-level variable to it -- the constituent of a field on a pressure
        surface -- passes that variable instead, since the list does not have
        it yet.

    Returns
    -------
    list of str
        The names added, in the order they were found.  Empty when there was
        nothing to add.
    """
    names = adf.get_basic_info("pressure_field_names")
    wanted = adf.diag_var_list if variables is None else list(variables)
    added = []
    for level_dim in ("lev", "ilev"):
        # Only for a vertical dimension the run actually uses.  A history file
        # can carry both 'lev' and 'ilev' while every requested variable sits on
        # midpoints, and interface pressure is a whole extra 3-D field to make.
        if not any(var in dset and level_dim in dset[var].dims for var in wanted):
            continue
        found = find_pressure_field(dset, level_dim, names)
        if found and found not in adf.diag_var_list:
            msg = f"\t    INFO: Adding '{found}' to the variable list; it is the "
            msg += "pressure field used to interpolate the model's vertical coordinate."
            print(msg)
            adf.add_diag_var(found)
            added.append(found)
        # End if
    # End for
    return added


def _ts_uses_level(ts_dir, case_name, streams, variables, level_dim):
    """True if one of `variables` has a time series on `level_dim`.

    Each stream is listed once and the names filtered in Python, rather than
    globbing per variable: a variable with no time series would otherwise cost a
    walk of the whole tree, which is what find_ts_files asks callers with many
    patterns to avoid.  Only metadata is read, and the search stops at the first
    3-D field.
    """
    wanted = set(variables)
    for stream in streams:
        for fil in find_ts_files(ts_dir, f"{case_name}.{stream}.*.nc"):
            var = ts_var_from_filename(fil)
            if var not in wanted:
                continue
            try:
                with xr.open_dataset(fil, decode_cf=False, decode_times=False) as dset:
                    if var in dset and level_dim in dset[var].dims:
                        return True
                    # End if
            except (OSError, ValueError):
                # An unreadable time series is the next stage's problem to
                # report, not this one's.
                continue
            # End try
            wanted.discard(var)
        # End for
    # End for
    return False


def request_pressure_field_from_ts(adf, ts_dir, case_name, hist_strs=None):
    """Add the model's 3-D pressure field from a directory of time series.

    ``calc_cam_ts: false`` skips the history files entirely, so there is nothing
    to inspect for a pressure field -- but a time series of it may well be
    sitting in the directory the ADF was pointed at, and using it is the whole
    point of :func:`request_pressure_field`.  A file named after the variable is
    the only handle here, so this looks for the configured (or CAM's) name and
    cannot fall back on CF metadata the way the history-file scan does.

    The search is anchored on the case name, since several cases can share one
    time series tree, and goes through :func:`find_ts_files`, so a GenTS archive
    laid out as <component>/proc/tseries/<frequency>/ is found as well.  As with
    the history-file version, nothing is added for a vertical dimension that no
    requested variable sits on.

    Parameters
    ----------
    adf : AdfDiag
        The ADF object whose variable list is being added to.
    ts_dir : str or pathlib.Path
        The time series directory to look in.
    case_name : str
        The case whose time series these are; time series file names start with
        it.
    hist_strs : str or list of str, optional
        The history stream(s) configured for the case, which narrow the search
        further.  Any stream is accepted when this is left out.

    Returns
    -------
    list of str
        The names added, empty when there was nothing to add.
    """
    names = adf.get_basic_info("pressure_field_names")
    if names is False:
        return []
    streams = as_hist_str_list(hist_strs) or ["*"]
    wanted = list(adf.diag_var_list)
    added = []
    for level_dim in ("lev", "ilev"):
        name = pressure_field_name(level_dim, names)
        if not name or name in adf.diag_var_list:
            continue
        patterns = [f"{case_name}.{stream}.{name}.*.nc" for stream in streams]
        # Flat first for every stream, then one recursive pass: a nested GenTS
        # tree is worth walking once, but not once per pattern.
        found = []
        for recursive in (False, True):
            for pattern in patterns:
                found = find_ts_files(ts_dir, pattern, recursive=recursive)
                if found:
                    break
                # End if
            # End for
            if found:
                break
            # End if
        # End for
        if not found:
            continue
        # End if
        if not _ts_uses_level(ts_dir, case_name, streams, wanted, level_dim):
            # There is a pressure field here, but nothing in this run sits on
            # that vertical dimension, and a 3-D field is a whole climatology to
            # compute.  The history-file path makes the same check.  Asked in
            # this order, the cost is only paid when there is something to gain.
            continue
        # End if
        msg = f"\t    INFO: Found a '{name}' time series for '{case_name}'; adding "
        msg += "it to the variable list as the pressure field used to interpolate "
        msg += "the model's vertical coordinate."
        print(msg)
        adf.add_diag_var(name)
        added.append(name)
    # End for
    return added


def mask_land_or_ocean(arr, msk, use_nan=False):
    """Apply a land or ocean mask to provided variable.

    Parameters
    ----------
    arr : xarray.DataArray
        the xarray variable to apply the mask to.
    msk : xarray.DataArray
        the xarray variable that contains the land or ocean mask,
        assumed to be the same shape as "arr".
    use_nan : bool, optional
        argument for whether to set the missing values
        to np.nan values instead of the defaul "-999." values.

    Returns
    -------
    arr : xarray.DataArray
        Same as input `arr` but masked as specified.
    """

    if use_nan:
        missing_value = np.nan
    else:
        missing_value = -999.0
    # End if

    arr = xr.where(msk >= 0.9, arr, missing_value, keep_attrs=True)
    arr.attrs["missing_value"] = missing_value
    return arr


#######


def global_average(fld, wgt, verbose=False):
    """A simple, pure numpy global average.

    Parameters
    ----------
    fld : np.ndarray
        an input ndarray
    wgt : np.ndarray
        a 1-dimensional array of weights, should be same size as one dimension of `fld`
    verbose : bool, optional
        prints information when `True`

    Returns
    -------
    weighted average of `fld`
    """

    s = fld.shape
    for i in range(len(s)):
        if np.size(fld, i) == len(wgt):
            a = i
            break
    fld2 = np.ma.masked_invalid(fld)
    if verbose:
        print(
            "(global_average)-- fraction of mask that is True: "
            f"{np.count_nonzero(fld2.mask) / np.size(fld2)}"
        )
        print(
            f"(global_average)-- apply ma.average along axis = {a} // validate: {fld2.shape}"
        )
    avg1 = np.ma.average(fld2, axis=a, weights=wgt)

    return np.ma.average(avg1)


def native_grid_weights(ts_file):
    """Cell weights for averaging native-grid (``ncol``) data of one case.

    The model's cell areas are what an average on the native grid has to be
    weighted by.  CAM writes them to its history files as ``area``, GenTS
    copies them into every time series file, and the ADF adds them to the
    time series it makes for 'unstructured_plotting'.

    Parameters
    ----------
    ts_file : str or pathlib.Path
        Any of the case's native-grid time series files.

    Returns
    -------
    xarray.DataArray
        The cell areas, or equal weights (with a warning) when the file has
        none: SE grids are close to uniform, so equal weights come much closer
        than cos(latitude), which is only right for a lat/lon grid.
    """
    with xr.open_dataset(ts_file, decode_times=False) as dset:
        if "area" in dset:
            area = dset["area"]
            if "time" in area.dims:
                area = area.isel(time=0)
            # End if
            return area.load()
        # End if
        ncol = dset.sizes["ncol"]
    # End with
    warnings.warn(
        f"\t    WARNING: No 'area' in {Path(ts_file).name}, so averages over the"
        " native grid are not area-weighted."
    )
    return xr.DataArray(np.ones(ncol), dims=["ncol"])


def land_weights(ts_file, normalize=True):
    """Cell weights for averaging land (CLM) data of one case.

    Land values are weighted by the land area of each cell, ``area`` times
    ``landfrac``, which CLM writes to its history files and so to every time
    series file.

    Parameters
    ----------
    ts_file : str or pathlib.Path
        Any of the case's time series files.
    normalize : bool, optional
        If True (the default), scale the weights to sum to 1, for a weighted
        mean; if False, keep them as land areas, for a global total.

    Returns
    -------
    xarray.DataArray or None
        The weights, or None when the file has no ``area`` or ``landfrac``.
    """
    with xr.open_dataset(ts_file, decode_times=False) as dset:
        if ("area" not in dset) or ("landfrac" not in dset):
            return None
        # End if
        wgt = dset["area"] * dset["landfrac"]
        if "time" in wgt.dims:
            wgt = wgt.isel(time=0)
        # End if
        wgt = wgt.load()
    # End with
    if normalize:
        wgt = normalize_weights(wgt)
    # End if
    return wgt


def spatial_average(indata, weights=None, spatial_dims=None):
    """Compute spatial average.

    Parameters
    ----------
    indata : xr.DataArray
        input data
    weights : np.ndarray or xr.DataArray, optional
        the weights to apply, see Notes for default behavior
    spatial_dims : list, optional
        list of dimensions to average, see Notes for default behavior

    Returns
    -------
    xr.DataArray
        weighted average of `indata`

    Notes
    -----
    When `weights` is not provided, tries to find sensible values.
    If there is a 'lat' dimension, use `cos(lat)`.
    If there is a 'ncol' dimension, looks for `area` in `indata`.
    If there is an 'n_face' dimension (uxarray), uses the mesh's face areas.
    Otherwise, set to equal weights.

    Makes an attempt to identify the spatial variables when `spatial_dims` is None.
    Will average over `ncol` (or `n_face`) if present, and then will check for
    `lat` and `lon`.
    When none of those three are found, raise an AdfError.
    """
    if weights is None:
        # Calculate spatial weights:
        if "lat" in indata.coords:
            weights = np.cos(np.deg2rad(indata.lat))
            weights.name = "weights"
        elif "ncol" in indata.dims:
            if "area" in indata:
                warnings.warn(
                    "area variable being used to generated normalized weights."
                )
                weights = indata["area"] / indata["area"].sum()
            else:
                warnings.warn(
                    "\t  We need a way to get area variable. Using equal weights."
                )
                weights = xr.DataArray(1.0)
            weights.name = "weights"
        elif "n_face" in indata.dims and hasattr(indata, "uxgrid"):
            weights = xr.DataArray(indata.uxgrid.face_areas.values, dims=["n_face"])
            weights.name = "weights"
        else:
            weights = xr.DataArray(1.0)
            weights.name = "weights"
            warnings.warn(
                "Un-recognized spatial dimensions: using equal weights for all grid points."
            )
        # End if
    # End if

    # Apply weights to input data:
    weighted = indata.weighted(weights)

    # we want to average over all non-time dimensions
    if spatial_dims is None:
        if "ncol" in indata.dims:
            spatial_dims = ["ncol"]
        elif "n_face" in indata.dims:
            spatial_dims = ["n_face"]
        else:
            spatial_dims = [
                dimname
                for dimname in indata.dims
                if (("lat" in dimname.lower()) or ("lon" in dimname.lower()))
            ]

    if not spatial_dims:
        # Scripts using this function likely expect the horizontal dimensions
        # to be removed via the application of the mean. So in order to avoid
        # possibly unexpected behavior due to arrays being incorrectly dimensioned
        # (which could be difficult to debug) the ADF should die here:
        emsg = "spatial_average: No spatial dimensions were identified,"
        emsg += " so can not perform average."
        raise AdfError(emsg)

    return weighted.mean(dim=spatial_dims, keep_attrs=True)


def normalize_weights(wgt):
    """Return wgt / sum(wgt), raising a clear error if the weights sum to zero.

    Parameters
    ----------
    wgt : array-like
        weights, e.g. area * landfrac

    Returns
    -------
    same type as input
        weights normalized to sum to 1

    Raises
    ------
    ValueError
        if the weights sum to zero or NaN (e.g. empty region or no land)
    """
    total = float(np.nansum(wgt))
    if (not np.isfinite(total)) or (total <= 0):
        raise ValueError(
            "Weights sum to zero (empty region or no land?); cannot normalize."
        )
    return wgt / total


def spatial_average_lnd(indata, weights, spatial_dims=None):
    """Compute a land spatial average.

    Parameters
    ----------
    indata : xr.DataArray
        input data
    weights : xr.DataArray
        normalized weights, see `normalize_weights` (area * landfrac)
    spatial_dims : list, optional
        list of dimensions to average, see Notes for default behavior

    Returns
    -------
    xr.DataArray
        weighted average of `indata`

    Notes
    -----
    The weights are required, and must already sum to 1: the average is the
    weighted sum, so that cells without land (NaN) don't count.

    Makes an attempt to identify the spatial variables when `spatial_dims` is None.
    Will average over `lndgrid` if present, and then will check for `lat` and `lon`.
    When none of those are found, raise an AdfError.
    """
    # Apply weights to input data:
    weighted = indata * weights

    # we want to average over all non-time dimensions
    if spatial_dims is None:
        if "lndgrid" in indata.dims:
            spatial_dims = ["lndgrid"]
        else:
            spatial_dims = [
                dimname
                for dimname in indata.dims
                if ("lat" in dimname.lower()) or ("lon" in dimname.lower())
            ]
    if not spatial_dims:
        # Scripts using this function likely expect the horizontal dimensions
        # to be removed via the application of the mean. So in order to avoid
        # possibly unexpected behavior due to arrays being incorrectly dimensioned
        # (which could be difficult to debug) the ADF should die here:
        emsg = "spatial_average_lnd: No spatial dimensions were identified,"
        emsg += " so can not perform average."
        raise AdfError(emsg)

    return weighted.sum(dim=spatial_dims, keep_attrs=True)


def cell_weights(dset, comp="atm"):
    """Normalized cell weights for averaging native-grid data of one case.

    Parameters
    ----------
    dset : xr.Dataset or ux.UxDataset
        a climatology or time series dataset of the case, holding its cell
        areas as "area" and, for land, its land fraction as "landfrac"
    comp : str, optional
        the model component, "atm" (the default) or "lnd"

    Returns
    -------
    xr.DataArray or ux.UxDataArray
        area (atm) or area * landfrac (lnd), normalized to sum to 1
    """
    # Before isel, which can leave a uxarray dataset without its grid:
    uxgrid = getattr(dset, "uxgrid", None)
    if "time" in dset.dims:
        dset = dset.isel(time=0)
    # End if
    if "area" in dset:
        wgt = dset["area"]
    elif uxgrid is not None:
        # No areas in the file, so use the mesh's face areas:
        wgt = xr.DataArray(uxgrid.face_areas.values, dims=["n_face"])
    else:
        raise AdfError("cell_weights: no 'area' in the dataset to weight by.")
    # End if
    if comp == "lnd" and "landfrac" in dset:
        wgt = wgt * dset["landfrac"].fillna(0)
    # End if
    return normalize_weights(wgt.fillna(0))


#: Native (unstructured) horizontal dimensions, as in the regridding script.
NATIVE_DIMS = ("ncol", "ncols", "lndgrid", "n_face")

#: Mean cell areas within this fraction of each other count as the same
#: resolution (see :func:`coarser_grid`).
RESOLUTION_TOLERANCE = 0.10


def mean_cell_area(obj):
    """Mean horizontal cell area of the grid `obj` is on, in steradians.

    A lat/lon grid's cells are bounded half-way between the centres (the outer
    rows at the poles when the grid reaches them), so a regional grid gets its
    own cell size.  A native grid is taken to cover the sphere, each cell an
    equal share of it, which is the mean whatever the cell shapes.

    Parameters
    ----------
    obj : xarray.Dataset or xarray.DataArray
        Data with ``lat`` and ``lon`` dimensions, or a native dimension
        (``ncol``, ``ncols``, ``lndgrid`` or ``n_face``).

    Returns
    -------
    float or None
        The mean cell area, or ``None`` when the grid is not recognised.
    """
    dims = getattr(obj, "sizes", {})
    for dim in NATIVE_DIMS:
        if dims.get(dim):
            return 4.0 * np.pi / dims[dim]
    if not ("lat" in dims and "lon" in dims) or dims["lat"] < 2 or dims["lon"] < 2:
        return None

    def edges(centres, lo, hi):
        centres = np.sort(np.asarray(centres, dtype=float))
        mid = 0.5 * (centres[1:] + centres[:-1])
        first = centres[0] - (mid[0] - centres[0])
        last = centres[-1] + (centres[-1] - mid[-1])
        return np.clip(np.concatenate([[first], mid, [last]]), lo, hi)

    lat_e = np.deg2rad(edges(obj["lat"].values, -90.0, 90.0))
    lon_c = np.asarray(obj["lon"].values, dtype=float)
    lon_e = edges(lon_c, -np.inf, np.inf)
    # A global grid wraps around: its longitudes span 360 degrees in all.
    lon_span = min(lon_e[-1] - lon_e[0], 360.0)
    band = np.abs(np.diff(np.sin(lat_e))).sum()
    return float(np.deg2rad(lon_span) * band / (dims["lat"] * dims["lon"]))


def coarser_grid(test, ref, tol=RESOLUTION_TOLERANCE):
    """Which of two grids is clearly coarser, by mean cell area.

    Comparisons are made on the coarser grid of the two: the finer one is
    regridded onto it, so no field is interpolated to a resolution it does
    not have.  Grids whose mean cell areas are within `tol` of each other
    count as the same resolution.

    Parameters
    ----------
    test, ref : xarray.Dataset or xarray.DataArray
        The two data sets (see :func:`mean_cell_area`).
    tol : float, optional
        The relative difference in mean cell area below which neither grid is
        coarser.

    Returns
    -------
    str or None
        ``"test"`` or ``"ref"`` for the coarser grid; ``None`` for a tie, or
        when either grid is not recognised.
    """
    a_test = mean_cell_area(test)
    a_ref = mean_cell_area(ref)
    if not a_test or not a_ref:
        return None
    if a_test > a_ref * (1.0 + tol):
        return "test"
    if a_ref > a_test * (1.0 + tol):
        return "ref"
    return None


def same_latlon_grid(a, b):
    """Whether `a` and `b` are on the same lat/lon grid (same centres).

    Parameters
    ----------
    a, b : xarray.Dataset or xarray.DataArray
        Data with ``lat`` and ``lon`` coordinates.

    Returns
    -------
    bool
        True when both have the same latitudes and longitudes, to within 1e-6
        degrees.
    """
    try:
        lat_a, lat_b = np.asarray(a["lat"].values), np.asarray(b["lat"].values)
        lon_a, lon_b = np.asarray(a["lon"].values), np.asarray(b["lon"].values)
    except KeyError:
        return False
    return (
        lat_a.shape == lat_b.shape
        and lon_a.shape == lon_b.shape
        and np.allclose(lat_a, lat_b, atol=1e-6)
        and np.allclose(lon_a, lon_b, atol=1e-6)
    )


def grid_label(obj):
    """A short name for the horizontal grid `obj` is on, for plots and notes.

    Parameters
    ----------
    obj : xarray.Dataset or xarray.DataArray
        Data on a lat/lon grid (``lat`` and ``lon`` dimensions) or on a native
        grid (one of :data:`NATIVE_DIMS`).

    Returns
    -------
    str
        e.g. ``"192x288 lat/lon grid"`` or ``"21,600-cell native grid"``;
        ``"unknown grid"`` when neither is found.
    """
    sizes = obj.sizes
    if "lat" in sizes and "lon" in sizes:
        return f"{sizes['lat']}x{sizes['lon']} lat/lon grid"
    for dim in NATIVE_DIMS:
        if dim in sizes:
            return f"{sizes[dim]:,}-cell native grid"
    return "unknown grid"


# Percent changes are blanked where |baseline| is below this fraction of the
# field's area-mean |baseline| (see pct_change):
PCT_MIN_BASE_FRAC = 0.01


def _area_weights(da):
    """Area weights for `da` as a numpy array that broadcasts against `da.values`.

    cos(latitude) for a field with a `lat` dimension, the mesh's face areas
    for a uxarray field on `n_face`, and equal weights otherwise (e.g. a
    meridional-mean profile along longitude).
    """
    if "lat" in da.dims:
        shape = [1] * da.ndim
        shape[da.dims.index("lat")] = da.sizes["lat"]
        return np.cos(np.deg2rad(np.asarray(da["lat"].values, dtype=float))).reshape(
            shape
        )
    if "n_face" in da.dims and getattr(da, "uxgrid", None) is not None:
        shape = [1] * da.ndim
        shape[da.dims.index("n_face")] = da.sizes["n_face"]
        return np.asarray(da.uxgrid.face_areas.values, dtype=float).reshape(shape)
    return np.ones([1] * da.ndim)


def _weighted_nanmean(vals, wgt):
    """Weighted mean of `vals` over its finite entries (NaN if there are none)."""
    wgt = np.broadcast_to(wgt, vals.shape)
    ok = np.isfinite(vals)
    wsum = wgt[ok].sum()
    return float((vals[ok] * wgt[ok]).sum() / wsum) if wsum > 0 else np.nan


def pct_change(case, base, min_frac=PCT_MIN_BASE_FRAC):
    """Percent change 100 * (case - base) / |base|, blank where |base| is ~zero.

    Parameters
    ----------
    case, base : xr.DataArray or ux.UxDataArray
        test and baseline fields, with matching shapes
    min_frac : float, optional
        cells where |base| is below `min_frac` times the area-weighted mean of
        |base| (over the cells with data) are set to NaN, as are cells where the
        result is not finite.  Relative to the field's own magnitude, so it works
        for any variable's units.  0 blanks only a zero baseline.

    Returns
    -------
    same type as `case`
        the percent change, with units "%": on the same mesh for native
        fields, and on the common coordinates of the two (as `case - base`)
        for lat/lon ones

    Notes
    -----
    A baseline close to zero (no sea ice, a flux that changes sign, a dry
    region) makes the percent change arbitrarily large, so a handful of cells
    can dominate the panel's statistics (C01: SHFLX against OAFlux had a
    baseline of 7e-15 W/m2 and a mean of -1e11 %).  Those cells are left blank.
    """
    if getattr(case, "uxgrid", None) is None and getattr(base, "uxgrid", None) is None:
        # On their common coordinates, as `case - base` would be:
        case, base = xr.align(case, base, join="inner")
    if case.shape != base.shape:
        raise ValueError("pct_change: case and base must have the same shape")
    b = np.asarray(base.values, dtype=float)
    abs_b = np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = (np.asarray(case.values, dtype=float) - b) / abs_b * 100.0
    thresh = min_frac * _weighted_nanmean(abs_b, _area_weights(base))
    vals = np.where(np.isfinite(vals) & (abs_b > thresh), vals, np.nan)
    out = case.copy(deep=True)
    out.values = vals
    out.attrs = dict(case.attrs)
    out.attrs["long_name"] = f"Percent difference ({case.name})"
    out.attrs["units"] = "%"
    return out


def pct_change_of_means(case, base, weights=None):
    """Percent change of the area means: 100 * (mean(case) - mean(base)) / |mean(base)|.

    The headline number for a percent-difference panel: unlike the mean of the
    per-cell percent changes, it is not swamped by cells with a tiny baseline.

    Parameters
    ----------
    case, base : xr.DataArray or ux.UxDataArray
        test and baseline fields, with matching shapes
    weights : array-like, optional
        area weights that broadcast against the fields; by default cos(lat), or
        the mesh's face areas for a native field (see `_area_weights`)

    Returns
    -------
    float
        the percent change, over the cells where both fields have data; NaN if
        the baseline mean is zero or there are no such cells
    """
    a = np.asarray(case.values, dtype=float)
    b = np.asarray(base.values, dtype=float)
    if weights is None:
        wgt = _area_weights(base)
    elif isinstance(weights, xr.DataArray):
        # e.g. cos(lat) along `lat` only, or native cell weights on `n_face`:
        wgt = np.asarray(
            xr.DataArray(weights).broadcast_like(xr.DataArray(base)).values, dtype=float
        )
    else:
        wgt = np.asarray(weights, dtype=float)
    both = np.isfinite(a) & np.isfinite(b)
    mean_a = _weighted_nanmean(np.where(both, a, np.nan), wgt)
    mean_b = _weighted_nanmean(np.where(both, b, np.nan), wgt)
    if not np.isfinite(mean_b) or mean_b == 0:
        return np.nan
    return 100.0 * (mean_a - mean_b) / abs(mean_b)


def wgt_rmse(fld1, fld2, wgt):
    """Calculate the area-weighted RMSE.

    Parameters
    ----------
    fld1, fld2 : array-like
        2-dimensional spatial fields with the same shape.
        They can be xarray DataArray or numpy arrays.
    wgt : array-like
        the weight vector, expected to be 1-dimensional,
        matching length of one dimension of the data.

    Returns
    -------
    float
        root mean squared error

    Notes:
    ```rmse = sqrt( mean( (fld1 - fld2)**2 ) )```
    """
    # Native-grid (n_face) fields are 1-D; lat/lon fields are 2-D:
    assert len(fld1.shape) <= 2, "Input fields must have no more than two dimensions."
    if hasattr(wgt, "fillna"):
        wgt = wgt.fillna(0)
    assert fld1.shape == fld2.shape, "Input fields must have the same array shape."
    # in case these fields are in dask arrays, compute them now.
    if hasattr(fld1, "compute"):
        fld1 = fld1.compute()
    if hasattr(fld2, "compute"):
        fld2 = fld2.compute()
    if isinstance(fld1, xr.DataArray) and isinstance(fld2, xr.DataArray):
        return (np.sqrt(((fld1 - fld2) ** 2).weighted(wgt).mean())).values.item()
    check = [len(wgt) == s for s in fld1.shape]
    if ~np.any(check):
        raise IOError(
            f"Sorry, weight array has shape {wgt.shape} which is not compatible "
            f"with data of shape {fld1.shape}"
        )
    check = [len(wgt) != s for s in fld1.shape]
    dimsize = fld1.shape[
        np.argwhere(check).item()
    ]  # want to get the dimension length for the dim that does not match the size of wgt
    warray = np.tile(
        wgt, (dimsize, 1)
    ).transpose()  # May need more logic to ensure shape is correct.
    warray = warray / np.sum(warray)  # normalize
    wmse = np.sum(warray * (fld1 - fld2) ** 2)
    return np.sqrt(wmse).item()


def coslat_average(darray, lat1, lat2):
    """
    Calculate the weighted average for an [:,lat] array over the region
    lat1 to lat2
    """

    # flip latitudes if they are decreasing
    if darray.lat[0] > darray.lat[darray.lat.size - 1]:
        print("flipping latitudes")
        darray = darray.sortby("lat")

    region = darray.sel(lat=slice(lat1, lat2))
    weights = np.cos(np.deg2rad(region.lat))
    regionw = region.weighted(weights)
    regionm = regionw.mean("lat")

    return regionm


#######
# Time-weighted averaging


def annual_mean(data, whole_years=False, time_name="time"):
    """Calculate annual averages from monthly time series data.

    Parameters
    ----------
    data : xr.DataArray or xr.Dataset
        monthly data values with temporal dimension
    whole_years : bool, optional
        whether to restrict endpoints of the average to
        start at first January and end at last December
    time_name : str, optional
        name of the time dimension, defaults to `time`

    Returns
    -------
    result : xr.DataArray or xr.Dataset
        `data` reduced to annual averages

    Notes
    -----
    This function assumes monthly data, and weights the average by the
    number of days in each month.

    `result` includes an attribute that reports the date range used for the average.
    """
    assert (
        time_name in data.coords
    ), f"Did not find the expected time coordinate '{time_name}' in the data"
    if whole_years:
        first_january = np.argwhere((data.time.dt.month == 1).values)[0].item()
        last_december = np.argwhere((data.time.dt.month == 12).values)[-1].item()
        data_to_avg = data.isel(
            time=slice(first_january, last_december + 1)
        )  # PLUS 1 BECAUSE SLICE DOES NOT INCLUDE END POINT
    else:
        data_to_avg = data
    date_range_string = f"{data_to_avg['time'][0]} -- {data_to_avg['time'][-1]}"

    # this provides the normalized monthly weights in each year
    # -- do it for each year to allow for non-standard calendars (360-day)
    # -- and also to provision for data with leap years
    days_gb = data_to_avg.time.dt.daysinmonth.groupby("time.year").map(
        lambda x: x / x.sum()
    )
    # weighted average with normalized weights: <x> = SUM x_i * w_i  (implied division by SUM w_i)
    result = (data_to_avg * days_gb).groupby("time.year").sum(dim="time")
    result.attrs["averaging_period"] = date_range_string
    result.attrs["units"] = data.attrs.get("units", None)
    return result


def seasonal_mean(data, season=None, is_climo=None):
    """Calculates the time-weighted seasonal average (or average over all time).

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        data to be averaged
    season : str, optional
        the season to extract from `data`
        If season is `ANN` or None, average all available time.
    is_climo : bool, optional
        If True, expects data to have time or month dimenion of size 12.
        If False, then 'time' must be a coordinate,
        and the `time.dt.days_in_month` attribute must be available.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        the average of `data` in season `season`

    Notes
    -----
    If the data is a climatology, the code will make an attempt to understand the time or month
    dimension, but will assume that it is ordered from January to December.
    If the data is a climatology and is just a numpy array with one dimension that is size 12,
    it will assume that dimension is time running from January to December.
    """
    if season is not None:
        assert season in [
            "ANN",
            "DJF",
            "JJA",
            "MAM",
            "SON",
        ], f"Unrecognized season string provided: '{season}'"
    elif season is None:
        season = "ANN"

    unstruct = False
    uxgrid = None
    if hasattr(data, "uxgrid") and data.uxgrid is not None:
        unstruct = True
        uxgrid = data.uxgrid

    if (
        isinstance(data, (xr.DataArray, xr.Dataset))
        and "time" in data.coords
        and "time" not in data.dims
    ):
        # Time-invariant field: a scalar time coordinate, which is what is left
        # after squeeze() collapses the length-1 time dimension of a
        # single-timestamp file (e.g. a land-sea mask). Every season is the same
        # field, so there is nothing to average, and .sel(time=...) below would
        # fail with "no index found for coordinate 'time'".
        return data.drop_vars("time")

    try:
        # Check for a decoded time dimension (the value itself is not needed):
        _ = data.time.dt.days_in_month
    except (AttributeError, TypeError) as err:
        # do our best to determine the temporal dimension and assign weights
        if not is_climo:
            raise ValueError(
                "Non-climo file provided, but without a decoded time dimension."
            ) from err
        # CLIMO file: try to determine which dimension is month
        has_time = False
        if isinstance(data, xr.DataArray):
            has_time = "time" in data.dims
            if not has_time:
                if "month" in data.dims:
                    data = data.rename({"month": "time"})
                    has_time = True
        if not has_time:
            # this might happen if a pure numpy array gets passed in
            # --> assumes ordered January to December.
            assert (12 in data.shape) and (data.shape.count(12) == 1), (
                f"Sorry, {data.shape.count(12)} dimensions have size 12, making "
                "determination of which dimension is month ambiguous. Please "
                "provide a `time` or `month` dimension."
            )
            time_dim_num = data.shape.index(12)
            fakedims = [f"dim{n}" for n in range(len(data.shape))]
            fakedims[time_dim_num] = "time"
            data = xr.DataArray(data, dims=fakedims, attrs=data.attrs)
        timefix = pd.date_range(
            start="1/1/1999", end="12/1/1999", freq="MS"
        )  # generic time coordinate from a non-leap-year
        data = data.assign_coords({"time": timefix})
    # End try/except

    data = data.sel(
        time=data.time.dt.month.isin(seasons[season])
    )  # directly take the months we want based on season kwarg
    weighted_mean = data.weighted(data.time.dt.daysinmonth).mean(
        dim="time", keep_attrs=True
    )

    # Only wrap if the input had uxgrid
    if unstruct:
        weighted_mean = ux.UxDataArray(
            weighted_mean, uxgrid=uxgrid, attrs=weighted_mean.attrs
        )
    return weighted_mean


#######


def array_diff(a, b, percent=False, fill_nan=None, min_frac=PCT_MIN_BASE_FRAC):
    """
    Compute difference or percent difference between two data arrays

    Both unstructured UxDataArrays while preserving uxgrid and structure and xarray DataArrays

    Parameters
    ----------
    a, b : UxDataArray/DataArray
        Input arrays (must have same shape/grid)
    percent : bool, optional
        If True, compute percent difference
    fill_nan : float or None
        If set, replace NaNs with this value
    min_frac : float, optional
        Percent difference only: the result is NaN where |b| is below min_frac
        times the area-mean |b|, or where it is not finite (see `pct_change`)

    Returns
    -------
    UxDataArray
        Result with same uxgrid as input
    or
    DataArray
    """

    if a.shape != b.shape:
        raise ValueError("Input arrays must have same shape")

    if hasattr(a, "uxgrid") and a.uxgrid is None:
        raise ValueError(
            "Input appears to be on an unstructured grid but is missing the uxgrid coordinate"
        )

    if percent:
        vals = pct_change(a, b, min_frac=min_frac).values
    else:
        vals = a.values - b.values

    if fill_nan is not None:
        vals = np.where(np.isfinite(vals), vals, fill_nan)

    out = a.copy(deep=True)
    out.values = vals

    if percent:
        out.attrs = dict(a.attrs)
        out.attrs["long_name"] = f"Percent difference ({a.name})"
        out.attrs["units"] = "%"

    return out


def seasonal_diffs(test_data, ref_data, season):
    """Seasonal means of two climatologies, their difference and percent difference.

    Parameters
    ----------
    test_data : xarray.DataArray
        test case climatology, with 12 months on a ``time`` or ``month`` dimension
    ref_data : xarray.DataArray
        reference (baseline or observations) climatology, same layout as `test_data`
    season : str
        season to average, one of ANN, DJF, JJA, MAM, SON

    Returns
    -------
    test_season : xarray.DataArray
        month-length weighted seasonal mean of `test_data`
    ref_season : xarray.DataArray
        month-length weighted seasonal mean of `ref_data`
    diff_season : xarray.DataArray
        ``test_season - ref_season``, with the units of `test_data` when it has any
    pct_season : xarray.DataArray
        ``100 * diff_season / abs(ref_season)``, in units of ``%``

    Notes
    -----
    Points where the percent difference cannot be computed -- masked or
    missing in either field, or a reference value of zero -- are left
    missing (NaN), so that they plot as blank rather than as 0%.
    """
    test_season = seasonal_mean(test_data, season=season, is_climo=True)
    ref_season = seasonal_mean(ref_data, season=season, is_climo=True)

    diff_season = test_season - ref_season
    # Some CAM fields (e.g. AODVISdn) are written with no units at all.
    if "units" in test_season.attrs:
        diff_season.attrs["units"] = test_season.attrs["units"]

    pct_season = diff_season / np.abs(ref_season) * 100.0
    # Dividing by a zero reference gives +/-inf; treat it like a masked point.
    pct_season = pct_season.where(np.isfinite(pct_season))
    pct_season.attrs["units"] = "%"

    return test_season, ref_season, diff_season, pct_season


#######


# Polar Plot functions


def domain_stats(data, domain, unstructured=False):
    """Provides statistics in specified region.

    Parameters
    ----------
    data : xarray.DataArray
        data values on a 2-D `lat` by `lon` grid (no time or level dimension)
    domain : list or tuple or numpy.ndarray
        the domain specification as:
        [west_longitude, east_longitude, south_latitude, north_latitude]
        Longitudes can be given in either -180 to 180 or 0 to 360, whichever
        the data uses.  If west is greater than east the region crosses
        the 0/360 line, and a span of 360 degrees or more is the whole circle.
    unstructured : bool, optional
        if True, `data` is a uxarray UxDataArray on an unstructured grid
        (`n_face` dimension); the region is selected by latitude only and the
        mean is weighted by the grid face areas.

    Returns
    -------
    x_region_mean : float
        the regional area-weighted average
    x_region_max : float
        the maximum value in the region
    x_region_min : float
        the minimum value in the region

    Notes
    -----
    The average is `spatial_average`, so it uses `cos(lat)` weights.
    The region is picked with a mask, so latitude can run in either order.

    See Also
    --------
    spatial_average

    """
    if not unstructured:
        west, east, south, north = domain
        # Compare longitudes on a common 0-360 basis, so that the data and the
        # domain do not have to use the same convention:
        lon = data["lon"] % 360
        if east - west >= 360:
            lon_mask = xr.ones_like(lon, dtype=bool)
        elif (west % 360) <= (east % 360):
            lon_mask = (lon >= west % 360) & (lon <= east % 360)
        else:
            lon_mask = (lon >= west % 360) | (lon <= east % 360)
        lat_mask = (data["lat"] >= south) & (data["lat"] <= north)
        x_region = data.where(lon_mask & lat_mask, drop=True)
        x_region_mean = spatial_average(x_region).item()
    else:
        lon = data.uxgrid.face_lon.values
        lat = data.uxgrid.face_lat.values

        _, _, lat_min, lat_max = domain

        mask = (lat >= lat_min) & (lat <= lat_max)

        indices = np.where(mask)[0]

        x_region = data.isel(n_face=indices)
        weights = x_region.uxgrid.face_areas.values
        # Missing faces (ocean, for land output) carry no weight, as in the
        # lat/lon average; otherwise one NaN makes the mean NaN:
        values = np.asarray(x_region.values, dtype=float)
        valid = np.isfinite(values)
        if valid.any():
            x_region_mean = (values[valid] * weights[valid]).sum() / weights[
                valid
            ].sum()
        else:
            x_region_mean = np.nan
    x_region_min = x_region.min().item()
    x_region_max = x_region.max().item()
    return x_region_mean, x_region_max, x_region_min


def nearest_cells(cell_lat, cell_lon, grid_lat, grid_lon):
    """Index of the nearest cell of a lat/lon grid to each of a set of points.

    Parameters
    ----------
    cell_lat, cell_lon : array-like
        the points (e.g. native-grid cell centres), 1-D, in degrees
    grid_lat, grid_lon : array-like
        the lat/lon grid's 1-D coordinates, in degrees; longitudes may use
        either 0-360 or -180-180, whatever the points use

    Returns
    -------
    tuple of numpy.ndarray
        ``(ilat, ilon)``: for each point, the index along `grid_lat` and
        along `grid_lon` of the nearest grid cell (longitude is periodic)

    Notes
    -----
    Nearest neighbour, coordinate by coordinate: for a regular or Gaussian
    grid that is the grid cell the point falls in, which is all a mask
    lookup (see :func:`overlap_stats`) needs.
    """
    cell_lat = np.asarray(cell_lat, dtype=float).ravel()
    cell_lon = np.asarray(cell_lon, dtype=float).ravel()
    grid_lat = np.asarray(grid_lat, dtype=float)
    grid_lon = np.asarray(grid_lon, dtype=float)
    ilat = np.abs(cell_lat[:, None] - grid_lat[None, :]).argmin(axis=1)
    # Longitude differences wrapped to [-180, 180):
    dlon = (cell_lon[:, None] - grid_lon[None, :] + 180.0) % 360.0 - 180.0
    ilon = np.abs(dlon).argmin(axis=1)
    return ilat, ilon


def overlap_stats(values, weights, keep=None):
    """Area-weighted mean, maximum and minimum over the cells kept.

    The numbers in the header of a test or reference map, taken over the
    cells where both fields have data (see :func:`overlap_mask`), so that the
    two panels' means are over the same area.

    Parameters
    ----------
    values : array-like
        the field, any shape
    weights : array-like
        area weights that broadcast against `values` (cos(lat), or a native
        grid's cell areas)
    keep : array-like of bool, optional
        the cells to use, broadcasting against `values`; by default every cell
        with data

    Returns
    -------
    tuple of float
        ``(mean, max, min)``; NaNs when no cell is kept
    """
    vals = np.asarray(values, dtype=float)
    wgt = np.broadcast_to(np.asarray(weights, dtype=float), vals.shape)
    use = np.isfinite(vals) & np.isfinite(wgt)
    if keep is not None:
        use &= np.broadcast_to(np.asarray(keep, dtype=bool), vals.shape)
    if not use.any() or wgt[use].sum() == 0:
        return np.nan, np.nan, np.nan
    mean = float((vals[use] * wgt[use]).sum() / wgt[use].sum())
    return mean, float(vals[use].max()), float(vals[use].min())


def overlap_mask(test, ref):
    """Where both of two lat/lon fields have data.

    Parameters
    ----------
    test, ref : xarray.DataArray
        the test and reference fields on the same lat/lon grid, as plotted

    Returns
    -------
    xarray.DataArray
        bool, on the fields' common (lat, lon) coordinates
    """
    test, ref = xr.align(test, ref, join="inner")
    return np.isfinite(test) & np.isfinite(ref)


#
#  -- vertical interpolation code --
#


def pres_from_hybrid(psfc, hya, hyb, p0=100000.0):
    """Calculates pressure field

    pressure derived with the formula:
    ```p = a(k)*p0 + b(k)*ps```

    Parameters
    ----------
    psfc
        surface pressure
    hya, hyb
        hybrid-sigma A and B coefficients
    p0 : optional
        reference pressure, defaults to 100000 Pa

    Returns
    -------
    pressure, size is same as `psfc` with `len(hya)` levels
    """
    return hya * p0 + hyb * psfc


#####


def vert_remap(x_mdl, p_mdl, plev):
    """Apply simple 1-d interpolation to a field

    Parameters
    ----------
    x_mdl : xarray.DataArray or numpy.ndarray
        input data
    p_mdl : xarray.DataArray or numpy.ndarray
        pressure field, same shape as `x_mdl`
    plev : xarray.DataArray or numpy.ndarray
        the new pressures

    Returns
    -------
    output
        `x_mdl` interpolated to `plev`

    Notes
    -----
    Interpolation done in log pressure
    """

    # Determine array shape of output array:
    out_shape = (plev.shape[0], x_mdl.shape[1])

    # Initialize interpolated output numpy array:
    output = np.full(out_shape, np.nan)

    # Perform 1-D interpolation in log-space:
    for i in range(out_shape[1]):
        output[:, i] = np.interp(np.log(plev), np.log(p_mdl[:, i]), x_mdl[:, i])
    # End for

    # Return interpolated output:
    return output


#####


# "P0" is kept to match the CAM variable name, and callers pass it by keyword:
# pylint: disable-next=too-many-positional-arguments
def lev_to_plev(
    data,
    ps,
    hyam,
    hybm,
    P0=100000.0,  # pylint: disable=invalid-name
    new_levels=None,
    convert_to_mb=False,
):
    """Interpolate model hybrid levels to specified pressure levels.

    Parameters
    ----------
    data : xarray.DataArray
    ps :
        surface pressure
    hyam, hybm :
        hybrid-sigma A and B coefficients
    P0 : float, optional
        reference pressure, defaults to 100000 Pa
    new_levels : numpy.ndarray, optional
        1-D array containing pressure levels in Pascals (Pa).
        If not specified, then the levels will be set
        to the GeoCAT defaults, which are (in hPa):
        `1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50,
        30, 20, 10, 7, 5, 3, 2, 1`
    convert_to_mb : bool, optional
        If True, then vertical (lev) dimension will have
        values of mb/hPa, otherwise the units are Pa.

    Returns
    -------
    data_interp_rename
        data interpolated to new pressure levels

    Notes
    -----
    The function `interp_hybrid_to_pressure` used here is dask-enabled,
    and so can potentially be sped-up via the use of a DASK cluster.
    """

    # Temporary print statement to notify users to ignore warning messages.
    # This should be replaced by a debug-log stdout filter at some point:
    print("Please ignore the interpolation warnings that follow!")

    # Apply GeoCAT hybrid->pressure interpolation:
    if new_levels is not None:
        data_interp = gcomp.interpolation.interp_hybrid_to_pressure(
            data, ps, hyam, hybm, p0=P0, new_levels=new_levels
        )
    else:
        data_interp = gcomp.interpolation.interp_hybrid_to_pressure(
            data, ps, hyam, hybm, p0=P0
        )

    # data_interp may contain a dask array, which can cause
    # trouble downstream with numpy functions, so call compute() here.
    if hasattr(data_interp, "compute"):
        data_interp = data_interp.compute()

    # Rename vertical dimension back to "lev" in order to work with
    # the ADF plotting functions:
    data_interp_rename = data_interp.rename({"plev": "lev"})
    attrs = data_interp_rename.attrs.copy()
    lev_orig = data_interp_rename["lev"]
    lev_orig_attrs = lev_orig.attrs.copy()

    # Convert vertical dimension to mb/hPa, if requested:
    if convert_to_mb:
        lev_new = lev_orig / 100.0
        lev_new.attrs = lev_orig_attrs
        lev_new.name = "lev"
        lev_new.attrs["units"] = "hPa"
        lev_new.attrs["history"] = (
            "converted to hPa by dividing by 100 in adf_utils.lev_to_plev"
        )
        data_interp_rename["lev"] = lev_new
        data_interp_rename.attrs = attrs
    else:
        data_interp_rename.attrs["units"] = "Pa"
        data_interp_rename.attrs["history"] = (
            "Interpolated using GeoCAT, assume units of Pa in adf_utils.lev_to_plev"
        )

    return data_interp_rename


#####


def pmid_to_plev(data, pmid, new_levels=None, convert_to_mb=False):
    """Interpolate data from hybrid-sigma levels to isobaric levels.

    Parameters
    ----------
    data : xarray.DataArray
        field with a 'lev' coordinate
    pmid : xarray.DataArray
        the pressure field (Pa), same shape as `data`
    new_levels : optional
        the output pressure levels (Pa), defaults to standard levels
    convert_to_mb : bool, optional
        flag to convert output to mb (i.e., hPa), defaults to False

    Returns
    -------
    output : xarray.DataArray
        `data` interpolated onto `new_levels`
    """

    # determine pressure levels to interpolate to:
    if new_levels is None:
        pnew = 100.0 * np.array(
            [
                1000,
                925,
                850,
                700,
                500,
                400,
                300,
                250,
                200,
                150,
                100,
                70,
                50,
                30,
                20,
                10,
                7,
                5,
                3,
                2,
                1,
            ]
        )  # mandatory levels, converted to Pa
    else:
        pnew = new_levels
    # End if

    # save name of DataArray:
    data_name = data.name

    # reshape data and pressure assuming "lev" is the name of the coordinate
    zdims = [i for i in data.dims if i != "lev"]
    dstack = data.stack(z=zdims)
    pstack = pmid.stack(z=zdims)
    output = vert_remap(dstack.values, pstack.values, pnew)
    output = xr.DataArray(
        output,
        name=data_name,
        dims=("lev", "z"),
        coords={"lev": pnew, "z": pstack["z"]},
    )
    output = output.unstack()

    # convert vertical dimension to mb/hPa, if requested:
    if convert_to_mb:
        output["lev"] = output["lev"] / 100.0
    # End if

    # Return interpolated output:
    return output


def plev_to_plev(data, new_levels=None, convert_to_mb=False):
    """Interpolate data from isobaric levels to new isobaric levels.

    Parameters
    ----------
    data : xarray.DataArray
        field with a vertical pressure coordinate (e.g., 'lev', 'plev', 'pressure')
    new_levels : optional
        the output pressure levels (Pa), defaults to standard levels
    convert_to_mb : bool, optional
        flag to convert output to mb (i.e., hPa), defaults to False

    Returns
    -------
    output : xarray.DataArray
        `data` interpolated onto `new_levels`
    """

    # Try to identify the vertical coordinate name
    vert_coord_names = ["lev", "plev", "pressure"]
    vert_coord = None
    for name in vert_coord_names:
        if name in data.dims:
            vert_coord = name
            break

    if vert_coord is None:
        raise AdfError(
            f"plev_to_plev: Could not find a vertical coordinate in {vert_coord_names}."
        )

    # determine pressure levels to interpolate to:
    if new_levels is None:
        pnew = 100.0 * np.array(
            [
                1000,
                925,
                850,
                700,
                500,
                400,
                300,
                250,
                200,
                150,
                100,
                70,
                50,
                30,
                20,
                10,
                7,
                5,
                3,
                2,
                1,
            ]
        )  # mandatory levels, converted to Pa
    else:
        pnew = new_levels
    # End if

    # save name of DataArray:
    data_name = data.name

    # vert_remap uses np.interp, which needs the source pressures increasing:
    if data[vert_coord][0] > data[vert_coord][-1]:
        data = data.isel({vert_coord: slice(None, None, -1)})

    # Create a pressure field that matches the data shape
    p_mdl = data[vert_coord] * xr.ones_like(data)

    # reshape data and pressure
    zdims = [i for i in data.dims if i != vert_coord]
    dstack = data.stack(z=zdims)
    pstack = p_mdl.stack(z=zdims)

    # Need to transpose to (vert_coord, z)
    dstack = dstack.transpose(vert_coord, "z")
    pstack = pstack.transpose(vert_coord, "z")

    output = vert_remap(dstack.values, pstack.values, pnew)
    output = xr.DataArray(
        output,
        name=data_name,
        dims=("lev", "z"),
        coords={"lev": pnew, "z": pstack["z"]},
    )
    output = output.unstack()

    # convert vertical dimension to mb/hPa, if requested:
    if convert_to_mb:
        ## DEAL WITH METADATA BETTER HERE
        output["lev"] = output["lev"] / 100.0
    # End if

    # Return interpolated output:
    return output


def create_clean_grid(da):
    """
    Creates a minimal, CF-compliant xarray Dataset for xesmf from a DataArray.
    Used by both the regridder and the Taylor diagram's derived variables.
    """
    if isinstance(da, xr.DataArray):
        # name it if it isn't: only the coordinates are used below, but
        # to_dataset() refuses an unnamed DataArray
        ds = da.to_dataset(name=da.name or "field")
    else:
        ds = da

    # Extract raw values
    lat_centers = ds.lat.values.astype(np.float64)
    lon_centers = ds.lon.values.astype(np.float64)

    if np.any(np.isnan(lat_centers)) or np.any(np.isinf(lat_centers)):
        warnings.warn("\t    WARNING: Found NaNs or Infs in latitude centers!")
        lat_centers = np.nan_to_num(lat_centers, nan=0.0, posinf=90.0, neginf=-90.0)

    # NOTE: do NOT nudge the centers off the poles. These become the output
    # coordinate, and a target grid at -89.999999 instead of -90 will not align
    # with the reference in xarray arithmetic, silently dropping both polar rows
    # from every difference field.

    # Build basic Dataset
    clean_ds = xr.Dataset(
        coords={
            "lat": (
                ["lat"],
                lat_centers,
                {"units": "degrees_north", "standard_name": "latitude"},
            ),
            "lon": (
                ["lon"],
                lon_centers,
                {"units": "degrees_east", "standard_name": "longitude"},
            ),
        }
    )

    # Add Bounds as vertices if they exist
    # Check for various possible bounds names
    lat_bnds_names = ["lat_bnds", "lat_bounds", "latitude_bnds", "latitude_bounds"]
    lon_bnds_names = ["lon_bnds", "lon_bounds", "longitude_bnds", "longitude_bounds"]

    lat_bnds = None
    lon_bnds = None

    for name in lat_bnds_names:
        if name in ds:
            lat_bnds = ds[name]
            break

    for name in lon_bnds_names:
        if name in ds:
            lon_bnds = ds[name]
            break

    if lat_bnds is not None and lon_bnds is not None:
        # Bounds copied from history files can carry a time dimension, e.g.
        # lat_bnds(time, lat, nbnd).  They are the same at every step, so keep
        # the first entry of any extra dimension to get back to (lat, nbnd):
        lat_bnds = lat_bnds.isel(
            {d: 0 for d in lat_bnds.dims if d not in ("lat", lat_bnds.dims[-1])}
        )
        lon_bnds = lon_bnds.isel(
            {d: 0 for d in lon_bnds.dims if d not in ("lon", lon_bnds.dims[-1])}
        )
        lat_v = np.append(lat_bnds.values[:, 0], lat_bnds.values[-1, 1])
        lon_v = np.append(lon_bnds.values[:, 0], lon_bnds.values[-1, 1])
    else:
        # CAM history/climo files carry no bounds, but conservative regridding needs
        # them, so infer cell edges as the midpoints between centers:
        lat_v = _edges_from_centers(lat_centers)
        lon_v = _edges_from_centers(lon_centers)

    # Cell edges may be extrapolated past the poles; clamp them to the valid range.
    # This is the bounds array, not the centers, so it does not affect the output grid.
    lat_v = np.clip(lat_v, -90.0, 90.0).astype(np.float64)

    # xesmf looks for 'lat_b' and 'lon_b' in the dataset for conservative regridding
    clean_ds["lat_b"] = (["lat_f"], lat_v, {"units": "degrees_north"})
    clean_ds["lon_b"] = (["lon_f"], lon_v.astype(np.float64), {"units": "degrees_east"})
    return clean_ds


def _edges_from_centers(centers):
    """Cell edges midway between centers, with the outer two extrapolated."""
    mids = (centers[:-1] + centers[1:]) / 2.0
    return np.concatenate(
        [[2 * centers[0] - mids[0]], mids, [2 * centers[-1] - mids[-1]]]
    )


def validate_dims(fld, list_of_dims):
    """Check if specified dimensions are in a DataArray.

    Parameters
    ----------
    fld : xarray.DataArray
        field to check for named dimensions
    list_of_dims : list
        list of strings that specifiy the dimensions to check for

    Returns
    -------
    dict
        dict with keys that are "has_{x}" where x is the name from
        `list_of_dims` and values that are boolean

    """
    if not isinstance(list_of_dims, list):
        list_of_dims = list(list_of_dims)
    return {"_".join(["has", f"{v}"]): (v in fld.dims) for v in list_of_dims}


def lat_lon_validate_dims(fld):
    """Check if input field has lat and lon.

    Parameters
    ----------
    fld : xarray.DataArray
        data with named dimensions

    Returns
    -------
    bool
        True if lat and lon are both dimensions, False otherwise.

    See Also
    --------
    validate_dims
    """
    # note: we can only handle variables that reduce to (lat,lon)
    if len(fld.dims) > 3:
        return False
    validate = validate_dims(fld, ["lat", "lon"])
    return all(validate.values())


def zm_validate_dims(fld):
    """Check for dimensions for zonal average.

    Looks for dimensions called 'lev' and 'lat'.


    Parameters
    ----------
    fld : xarray.DataArray
        field to check for lat and/or lev dimensions
    Returns
    -------
    tuple
        (has_lat, has_lev) each are bool
    None
        If 'lat' is not in dimensions, returns None.
    """
    # note: we can only handle variables that reduce to (lev, lat) or (lat,)
    if len(fld.dims) > 4:
        print(f"Sorry, too many dimensions: {fld.dims}")
        return None
    validate = validate_dims(fld, ["lev", "lat"])
    has_lev, has_lat = validate["has_lev"], validate["has_lat"]
    return has_lat, has_lev


def zonal_mean_xr(fld):
    """Average over all dimensions except `lev` and `lat`."""
    if isinstance(fld, xr.DataArray):
        d = fld.dims
        davgovr = [dim for dim in d if dim not in ("lev", "lat")]
    else:
        raise IOError("zonal_mean_xr requires Xarray DataArray input.")
    fld = fld.mean(dim=davgovr, keep_attrs=True)
    return fld


# Gridding/Regridding


# =========================
# Helpers
# =========================


def check_unstructured(ds, case, ts_dir):
    """
    Check if a dataset is unstructured based on its dimensions.
    """
    if ("lat" not in ds.dims) and ("lon" not in ds.dims):
        if "ncol" in ds.dims:
            print(
                f"\t    INFO: Looks like case '{case}' is unstructured, eh? -> {ts_dir}"
            )
            return True
    return False


def save_to_nc(ds, outname):
    # An encoding given to to_netcdf replaces the variable's own, so keep any
    # time units it had (see adf_diag.save_to_nc):
    def _enc(name):
        kept = {
            key: val
            for key, val in ds[name].encoding.items()
            if key in ("units", "calendar")
        }
        return {"_FillValue": None, **kept}

    enc = {v: _enc(v) for v in ds.data_vars}
    enc.update({c: _enc(c) for c in ds.coords})
    ds.to_netcdf(outname, format="NETCDF4", encoding=enc)


def ensure_latlon(ds, src_grid_file):

    if "lat" in ds and "lon" in ds:
        return ds

    # print("Adding lat/lon from grid file")

    grid = xr.open_dataset(src_grid_file)
    # print("grid ncol:", grid.dims.get("ncol"))
    # print("data ncol:", ds.dims.get("ncol"))

    return ds.assign_coords(
        {
            "lat": ("ncol", grid["lat"].values),
            "lon": ("ncol", grid["lon"].values),
        }
    )


# Gridding Unstructured to Lat/Lon
# Regrids unstructured SE grid to regular lat-lon
# Shamelessly borrowed from @maritsandstad with NorESM who deserves credit for this work
# https://github.com/NorESMhub/xesmf_clm_fates_diagnostic/blob/main/src/xesmf_clm_fates_diagnostic/plotting_methods.py


def make_se_regridder(weight_file, s_data, d_data, method="coservative"):
    """An xESMF regridder that applies a native-grid weights file.

    Parameters
    ----------
    weight_file : str or pathlib.Path
        ESMF/ncremap weights file from the native grid to the lat/lon grid.
    s_data, d_data : xarray.DataArray or None
        Source and destination masks (land fraction and land mask for CLM);
        None for no mask.
    method : str, optional
        How xESMF applies the weights: "coservative" (sic, see
        :func:`grid_to_latlon`) or "bilinear".

    Returns
    -------
    xesmf.Regridder
    """
    weights = xr.open_dataset(weight_file)
    in_shape = weights.src_grid_dims.load().data

    # Since xESMF expects 2D vars, we'll insert a dummy dimension of size-1
    if len(in_shape) == 1:
        in_shape = [1, in_shape.item()]

    # output variable shape
    out_shape = weights.dst_grid_dims.load().data.tolist()[::-1]

    dummy_in = xr.Dataset(
        {
            "lat": ("lat", np.empty((in_shape[0],))),
            "lon": ("lon", np.empty((in_shape[1],))),
        }
    )
    dummy_out = xr.Dataset(
        {
            "lat": ("lat", weights.yc_b.data.reshape(out_shape)[:, 0]),
            "lon": ("lon", weights.xc_b.data.reshape(out_shape)[0, :]),
        }
    )

    # Hard code masks for now, not sure this does anything?
    if isinstance(s_data, xr.DataArray):
        s_mask = xr.DataArray(
            s_data.data.reshape(in_shape[0], in_shape[1]), dims=("lat", "lon")
        )
        dummy_in["mask"] = s_mask
    if isinstance(d_data, xr.DataArray):
        d_mask = xr.DataArray(d_data.values, dims=("lat", "lon"))
        dummy_out["mask"] = d_mask

    # do source and destination grids need masks here?  See the xesmf docs:
    # https://xesmf.readthedocs.io/en/stable/notebooks/Masking.html
    regridder = xesmf.Regridder(
        dummy_in,
        dummy_out,
        weights=weight_file,
        # results seem insensitive to this method choice
        # choices are coservative_normed, coservative, and bilinear
        method=method,
        reuse_weights=True,
        periodic=True,
    )
    return regridder


def regrid_se_data_bilinear(regridder, data_to_regrid, comp_grid):
    """Regrid native-grid data along `comp_grid` with a bilinear regridder, skipping NaNs."""
    updated = (
        data_to_regrid.copy().transpose(..., comp_grid).expand_dims("dummy", axis=-2)
    )
    regridded = regridder(
        updated.rename({"dummy": "lat", comp_grid: "lon"}),
        skipna=True,
        na_thres=1,
    )
    return regridded


def regrid_se_data_conservative(regridder, data_to_regrid, comp_grid):
    """Regrid native-grid data along `comp_grid` with a conservative regridder."""
    updated = (
        data_to_regrid.copy().transpose(..., comp_grid).expand_dims("dummy", axis=-2)
    )
    regridded = regridder(updated.rename({"dummy": "lat", comp_grid: "lon"}))
    return regridded


def regrid_atm_se_data_bilinear(regridder, data_to_regrid, comp_grid="ncol"):
    """Regrid CAM native-grid data (a Dataset or DataArray with `comp_grid`), bilinearly."""
    if isinstance(data_to_regrid, xr.Dataset):
        vars_with_ncol = [
            name
            for name in data_to_regrid.variables
            if comp_grid in data_to_regrid[name].dims
        ]
        updated = data_to_regrid.copy().update(
            data_to_regrid[vars_with_ncol]
            .transpose(..., comp_grid)
            .expand_dims("dummy", axis=-2)
        )
    elif isinstance(data_to_regrid, xr.DataArray):
        updated = data_to_regrid.transpose(..., comp_grid).expand_dims("dummy", axis=-2)
    else:
        raise ValueError(
            f"Something is wrong because the data to regrid isn't xarray: {type(data_to_regrid)}"
        )
    regridded = regridder(updated)
    return regridded


def regrid_atm_se_data_conservative(regridder, data_to_regrid, comp_grid="ncol"):
    """Regrid CAM native-grid data (a Dataset or DataArray with `comp_grid`), conservatively."""
    if isinstance(data_to_regrid, xr.Dataset):
        vars_with_ncol = [
            name
            for name in data_to_regrid.variables
            if comp_grid in data_to_regrid[name].dims
        ]
        updated = data_to_regrid.copy().update(
            data_to_regrid[vars_with_ncol]
            .transpose(..., comp_grid)
            .expand_dims("dummy", axis=-2)
        )
    elif isinstance(data_to_regrid, xr.DataArray):
        updated = data_to_regrid.transpose(..., comp_grid).expand_dims("dummy", axis=-2)
    else:
        raise ValueError(
            f"Something is wrong because the data to regrid isn't xarray: {type(data_to_regrid)}"
        )
    regridded = regridder(updated, skipna=True, na_thres=1)
    return regridded


def gridded_ts_name(native_file):
    """The "gridded" copy the ADF makes of a native-grid time series file.

    Parameters
    ----------
    native_file : str or pathlib.Path
        A native-grid time series file.

    Returns
    -------
    pathlib.Path
        ``<its directory>/gridded/<its name>_gridded.nc``.
    """
    native_file = Path(native_file)
    return (
        native_file.parent / "gridded" / native_file.name.replace(".nc", "_gridded.nc")
    )


def gridding_signature(wgts_file, method, latlon_file, keep_precision):
    """The settings a native time series file is gridded with, as file attributes.

    They are written into each gridded copy, so that a later run can tell
    whether the copy was made the way it would make it now.

    Parameters
    ----------
    wgts_file : str or pathlib.Path or None
        The weights file used for the variable.
    method : str or None
        The regridding method used with it.
    latlon_file : str or pathlib.Path or None
        The CLM land-mask file, if any.
    keep_precision : bool
        Whether the gridded fields keep the native files' precision.

    Returns
    -------
    dict
        Global attribute names and (string) values.
    """
    return {
        "adf_gridding_weights_file": str(wgts_file or ""),
        "adf_gridding_method": str(method or ""),
        "adf_gridding_latlon_file": str(latlon_file or ""),
        "adf_gridding_keep_precision": "true" if keep_precision else "false",
    }


def gridded_copy_problem(native_file, gridded_file, signature):
    """Why a gridded copy cannot stand in for its native time series file.

    Parameters
    ----------
    native_file : str or pathlib.Path
        The native-grid time series file.
    gridded_file : str or pathlib.Path
        Its gridded copy (see :func:`gridded_ts_name`).
    signature : dict
        The settings the copy should have been made with
        (see :func:`gridding_signature`).

    Returns
    -------
    str or None
        A short reason, or ``None`` when the copy is up to date: it exists, is
        not older than the native file, and records the same settings.
    """
    gridded_file = Path(gridded_file)
    if not gridded_file.is_file():
        return "it has no gridded copy"
    # End if
    if gridded_file.stat().st_mtime < Path(native_file).stat().st_mtime:
        return "its gridded copy is older than the native file"
    # End if
    try:
        with xr.open_dataset(gridded_file, decode_times=False) as gridded_ds:
            attrs = dict(gridded_ds.attrs)
    except (OSError, ValueError) as err:
        return f"its gridded copy cannot be read ({err})"
    # End try
    problem = gridding_signature_problem(attrs, signature)
    return f"its gridded copy {problem}" if problem else None


def gridding_signature_problem(attrs, signature):
    """How a file's recorded gridding settings differ from `signature`.

    Parameters
    ----------
    attrs : dict
        The file's global attributes.
    signature : dict
        The settings it should have been gridded with
        (see :func:`gridding_signature`).

    Returns
    -------
    str or None
        e.g. "was made with another weights file ('a.nc', now 'b.nc')", or
        ``None`` when every setting matches.
    """
    for key, wanted in signature.items():
        found = attrs.get(key)
        if found is None:
            return "does not record how it was gridded"
        # End if
        if str(found) != wanted:
            setting = key.replace("adf_gridding_", "").replace("_", " ")
            return f"was made with another {setting} ('{found}', now '{wanted}')"
        # End if
    # End for
    return None


def grid_to_latlon(  # pylint: disable=too-many-positional-arguments
    model_dataset,
    var_name,
    wgt_file,
    method=None,
    comp="atm",
    latlon_file=None,
    *,
    keep_dtype=False,
):
    """Grid native-grid data (CAM ``ncol`` or CLM ``lndgrid``) to lat/lon with a weights file.

    Parameters
    ----------
    model_dataset : xarray.Dataset
        The model data on its native grid.
    var_name : str
        The variable to grid.
    wgt_file : str or pathlib.Path
        ESMF weights file mapping the native grid to the lat/lon grid.
    method : str, optional
        "conservative" (the default) or "bilinear"; should match how the
        weights file was made.
    comp : str, optional
        The model component, "atm" (the default) or "lnd".  Land data is
        weighted by its land fraction while it is gridded.
    latlon_file : str or pathlib.Path, optional
        Land only: a file on the target lat/lon grid holding its "landmask",
        used to mask the gridding and carried over to the result.
    keep_dtype : bool, optional
        Give the gridded fields the precision of the native ones (e.g. 32-bit
        floats), instead of the 64-bit floats xesmf returns.  Halves the size
        of the gridded files of 32-bit model output.  Default False.

    Returns
    -------
    xarray.Dataset
        The data on the lat/lon grid, with every variable that is not on the
        native grid (hyam, hybm, P0, time bounds, ...) carried over, and the
        grid-cell areas as "area".
    """
    land = comp == "lnd"
    comp_grid = "lndgrid" if land else "ncol"

    # The weights file decides the actual algorithm; the method only picks how
    # the regridder is applied.  xesmf demands cell bounds for "conservative",
    # which the dummy grids in make_se_regridder do not have, so the misspelled
    # "coservative" is passed on purpose to get past that check.  Accept the
    # real spelling (and nothing at all) from the config file:
    if method in (None, "conservative", "coservative"):
        method = "coservative"
    elif method != "bilinear":
        raise ValueError(
            f"Unknown regrid method '{method}'; use 'conservative' or 'bilinear'."
        )

    # Work on a copy, so the caller's dataset is not filled in place:
    model_dataset = model_dataset.copy()
    model_dataset[var_name] = model_dataset[var_name].fillna(0)
    da_attrs = model_dataset[var_name].attrs

    # Land: grid the land-fraction-weighted field (divided out again below),
    # masked by the source and, if given, target land masks:
    s_data = None
    d_data = None
    latlon_landmask = None
    if land:
        model_dataset["landfrac"] = model_dataset["landfrac"].fillna(0)
        model_dataset[var_name] = model_dataset[var_name] * model_dataset["landfrac"]
        s_data = model_dataset["landmask"]
        if "time" in s_data.dims:
            s_data = s_data.isel(time=0)
        if latlon_file:
            with xr.open_dataset(latlon_file) as latlon_ds:
                latlon_landmask = latlon_ds["landmask"].load()
            d_data = latlon_landmask
        # End if
    # End if

    # Grid model data to match target grid lat/lon:
    regridder = make_se_regridder(
        weight_file=wgt_file, s_data=s_data, d_data=d_data, method=method
    )

    # Only the fields on the native grid can be regridded; everything else
    # (hyam, hybm, P0, time bounds, ...) is carried over unchanged below:
    native = [v for v in model_dataset.data_vars if comp_grid in model_dataset[v].dims]
    if method == "coservative":
        rgdata = regrid_se_data_conservative(
            regridder, model_dataset[native], comp_grid
        )
    else:
        rgdata = regrid_se_data_bilinear(regridder, model_dataset[native], comp_grid)
    for name, value in model_dataset.variables.items():
        if name not in rgdata.variables and comp_grid not in value.dims:
            rgdata[name] = value
    for dim in ("lev", "ilev"):
        if dim in rgdata.coords and dim in model_dataset.coords:
            rgdata[dim].attrs = model_dataset[dim].attrs
    # The regridders return a new time coordinate without the original's
    # attributes ("bounds") or encoding (units), so it would be written in
    # units of its own while the carried-over time bounds keep the file's;
    # anything that reads the bounds (use_time_bounds_midpoint) then
    # misplaces every step.  Keep the original's:
    if "time" in rgdata.coords and "time" in model_dataset.coords:
        rgdata["time"].attrs = model_dataset["time"].attrs
        rgdata["time"].encoding = model_dataset["time"].encoding
    rgdata.attrs = model_dataset.attrs

    if land:
        landfrac = rgdata["landfrac"]
        if "time" in landfrac.dims:
            landfrac = landfrac.isel(time=0)
        rgdata["landfrac"] = landfrac
        rgdata[var_name] = rgdata[var_name] / landfrac.where(landfrac > 0)
        if latlon_landmask is not None:
            # By position: the file's lat/lon values need not match the
            # weights file's to the last digit, and aligning on them would
            # leave NaNs.
            rgdata["landmask"] = (("lat", "lon"), latlon_landmask.values)
        # End if
    # End if

    # xesmf returns 64-bit floats; optionally go back to the native precision:
    if keep_dtype:
        for name in native:
            if name in rgdata.data_vars:
                native_dtype = model_dataset[name].dtype
                if native_dtype.kind == "f" and rgdata[name].dtype != native_dtype:
                    rgdata[name] = rgdata[name].astype(native_dtype)
                # End if
            # End if
        # End for
    # End if

    # calculate area
    rgdata = calc_area(rgdata)
    rgdata[var_name].attrs = da_attrs

    # Return dataset:
    return rgdata


def latlon_to_mesh(data, mesh, method="bilinear"):
    """Put a lat/lon field onto a native mesh with uxarray's remapping.

    The reverse of `grid_to_latlon`, so that a native-grid case can be
    compared, on its own mesh, with a lat/lon case or observations.  Needs no
    weights file, so it works for any lat/lon grid; the remap is not
    conservative (see `apply_mesh_weights` for one that is).

    Parameters
    ----------
    data : xr.DataArray
        field with "lat" and "lon" dimensions (others, e.g. time, are kept)
    mesh : str, Path or ux.Grid
        the destination mesh (e.g. the case's 'mesh_file')
    method : str, optional
        "bilinear" (the default), "inverse_distance_weighted" or
        "nearest_neighbor"

    Returns
    -------
    ux.UxDataArray
        the field on the mesh's faces ("n_face")
    """
    grid = mesh if isinstance(mesh, ux.Grid) else ux.open_grid(mesh)
    lat = data["lat"].values
    lon = data["lon"].values
    # From the cell centres: UxDataset.from_structured would reject grids
    # whose spacing is regular only to float round-off (f09).
    src_grid = ux.Grid.from_structured(lon=lon, lat=lat)
    # Each face's (lat, lon) cell, matched by centre, so the result does not
    # depend on the order uxarray gives the faces:
    lat_idx = _nearest_index(lat, src_grid.face_lat.values)
    lon_idx = _nearest_index(lon % 360, src_grid.face_lon.values % 360, period=360)
    other = [d for d in data.dims if d not in ("lat", "lon")]
    values = data.transpose(*other, "lat", "lon").values[..., lat_idx, lon_idx]
    src = ux.UxDataArray(
        values,
        dims=other + ["n_face"],
        coords={d: data[d] for d in other if d in data.coords},
        name=data.name,
        uxgrid=src_grid,
    )
    out = getattr(src.remap, method)(grid)
    out.attrs = dict(data.attrs, remap_method=f"uxarray {method}")
    return out


def _nearest_index(centers, targets, period=None):
    """Index of the nearest of `centers` (1-D) to each of `targets`."""
    order = np.argsort(centers)
    srt = centers[order]
    if period is not None:
        # Wrap around, so a target near the seam can match either end:
        srt = np.concatenate([srt[-1:] - period, srt, srt[:1] + period])
        order = np.concatenate([order[-1:], order, order[:1]])
    pos = np.clip(np.searchsorted(srt, targets), 1, len(srt) - 1)
    left_closer = (targets - srt[pos - 1]) <= (srt[pos] - targets)
    return order[np.where(left_closer, pos - 1, pos)]


def write_latlon_scrip(lat, lon, path):
    """Write a SCRIP grid file for a regular lat/lon grid (for ESMF).

    Cell corners are midway between the centres, with the outer edges
    extrapolated and the latitudes clipped to the poles.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat_edges = np.clip(_edges_from_centers(lat), -90.0, 90.0)
    lon_edges = _edges_from_centers(lon)
    clat, clon = np.meshgrid(lat, lon, indexing="ij")
    # Corners counter-clockwise from the south-west:
    corner_lat = np.stack(
        np.broadcast_arrays(
            lat_edges[:-1, None],
            lat_edges[:-1, None],
            lat_edges[1:, None],
            lat_edges[1:, None],
        ),
        axis=-1,
    )
    corner_lat = np.broadcast_to(corner_lat, clat.shape + (4,))
    corner_lon = np.stack(
        np.broadcast_arrays(
            lon_edges[None, :-1],
            lon_edges[None, 1:],
            lon_edges[None, 1:],
            lon_edges[None, :-1],
        ),
        axis=-1,
    )
    corner_lon = np.broadcast_to(corner_lon, clat.shape + (4,))
    size = clat.size
    deg = {"units": "degrees"}
    xr.Dataset(
        {
            "grid_dims": ("grid_rank", np.array([len(lon), len(lat)], dtype="i4")),
            "grid_center_lat": ("grid_size", clat.ravel(), deg),
            "grid_center_lon": ("grid_size", clon.ravel(), deg),
            "grid_imask": ("grid_size", np.ones(size, dtype="i4")),
            "grid_corner_lat": (
                ("grid_size", "grid_corners"),
                corner_lat.reshape(size, 4),
                deg,
            ),
            "grid_corner_lon": (
                ("grid_size", "grid_corners"),
                corner_lon.reshape(size, 4),
                deg,
            ),
        }
    ).to_netcdf(
        path,
        encoding={
            v: {"_FillValue": None}
            for v in (
                "grid_center_lat",
                "grid_center_lon",
                "grid_corner_lat",
                "grid_corner_lon",
            )
        },
    )
    return Path(path)


def make_mesh_weights(src_scrip, mesh_file, weights_file, method="conserve"):
    """Make lat/lon-to-mesh weights with ESMF_RegridWeightGen.

    `src_scrip` is a SCRIP file of the lat/lon grid (see
    `write_latlon_scrip`), `mesh_file` the ESMF mesh of the native grid.
    """
    import subprocess  # pylint: disable=import-outside-toplevel

    cmd = [
        "ESMF_RegridWeightGen",
        "-s",
        str(src_scrip),
        "-d",
        str(mesh_file),
        "-w",
        str(weights_file),
        "-m",
        method,
        "--dst_type",
        "ESMFMESH",
        "-i",
        "--no_log",
    ]
    run = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if run.returncode != 0:
        raise AdfError(
            f"ESMF_RegridWeightGen failed ({run.returncode}):\n{run.stdout}{run.stderr}"
        )
    return Path(weights_file)


def apply_mesh_weights(data, weights_file, mesh):
    """Apply lat/lon-to-mesh weights (an ESMF/SCRIP map file) to a field.

    Missing source cells are left out and the rest renormalized, so a field
    with gaps (e.g. observations, or land-only data) is not pulled towards 0.
    Faces with no valid source are missing.

    Returns
    -------
    ux.UxDataArray
        the field on the mesh's faces ("n_face")
    """
    import scipy.sparse  # pylint: disable=import-outside-toplevel

    grid = mesh if isinstance(mesh, ux.Grid) else ux.open_grid(mesh)
    wts = xr.open_dataset(weights_file)
    n_a, n_b = wts.sizes["n_a"], wts.sizes["n_b"]
    smat = scipy.sparse.csr_matrix(
        (wts["S"].values, (wts["row"].values - 1, wts["col"].values - 1)),
        shape=(n_b, n_a),
    )
    other = [d for d in data.dims if d not in ("lat", "lon")]
    src = data.transpose(*other, "lat", "lon").values.reshape(-1, n_a).T
    valid = np.isfinite(src)
    num = smat @ np.where(valid, src, 0.0)
    den = smat @ valid.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        dst = np.where(den > 1e-6, num / den, np.nan)
    shape = [data.sizes[d] for d in other] + [n_b]
    out = xr.DataArray(
        dst.T.reshape(shape),
        dims=other + ["n_face"],
        coords={d: data[d] for d in other if d in data.coords},
        name=data.name,
        attrs=dict(data.attrs, remap_method=f"ESMF {Path(weights_file).name}"),
    )
    return ux.UxDataArray(out, uxgrid=grid)


def ts_time_chunk(ds, var_name, target_bytes=256e6):
    """Time steps per dask chunk so that one chunk of ``ds[var_name]`` is ~`target_bytes`.

    Used to grid long, high-frequency time series a block of time steps at a
    time instead of all at once.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset holding the variable.
    var_name : str
        The variable whose size sets the chunk.
    target_bytes : float, optional
        Approximate size of one chunk, in bytes (default 256 MB).

    Returns
    -------
    int or None
        The number of time steps per chunk (at least 1), or None if the
        variable has no time dimension.
    """
    data = ds[var_name]
    if "time" not in data.dims or data.sizes["time"] == 0:
        return None
    # End if
    bytes_per_step = data.dtype.itemsize * (data.size // data.sizes["time"])
    return max(1, int(target_bytes // max(1, bytes_per_step)))


def chunk_native_in_time(ds, var_name, target_bytes=256e6):
    """Put the native-grid fields of `ds` in dask chunks of time steps.

    Only the fields on the native grid ("ncol" or "lndgrid") are chunked,
    with `ts_time_chunk` steps per chunk.  Everything else (time bounds,
    date, hybrid coefficients, ...) is small and left as it is: xarray
    cannot write chunked datetime arrays, such as decoded time bounds, whose
    encoding gives units but no dtype.

    Parameters
    ----------
    ds : xarray.Dataset
        A native-grid time series.
    var_name : str
        The time series' variable, whose size sets the chunk.
    target_bytes : float, optional
        Approximate size of one chunk of `var_name`, in bytes (default 256 MB).

    Returns
    -------
    xarray.Dataset
        `ds`, with its native-grid fields chunked (or unchanged if
        `var_name` has no time dimension).
    """
    time_chunk = ts_time_chunk(ds, var_name, target_bytes)
    if not time_chunk:
        return ds
    # End if
    chunked = ds.copy()
    for name, data in ds.data_vars.items():
        if "time" in data.dims and {"ncol", "lndgrid"} & set(data.dims):
            chunked[name] = data.chunk({"time": time_chunk})
        # End if
    # End for
    return chunked


def calc_area(rgdata):
    """Add each lat/lon cell's area (km2) to `rgdata` as "area"."""
    area_km2 = np.zeros(shape=(len(rgdata["lat"]), len(rgdata["lon"])))
    earth_radius_km = 6.37122e3  # in meters

    yres_deg_n = np.abs(
        np.diff(rgdata["lat"].data)
    )  # distances between gridcell centers...
    xres_deg_e = np.abs(
        np.diff(rgdata["lon"])
    )  # ...end up with one less element, so...
    yres_deg_n = np.append(
        yres_deg_n, yres_deg_n[-1]
    )  # shift left (edges <-- centers); assume...
    xres_deg_e = np.append(
        xres_deg_e, xres_deg_e[-1]
    )  # ...last 2 distances bet. edges are equal

    dy_km = yres_deg_n * earth_radius_km * np.pi / 180  # distance in m
    phi_rad = rgdata["lat"].data * np.pi / 180  # degrees to radians

    # grid cell area
    for j in range(len(rgdata["lat"])):
        for i in range(len(rgdata["lon"])):
            dx_km = (
                xres_deg_e[i] * np.cos(phi_rad[j]) * earth_radius_km * np.pi / 180
            )  # distance in m
            area_km2[j, i] = dy_km[j] * dx_km

    rgdata["area"] = xr.DataArray(
        area_km2, coords={"lat": rgdata.lat, "lon": rgdata.lon}, dims=["lat", "lon"]
    )
    rgdata["area"].attrs["units"] = "km2"
    rgdata["area"].attrs["long_name"] = "Grid cell area"

    return rgdata


#####################
# END HELPER FUNCTIONS

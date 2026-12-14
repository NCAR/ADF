"""
Tables of global-mean statistics for each case, and their differences.

Formerly ``amwg_table`` (atmosphere) and ``lmwg_table`` (land); config files
listing either old name still run this script.  The tables keep their
component names: ``amwg_table_<case>.csv``, or ``lmwg_table_<case>.csv`` for
land cases.
"""

import numpy as np
import xarray as xr
import sys
from pathlib import Path
import warnings  # use to warn user about missing files.

#Import "special" modules:
try:
    import scipy.stats as stats # for easy linear regression and testing
except ImportError:
    print("Scipy module does not exist in python path, but is needed for statistics_table.")
    print("Please install module, e.g. 'pip install scipy'.")
    sys.exit(1)
#End except

try:
    import pandas as pd
except ImportError:
    print("Pandas module does not exist in python path, but is needed for statistics_table.")
    print("Please install module, e.g. 'pip install pandas'.")
    sys.exit(1)
#End except

def statistics_table(adf):

    """
    Main function goes through series of steps:
    - load the variable data
    - Determine whether there are spatial dims; if yes, do global average (TODO: regional option)
    - Apply annual average (TODO: add seasonal here)
    - calculates the statistics
      + mean
      + sample size
      + standard deviation
      + standard error of the mean
      + 5/95% confidence interval of the mean
      + linear trend
      + p-value of linear trend
    - puts statistics into a CSV file
    - generates simple HTML that can display the data

    Land (CLM) cases, where ``adf.model_component`` is "lnd", make the LMWG
    table ("lmwg_table_*.csv") with the same steps, except that:
    - values are weighted by the land area of each cell (area * landfrac);
    - the variable defaults' 'avg_method' gives a weighted mean ('mean') or a
      global total ('sum' or 'cumsum'), scaled by 'scale_factor_table' and
      reported in 'table_unit'.

    Both tables use the time series years ("adf.ts_yrs"), which may cover more
    than the climatology years ("adf.climo_yrs").

    A case on a native grid (CAM "ncol", CLM "lndgrid") is averaged on that
    grid, weighted by its own cell areas ('area', with 'landfrac' for land),
    in both plotting modes: its native time series are read even when the
    ADF made gridded copies for the lat/lon plots.  Interpolating first
    changes the means (most for small residuals such as RESTOM).

    Description of needed inputs from ADF:

    case_names      -> Name(s) of CAM case provided by "cam_case_name"
    input_ts_locs   -> Location(s) of CAM time series files provided by "cam_ts_loc"
    output_loc      -> Location to write AMWG table files to, provided by "cam_diag_plot_loc"
    var_list        -> List of CAM output variables to tabulate, from "plot_var_list"
                       ("diag_var_list" without the ADF's own support variables)
    var_defaults    -> Dict that has keys that are variable names and values that are plotting preferences/defaults.
    adf.data        -> The ADF's data layer, used to read the time series so
                       that the scale factor, offset and units from the
                       variable defaults are applied.

    and if doing a CAM baseline comparison:

    baseline_name     -> Name of CAM baseline case provided by "cam_case_name"
    input_ts_baseline -> Location of CAM baseline time series files provied by "cam_ts_loc"

    """

    #Import necessary modules:
    import adf_utils as utils

    #Additional information:
    #----------------------

    # GOAL: replace the "Tables" set in AMWG
    #       Set Description
    #   1 Tables of ANN, DJF, JJA, global and regional means and RMSE.
    #
    # STRATEGY:
    # I think the right solution is to generate one CSV (or other?) file that
    # contains all of the data.
    # So we need:
    # - a function that would produces the data, and
    # - then call a function that adds the data to a file
    # - another function(module?) that uses the file to produce a "web page"

    # IMPLEMENTATION:
    # - assume that we will have time series of global averages already ... that should be done ahead of time
    # - given a variable or file for a variable (equivalent), we will calculate the all-time, DJF, JJA, MAM, SON
    #   + mean
    #   + standard error of the mean
    #     -- 95% confidence interval for the mean, estimated by:
    #     ---- CI95 = mean + (SE * 1.96)
    #     ---- CI05 = mean - (SE * 1.96)
    #   + standard deviation
    # AMWG also includes the RMSE b/c it is comparing two things, but I will put that off for now.

    # DETAIL: we use python's type hinting as much as possible

    # in future, provide option to do multiple domains
    # They use 4 pre-defined domains:
    domains = {"global": (0, 360, -90, 90),
               "tropics": (0, 360, -20, 20),
               "southern": (0, 360, -90, -20),
               "northern": (0, 360, 20, 90)}

    # and then in time it is DJF JJA ANN

    #Land cases get the land working group's (LMWG) table:
    is_lnd = adf.model_component == "lnd"
    table_name = "LMWG" if is_lnd else "AMWG"
    table_prefix = f"{table_name.lower()}_table"

    #Notify user that script has started:
    msg = f"\n  Calculating {table_name} variable tables..."
    print(f"{msg}\n  {'-' * (len(msg)-3)}")

    # within each domain and season
    # the result is just a table of
    # VARIABLE-NAME, RUN VALUE, OBS VALUE, RUN-OBS, RMSE
    #----------------------

    # Extract needed quantities from ADF object:
    # -----------------------------------------
    # "plot_var_list" rather than "diag_var_list": support variables such as
    # PMID, which the ADF adds by itself to interpolate the vertical coordinate,
    # are not diagnostics anyone asked to tabulate.
    var_list = adf.plot_var_list
    var_defaults = adf.variable_defaults

    #Check if ocean or land fraction exist
    #in the variable list:
    for var in ["OCNFRAC", "LANDFRAC"]:
        if var in var_list:
            #If so, then move them to the front of variable list so
            #that they can be used to mask or vertically interpolate
            #other model variables if need be:
            var_idx = var_list.index(var)
            var_list.pop(var_idx)
            var_list.insert(0,var)
        #End if
    #End if

    #Special ADF variable which contains the output paths for
    #all generated plots and tables for each case:
    output_locs = adf.plot_location

    #Cases run on pre-made climatologies alone have no time series to read;
    #they get no table, and the others still do:
    if not adf.data.timeseries_available("statistics_table", any_case=True):
        return
    #End if

    #CAM simulation variables (these quantities are always lists):
    case_names    = adf.get_cam_info("cam_case_name", required=True)
    input_ts_locs = adf.get_cam_info("cam_ts_loc") or [None] * len(case_names)

    #Grab case years.  The table is made from the time series, so it uses the
    #time series years, which may cover more than the climatology years:
    table_yrs = adf.ts_yrs
    syear_cases = table_yrs["syears"]
    eyear_cases = table_yrs["eyears"]

    #Check if a baseline simulation is also being used:
    if not adf.get_basic_info("compare_obs"):
        #Extract CAM baseline variaables:
        baseline_name     = adf.get_baseline_info("cam_case_name", required=True)
        input_ts_baseline = adf.get_baseline_info("cam_ts_loc")

        case_names.append(baseline_name)
        input_ts_locs.append(input_ts_baseline)

        #Grab baseline years (which may be empty strings if using Obs):
        syear_baseline = table_yrs["syear_baseline"]
        eyear_baseline = table_yrs["eyear_baseline"]

        syear_cases.append(syear_baseline)
        eyear_cases.append(eyear_baseline)

        #Save the baseline to the first case's plots directory:
        output_locs.append(output_locs[0])
    else:
        print(f"\t WARNING: {table_name} table doesn't currently work with obs, so obs table won't be created.")
    #End if

    #-----------------------------------------

    #Loop over CAM cases:
    #Initialize list of case name csv files for case comparison check later
    csv_list = []
    for case_idx, case_name in enumerate(case_names):

        #Convert output location string to a Path object:
        output_location = Path(output_locs[case_idx])

        #A case with no time series gets no table; the others still do:
        if not input_ts_locs[case_idx]:
            print(f"\t WARNING: No time series location for '{case_name}', so no table for it.")
            continue
        #End if

        #Generate input file path.  A native-grid case is averaged on its own
        #grid with its own cell areas, so its native time series are read even
        #when the ADF made gridded copies for the lat/lon plots:
        input_location = Path(input_ts_locs[case_idx])
        #The baseline, when there is one, was appended last:
        is_baseline = (not adf.compare_obs) and (case_idx == len(case_names) - 1)

        #Check that time series input directory actually exists:
        if not input_location.is_dir():
            print(f"\t WARNING: Time series directory '{input_location}' not found, so no table for '{case_name}'.")
            continue
        #Write to debug log if enabled:
        adf.debug_log(f"DEBUG: location of files is {str(input_location)}")

        #Notify user that script has started:
        print(f"\n  Creating table for '{case_name}'...")
        if eyear_cases[case_idx]-syear_cases[case_idx] == 0:
            calc_stats = False
            print("\t INFO: Looks like there is only one year of data, will skip statistics and just add means to table")
        else:
            calc_stats = True

        #Create output file name:
        output_csv_file = output_location / f"{table_prefix}_{case_name}.csv"

        #Given that this is a final, user-facing analysis, go ahead and re-do it every time:
        if Path(output_csv_file).is_file():
            Path.unlink(output_csv_file)
        #End if

        #Create/reset new variable that potentially stores the re-gridded
        #ocean fraction xarray data-array:
        ocn_frc_da = None

        #Loop over CAM output variables:
        for var in var_list:

            #Notify users of variable being added to table:
            print(f"\t - Variable '{var}' being added to table")

            #Create list of time series files present for variable:
            ts_filenames = f'{case_name}.*.{var}.*nc'
            var_location = adf.data.timeseries_dir(case_name, input_location, var,
                                                   baseline=is_baseline, skip_gridded_copy=True)
            ts_files = utils.find_ts_files(var_location, ts_filenames)

            #Keep only the files needed for this case's years, so that a
            #directory holding more than one set for the same variable
            #(years 1-20 alongside years 1-40, say) is not a problem:
            ts_files = utils.select_ts_files(ts_files, syear_cases[case_idx],
                                             eyear_cases[case_idx])

            # If no files exist, try to move to next variable. --> Means we can not proceed with this variable, and it'll be problematic later.
            if not ts_files:
                errmsg = f"\t    WARNING: Time series files for variable '{var}' not found.  Script will continue to next variable."
                warnings.warn(errmsg)
                continue
            #End if

            #A variable split into consecutive chunks, which is what GenTS
            #produces when 'slice_years' is set, can be opened together.
            #Overlapping sets cannot, because the combined time axis would
            #contain duplicates.  Only ADF/GenTS names have readable dates, so
            #anything else is skipped rather than combined on a guess:
            if utils.ts_files_overlap(ts_files):
                errmsg =  "\t    WARNING: Time series files for the variable "
                errmsg += f"'{var}' cover overlapping or unrecognized periods, so it will be"
                errmsg += " skipped.  Please leave only one set of time series files per"
                errmsg += " variable in the directory."
                print(errmsg)
                continue
            #End if

            # Load model variable data from file, through the ADF's own data
            # layer so that the scale factor, offset and units named in the
            # variable defaults are applied.  Reading the files directly gave
            # tables in the model's raw units, which is not what the defaults
            # say the variable should be reported in.
            add_offset, scale_factor = adf.data.get_value_converters(case_name, var)
            data = adf.data.load_da(
                ts_files,
                var,
                use_time_bounds=True,
                add_offset=add_offset,
                scale_factor=scale_factor,
            )
            if data is None:
                errmsg = f"\t    WARNING: Load failed for variable '{var}', "
                errmsg += "so it will be skipped."
                print(errmsg)
                continue
            # End if

            # Extract units string, if available.  The defaults write units
            # for plot labels, where matplotlib renders the LaTeX in them, so
            # they are resolved to plain text before going into a table:
            if hasattr(data, "units"):
                unit_str = utils.plain_text_units(data.units)
            else:
                unit_str = '--'

            #Check if variable has a vertical coordinate:
            if 'lev' in data.coords or 'ilev' in data.coords:
                print(f"\t    WARNING: Variable '{var}' has a vertical dimension, "+\
                      f"which is currently not supported for the {table_name} Table. Skipping...")
                #Skip this variable and move to the next variable in var_list:
                continue
            #End if

            #Extract defaults for variable:
            var_default_dict = var_defaults.get(var, {})

            #Land values are weighted by land area, and are either a weighted
            #mean or a global total, in the units the defaults give for tables:
            if is_lnd:
                avg_method = var_default_dict.get('avg_method', 'mean')
                weights = utils.land_weights(ts_files[0], normalize=(avg_method == 'mean'))
                if weights is None:
                    print(f"\t    WARNING: No 'area' or 'landfrac' with '{var}', so it can't be"
                          " averaged over land and will be skipped.")
                    continue
                #End if
                data = data * var_default_dict.get('scale_factor_table', 1)
                unit_str = var_default_dict.get("new_unit", unit_str)
                unit_str = utils.plain_text_units(var_default_dict.get("table_unit", unit_str))
            #End if

            #Check if variable should be masked:
            if 'mask' in var_default_dict:
                if var_default_dict['mask'].lower() == 'ocean':
                    #Check if the ocean fraction has already been regridded
                    #and saved:
                    if ocn_frc_da is not None:
                        ofrac = ocn_frc_da
                        # set the bounds of regridded ocnfrac to 0 to 1
                        ofrac = xr.where(ofrac>1,1,ofrac)
                        ofrac = xr.where(ofrac<0,0,ofrac)

                        # apply ocean fraction mask to variable
                        data = utils.mask_land_or_ocean(data, ofrac, use_nan=True)
                        #data = var_tmp
                    else:
                        print(f"\t    WARNING: OCNFRAC not found, unable to apply mask to '{var}'")
                    #End if
                else:
                    #Currently only an ocean mask is supported, so print warning here:
                    wmsg = "\t    WARNING: Currently the only variable mask option is 'ocean',"
                    wmsg += f"not '{var_default_dict['mask'].lower()}'"
                    print(wmsg)
                #End if
            #End if

            #If the variable is ocean fraction, then save the dataset for use later:
            if var == 'OCNFRAC':
                ocn_frc_da = data
            #End if

            # we should check if we need to do area averaging:
            if len(data.dims) > 1:
                # flags that we have spatial dimensions
                # Note: that could be 'lev' which should trigger different behavior
                # Note: we should be able to handle (lat, lon) or (ncol,) cases, at least
                if is_lnd:
                    data = utils.spatial_average_lnd(data, weights)
                else:
                    weights = utils.native_grid_weights(ts_files[0]) if "ncol" in data.dims else None
                    data = utils.spatial_average(data, weights=weights)  # changes data "in place"
                #End if

            # In order to get correct statistics, average to annual or seasonal
            data = utils.annual_mean(data, whole_years=True, time_name='time')

            # Set values for columns
            cols = ['variable', 'unit', 'mean', 'sample size', 'standard dev.',
                    'standard error', '95% CI', 'trend', 'trend p-value']
            if not calc_stats:
                row_values = [var, unit_str] + [data.data.mean()] + ["-","-","-","-","-","-"]
            else:
                stats_list = _get_row_vals(data)
                row_values = [var, unit_str] + stats_list

            # Format entries:
            dfentries = {c:[row_values[i]] for i,c in enumerate(cols)}

            # Add entries to Pandas structure and create a dataframe:
            df = pd.DataFrame(dfentries)

            # Check if the output CSV file exists,
            # if so, then append to it:
            if output_csv_file.is_file():
                df.to_csv(output_csv_file, mode='a', header=False, index=False)
            else:
                df.to_csv(output_csv_file, header=cols, index=False)

        #End of var_list loop
        #--------------------

        # Move RESTOM to top of table (if applicable)
        #--------------------------------------------
        try:
            table_df = pd.read_csv(output_csv_file)
            if 'RESTOM' in table_df['variable'].values:
                table_df = pd.concat([table_df[table_df['variable'] == 'RESTOM'], table_df]).reset_index(drop = True)
                table_df = table_df.drop_duplicates()
                table_df.to_csv(output_csv_file, header=cols, index=False)

            # last step is to add table dataframe to website (if enabled):
            adf.add_website_data(table_df, case_name, case_name, plot_type="Tables")
        except FileNotFoundError:
            print(f"\n\t{table_name} table for '{case_name}' not created.\n")
        #End try/except

        #Keep track of case csv files for comparison table check later
        csv_list.extend(sorted(output_location.glob(f"{table_prefix}_{case_name}.csv")))

    #End of model case loop
    #----------------------

    #Start case comparison tables
    #----------------------------
    #Check if observations are being compared to, if so skip table comparison...
    if not adf.get_basic_info("compare_obs"):
        #The baseline was appended last, and its table went to its own output location:
        base_csv = Path(output_locs[len(case_names) - 1]) / f"{table_prefix}_{case_names[-1]}.csv"
        if base_csv not in csv_list:
            print("\tNo baseline table to compare against, skipping comparison tables...")
        else:
            #One comparison table per test case, in that case's output location:
            for case_idx, case_name in enumerate(case_names[:-1]):
                case_loc = Path(output_locs[case_idx])
                case_csv = case_loc / f"{table_prefix}_{case_name}.csv"
                if case_csv not in csv_list:
                    print(f"\tNo table for '{case_name}', skipping its comparison table...")
                    continue
                #End if
                print(f"\n  Making comparison table for '{case_name}'...")
                _df_comp_table(adf, case_loc, case_csv, base_csv, case_name, table_prefix)
                print("  ... Comparison table has been generated successfully")
            #End for
        #End if
    else:
        print(" No comparison table will be generated due to running against obs.")
    #End if

    #Notify user that script has ended:
    print(f"  ...{table_name} variable table(s) have been generated successfully.")


##################
# Helper functions
##################

#####

def _get_row_vals(data):
    # Now that data is (time,), we can do our simple stats:

    #Reduce to plain floats up front.  When a variable spans several time
    #series files these arrays are dask-backed (open_mfdataset), and a dask
    #scalar has no .item() and does not honour a numeric format spec.
    data_mean = float(data.data.mean())
    #Conditional Formatting depending on type of float
    if np.abs(data_mean) < 1:
        formatter = ".3g"
    else:
        formatter = ".3f"

    data_sample = len(data)
    #Sample standard deviation (ddof=1), as the standard error wants:
    data_std = float(data.std(ddof=1))
    data_sem = data_std / np.sqrt(data_sample)
    data_ci = data_sem * 1.96  # https://en.wikipedia.org/wiki/Standard_error
    data_trend = stats.linregress(data.year, data.values)

    stdev = f'{data_std : {formatter}}'
    sem = f'{data_sem : {formatter}}'
    ci = f'{data_ci : {formatter}}'
    slope_int = f'{data_trend.intercept : {formatter}} + {data_trend.slope : {formatter}} t'
    pval = f'{data_trend.pvalue : {formatter}}'

    return [f'{data_mean:{formatter}}', data_sample, stdev, sem, ci, slope_int, pval]

#####

def _df_comp_table(adf, output_location, case, baseline, case_name, table_prefix="amwg_table"):
    """Write and post the table comparing one test case with the baseline.

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object.
    output_location : pathlib.Path
        Directory the comparison table is written to (the test case's).
    case : pathlib.Path
        The test case's table (CSV).
    baseline : pathlib.Path
        The baseline's table (CSV).
    case_name : str
        Name of the test case, which the website files the table under.
    table_prefix : str, optional
        Prefix of the table file names.
    """
    import pandas as pd

    output_csv_file_comp = output_location / f"{table_prefix}_comp.csv"

    #Read in test case and baseline dataframes:
    df_case = pd.read_csv(case)
    df_base = pd.read_csv(baseline)

    #Create a merged dataframe that contains only the variables
    #contained within both the test case and the baseline:
    df_merge = pd.merge(df_case, df_base, how='inner', on=['variable'])

    #Create the "comparison" dataframe:
    df_comp = pd.DataFrame(dtype=object)
    df_comp[['variable','unit','case']] = df_merge[['variable','unit_x','mean_x']]
    df_comp['baseline'] = df_merge[['mean_y']]

    diffs = df_comp['case'].values-df_comp['baseline'].values
    df_comp['diff'] = [f'{i:.3g}' if np.abs(i) < 1 else f'{i:.3f}' for i in diffs]

    #Write the comparison dataframe to a new CSV file:
    cols_comp = ['variable', 'unit', 'test', 'control', 'diff']
    df_comp.to_csv(output_csv_file_comp, header=cols_comp, index=False)

    #Add comparison table dataframe to website (if enabled):
    adf.add_website_data(df_comp, "Case Comparison", case_name, plot_type="Tables")

##############
#END OF SCRIPT

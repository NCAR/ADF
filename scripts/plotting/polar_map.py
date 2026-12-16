"""Module to make polar stereographic maps."""
from pathlib import Path
import numpy as np

# ADF library
import plotting_functions as pf
import plotting_utils as plot_utils
import adf_utils as utils

# Polar plot types (website tabs) for each model component; the land
# diagnostics call them "Arctic" and "Antarctic":
HEMI_TYPES = {"atm": ["NHPolar", "SHPolar"], "lnd": ["Arctic", "Antarctic"]}


def get_hemisphere(hemi_type):
    """Helper function to convert plot type to hemisphere code.
    
    Parameters
    ----------
    hemi_type : str
        `NHPolar` or `SHPolar`, or the land plot types `Arctic` or `Antarctic`
        
    Returns
    -------
    str
        NH or SH, or Arctic or Antarctic (which make_polar_plot also takes)
    """
    return {"NHPolar": "NH", "SHPolar": "SH"}.get(hemi_type, hemi_type)

def process_seasonal_data(mdata, odata, season, comp="atm"):
    """Helper function to calculate seasonal means and differences.
    Parameters
    ----------
    mdata : xarray.DataArray
        test case data
    odata : xarray.DataArray
        reference case data
    season : str
        season (JJA, DJF, MAM, SON)
    comp : str, optional
        model component; no longer changes the percent difference, which is
        blank where the baseline is ~zero for every component

    Returns
    -------
    mseason : xarray.DataArray
    oseason : xarray.DataArray
    dseason : xarray.DataArray
    pseason : xarray.DataArray
        Seasonal means for test, reference, difference, and percent difference    
    """
    mseason = utils.seasonal_mean(mdata, season=season, is_climo=True)
    oseason = utils.seasonal_mean(odata, season=season, is_climo=True)
    
    # Calculate differences
    dseason = mseason - oseason
    # Some CAM fields (e.g. AODVISdn) are written with no units at all:
    if "units" in mseason.attrs:
        dseason.attrs["units"] = mseason.attrs["units"]
    
    # Percent change, blank where the baseline is ~zero (see utils.pct_change),
    # for land and atmosphere alike: a blank cell, not 0 ("no change"):
    pseason = utils.pct_change(mseason, oseason)
    
    return mseason, oseason, dseason, pseason

def polar_map(adfobj):
    """Generate polar maps of model fields with continental overlays.

    Parameters
    ----------
    adfobj : AdfDiag
        The diagnostics object that contains all the configuration information.

    Returns
    -------
    None
        Produces plots and saves files.

    Notes
    -----
    The header Mean/Max/Min of the test and reference panels come from
    ``adfobj.data.header_stats`` over the polar cap (``pf.polar_domain``): over
    the cells both fields cover, and from the native grid for a native case
    drawn on lat/lon.
    """
    #Notify user that script has started:
    msg = "\n  Generating polar maps..."
    print(f"{msg}\n  {'-' * (len(msg)-3)}")

    var_list = adfobj.plot_var_list

    #Special ADF variable which contains the output paths for
    #all generated plots and tables for each case:
    plot_locations = adfobj.plot_location
    
    kwargs = {}

    # Check for unstructured
    unstruct_plotting = adfobj.unstructured_plotting
    if unstruct_plotting:
        kwargs["unstructured_plotting"] = unstruct_plotting
    else:
        unstructured=False

    #CAM simulation variables (this is always assumed to be a list):
    case_names = adfobj.get_cam_info("cam_case_name", required=True)

    #Grab case years
    syear_cases = adfobj.climo_yrs["syears"]
    eyear_cases = adfobj.climo_yrs["eyears"]

    # if doing comparison to obs, but no observations are found, quit
    if adfobj.get_basic_info("compare_obs"):
        var_obs_dict = adfobj.var_obs_dict
        if not var_obs_dict:
            print("\t No observations found to plot against, so no polar maps will be generated.")
            return


    #Grab baseline years (which may be empty strings if using Obs):
    syear_baseline = adfobj.climo_yrs["syear_baseline"]
    eyear_baseline = adfobj.climo_yrs["eyear_baseline"]

    #Grab all case nickname(s)
    test_nicknames = adfobj.case_nicknames["test_nicknames"]
    base_nickname = adfobj.case_nicknames["base_nickname"]


    res = adfobj.variable_defaults # will be dict of variable-specific plot preferences
    # or an empty dictionary if use_defaults was not specified in YAML.

    #Set plot file type:
    # -- this should be set in basic_info_dict, but is not required
    # -- So check for it, and default to png
    basic_info_dict = adfobj.read_config_var("diag_basic_info")
    plot_type = basic_info_dict.get('plot_type', 'png')

    # Polar plot types (website tabs) for this model component:
    hemi_types = HEMI_TYPES.get(adfobj.model_component, HEMI_TYPES["atm"])
    #print(f"\t NOTE: Plot type is set to {plot_type}")

    # check if existing plots need to be redone
    redo_plot = adfobj.get_basic_info('redo_plot')
    #print(f"\t NOTE: redo_plot is set to {redo_plot}")
    #-----------------------------------------


    #Determine if user wants to plot 3-D variables on
    #pressure levels:
    #(none given, e.g. in land config files, means no pressure-level plots)
    pres_levs = adfobj.get_basic_info("plot_press_levels") or []

    #Set seasonal ranges:
    seasons = {"ANN": np.arange(1,13,1),
               "DJF": [12, 1, 2],
               "JJA": [6, 7, 8],
               "MAM": [3, 4, 5],
               "SON": [9, 10, 11]
               }

    # probably want to do this one variable at a time:
    for var in var_list:
        print(f"\t - polar maps for {var}")

        if var not in adfobj.data.ref_var_nam:
            dmsg = f"\t    WARNING: No reference data found for variable `{var}`, polar lat/lon mean plotting skipped."
            adfobj.debug_log(dmsg)
            print(dmsg)
            continue

        if not adfobj.compare_obs:
            base_name = adfobj.data.ref_labels[var]
        else:
            base_name = adfobj.data.ref_case_label


        # Get variable-specific settings
        vres = res.get(var, {})
        vres = plot_utils.add_var_name_key_to_vres(adfobj, var, vres)
        web_category = vres.get("category", None)
        vres["plot_type"] = __name__

        # A complete set of plots can be recognised from the file names alone,
        # because a 2-D variable and a 3-D one are named differently.  Doing
        # that first means a re-run never opens the regridded files just to
        # find out which of the two it is looking at.
        settled = _existing_plot_set(
            plot_locations, case_names, var, seasons, pres_levs, plot_type,
            hemi_types,
        )
        if settled and not redo_plot:
            for path, web_name, case_name, season, hemi_type in settled:
                adfobj.add_website_data(
                    path,
                    web_name,
                    case_name,
                    category=web_category,
                    season=season,
                    plot_type=hemi_type,
                )
            # End for
            print(f"\t    Skipping {var} - all plots already exist")
            continue
        # End if

        # Get all plot info and check existence
        plot_info = []
        all_plots_exist = True

        for case_idx, case_name in enumerate(case_names):
            plot_loc = Path(plot_locations[case_idx])

            tmp_ds = adfobj.data.load_regrid_dataset(case_name, var)
            if tmp_ds is None:
                continue

            has_lev = "lev" in tmp_ds.dims

            for s in seasons:
                for hemi_type in hemi_types:
                    if pres_levs and has_lev: # 3-D variable & pressure levels specified
                        for pres in pres_levs:
                            plot_name = plot_loc / f"{var}_{pres}hpa_{s}_{hemi_type}_Mean.{plot_type}"
                            info = {
                                'path': plot_name,
                                'var': f"{var}_{pres}hpa",
                                'case': case_name,
                                'case_idx': case_idx,
                                'season': s,
                                'hemi': hemi_type,
                                'lev': pres,
                                'exists': plot_name.is_file()
                            }
                            plot_info.append(info)
                            if (redo_plot is False) and info['exists']:
                                adfobj.add_website_data(info['path'], info['var'],
                                                    info['case'], category=web_category,
                                                    season=s, plot_type=hemi_type)
                            else:
                                all_plots_exist = False
                    elif (not has_lev): # 2-D variable
                        plot_name = plot_loc / f"{var}_{s}_{hemi_type}_Mean.{plot_type}"
                        info = {
                            'path': plot_name,
                            'var': var,
                            'case': case_name,
                            'case_idx': case_idx,
                            'season': s,
                            'hemi': hemi_type,
                            'exists': plot_name.is_file()
                        }
                        plot_info.append(info)
                        if (redo_plot is False) and info['exists']:
                            adfobj.add_website_data(info['path'], info['var'],
                                                  info['case'], category=web_category,
                                                  season=s, plot_type=hemi_type)
                        else:
                            all_plots_exist = False
                    if unstruct_plotting:
                        if case_name == base_name:
                            info["mesh_file"] = adfobj.mesh_files["baseline_mesh_file"]
                        else:
                            info["mesh_file"] = adfobj.mesh_files["test_mesh_file"][case_idx]

        if all_plots_exist:
            print(f"\t    Skipping {var} - all plots already exist")
            continue

        if unstruct_plotting:
            kwargs["mesh_file"] = adfobj.mesh_files["baseline_mesh_file"]
            unstruct_base = True

        if unstruct_plotting:
            # On the mesh, each case is compared with the reference on its own
            # mesh (a lat/lon reference is put there by the regridding step;
            # see AdfData._reference_files), so it is loaded with the case:
            ref_by_case = {}
        else:
            odataset = adfobj.data.load_reference_regrid_dataset(var, **kwargs)
            odata = adfobj.data.load_reference_regrid_da(var, **kwargs)
            if odataset is None or odata is None:
                print(f"\t    WARNING: No reference data found for {var}")
                continue
            # e.g. an obs file whose variable is on its own dimensions (MODIS
            # albedo on lsmlat/lsmlon), as global_latlon_map checks:
            if not all(utils.validate_dims(odata, ["lat", "lon"]).values()):
                print(f"\t    WARNING: Reference data for {var} missing lat/lon dimensions, polar map plotting skipped.")
                continue
            shared_odata = odata
            # A case on a coarser grid than the reference gets the reference
            # on its own grid, loaded with the case:
            ref_by_case = {}

        # Process each case
        for plot in plot_info:
            if plot['exists'] and not redo_plot:
                continue
                
            case_name = plot['case']
            case_idx = plot['case_idx']
            vres['season'] = plot['season']
            vres['hemi'] = plot['hemi']
            plot_loc = Path(plot_locations[case_idx])

            if unstruct_plotting:
                vres["mesh_file"] = info["mesh_file"]

            # Ensure plot directory exists
            plot_loc.mkdir(parents=True, exist_ok=True)

            # Load and validate model data (units transformation included in load_regrid_da)
            if unstruct_plotting:
                if case_name not in ref_by_case:
                    rkw = dict(kwargs, test_case=case_name,
                               mesh_file=adfobj.mesh_files["baseline_mesh_file"])
                    odataset = adfobj.data.load_reference_regrid_dataset(var, **rkw)
                    odata = adfobj.data.load_reference_regrid_da(var, **rkw)
                    ref_by_case[case_name] = None if odataset is None or odata is None else (
                        odata, utils.cell_weights(odataset, adfobj.model_component))
                if ref_by_case[case_name] is None:
                    print(f"\t    WARNING: No native-grid reference data for {case_name} for variable `{var}`, polar map plotting skipped.")
                    continue
                # Reference weights, checked against the case's below:
                odata, wgt_base = ref_by_case[case_name]
                kwargs["mesh_file"] = adfobj.mesh_files["test_mesh_file"][case_idx]
                #mdata = adfobj.data.load_climo_da(case_name, var, **kwargs)
                mdata = adfobj.data.load_regrid_da(case_name, var, **kwargs)

                unstruct_case = True
                #mdataset = adfobj.data.load_climo_dataset(case_name, var, **kwargs)
                mdataset = adfobj.data.load_regrid_dataset(case_name, var, **kwargs)
                if (mdataset is None) or (mdata is None):
                    # e.g. no regridded file: the regridding step skips a native
                    # case whose reference is not on the same native grid.
                    dmsg = f"\t    WARNING: No native-grid regridded test file for {case_name} for variable `{var}`, polar map plotting skipped."
                    adfobj.debug_log(dmsg)
                    print(dmsg)
                    continue
                # On the mesh (the case's own, or the reference's when a
                # lat/lon case was put onto it):
                wgt = utils.cell_weights(mdataset, adfobj.model_component)
            else:
                odata = shared_odata
                if adfobj.data.get_ref_on_case_grid_file(case_name, var):
                    # This case is on a coarser grid than the reference, so the
                    # regridding step put the reference onto the case's grid:
                    if case_name not in ref_by_case:
                        ref_by_case[case_name] = adfobj.data.load_reference_regrid_da(
                            var, test_case=case_name, **kwargs)
                    if ref_by_case[case_name] is not None:
                        odata = ref_by_case[case_name]
                mdata = adfobj.data.load_regrid_da(case_name, var, **kwargs)
                """#Skip this variable/case if the regridded climo file doesn't exist:
                if mdata is None:
                    dmsg = f"\t    WARNING: No regridded test file for {case_name} for variable `{var}`, polar lat/lon mean plotting skipped."
                    adfobj.debug_log(dmsg)
                    continue
                #Determine dimensions of variable:
                has_dims = utils.validate_dims(mdata, ["lat", "lon", "lev"])
                if (not has_dims['has_lat']) or (not has_dims['has_lon']):
                    print(f"\t    WARNING: skipping polar map for {var} for case {case_name} as it does not have both lat and lon")
                    continue
                else: # i.e., has lat&lon
                    if (has_dims['has_lev']) and (not pres_levs):
                        print(f"\t    WARNING: skipping polar map for {var} as it has more than lev dimension, but no pressure levels were provided")
                        continue"""

            if unstruct_plotting:
                has_dims = {}
                if len(wgt.n_face) == len(wgt_base.n_face):
                    vres["wgt"] = wgt
                    has_dims = {}
                    has_dims['has_lev'] = False
                else:
                    print("The weights are different between test and baseline. Won't continue, eh.")
                    return

                if (not unstruct_case) and (unstruct_base):
                    print("Base is unstructured but Test is lat/lon. Can't continue?")
                    return
                if (unstruct_case) and (not unstruct_base):
                    print("Base is lat/lon but Test is unstructured. Can't continue?")
                    return
                if (unstruct_case) and (unstruct_base):
                    unstructured=True
                if (not unstruct_case) and (not unstruct_base):
                    unstructured=False

            #Skip this variable/case if the regridded climo file doesn't exist:
            if mdata is None:
                dmsg = f"\t    WARNING: No test file for {case_name} for variable `{var}`, polar lat/lon mean plotting skipped."
                print(dmsg)
                adfobj.debug_log(dmsg)
                continue
            

            has_dims = utils.lat_lon_validate_dims(odata)
            has_lat_ref, has_lev_ref = utils.zm_validate_dims(odata)
            has_lat, has_lev = utils.zm_validate_dims(mdata)


            # Process data based on dimensionality
            if "lev" in mdata.dims:
                has_lev = True
                #Check that case inputs have the correct dimensions (including "lev"):
                has_lat, has_lev = utils.zm_validate_dims(mdata)
            else:
                has_lev = False

            if has_lev and pres_levs and plot.get('lev'):
                # Native-grid data has no 'lat' dimension to check:
                if not unstructured and not all(dim in mdata.dims for dim in ['lat', 'lev']):
                    continue
                pres = plot["lev"]
                # The level has to be one that was interpolated to -- see
                # 'interp_press_levels' in the config file.  Without this an
                # unavailable level ends the whole run in a KeyError from .sel,
                # where global_latlon_map warns and moves on.
                if (pres not in mdata["lev"]) or (pres not in odata["lev"]):
                    print(
                        f"\t    WARNING: plot_press_levels value '{pres}' not "
                        f"present in {var} [test: {pres in mdata['lev']}, "
                        f"ref: {pres in odata['lev']}], so skipping."
                    )
                    continue
                mdata = mdata.sel(lev=pres)
                odata_level = odata.sel(lev=pres)
                vres["lev"] = pres
            else:
                if not unstructured and not utils.lat_lon_validate_dims(mdata):
                    continue

            # Calculate seasonal means and differences
            use_odata = odata_level if has_lev else odata
            mseason, oseason, dseason, pseason = process_seasonal_data(
                mdata, 
                use_odata,
                plot['season'],
                comp=adfobj.model_component,
            )

            # Header numbers for the test and reference panels: over the cells
            # where both have data, and from the native grid for a native case
            # drawn on lat/lon (native-grid plots already weight by cell area):
            vres["panel_stats"] = None
            if not unstructured:
                vres["panel_stats"] = adfobj.data.header_stats(
                    case_name, var, plot['season'], mseason, oseason,
                    lev=vres.get("lev") if has_lev else None,
                    domain=pf.polar_domain(get_hemisphere(plot['hemi'])),
                )

            # Create plot
            if plot['path'].exists():
                plot['path'].unlink()

            # Log the grid the panels are compared on, and how each side got onto it:
            adfobj.data.log_regrid_note(
                "polar_map", case_name, var, unstructured_plotting=unstructured
            )
            pf.make_polar_plot(adfobj, 
                plot['path'], test_nicknames[case_idx], base_nickname,
                [syear_cases[case_idx], eyear_cases[case_idx]],
                [syear_baseline, eyear_baseline],
                mseason, oseason, dseason, pseason,
                hemisphere=get_hemisphere(plot['hemi']),
                obs=adfobj.compare_obs, unstructured=unstructured,
                **vres
            )

            # Add to website
            adfobj.add_website_data(
                plot['path'], plot['var'], case_name,
                category=web_category, season=plot['season'],
                plot_type=plot['hemi']
            )

    print("  ...polar maps have been generated successfully.")

##############
#END OF `polar_map` function


def _existing_plot_set(
    plot_locations, case_names, var, seasons, pres_levs, plot_type, hemi_types=None
):
    """
    Return the complete set of polar plots for `var`, if one is on disk.

    A 2-D variable is plotted as ``{var}_{season}_{hemisphere}_Mean`` and a
    3-D one as ``{var}_{pressure}hpa_{season}_{hemisphere}_Mean``, so which
    of the two a variable is can be read off the file names.  That is what
    lets a re-run decide there is nothing to do without opening the regridded
    file to look for a ``lev`` dimension.

    Parameters
    ----------
    plot_locations : list
        output plot directory for each case
    case_names : list
        names of the test cases
    var : str
        ADF name of the variable being plotted
    seasons : list or dict
        the seasons being plotted
    pres_levs : list
        the configured pressure levels, empty when none are set
    plot_type : str
        file extension the plots are written with, e.g. "png"
    hemi_types : list, optional
        the polar plot types, see `HEMI_TYPES`; CAM's when not given

    Returns
    -------
    list
        ``(path, website name, case, season, hemisphere)`` for every plot,
        when a complete set exists; an empty list when it does not.
    """
    if hemi_types is None:
        hemi_types = HEMI_TYPES["atm"]
    flat = []
    levelled = []
    for case_idx, case_name in enumerate(case_names):
        plot_loc = Path(plot_locations[case_idx])
        for season in seasons:
            for hemi_type in hemi_types:
                flat.append(
                    (
                        plot_loc / f"{var}_{season}_{hemi_type}_Mean.{plot_type}",
                        var,
                        case_name,
                        season,
                        hemi_type,
                    )
                )
                for pres in pres_levs:
                    levelled.append(
                        (
                            plot_loc
                            / (
                                f"{var}_{pres}hpa_{season}_{hemi_type}"
                                f"_Mean.{plot_type}"
                            ),
                            f"{var}_{pres}hpa",
                            case_name,
                            season,
                            hemi_type,
                        )
                    )
                # End for
            # End for
        # End for
    # End for
    return plot_utils.first_complete_plot_set([levelled, flat])


##############
# END OF FILE

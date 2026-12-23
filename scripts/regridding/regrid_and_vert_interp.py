"""Driver for horizontal and vertical interpolation.
"""
import hashlib
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
import xesmf as xe

import adf_utils as utils


# Default pressure levels (hPa) for vertical interpolation.  A model whose top
# is above 1 hPa, or a run that wants a different set, overrides these with
# 'interp_press_levels' in the config file -- see _interp_levels.
DEFAULT_PLEVS = [
    1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50,
    30, 20, 10, 7, 5, 3, 2, 1
]
# ndarray, not a list: geocat's interp_hybrid_to_pressure and utils.vert_remap
# both index it as an array (.size / .shape).
DEFAULT_PLEVS_Pa = np.array(DEFAULT_PLEVS, dtype=float) * 100.0

# Horizontal dimension of native (unstructured, e.g. spectral-element) CAM
# output.  See _to_latlon for how such data is handled.
# Native grid dimensions: CAM's "ncol" and CLM's "lndgrid":
UNSTRUCTURED_DIMS = ("ncol", "lndgrid")

# Resolution notes already printed, so each is said once per run (see _note_once).
_NOTED = set()

# When a finer field is regridded onto a coarser grid, a coarse cell is kept
# only if source cells with data cover at least this fraction of it (xESMF's
# na_thres is the largest missing fraction allowed).  See _regrid_to_coarser.
COARSEN_NA_THRES = 0.5


def _interp_levels(adf):
    """The pressure levels to interpolate onto, in Pa.

    'interp_press_levels' (hPa, in diag_basic_info) replaces DEFAULT_PLEVS.
    The levels the config asks to *plot* are checked against them here: a
    'plot_press_levels' entry that was never interpolated to cannot be plotted,
    and saying so once at the start of regridding beats a plotting script
    finding an empty selection later on.

    Parameters
    ----------
    adf : AdfDiag
        The ADF object, for the config entries and for end_diag_fail.

    Returns
    -------
    numpy.ndarray
        The interpolation levels, in Pa, largest pressure first.
    """
    levels_pa = DEFAULT_PLEVS_Pa
    try:
        levels_pa = utils.pressure_levels_pa(
            adf.get_basic_info("interp_press_levels"), DEFAULT_PLEVS
        )
    except ValueError as err:
        # end_diag_fail raises AdfError; starting from the default means the
        # lines below cannot run on an unbound name if that ever changes.
        adf.end_diag_fail(f"Bad 'interp_press_levels' in the config file: {err}")

    levels_hpa = levels_pa / 100.0
    if not np.array_equal(levels_hpa, np.array(DEFAULT_PLEVS, dtype=float)):
        print(
            f"\t INFO: Interpolating onto {len(levels_hpa)} pressure levels "
            f"(hPa): {[float(lev) for lev in levels_hpa]}"
        )

    plot_levels = adf.get_basic_info("plot_press_levels") or []
    if isinstance(plot_levels, (int, float)) and not isinstance(plot_levels, bool):
        plot_levels = [plot_levels]
    try:
        missing = [lev for lev in plot_levels if float(lev) not in set(levels_hpa)]
    except (TypeError, ValueError):
        # Whatever 'plot_press_levels' holds, it is the plotting scripts' to
        # complain about; this check is a convenience and must not end the run.
        missing = []
    if missing:
        print(
            f"\t WARNING: 'plot_press_levels' asks for {missing} hPa, which "
            "is not among the levels being interpolated to, so those levels "
            "cannot be plotted.  Add them to 'interp_press_levels'."
        )
    return levels_pa

def regrid_and_vert_interp(adf):
    """
    Regrids the test cases to the same horizontal
    grid as the reference climatology and vertically
    interpolates the test case (and reference if needed)
    to match a default set of pressure levels (in hPa).
    """
    msg = "\n  Regridding CAM climatologies..."
    print(f"{msg}\n  {'-' * (len(msg)-3)}")

    overwrite_regrid = adf.get_basic_info("cam_overwrite_regrid", required=True)
    output_loc = Path(adf.get_basic_info("cam_regrid_loc", required=True))
    output_loc.mkdir(parents=True, exist_ok=True)
    var_list = adf.diag_var_list
    var_defaults = adf.variable_defaults
    levels_pa = _interp_levels(adf)

    # Cases whose pressure source has been reported; see _announce_pressure_source.
    announced = set()
    pressure_names = _pressure_field_names(adf)

    case_names = adf.get_cam_info("cam_case_name", required=True)
    syear_cases = adf.climo_yrs["syears"]
    eyear_cases = adf.climo_yrs["eyears"]

    # Move critical variables to the front of the list
    for var in ["PMID", "OCNFRAC", "LANDFRAC", "PS"]:
        if var in var_list:
            var_list.insert(0, var_list.pop(var_list.index(var)))

    # The reference does not depend on the test cases, so do it once, up front:
    if not adf.compare_obs:
        _write_reference_files(
            adf, var_list, var_defaults, output_loc, overwrite_regrid, levels_pa
        )

    for case_idx, case_name in enumerate(case_names):
        # print(f"\t Regridding case '{case_name}':")
        syear = syear_cases[case_idx]
        eyear = eyear_cases[case_idx]

        for var in var_list:
            if var in adf.data.ref_var_nam:
                target_name = adf.data.ref_labels[var]
            elif var in pressure_names:
                # The pressure field the ADF added for itself.  It has no
                # observational counterpart and needs none: the interpolation
                # reads it straight from the climo file.  Saying "ERROR" here
                # would report a problem the run does not have.
                adf.debug_log(
                    f"No reference data for the pressure field '{var}';"
                    " not regridded, which is expected."
                )
                continue
            else:
                print(f"\t ERROR: No reference data available for {var}.")
                continue

            # Named after the case's climatology years, as its climo file is:
            regridded_file_loc = output_loc / utils.year_tagged_names(
                f'{target_name}_{case_name}_{var}_regridded', syear, eyear)[0]

            climo_files = lambda: adf.data.get_climo_file(case_name, var)
            if _reuse_existing(
                regridded_file_loc,
                climo_files,
                overwrite_regrid,
                "Regridded file",
                find_signature=lambda: _climo_gridding_signature(
                    adf, case_name, case_idx, climo_files()
                ),
            ):
                continue


            model_ds = adf.data.load_climo_dataset(case_name, var)
            ref_ds = adf.data.load_reference_climo_dataset(var)
            if not ref_ds:
                # The reference only supplies the target grid (the vertical
                # target is the fixed pressure levels), and its regridded file
                # is on that same grid -- so a baseline whose climo files are
                # gone but whose regridded files are still here will do:
                ref_ds = adf.data.load_reference_regrid_dataset(
                    var
                )
                if ref_ds:
                    adf.debug_log(
                        f"regrid: no reference climo for '{var}'; using the "
                        "reference's regridded file for the target grid"
                    )
            if not ref_ds:
                print(f"\t ERROR: Missing reference data for {var}. Skipping.")
                continue
            if not model_ds:
                print(f"\t ERROR: Missing model data for {var}. Skipping.")
                continue

            # How this case got onto the grid the plots compare on, written
            # into its regridded file for the plots' debug-log note.  A native
            # case not plotted natively is gridded first, here from native
            # climo or before from its time series:
            gridding_note = ""
            gridding_signature = None
            if getattr(adf, "native_grid", {}).get(case_name, False) and not adf.plot_on_mesh(case_name):
                gridding_note = _gridding_note(
                    adf, var, case_idx, from_climo=_is_unstructured(model_ds)
                )
                # Native climo is gridded below; record the settings used:
                gridding_signature = _climo_gridding_signature(
                    adf, case_name, case_idx, adf.data.get_climo_file(case_name, var)
                )

            # Native-grid data that is not being plotted natively goes onto
            # its lat/lon grid first; from here on it is handled exactly like
            # any other lat/lon case:
            ref_ds = _to_latlon(adf, ref_ds, var)
            model_ds = _to_latlon(adf, model_ds, var, case_name=case_name, save=True)

            model_da = model_ds[var].squeeze()
            original_attrs = model_da.attrs.copy()

            # A lat/lon case against a reference on its native grid (plotted
            # natively): the case goes onto the reference's mesh, so the two
            # can be compared there.
            ref_mesh = None
            if _is_unstructured(ref_ds) and not _is_unstructured(model_da):
                ref_mesh = adf.mesh_files["baseline_mesh_file"]
                if not ref_mesh:
                    print(
                        f"\t WARNING: The reference for '{var}' is on a native grid "
                        f"with no 'mesh_file', so '{case_name}' cannot be put onto "
                        "it.  Skipping."
                    )
                    continue

            if _is_unstructured(model_da) and not _same_native_grid(model_da, ref_ds):
                # Plotting natively needs the test case and the reference on
                # one mesh.  A lat/lon reference (a lat/lon baseline or
                # observations) is put onto this case's mesh; the case itself
                # then passes through below, as for a reference on its mesh.
                # A reference on another mesh cannot be compared:
                if _is_unstructured(ref_ds) or not _write_reference_on_mesh(
                    adf, case_idx, case_name, var, target_name, model_ds,
                    output_loc, overwrite_regrid, (syear, eyear),
                ):
                    print(
                        f"\t WARNING: '{case_name}' is on a native grid but the "
                        f"reference for '{var}' is not on that same grid, so it can "
                        "not be plotted natively.  Skipping."
                    )
                    continue

            if ref_mesh and utils.coarser_grid(model_da, ref_ds) == "test":
                _note_once(
                    ("mesh", case_name),
                    f"\t    WARNING: '{case_name}' is on a coarser grid than the "
                    f"reference's mesh, so putting it onto that mesh interpolates "
                    "it to a resolution it does not have."
                )

            # Compare on the coarser grid: when this case's lat/lon grid is
            # clearly coarser than the reference's, the reference goes onto the
            # case's grid (written for this case alone) and the case keeps its
            # own grid.  Otherwise the case goes onto the reference's grid, as
            # before; on the same grid nothing is regridded.
            target_ds = ref_ds
            if (
                not _is_unstructured(model_da)
                and not _is_unstructured(ref_ds)
                and utils.coarser_grid(model_da, ref_ds) == "test"
                and _write_reference_on_case_grid(
                    adf, case_name, var, target_name, model_da, output_loc,
                    overwrite_regrid, (syear, eyear),
                )
            ):
                target_ds = model_ds

            # --- Horizontal Regridding ---
            regridded_da = _handle_horizontal_regridding(
                model_da, target_ds, output_loc, mesh_file=ref_mesh
            )
            regrid_note = _join_notes(
                gridding_note, _horizontal_note(model_da, target_ds, regridded_da)
            )
            regridded_da.attrs.update(original_attrs)
            # --- Vertical Interpolation ---
            # pass the Dataset: the hyam/hybm fallback check needs the other
            # variables.  Pass the DataArray too, so a 2-D field is not treated
            # as a model-level one just because its file carries hybrid coefficients.
            vert_type = _determine_vertical_coord_type(model_ds, regridded_da)
            ps_da = None
            pres_da = None
            pressure_note = None
            if vert_type in ('hybrid', 'height'):
                # Prefer the model's own pressure field; fall back to PS + hybrid
                # coefficients. Either way it has to land on the target grid.
                lev_dim = 'lev' if 'lev' in model_ds.dims else 'ilev'
                pres_source = _find_pressure_field(model_ds, adf, lev_dim, case=case_name)
                if pres_source is not None:
                    pres_name = pres_source.name
                    original_pres_attrs = pres_source.attrs.copy()
                    pres_da = _handle_horizontal_regridding(
                        pres_source, target_ds, output_loc, mesh_file=ref_mesh
                    )
                    pres_da.attrs.update(original_pres_attrs)
                    pres_da = _pressure_in_pa(pres_da, name=pres_name)
                    _announce_pressure_source(announced, case_name, lev_dim, pres_name)
                    pressure_note = _pressure_note(pres_name)
                elif vert_type == 'hybrid':
                    ps_regridded_path = output_loc / utils.year_tagged_names(
                        f'{target_name}_{case_name}_PS_regridded', syear, eyear)[0]
                    if ps_regridded_path.exists():
                        ps_da = xr.open_dataset(ps_regridded_path)['PS']
                    else:
                        ps_da_source = _find_surface_pressure(model_ds, adf, case=case_name)
                        if ps_da_source is None:
                            print(f"\t    WARNING: No PS available, unable to interpolate '{var}'")
                            continue
                        original_ps_attrs = ps_da_source.attrs.copy()
                        ps_da = _handle_horizontal_regridding(
                            ps_da_source, target_ds, output_loc, mesh_file=ref_mesh
                        )
                        ps_da.attrs.update(original_ps_attrs)
                    ps_da = _pressure_in_pa(ps_da, name="PS")
                    # Announced here, not before the branch: the fallback can
                    # come up empty too, and that path has already skipped the
                    # variable with a warning of its own.
                    _announce_pressure_source(announced, case_name, lev_dim, None)
                    pressure_note = _pressure_note(None)
                else:
                    print(f"\t    WARNING: No PMID/PINT available, unable to interpolate '{var}'")
                    continue
            interp_da = _handle_vertical_interpolation(
                regridded_da,
                vert_type,
                model_ds,
                ps_da=ps_da,
                pres_da=pres_da,
                levels_pa=levels_pa,
            )
            interp_da.attrs.update(original_attrs)
            # --- Masking ---
            var_default_dict = var_defaults.get(var, {})
            if (
                "mask" in var_default_dict
                and var_default_dict["mask"].lower() == "ocean"
            ):
                ocn_frac_da = _get_ocean_fraction(
                    adf, case_name, target_name, output_loc, target_ds, (syear, eyear),
                    mesh_file=ref_mesh,
                )
                if ocn_frac_da is None:
                    # Writing the field unmasked is worse than not writing it:
                    # every plot and statistic downstream would be taken over
                    # land as well as ocean, and look perfectly plausible.
                    warnings.warn(
                        f"\t    WARNING: '{var}' is defined with 'mask: ocean', but no "
                        f"OCNFRAC is available for case '{case_name}'.  Skipping '{var}' "
                        "rather than writing it unmasked -- add 'OCNFRAC' to "
                        "'diag_var_list' to get this variable."
                    )
                    continue
                interp_da = _apply_ocean_mask(interp_da, ocn_frac_da)

            # --- Save to file ---
            final_ds = interp_da.to_dataset(name=var)
            # On a mesh, the cells' area (and land fraction) come from the
            # native data: the case's own, or the reference's when the case
            # was put onto the reference's mesh.
            _keep_native_area(final_ds, ref_ds if ref_mesh else model_ds)

            test_attrs_dict = {
                "adf_user": adf.user,
                # "YYYY-YYYY", as in the file name and the climo files:
                "climo_yrs": utils.years_tag(syear, eyear) or f"{syear}-{eyear}",
                "climo_case": case_name,
                "climatology_files": str(adf.data.get_climo_file(case_name, var)),
            }
            if pressure_note:
                # Provenance: this file may be reused by a later run, which will
                # not repeat the choice or say anything about it.
                test_attrs_dict["vert_interp_pressure"] = pressure_note
            if regrid_note:
                test_attrs_dict[REGRID_NOTE_ATTR] = regrid_note
            if gridding_signature:
                test_attrs_dict.update(gridding_signature)
            final_ds = final_ds.assign_attrs(test_attrs_dict)
            save_to_nc(final_ds, regridded_file_loc)

    if getattr(adf, "unstructured_plotting", False) or any(
        getattr(adf, "native_grid", {}).values()
    ):
        adf.debug_log(
            "regrid: plot statistics (means, RMSE, differences) are computed on "
            "the grid named in the 'regrid:' lines the plots log.  With "
            "'unstructured_plotting: true' for a native case, a comparison with "
            "it is on its native mesh, and without it on a lat/lon grid, so the "
            "same pair of cases gives slightly different statistics in the two modes."
        )
    print("  ...CAM climatologies have been regridded successfully.")


def _pressure_field_names(adf):
    """The names the ADF may have added to the variable list for itself.

    The pressure fields are the only variables the ADF requests on a user's
    behalf here, and they are the only ones allowed to have no reference
    counterpart, so name them exactly rather than inferring it from a variable
    default that means something else.

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object, for the 'pressure_field_names' config entry.

    Returns
    -------
    set of str
        Names to treat as the ADF's own; empty when the model's pressure field
        has been turned off in the config.
    """
    names = adf.get_basic_info("pressure_field_names")
    return {
        name
        for name in (utils.pressure_field_name(dim, names) for dim in ("lev", "ilev"))
        if name
    }


def _pressure_note(pres_name):
    """How the pressure for vertical interpolation was obtained, for the file.

    A regridded file outlives the run that made it: a later run reuses it
    without repeating the choice, or saying anything about it, so the answer
    belongs in the file as well as in the log.

    Parameters
    ----------
    pres_name : str or None
        Name of the model's own pressure field, or ``None`` when pressure was
        rebuilt from PS and the hybrid coefficients.

    Returns
    -------
    str
        A short description, for the "vert_interp_pressure" attribute.
    """
    if pres_name:
        return f"{pres_name} (the model's own pressure field)"
    return "reconstructed from PS and the hybrid coefficients"


def _announce_pressure_source(announced, label, level_dim, pres_name):
    """Say which pressure the vertical interpolation is using, once per case.

    Which pressure a run used is not a detail: the model's own field is the
    pressure the model actually had, while PS and the hybrid coefficients only
    reproduce it for a pure hybrid-sigma coordinate -- not for the dry-mass
    coordinate of recent CAM/WACCM.  Two runs of the same case can therefore
    differ for no reason visible in the output, so say which one this is.

    Call this only once the source is settled.  A variable whose pressure could
    not be worked out at all has already been skipped with a warning naming it,
    and announcing a source for it would contradict that warning.

    Parameters
    ----------
    announced : set
        Case/dimension pairs already announced; added to in place.
    label : str
        The case (or reference) name, so each one is announced once.
    level_dim : str
        The vertical dimension, ``'lev'`` or ``'ilev'``: a run can hold fields
        on both, with a pressure field for one and not the other.
    pres_name : str or None
        Name of the model's own pressure field, or ``None`` when pressure was
        rebuilt from PS and the hybrid coefficients.  A name is passed rather
        than the field itself because regridding drops it.
    """
    key = (label, level_dim)
    if key in announced:
        return
    announced.add(key)
    if pres_name:
        print(
            f"\t INFO: '{label}' ({level_dim}): vertical interpolation is using "
            f"the model's own pressure field, '{pres_name}'."
        )
    else:
        print(
            f"\t INFO: '{label}' ({level_dim}): no pressure field was found, so "
            "pressure is being reconstructed from PS and the hybrid "
            "coefficients.  That reproduces the model's pressure only for a "
            "pure hybrid-sigma coordinate; for the dry-mass coordinate of "
            "recent CAM/WACCM it is an approximation.  Add the model's "
            "pressure field to the run to avoid it."
        )


def _pressure_in_pa(pres_da, name="PS"):
    """Return a pressure field in Pascals; see adf_utils.pressure_in_pa."""
    return utils.pressure_in_pa(pres_da, name=name)


def _find_surface_pressure(dset, adf, case=None):
    """Surface pressure for hybrid-level interpolation, on the grid of `dset`.

    ADF climo files for a 3-D variable carry PS alongside hyam/hybm, so prefer
    that; fall back to a standalone PS climo file, which only exists when PS is
    itself in diag_var_list. Returns None if neither is available.

    Pass `case` for a test case; omit it for the reference.
    """
    if 'PS' in dset:
        return dset['PS'].squeeze()
    if case is None:
        # get_reference_climo_file avoids load_reference_climo_da's ref_var_nam
        # lookup, which raises KeyError when PS is not in diag_var_list.
        fils = adf.data.get_reference_climo_file('PS')
        ps_ds = adf.data.load_dataset(fils) if fils else None
    else:
        # Raw, in Pa: the defaults convert PS to hPa for plotting.
        ps_ds = adf.data.load_climo_dataset(case, 'PS', apply_scaling=False)
    ps_ds = _to_latlon(adf, ps_ds, 'PS', case_name=case)
    if ps_ds is None or 'PS' not in ps_ds:
        return None
    return ps_ds['PS'].squeeze()


def _find_pressure_field(dset, adf, level_dim, case=None):
    """The model's own 3-D pressure field, on the grid of `dset`.

    PMID for data on layer midpoints, PINT for data on interfaces -- or
    whatever the model calls them, resolved by adf_utils.find_pressure_field.
    This is preferred over reconstructing pressure from PS and the hybrid
    coefficients: it is what the model actually used, and it is the only option
    for vertical coordinates that are not hybrid-sigma. Returns None when no
    pressure field is available, in which case the caller falls back to
    PS + hyam/hybm.

    Note this deliberately does not look at "*_PMID_regridded.nc". PMID is a 3-D
    field, so if it is in diag_var_list then that file has already been
    interpolated onto the output pressure levels and is useless as a source
    pressure. The climo file is the honest source.

    Pass `case` for a test case; omit it for the reference.
    """
    names = adf.get_basic_info("pressure_field_names")
    found = utils.find_pressure_field(dset, level_dim, names)
    if found:
        return dset[found].squeeze()
    name = utils.pressure_field_name(level_dim, names)
    if name is None:
        return None
    if case is None:
        # get_reference_climo_file avoids load_reference_climo_da's ref_var_nam
        # lookup, which raises KeyError when the field is not in diag_var_list.
        fils = adf.data.get_reference_climo_file(name)
        pres_ds = adf.data.load_dataset(fils) if fils else None
    else:
        pres_ds = adf.data.load_climo_dataset(case, name, apply_scaling=False)
    pres_ds = _to_latlon(adf, pres_ds, name, case_name=case)
    if pres_ds is None or name not in pres_ds:
        return None
    return pres_ds[name].squeeze()


def _interp_with_pressure_field(da, pres_da, levels_pa=None):
    """Interpolate `da` onto `levels_pa` using an explicit 3-D pressure field.

    `levels_pa` defaults to DEFAULT_PLEVS_Pa.
    """
    if levels_pa is None:
        levels_pa = DEFAULT_PLEVS_Pa
    level_dim = 'lev' if 'lev' in da.dims else 'ilev'

    # utils.pmid_to_plev stacks on a dimension literally named "lev", so
    # interface data has to be renamed on the way in. The output lands on
    # pressure levels named "lev" either way.
    if level_dim != 'lev':
        da = da.rename({level_dim: 'lev'})
        pres_da = pres_da.rename({level_dim: 'lev'})

    # vert_remap pairs the two stacked arrays column by column, so the pressure
    # field has to carry exactly the same dimensions in the same order.
    pres_da = pres_da.broadcast_like(da).transpose(*da.dims)

    out = utils.pmid_to_plev(da, pres_da, new_levels=levels_pa, convert_to_mb=True)

    # vert_remap interpolates with np.interp, which clamps to the end values
    # instead of returning NaN outside the source range. The hybrid path (geocat)
    # returns NaN there, so mask below-ground and above-model-top levels to keep
    # the two paths comparable -- otherwise a 1000 hPa level over Tibet quietly
    # reports the lowest model level's value.
    lev_pa = out['lev'] * 100.0
    in_range = (lev_pa >= pres_da.min(dim='lev')) & (lev_pa <= pres_da.max(dim='lev'))
    out = out.where(in_range)

    # pmid_to_plev stacks and unstacks, which leaves 'lev' leading. Put the
    # dimensions back in the source order so a file written through this path
    # looks like one written through the hybrid path.
    return out.transpose(*da.dims)


def _write_reference_files(
    adf, var_list, var_defaults, output_loc, overwrite, levels_pa=None
):
    """Write the reference climo on the target grid as {base}_{var}_baseline.nc.

    The reference defines the target grid, so it needs no horizontal regridding,
    but 3-D fields still have to land on the same pressure levels as the test
    cases. 2-D fields are written as a pass-through, because the plotting
    scripts read this file for every variable, not just the 3-D ones.
    """
    base = adf.data.ref_case_label
    announced = set()
    syear = adf.climo_yrs["syear_baseline"]
    eyear = adf.climo_yrs["eyear_baseline"]

    pressure_names = _pressure_field_names(adf)

    for var in var_list:
        if var in pressure_names and var not in adf.data.ref_var_nam:
            # The pressure field, added to the variable list after AdfData read
            # it, so it is not part of the reference bookkeeping.  Interpolating
            # it onto pressure levels would be circular anyway --
            # _find_pressure_field reads the climo file.  Without this,
            # load_reference_climo_dataset raises KeyError as soon as the baseline
            # has a climo file of its own for it.
            adf.debug_log(
                f"The pressure field '{var}' is not a reference variable;"
                " not regridded for the baseline."
            )
            continue

        # Named after the baseline's climatology years:
        baseline_file = output_loc / utils.year_tagged_names(f'{base}_{var}_baseline', syear, eyear)[0]
        base_climo = lambda: adf.data.get_reference_climo_file(var)
        if _reuse_existing(
            baseline_file,
            base_climo,
            overwrite,
            "Baseline file",
            find_signature=lambda: _climo_gridding_signature(
                adf, base, None, base_climo()
            ),
        ):
            continue

        ref_ds = adf.data.load_reference_climo_dataset(var)
        if ref_ds is None:
            print(f"\t ERROR: Missing reference data for {var}. Skipping.")
            continue
        # How the baseline got onto its lat/lon grid, for the plots' debug-log
        # note (see REGRID_NOTE_ATTR):
        gridding_note = ""
        gridding_signature = None
        if getattr(adf, "native_grid", {}).get(base, False) and not adf.plot_on_mesh(base):
            gridding_note = _gridding_note(
                adf, var, from_climo=_is_unstructured(ref_ds)
            )
            # Native climo is gridded below; record the settings used:
            gridding_signature = _climo_gridding_signature(
                adf, base, None, adf.data.get_reference_climo_file(var)
            )
        # A native-grid baseline that is not being plotted natively goes onto
        # its lat/lon grid, which then becomes the target grid for the cases:
        ref_ds = _to_latlon(adf, ref_ds, var, save=True)
        ref_da = ref_ds[adf.data.ref_var_nam[var]].squeeze()
        original_attrs = ref_da.attrs.copy()

        # --- Vertical Interpolation (no horizontal regrid: this IS the target grid) ---
        vert_type = _determine_vertical_coord_type(ref_ds, ref_da)
        ps_da = None
        pres_da = None
        pressure_note = None
        if vert_type in ('hybrid', 'height'):
            # No horizontal regrid needed: the reference already defines the target grid.
            lev_dim = 'lev' if 'lev' in ref_ds.dims else 'ilev'
            pres_da = _find_pressure_field(ref_ds, adf, lev_dim)
            if pres_da is not None:
                pres_name = pres_da.name
                pres_da = _pressure_in_pa(pres_da, name=pres_name)
                _announce_pressure_source(announced, base, lev_dim, pres_name)
                pressure_note = _pressure_note(pres_name)
            elif vert_type == 'hybrid':
                ps_da = _find_surface_pressure(ref_ds, adf)
                if ps_da is None:
                    print(f"\t    WARNING: No baseline PS, unable to interpolate '{var}'")
                    continue
                ps_da = _pressure_in_pa(ps_da, name="PS")
                _announce_pressure_source(announced, base, lev_dim, None)
                pressure_note = _pressure_note(None)
            else:
                print(f"\t    WARNING: No baseline PMID/PINT, unable to interpolate '{var}'")
                continue
        interp_da = _handle_vertical_interpolation(
            ref_da, vert_type, ref_ds, ps_da=ps_da, pres_da=pres_da, levels_pa=levels_pa
        )
        interp_da.attrs.update(original_attrs)

        # --- Masking ---
        var_default_dict = var_defaults.get(var, {})
        if 'mask' in var_default_dict and var_default_dict['mask'].lower() == 'ocean':
            # var_list is sorted so OCNFRAC is written before anything that needs it:
            ocn_frac_path = output_loc / utils.year_tagged_names(
                f'{base}_OCNFRAC_baseline', syear, eyear)[0]
            if ocn_frac_path.exists():
                ocn_frac_da = xr.open_dataset(ocn_frac_path)['OCNFRAC']
                interp_da = _apply_ocean_mask(interp_da, ocn_frac_da)
            else:
                print(f"\t    WARNING: OCNFRAC not found, unable to apply mask to '{var}'")

        final_ds = interp_da.to_dataset(name=var)
        _keep_native_area(final_ds, ref_ds)
        baseline_attrs = {
            "adf_user": adf.user,
            "climo_yrs": utils.years_tag(syear, eyear) or f"{syear}-{eyear}",
            "climo_case": base,
            "climatology_files": str(adf.data.get_reference_climo_file(var)),
        }
        if pressure_note:
            baseline_attrs["vert_interp_pressure"] = pressure_note
        if gridding_note:
            baseline_attrs[REGRID_NOTE_ATTR] = gridding_note
        if gridding_signature:
            baseline_attrs.update(gridding_signature)
        final_ds = final_ds.assign_attrs(baseline_attrs)
        save_to_nc(final_ds, baseline_file)


def _write_reference_on_mesh(
    adf, case_idx, case_name, var, target_name, model_ds, output_loc, overwrite, years
):
    """Write the lat/lon reference for `var` onto a native test case's mesh.

    A native case plotted on its mesh ('unstructured_plotting' set for it) is
    compared with its reference on that mesh (the mesh wins).  When the
    reference is on a lat/lon grid (a lat/lon baseline, a native baseline
    gridded to lat/lon, or observations), its file as the plots would read it -- the
    baseline file written by `_write_reference_files`, already on the
    pressure levels, or the observation file -- is remapped onto the mesh and
    written as {ref}_{case}_{var}_reference_on_mesh_YYYY-YYYY.nc (the case's
    years), on the case's native dimension ("ncol" or "lndgrid").  The
    variable keeps its name and attributes, so it is converted when plotted
    exactly as the lat/lon file would be (see AdfData._regrid_converters).
    The case's cell areas (and land fraction) go with it, so both are
    averaged over the same cells.

    The remap uses ESMF conservative weights, made once per lat/lon grid and
    mesh and kept in the "regrid_weights" directory, and falls back to
    uxarray's bilinear remap when ESMF_RegridWeightGen is not available.

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object.
    case_idx : int
        Index of the test case.
    case_name : str
        Name of the test case.
    var : str
        ADF name of the variable.
    target_name : str
        Label of the reference data set.
    model_ds : xarray.Dataset
        The case's climo, on its native grid.
    output_loc : pathlib.Path
        The regrid output directory.
    overwrite : bool
        Rewrite an existing file.
    years : tuple
        The case's climatology (first, last) years, which name the file.

    Returns
    -------
    bool
        True when the reference is on the mesh (written now or before).
    """
    out_file = output_loc / utils.year_tagged_names(
        f"{target_name}_{case_name}_{var}_reference_on_mesh", *years)[0]
    if out_file.is_file() and not overwrite:
        print(f"\t INFO: Reference on the mesh already exists, skipping: {out_file}")
        return True
    mesh_file = adf.mesh_files["test_mesh_file"][case_idx]
    if not mesh_file:
        print(
            f"\t WARNING: '{case_name}' has no 'mesh_file', so the reference "
            f"for '{var}' cannot be put onto its grid."
        )
        return False
    fils = adf.data.get_ref_regrid_file(var)
    if not fils:
        return False
    ref_ds = xr.open_dataset(fils[0])
    file_field = adf.data.ref_var_nam[var] if adf.compare_obs else var
    if file_field not in ref_ds:
        return False
    ref_da = ref_ds[file_field]
    if not ("lat" in ref_da.dims and "lon" in ref_da.dims):
        print(
            f"\t WARNING: The reference for '{var}' has no lat/lon dimensions "
            f"({', '.join(ref_da.dims)}), so it cannot be put onto the mesh."
        )
        return False

    if utils.coarser_grid(model_ds, ref_da) == "ref":
        # Plotting on the mesh is the point of 'unstructured_plotting', so the
        # remap still happens, but it cannot add detail the reference lacks:
        _note_once(
            ("mesh", case_name, len(ref_da.lat), len(ref_da.lon)),
            f"\t    WARNING: The reference ({len(ref_da.lat)}x{len(ref_da.lon)} lat/lon) "
            f"is coarser than the mesh of '{case_name}'.  It is still put onto the "
            "mesh, which interpolates it to a resolution it does not have; "
            "differences at the mesh's finest scales are not meaningful."
        )

    native_dim = next(dim for dim in UNSTRUCTURED_DIMS if dim in model_ds.dims)
    out = _on_native_dim(_latlon_to_mesh(ref_da, mesh_file, output_loc), ref_da, native_dim)
    final_ds = out.to_dataset()
    # The case's cell areas (and land fraction), which do not change with
    # time: taken at one time, so they do not have to line up with the
    # reference's time axis (one observation file has a single time, 0):
    for name in ("area", "landfrac", "landmask"):
        if name in model_ds:
            fld = model_ds[name]
            final_ds[name] = fld.isel(time=0, drop=True) if "time" in fld.dims else fld
    final_ds = final_ds.assign_attrs(
        dict(
            ref_ds.attrs,
            adf_user=adf.user,
            reference_file=str(fils[0]),
            mesh_file=str(mesh_file),
            remapped_for_case=case_name,
            **{
                REGRID_NOTE_ATTR: _join_notes(
                    ref_ds.attrs.get(REGRID_NOTE_ATTR),
                    f"remapped from {utils.grid_label(ref_da)} onto this case's "
                    f"{utils.grid_label(out)} "
                    f"({_method_name(out.attrs.get('remap_method'))})",
                )
            },
        )
    )
    save_to_nc(final_ds, out_file)
    return True


def _write_reference_on_case_grid(
    adf, case_name, var, target_name, model_da, output_loc, overwrite, years
):
    """Write the reference for `var` onto a coarser test case's lat/lon grid.

    Fields are compared on the coarser of the two grids, so that neither is
    interpolated to a resolution it does not have.  When a test case's grid is
    clearly coarser than the reference's (see :func:`adf_utils.coarser_grid`),
    the reference file as the plots would read it -- the baseline file written
    by `_write_reference_files`, already on the pressure levels, or the
    observation file -- is regridded onto the case's grid with area-conserving
    weights, normalised so that missing cells (below ground, masked) leave the
    others' average unchanged.  It is written as
    {ref}_{case}_{var}_reference_on_case_grid_YYYY-YYYY.nc (the case's years),
    keeping the variable's name and attributes, so it is converted when
    plotted exactly as the reference's own file would be.  AdfData picks it
    for this case (see AdfData.get_ref_on_case_grid_file).

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object.
    case_name : str
        Name of the test case.
    var : str
        ADF name of the variable.
    target_name : str
        Label of the reference data set.
    model_da : xarray.DataArray
        The case's field, on its lat/lon grid.
    output_loc : pathlib.Path
        The regrid output directory.
    overwrite : bool
        Rewrite an existing file.
    years : tuple
        The case's climatology (first, last) years, which name the file.

    Returns
    -------
    bool
        True when the reference is on the case's grid (written now or before).
    """
    out_file = output_loc / utils.year_tagged_names(
        f"{target_name}_{case_name}_{var}_reference_on_case_grid", *years)[0]
    fils = adf.data.get_ref_regrid_file(var)
    if _reuse_existing(out_file, lambda: fils, overwrite, "Reference on the case's grid"):
        return True
    if not fils:
        return False
    ref_ds = xr.open_dataset(fils[0])
    file_field = adf.data.ref_var_nam[var] if adf.compare_obs else var
    if file_field not in ref_ds:
        return False
    ref_da = ref_ds[file_field]
    if not ("lat" in ref_da.dims and "lon" in ref_da.dims):
        return False

    _note_once(
        ("coarser", case_name, target_name),
        f"\t NOTE: '{case_name}' ({len(model_da.lat)}x{len(model_da.lon)}) is on a "
        f"coarser grid than '{target_name}' ({len(ref_da.lat)}x{len(ref_da.lon)}), so "
        f"'{target_name}' is regridded onto the case's grid, not the other way round."
    )
    out = _regrid_to_coarser(ref_da, model_da, output_loc)
    final_ds = out.to_dataset(name=file_field)
    final_ds = final_ds.assign_attrs(
        dict(
            ref_ds.attrs,
            adf_user=adf.user,
            reference_file=str(fils[0]),
            regridded_for_case=case_name,
            **{
                REGRID_NOTE_ATTR: _join_notes(
                    ref_ds.attrs.get(REGRID_NOTE_ATTR),
                    f"regridded from {utils.grid_label(ref_da)} to this case's "
                    f"{utils.grid_label(out)} (conservative)",
                )
            },
        )
    )
    if out_file.is_file():
        out_file.unlink()
    save_to_nc(final_ds, out_file)
    return True


def _regrid_to_coarser(source_da, target_like, regrid_loc):
    """Regrid a lat/lon field onto a coarser lat/lon grid, conserving area means.

    Uses xESMF's normalised conservative method and skips missing source
    cells, so a target cell partly over missing cells (below ground on a
    pressure level, or masked) is the average of the cells that have data --
    but only when they cover at least half of it (`COARSEN_NA_THRES`).  A
    coastal cell with only a sliver of ocean in a masked ocean field is left
    missing, rather than taking the sliver's value for the whole cell.
    The weights are kept in `regrid_loc`/regrid_weights.

    Parameters
    ----------
    source_da : xarray.DataArray
        The finer field.
    target_like : xarray.DataArray or xarray.Dataset
        Data on the target grid.
    regrid_loc : pathlib.Path
        The regrid output directory.

    Returns
    -------
    xarray.DataArray
        `source_da` on the target grid, with its attributes.
    """
    source_grid = utils.create_clean_grid(source_da)
    target_grid = utils.create_clean_grid(target_like)
    method = "conservative_normed"
    weights_dir = Path(regrid_loc) / "regrid_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_file = weights_dir / (
        f"weights_structured_{len(source_da.lat)}_{len(source_da.lon)}_to_"
        f"structured_{len(target_like.lat)}_{len(target_like.lon)}_{method}.nc"
    )
    if weights_file.exists():
        regridder = xe.Regridder(source_grid, target_grid, method, weights=str(weights_file))
    else:
        regridder = xe.Regridder(source_grid, target_grid, method)
        regridder.to_netcdf(weights_file)
    out = regridder(source_da, keep_attrs=True, skipna=True, na_thres=COARSEN_NA_THRES)
    out.attrs.update(source_da.attrs)
    return out


def _note_once(key, message):
    """Print `message` the first time `key` comes up in this run."""
    if key not in _NOTED:
        _NOTED.add(key)
        print(message)


# How each regridded file got onto the grid the plots compare on is written into
# it as the global attribute REGRID_NOTE_ATTR, one step per regrid, joined with
# REGRID_NOTE_JOIN.  The plots write it to the debug log (AdfData.log_regrid_note); a
# file with no such attribute was not regridded.
REGRID_NOTE_ATTR = "adf_regrid"
REGRID_NOTE_JOIN = "; then "


def _method_name(method):
    """A regrid method as the notes name it."""
    method = str(method or "conservative")
    if method.startswith("coserv"):
        # The baseline's 'conservative' is stored with this spelling (adf_info).
        return "conservative"
    if method.startswith("ESMF"):
        # _latlon_to_mesh's ESMF weights are always conservative:
        return "ESMF conservative"
    if method.startswith("uxarray "):
        method = method[len("uxarray "):] + ", uxarray"
    return method.replace("inverse_distance_weighted", "inverse-distance").replace("_", " ")


def _join_notes(*notes):
    """The regrid steps that happened, in order, as one note."""
    return REGRID_NOTE_JOIN.join(note for note in notes if note)


def _gridding_note(adf, var, case_idx=None, from_climo=True):
    """How a native case's `var` got onto its lat/lon grid, as the config sets it.

    From native climo (`from_climo`) the regridding stage grids it with the
    case's 'weights_file' and 'regrid_method' (see `_to_latlon`).  Otherwise
    the climo was made from gridded time series, for which a variable marked
    'regrid_conservative' uses the case's 'conservative_weights_file', if it
    has one (see AdfDiag.grid_native_time_series).

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object.
    var : str
        The variable.
    case_idx : int, optional
        The test case's index; omit it for the baseline.
    from_climo : bool, optional
        Whether the native climo is gridded here rather than its time series.

    Returns
    -------
    str
    """
    wgt_files = adf.latlon_wgt_files
    if case_idx is None:
        wgts = wgt_files["baseline_wgts_file"]
        cons = wgt_files.get("baseline_cons_wgts_file")
        method = adf.latlon_regrid_method["baseline_regrid_method"]
    else:
        wgts = wgt_files["test_wgts_file"][case_idx]
        cons_files = wgt_files.get("test_cons_wgts_file") or []
        cons = cons_files[case_idx] if case_idx < len(cons_files) else None
        method = adf.latlon_regrid_method["test_regrid_method"][case_idx]
    var_default = (adf.variable_defaults or {}).get(var) or {}
    if not from_climo and cons and var_default.get("regrid_conservative", False):
        wgts, method = cons, "conservative"
    wgts_name = Path(wgts).name if wgts else "its weights file"
    return f"gridded from its native grid with {wgts_name} ({_method_name(method)})"


def _horizontal_note(source_da, target_grid, regridded_da):
    """What `_handle_horizontal_regridding` did to `source_da`, or "" if nothing."""
    if _is_unstructured(source_da):
        return ""
    if _is_unstructured(target_grid):
        return (
            f"remapped from {utils.grid_label(source_da)} onto the reference's mesh "
            f"({_method_name(regridded_da.attrs.get('remap_method'))})"
        )
    if utils.same_latlon_grid(source_da, target_grid):
        return ""
    return (
        f"regridded from {utils.grid_label(source_da)} to "
        f"{utils.grid_label(regridded_da)} (conservative)"
    )


def _on_native_dim(on_mesh, source_da, native_dim):
    """A remapped field (uxarray, on "n_face") as a plain DataArray on `native_dim`.

    The ADF writes and reads native files on the model's own dimension ("ncol"
    or "lndgrid"); the name, attributes and other coordinates of `source_da`
    are kept, with the remap method added.
    """
    other = [d for d in on_mesh.dims if d != "n_face"]
    return xr.DataArray(
        np.asarray(on_mesh.values),
        dims=other + [native_dim],
        coords={d: source_da[d] for d in other if d in source_da.coords},
        name=source_da.name,
        attrs=dict(source_da.attrs, remap_method=on_mesh.attrs.get("remap_method", "")),
    )


def _latlon_to_mesh(ref_da, mesh_file, output_loc):
    """Remap a lat/lon field onto a mesh: ESMF conservative, else uxarray.

    The weights are made once for each lat/lon grid and mesh and kept in
    `output_loc`/regrid_weights.
    """
    lat = ref_da["lat"].values
    lon = ref_da["lon"].values
    grid_id = hashlib.md5(lat.tobytes() + lon.tobytes()).hexdigest()[:8]
    weights_dir = Path(output_loc) / "regrid_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_file = weights_dir / (
        f"weights_latlon_{len(lat)}_{len(lon)}_{grid_id}_to_{Path(mesh_file).stem}_conserve.nc"
    )
    try:
        if not weights_file.is_file():
            scrip = weights_dir / f"scrip_latlon_{len(lat)}_{len(lon)}_{grid_id}.nc"
            utils.write_latlon_scrip(lat, lon, scrip)
            utils.make_mesh_weights(scrip, mesh_file, weights_file)
        return utils.apply_mesh_weights(ref_da, weights_file, mesh_file)
    except (OSError, utils.AdfError) as err:
        # e.g. no ESMF_RegridWeightGen on the PATH
        print(
            "\t    NOTE: ESMF weights for the mesh are not available "
            f"({str(err).splitlines()[0]}); using uxarray's bilinear remap."
        )
    try:
        return utils.latlon_to_mesh(ref_da, mesh_file, "bilinear")
    except (TypeError, ValueError):
        # uxarray 2025.6.0's bilinear remap fails on some grids (GPCP 2.5 deg)
        return utils.latlon_to_mesh(ref_da, mesh_file, "inverse_distance_weighted")


def _handle_horizontal_regridding(
    source_da, target_grid, regrid_loc, method='conservative', mesh_file=None
):
    """
    Performs horizontal regridding using xesmf.
    Manages and reuses regridding weight files.

    A lat/lon field whose target is on a native grid (a native reference
    plotted natively) is put onto that grid's mesh, `mesh_file`, instead (see
    `_latlon_to_mesh`).

    Parameters
    ----------
    source_da : xarray.DataArray
        The DataArray to regrid.
    target_grid : xarray.Dataset
        A dataset defining the target grid.
    regrid_loc : pathlib.Path
        The regrid output directory; weight files go in a subdirectory of it.
    method : str, optional
        Regridding method. Defaults to 'conservative'.
    mesh_file : str, optional
        The target's mesh, for a target on a native grid.

    Returns
    -------
    xarray.DataArray
        The regridded DataArray.
    """

    # Native-grid data being plotted natively stays on its mesh.  The main
    # loop has already checked that the target is that same mesh.
    if _is_unstructured(source_da):
        return source_da
    if _is_unstructured(target_grid):
        native_dim = next(dim for dim in UNSTRUCTURED_DIMS if dim in target_grid.dims)
        on_mesh = _latlon_to_mesh(source_da, mesh_file, regrid_loc)
        return _on_native_dim(on_mesh, source_da, native_dim)
    # Already on the target grid (the same grid, or a coarser case that keeps
    # its own): regridding would only alter it, e.g. the polar rows.
    if utils.same_latlon_grid(source_da, target_grid):
        return source_da

    # Generate a unique name for the weights file
    source_grid_type = "unstructured" if "ncol" in source_da.dims else "structured"
    target_grid_type = "unstructured" if "ncol" in target_grid.dims else "structured"

    # A simple naming convention for weight files.
    source_grid_desc = f"{source_grid_type}_{len(source_da.lat)}_{len(source_da.lon)}" if source_grid_type == "structured" else f"{source_grid_type}_{len(source_da.ncol)}"
    target_grid_desc = f"{target_grid_type}_{len(target_grid.lat)}_{len(target_grid.lon)}" if target_grid_type == "structured" else f"{target_grid_type}_{len(target_grid.ncol)}"

    if target_grid_type == "structured":
        target_grid = utils.create_clean_grid(target_grid)
    source_grid = utils.create_clean_grid(source_da) if source_grid_type == "structured" else source_da

    regrid_weights_dir = Path(regrid_loc) / "regrid_weights"
    regrid_weights_dir.mkdir(parents=True, exist_ok=True)
    weights_file = regrid_weights_dir / f"weights_{source_grid_desc}_to_{target_grid_desc}_{method}.nc"
    if weights_file.exists():
        # xesmf can accept a path to a weights file
        regridder = xe.Regridder(source_grid, target_grid, method, weights=str(weights_file))
    else:
        regridder = xe.Regridder(source_grid, target_grid, method)
        regridder.to_netcdf(weights_file)
    return regridder(source_da)


def _determine_vertical_coord_type(dset, da=None):
    """
    Determines the type of vertical coordinate in a dataset.

    Parameters
    ----------
    dset : xarray.Dataset
        The dataset to inspect.  The whole dataset is needed because the
        hyam/hybm fallback check looks at the other variables in the file.
    da : xarray.DataArray, optional
        The variable actually being interpolated.  When given, a variable with
        no vertical dimension of its own reports 'none' even if the dataset it
        came from carries one.  This matters for time series written by GenTS,
        which copies every non-time-varying variable -- ``lev``, ``ilev``,
        ``hyam``, ``hybm`` -- into *every* file, so a 2-D field such as TS
        arrives in a dataset that has a ``lev`` dimension it does not use.

    Returns
    -------
    str
        The vertical coordinate type: 'hybrid', 'height', 'pressure', or 'none'.
    """

    #The variable's own dimensions decide whether it needs interpolating:
    if da is not None and not ({'lev', 'ilev'} & set(da.dims)):
        return 'none'
    #End if

    if 'lev' in dset.dims or 'ilev' in dset.dims:
        lev_coord_name = 'lev' if 'lev' in dset.dims else 'ilev'
        lev_attrs = dset[lev_coord_name].attrs

        if 'vert_coord' in lev_attrs:
            return lev_attrs['vert_coord']

        if 'long_name' in lev_attrs:
            lev_long_name = lev_attrs['long_name']
            if 'hybrid level' in lev_long_name:
                return "hybrid"
            if 'pressure level' in lev_long_name:
                return "pressure"
            if 'zeta level' in lev_long_name:
                return "height"

        # If no specific metadata is found, make an educated guess.
        # This part might need refinement based on expected data conventions.
        if 'hyam' in dset or 'hyai' in dset:
            return "hybrid"

        print(f"\t WARNING: Vertical coordinate type for '{lev_coord_name}' could not be determined. Assuming 'pressure'.")
        return "pressure"

    return 'none'


def _handle_vertical_interpolation(
    da, vert_type, source_ds, ps_da=None, pres_da=None, levels_pa=None
):
    """
    Performs vertical interpolation to a set of pressure levels.

    Parameters
    ----------
    da : xarray.DataArray
        The DataArray to interpolate.
    vert_type : str
        The vertical coordinate type ('hybrid', 'height', 'pressure').
    source_ds : xarray.Dataset
        The source dataset containing auxiliary variables (e.g., hyam, hybm).
    ps_da : xarray.DataArray, optional
        Surface pressure (Pa), used to rebuild pressure from hybrid coefficients
        when no explicit pressure field is available.
    pres_da : xarray.DataArray, optional
        The model's own 3-D pressure field (Pa) -- PMID on midpoints, PINT on
        interfaces -- already on the same grid as `da`. Takes precedence over
        `ps_da`: it is the pressure the model used, rather than a reconstruction,
        and it is the only option for non-hybrid vertical coordinates.
    levels_pa : numpy.ndarray, optional
        The pressure levels to interpolate onto, in Pa.  Defaults to
        ``DEFAULT_PLEVS_Pa``.

    Returns
    -------
    xarray.DataArray
        The vertically interpolated DataArray.
    """
    if vert_type == 'none':
        return da

    if levels_pa is None:
        levels_pa = DEFAULT_PLEVS_Pa

    # An explicit pressure field wins whenever we have one.
    if pres_da is not None:
        return _interp_with_pressure_field(da, pres_da, levels_pa)

    if vert_type == "hybrid":
        if ps_da is None:
            raise ValueError("Surface pressure ('PS') is required for hybrid vertical interpolation.")
        
        lev_coord_name = 'lev' if 'lev' in source_ds.dims else 'ilev'
        hyam_name = 'hyam' if lev_coord_name == 'lev' else 'hyai'
        hybm_name = 'hybm' if lev_coord_name == 'lev' else 'hybi'

        if hyam_name not in source_ds or hybm_name not in source_ds:
            raise ValueError(f"Hybrid coefficients ('{hyam_name}', '{hybm_name}') not found in dataset.")

        hyam = source_ds[hyam_name]
        hybm = source_ds[hybm_name]
        
        if 'time' in hyam.dims:
            hyam = hyam.isel(time=0).squeeze()
        if 'time' in hybm.dims:
            hybm = hybm.isel(time=0).squeeze()

        p0 = source_ds.get('P0', 100000.0)
        if isinstance(p0, xr.DataArray):
            p0 = p0.values[0]

        # hot fix for lev attributes
        da[lev_coord_name].attrs["axis"] = "Z"
        da[lev_coord_name].attrs["positive"] = "down" # standard for pressure/hybrid
        da[lev_coord_name].attrs["standard_name"] = "atmosphere_hybrid_sigma_pressure_coordinate"

        return utils.lev_to_plev(
            da, ps_da, hyam, hybm, P0=p0, convert_to_mb=True, new_levels=levels_pa
        )

    elif vert_type == "height":
        # Reaching here means _find_pressure_field came up empty, and a height
        # coordinate cannot be converted without one.
        raise ValueError("'PMID' (or 'PINT') is required for height vertical "
                         "interpolation, and neither was found.")

    elif vert_type == "pressure":
        return utils.plev_to_plev(da, new_levels=levels_pa, convert_to_mb=True)

    else:
        raise ValueError(f"Unknown vertical coordinate type: '{vert_type}'")

def _get_ocean_fraction(
    adf, case_name, target_name, output_loc, ref_ds, years=(None, None), mesh_file=None
):
    """Return the case's OCNFRAC on the target grid, or ``None``.

    The already-regridded file is used when it exists.  In ``compare_obs`` mode
    it never does: OCNFRAC has no observational counterpart, so the main loop
    skips it.  The mask only needs the *model's* ocean fraction on the reference
    grid, though, so it is regridded here on the fly instead.

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object.
    case_name : str
        Name of the test case.
    target_name : str
        Label of the reference data set the case is being regridded onto.
    output_loc : pathlib.Path
        The regrid output directory.
    ref_ds : xarray.Dataset
        Reference dataset defining the target grid.
    years : tuple, optional
        The case's climatology (first, last) years, which name its files.
    mesh_file : str, optional
        The reference's mesh, when `ref_ds` is on a native grid (see
        `_handle_horizontal_regridding`).

    Returns
    -------
    xarray.DataArray or None
        Ocean fraction on the target grid, or ``None`` if the case has no
        OCNFRAC climatology.
    """
    ocn_frac_path = output_loc / utils.year_tagged_names(
        f"{target_name}_{case_name}_OCNFRAC_regridded", *years)[0]
    if ocn_frac_path.exists():
        return xr.open_dataset(ocn_frac_path)["OCNFRAC"]
    ocn_frac_ds = adf.data.load_climo_dataset(case_name, "OCNFRAC", apply_scaling=False)
    ocn_frac_ds = _to_latlon(adf, ocn_frac_ds, "OCNFRAC", case_name=case_name)
    if ocn_frac_ds is None or "OCNFRAC" not in ocn_frac_ds:
        return None
    return _handle_horizontal_regridding(
        ocn_frac_ds["OCNFRAC"].squeeze(), ref_ds, output_loc, mesh_file=mesh_file
    )


def _apply_ocean_mask(da, ocn_frac_da):
    """
    Applies an ocean mask to a DataArray.

    Parameters
    ----------
    da : xarray.DataArray
        The DataArray to mask.
    ocn_frac_da : xarray.DataArray
        The ocean fraction DataArray.

    Returns
    -------
    xarray.DataArray
        The masked DataArray.
    """
    # Ensure ocean fraction is between 0 and 1
    ocn_frac_da = ocn_frac_da.clip(0, 1)
    
    # Apply the mask
    return utils.mask_land_or_ocean(da, ocn_frac_da)

def _is_unstructured(obj):
    """Whether `obj` (a Dataset or DataArray) is on a native unstructured grid."""
    dims = getattr(obj, "dims", ())
    return any(dim in dims for dim in UNSTRUCTURED_DIMS)


def _same_native_grid(da, target_grid):
    """Whether `target_grid` is on the same native unstructured grid as `da`.

    Parameters
    ----------
    da : xarray.DataArray
        Data on a native grid.
    target_grid : xarray.Dataset
        The reference data.

    Returns
    -------
    bool
        True when both have the same unstructured dimension, of the same size.
    """
    return any(
        dim in da.dims and target_grid.sizes.get(dim) == da.sizes[dim]
        for dim in UNSTRUCTURED_DIMS
    )


def _keep_native_area(final_ds, source_ds):
    """Copy the grid-cell area into an output file that stays on its native grid.

    The native (uxarray) plotting weights its averages by the model's cell
    area (and, for land, its land fraction; see adf_utils.cell_weights), which
    it reads from the regridded and baseline files.  On a lat/lon
    grid the plots weight by latitude instead, and the source grid's area would
    be wrong after regridding anyway, so it is only kept for native data.

    Parameters
    ----------
    final_ds : xarray.Dataset
        The dataset about to be written; updated in place.
    source_ds : xarray.Dataset
        The climo dataset it was made from.
    """
    if _is_unstructured(final_ds):
        for name in ("area", "landfrac", "landmask"):
            if name in source_ds:
                final_ds[name] = source_ds[name]


def _reuse_existing(out_file, find_inputs, overwrite, label, find_signature=None):
    """Whether an existing regrid output can be reused as it is.

    It can when it exists, 'cam_overwrite_regrid' is off and none of the files
    it was made from has changed since it was written.  A file that
    is out of date, or that is to be overwritten, is removed so that it is made
    again.

    Parameters
    ----------
    out_file : pathlib.Path
        The output file.
    find_inputs : callable
        Returns the climo (or observation) files it is made from; called only
        when `out_file` exists and is not to be overwritten.
    find_signature : callable, optional
        Returns the gridding settings (:func:`adf_utils.gridding_signature`)
        `out_file` must record, or ``None`` when no gridding is involved: for
        native climo gridded here (see :func:`_climo_gridding_signature`), a
        change of 'weights_file', 'regrid_method' or 'latlon_file' makes no
        input file newer, so it is caught this way.
    overwrite : bool
        'cam_overwrite_regrid'.
    label : str
        What the file is, for the message ("Regridded file", ...).

    Returns
    -------
    bool
        True to skip making it.
    """
    if not out_file.is_file():
        return False
    if not overwrite:
        newer = utils.newer_inputs(out_file, find_inputs())
        problem = (
            f"is older than its input ({utils.stale_note(newer)})" if newer else None
        )
        signature = find_signature() if (find_signature and not problem) else None
        if signature:
            with xr.open_dataset(out_file, decode_times=False) as out_ds:
                problem = utils.gridding_signature_problem(dict(out_ds.attrs), signature)
        if not problem:
            print(f"\t INFO: {label} already exists, skipping: {out_file}")
            return True
        print(f"\t INFO: {label} {problem}, so it will be made again: {out_file}")
    out_file.unlink()
    return False


def _climo_gridding_signature(adf, case_name, case_idx, climo_files):
    """The settings native climo is gridded with in this step, or None.

    Only a native-grid case that is not plotted natively and whose climo is
    still on its native grid (pre-made native climo, or climo made from native
    time series) is gridded here, by :func:`_to_latlon`; its regridded file
    records these settings so that a later run can tell whether they changed.

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object.
    case_name : str
        The case (or the baseline's name).
    case_idx : int or None
        The test case's position, or ``None`` for the baseline.
    climo_files : list
        The case's climo file(s) for the variable.

    Returns
    -------
    dict or None
        :func:`adf_utils.gridding_signature` of the weights file, method and
        'latlon_file' :func:`_to_latlon` uses, or ``None`` when nothing is
        gridded here.
    """
    if not getattr(adf, "native_grid", {}).get(case_name, False):
        return None
    if adf.plot_on_mesh(case_name) or not climo_files:
        return None
    with xr.open_dataset(climo_files[0], decode_times=False) as climo_ds:
        if not _is_unstructured(climo_ds):
            return None
    if case_idx is None:
        wgt_file = adf.latlon_wgt_files["baseline_wgts_file"]
        method = adf.latlon_regrid_method["baseline_regrid_method"]
        latlon_file = adf.latlon_files["baseline_latlon_file"]
    else:
        wgt_file = adf.latlon_wgt_files["test_wgts_file"][case_idx]
        method = adf.latlon_regrid_method["test_regrid_method"][case_idx]
        latlon_file = adf.latlon_files["test_latlon_file"][case_idx]
    return utils.gridding_signature(wgt_file, method, latlon_file, False)


def _to_latlon(adf, dset, var, case_name=None, save=False):
    """Put native-grid climo data onto its lat/lon grid, unless plotting natively.

    Usually the climo files of a native-grid case are on lat/lon already: the
    ADF grids its time series (into a "gridded" directory) and builds the
    climatologies from those.  Climo files made from native time series --
    pre-made ones, say -- arrive here still on the native grid, and are gridded
    with the case's weights file, so that the rest of this script only ever
    sees lat/lon data and treats it exactly like any other lat/lon case.

    For a case plotted on its mesh ('unstructured_plotting' set for it), or
    for data that is not on a native grid, `dset` is returned unchanged.

    Parameters
    ----------
    adf : AdfDiag
        The diagnostics object.
    dset : xarray.Dataset or None
        The climo dataset.
    var : str
        The variable to grid.
    case_name : str, optional
        The test case; omit it for the baseline.
    save : bool, optional
        Allow writing the gridded data to
        "gridded/{case}_{var}_gridded_climo_YYYY-YYYY.nc" under the case's
        climo directory.  It is written only when the case (or baseline) also
        sets 'save_gridded_climo: true' in the config file (default false):
        nothing in the ADF reads the copy back, and with pre-made climo
        ('calc_cam_climo: false') that directory is an input folder.

    Returns
    -------
    xarray.Dataset or None
        The data on a lat/lon grid (or `dset` unchanged, see above).
    """
    # Check the data first: lat/lon data needs nothing else from `adf`.
    if not _is_unstructured(dset):
        return dset
    if adf.plot_on_mesh(adf.data.ref_case_label if case_name is None else case_name):
        return dset

    if case_name is None:
        label = adf.data.ref_case_label
        wgt_file = adf.latlon_wgt_files["baseline_wgts_file"]
        method = adf.latlon_regrid_method["baseline_regrid_method"]
        latlon_file = adf.latlon_files["baseline_latlon_file"]
        climo_loc = adf.get_baseline_info("cam_climo_loc", required=True)
        years = (adf.climo_yrs["syear_baseline"], adf.climo_yrs["eyear_baseline"])
        save_flag = adf.get_baseline_info("save_gridded_climo")
    else:
        case_idx = adf.get_cam_info("cam_case_name", required=True).index(case_name)
        label = case_name
        wgt_file = adf.latlon_wgt_files["test_wgts_file"][case_idx]
        method = adf.latlon_regrid_method["test_regrid_method"][case_idx]
        latlon_file = adf.latlon_files["test_latlon_file"][case_idx]
        climo_loc = adf.get_cam_info("cam_climo_loc", required=True)[case_idx]
        years = (adf.climo_yrs["syears"][case_idx], adf.climo_yrs["eyears"][case_idx])
        save_flag = (adf.get_cam_info("save_gridded_climo") or [None] * (case_idx + 1))[case_idx]

    if not wgt_file:
        # Every variable of the case would fail the same way, so stop here:
        adf.end_diag_fail(
            f"'{label}' is on a native grid, but has no 'weights_file' to grid it "
            "to lat/lon.  Add one, or set 'unstructured_plotting: true' for this case."
        )

    adf.debug_log(f"regrid: gridding native '{var}' for '{label}' to lat/lon")
    gridded = utils.grid_to_latlon(
        dset,
        var,
        wgt_file=wgt_file,
        method=method,
        comp=adf.model_component,
        latlon_file=latlon_file,
    )
    # (grid_to_latlon carries hyam, hybm, P0 and the rest over, which the
    # vertical interpolation needs.)
    if utils.coarser_grid(dset, gridded) == "test":
        _note_once(
            ("gridding", label),
            f"\t    WARNING: The 'weights_file' of '{label}' grids it to a finer "
            f"lat/lon grid ({len(gridded.lat)}x{len(gridded.lon)}) than its native "
            "grid, which interpolates it to a resolution it does not have.  A "
            "map to a grid at least as coarse as the native one is better."
        )

    # A copy for the user to look at, only on request ('save_gridded_climo'):
    if save and save_flag:
        gridded_loc = Path(climo_loc) / "gridded"
        gridded_file = gridded_loc / utils.year_tagged_names(
            f"{label}_{var}_gridded_climo", *years
        )[0]
        try:
            gridded_loc.mkdir(parents=True, exist_ok=True)
            save_to_nc(gridded, gridded_file)
        except OSError as err:
            # The copy is optional, so a folder that cannot be written to
            # (pre-made climo in someone else's directory) must not stop the run:
            print(
                f"\t    WARNING: Could not save the gridded climo copy {gridded_file}"
                f" ('save_gridded_climo'): {err}"
            )
    return gridded


def save_to_nc(tosave, outname, attrs=None, proc=None):
    """Saves xarray variable to new netCDF file
    
    Parameters
    ----------
    tosave : xarray.Dataset or xarray.DataArray
        data to write to file
    outname : str or Path
        output netCDF file path
    attrs : dict, optional
        attributes dictionary for data
    proc : str, optional
        string to append to "Processing_info" attribute    
    """

    xo = tosave
    # deal with getting non-nan fill values.  An encoding given to to_netcdf
    # replaces the variable's own, so keep any time units it had (see
    # adf_diag.save_to_nc):
    def _enc(xname):
        kept = {key: val for key, val in xo[xname].encoding.items()
                if key in ('units', 'calendar')}
        return {'_FillValue': None, **kept}

    if isinstance(xo, xr.Dataset):
        enc_dv = {xname: _enc(xname) for xname in xo.data_vars}
    else:
        enc_dv = {}
    #End if
    enc_c = {xname: _enc(xname) for xname in xo.coords}
    enc = {**enc_c, **enc_dv}
    if attrs is not None:
        xo.attrs = attrs
    if proc is not None:
        origname = tosave.attrs.get('climatology_files', 'unknown')
        xo.attrs['Processing_info'] = f"Start from file {origname}. " + proc
    xo.to_netcdf(outname, format='NETCDF4', encoding=enc)

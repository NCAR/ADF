"""The variable-defaults setting pct_diff_panel (true or false).

A percent change only means something for a field that does not change sign,
so the percent-difference panel is off unless the variable defaults turn it
on, for the whole variable or for one plot type.
"""

import sys
import warnings
from pathlib import Path

import pytest  # pylint: disable=import-error

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

sys.path.append(str(Path(__file__).parents[2]))


@pytest.fixture(name="pf")
def _pf():
    return pytest.importorskip("plotting_functions")


# pylint: disable=protected-access


@pytest.mark.parametrize("setting", [None, False, "absent"])
def test_off_by_default(pf, setting):
    """Unset or false: left out, with the "off" note."""
    kwargs = {} if setting == "absent" else {"pct_diff_panel": setting}
    assert pf._pct_panel_note(kwargs) == pf.PCT_OFF_MESSAGE


def test_true_draws_quietly(pf):
    """true: drawn, with no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert pf._pct_panel_note({"pct_diff_panel": True}) is None


def test_plot_section_wins(pf):
    """A setting in the plot type's section wins over the top-level one."""
    kwargs = {
        "pct_diff_panel": True,
        "plot_type": "zonal_mean",
        "zonal_mean": {"pct_diff_panel": False},
    }
    assert pf._pct_panel_note(kwargs) == pf.PCT_OFF_MESSAGE
    # another plot type takes the top-level setting:
    kwargs["plot_type"] = "polar_map"
    assert pf._pct_panel_note(kwargs) is None


def test_section_can_turn_it_on(pf):
    """A section can turn the panel on for one plot type only."""
    kwargs = {"plot_type": "polar_map", "polar_map": {"pct_diff_panel": True}}
    assert pf._pct_panel_note(kwargs) is None
    kwargs["plot_type"] = "zonal_mean"
    assert pf._pct_panel_note(kwargs) == pf.PCT_OFF_MESSAGE


@pytest.mark.parametrize("setting", ["auto", "always", "check", "yes", 1.5])
def test_unknown_setting_warns_and_leaves_it_out(pf, setting):
    """A value other than true or false warns and leaves the panel out."""
    with pytest.warns(UserWarning, match="pct_diff_panel"):
        note = pf._pct_panel_note({"pct_diff_panel": setting})
    assert note == pf.PCT_OFF_MESSAGE


@pytest.mark.parametrize(
    "path", ["adf_variable_defaults.yaml", "adf_variable_defaults_era5-1deg.yaml"]
)
def test_defaults_turn_it_on_only_for_one_signed_fields(path):
    """The shipped defaults turn the panel on for PRECT but not for U, T or TAUX."""
    yaml = pytest.importorskip("yaml")
    defaults = yaml.safe_load((Path(__file__).parents[2] / path).read_text())
    for var in ("PRECT", "Q", "SWCF", "CLDTOT"):
        assert defaults[var]["pct_diff_panel"] is True, var
    for var in ("U", "V", "T", "TAUX", "TAUY", "PSL", "RESTOM", "SHFLX"):
        assert "pct_diff_panel" not in (defaults[var] or {}), var

"""The LENS2 band on the global-mean time series is cut to the model's years.

LENS2 covers 1850-2100.  Drawn whole, it squeezes a run numbered from year 1,
or any short run, against one edge of the axis.  global_mean_timeseries keeps
only the LENS2 years within LENS2_PAD_YEARS of the model years, and leaves
LENS2 off when there are none.
"""

import sys
from pathlib import Path

import pytest

# Skip rather than fail collection when the science stack is absent, as in a
# local run outside the ADF environment.  CI runs these in the full ADF
# environment (.github/workflows/ADF_unit_tests.yaml), where a skip is a failure.
np = pytest.importorskip("numpy")
xr = pytest.importorskip("xarray")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

sys.path.append(str(Path(__file__).parents[3] / "scripts" / "plotting"))
sys.path.append(str(Path(__file__).parents[2]))

# pylint: disable-next=import-error,wrong-import-position
import global_mean_timeseries as gmt  # noqa: E402


def _lens2():
    """A small stand-in for a LENS2 file: 3 members, 1850-2100."""
    years = np.arange(1850, 2101)
    return xr.DataArray(
        np.ones((3, years.size)), dims=("M", "year"), coords={"year": years}
    )


def _series(first, last):
    years = np.arange(first, last + 1)
    return xr.DataArray(np.zeros(years.size), dims="year", coords={"year": years})


def test_cut_to_model_years_plus_padding():
    """A 1995-2004 run keeps LENS2 from 1990 to 2009."""
    kept = gmt.lens2_in_model_years(_lens2(), [_series(1995, 2004).year])
    assert int(kept.year.min()) == 1995 - gmt.LENS2_PAD_YEARS
    assert int(kept.year.max()) == 2004 + gmt.LENS2_PAD_YEARS
    assert kept.sizes["M"] == 3


def test_span_covers_every_case_and_the_baseline():
    """The span runs from the earliest first year to the latest last year."""
    kept = gmt.lens2_in_model_years(
        _lens2(), [_series(1980, 1990).year, _series(2000, 2014).year]
    )
    assert int(kept.year.min()) == 1975
    assert int(kept.year.max()) == 2019


def test_clipped_at_the_ends_of_lens2():
    """Padding past 1850 or 2100 keeps what LENS2 has."""
    kept = gmt.lens2_in_model_years(_lens2(), [_series(1850, 1855).year])
    assert int(kept.year.min()) == 1850
    assert int(kept.year.max()) == 1860


def test_no_overlap_gives_none():
    """A run numbered from year 1 is nowhere near LENS2, so LENS2 is left off."""
    assert gmt.lens2_in_model_years(_lens2(), [_series(1, 10).year]) is None


def test_no_model_years_gives_none():
    """With no series to compare, there are no years to keep."""
    assert gmt.lens2_in_model_years(_lens2(), []) is None


class _Lens2:  # pylint: disable=too-few-public-methods
    """The parts of Lens2Data that make_plot uses."""

    def __init__(self, field, data):
        self.field = field
        self.has_lens = data is not None
        self.lens2 = None if data is None else xr.Dataset({field: data})


def test_plot_leaves_lens2_off_for_year_one_runs(capsys):
    """make_plot draws the cases on their own years, without a LENS2 line."""
    fig, ax = gmt.make_plot({"353": _series(1, 10)}, _Lens2("SWCF", _lens2()))
    labels = [line.get_label() for line in ax.get_lines()]
    assert "LENS2" not in labels
    assert ax.get_xlim()[1] < 100
    assert "LENS2 is left off" in capsys.readouterr().out
    matplotlib.pyplot.close(fig)


def test_plot_draws_lens2_for_a_historical_run():
    """With overlapping years, the LENS2 mean is drawn, cut to the run."""
    fig, ax = gmt.make_plot({"hist": _series(1995, 2004)}, _Lens2("SWCF", _lens2()))
    lens_line = [line for line in ax.get_lines() if line.get_label() == "LENS2"]
    assert len(lens_line) == 1
    xdata = lens_line[0].get_xdata()
    assert xdata.min() == 1990 and xdata.max() == 2009
    matplotlib.pyplot.close(fig)

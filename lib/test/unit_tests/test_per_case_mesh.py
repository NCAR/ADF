"""'unstructured_plotting' set per case, and the mesh-wins rule.

Each test case and the baseline can set 'unstructured_plotting' in its own
config section; one that does not takes the value in 'diag_basic_info'.  A
case is plotted on its mesh only when it is on a native grid.  A test case and
the baseline are compared on a mesh when either is plotted on one: the test
case's mesh first, else the baseline's.  When neither is, the comparison is on
lat/lon.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest  # pylint: disable=import-error

# adf_info pulls in the science stack, which CI does not install:
pytest.importorskip("numpy")
pytest.importorskip("xarray")

sys.path.append(str(Path(__file__).parents[2]))

# pylint: disable=import-error,wrong-import-position
from adf_dataset import AdfData  # noqa: E402
from adf_info import mesh_requests  # noqa: E402
from mesh_fakes import mesh_settings  # noqa: E402

# pylint: enable=import-error,wrong-import-position


# Reading the config file
# -----------------------
def test_basic_info_is_the_default_for_every_case():
    """No per-case settings: every case takes 'diag_basic_info'."""
    assert mesh_requests(True, ["a", "b"], None, "base", None) == {
        "a": True,
        "b": True,
        "base": True,
    }
    assert mesh_requests(None, ["a"], None, "base", None) == {"a": False, "base": False}


def test_a_case_setting_overrides_the_default():
    """A case's own setting wins; the others keep the default."""
    assert mesh_requests(False, ["a", "b"], [True, None], "base", None) == {
        "a": True,
        "b": False,
        "base": False,
    }
    assert mesh_requests(True, ["a"], [False], "base", False) == {
        "a": False,
        "base": False,
    }


def test_observations_have_no_setting():
    """Against observations only the test cases are listed."""
    assert mesh_requests(True, ["a"], None) == {"a": True}


# Plotting on the mesh, and which mesh a comparison is on
# -------------------------------------------------------
def _settings(case, base, case_native=True, base_native=True, compare_obs=False):
    return SimpleNamespace(
        **mesh_settings(
            {"case": case, "base": base},
            {"case": case_native, "base": base_native},
            compare_obs=compare_obs,
        )
    )


def test_only_native_cases_are_plotted_on_a_mesh():
    """A lat/lon case that sets the flag has no mesh to be plotted on."""
    adf = _settings(True, True, case_native=False)
    assert not adf.plot_on_mesh("case")
    assert adf.plot_on_mesh("base")
    assert not adf.plot_on_mesh("Obs")


@pytest.mark.parametrize(
    "case, base, case_native, base_native, expected",
    [
        (True, False, True, True, "test"),  # the test case's mesh
        (True, True, True, True, "test"),  # both: the test case's mesh wins
        (
            False,
            True,
            True,
            True,
            "baseline",
        ),  # native case gridded, onto the baseline's mesh
        (False, True, False, True, "baseline"),  # lat/lon case onto the baseline's mesh
        (True, False, True, False, "test"),  # lat/lon baseline onto the case's mesh
        (False, False, True, True, None),  # both gridded: lat/lon
        (True, True, False, False, None),  # both lat/lon: the flag does nothing
    ],
)
def test_the_mesh_wins(case, base, case_native, base_native, expected):
    """The comparison is on a mesh when either side is plotted on one."""
    adf = _settings(case, base, case_native, base_native)
    assert adf.comparison_mesh("case") == expected


def test_against_observations_only_the_case_counts():
    """Observations are never on a mesh, whatever the baseline name holds."""
    adf = SimpleNamespace(
        **mesh_settings({"case": False}, {"case": True}, base="Obs", compare_obs=True)
    )
    assert adf.comparison_mesh("case") is None
    adf = SimpleNamespace(
        **mesh_settings({"case": True}, {"case": True}, base="Obs", compare_obs=True)
    )
    assert adf.comparison_mesh("case") == "test"


def test_unstructured_plotting_is_any_case_on_a_mesh():
    """The run-wide property: true when at least one case is on its mesh."""
    assert _settings(False, True).unstructured_plotting
    assert not _settings(False, False).unstructured_plotting
    assert not _settings(True, True, False, False).unstructured_plotting


# Loader keyword arguments
# ------------------------
def _data(case, base, case_native=True, base_native=True):
    data = AdfData.__new__(AdfData)
    data.adf = _settings(case, base, case_native, base_native)
    data.adf.mesh_files = {
        "test_mesh_file": ["case_mesh.nc"],
        "baseline_mesh_file": "base_mesh.nc",
    }
    data.case_names = ["case"]
    data.ref_case_label = "base"
    return data


def test_mesh_kwargs_follow_the_comparison():
    """A case reads its files on the mesh it is compared on."""
    on_case = _data(True, False)
    assert on_case.mesh_kwargs("case") == {
        "unstructured_plotting": True,
        "mesh_file": "case_mesh.nc",
    }
    # The baseline is gridded, so it is read on lat/lon (its copy on the
    # case's mesh comes from AdfData._reference_files):
    assert on_case.mesh_kwargs("base") == {}

    on_base = _data(False, True)
    # The loader picks the baseline's mesh for the case (AdfData._regrid_files):
    assert on_base.mesh_kwargs("case") == {"unstructured_plotting": True}
    assert on_base.mesh_kwargs("base") == {
        "unstructured_plotting": True,
        "mesh_file": "base_mesh.nc",
    }

    latlon = _data(False, False)
    assert latlon.mesh_kwargs("case") == latlon.mesh_kwargs("base") == {}


def test_native_header_field_is_per_case():
    """A native case drawn on lat/lon gets native header numbers; one on its mesh not."""
    data = _data(False, True)
    data.adf.native_grid = {"case": True, "base": True}
    # pylint: disable-next=protected-access
    data._native_fields = {"probe": None}
    assert data.native_header_field("base", "T", "ANN", baseline=True) is None

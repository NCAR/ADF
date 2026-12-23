"""Per-case 'unstructured_plotting' settings for the tests' stand-in ADF objects.

The stand-ins are SimpleNamespace objects, so they cannot carry AdfInfo's
properties; this hands them AdfInfo's own ``plot_on_mesh`` and
``comparison_mesh``, bound to the settings a test gives, so that the tests use
the same rules as a real run.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parents[2]))


def mesh_settings(requested, native, base="base", compare_obs=False):
    """Keyword arguments for a stand-in ADF object.

    Parameters
    ----------
    requested : dict
        Case (or baseline) name -> its 'unstructured_plotting' setting.
    native : dict
        Case (or baseline) name -> whether it is on a native grid.
    base : str, optional
        The baseline's name.
    compare_obs : bool, optional
        Whether the reference is observations.

    Returns
    -------
    dict
        ``plot_on_mesh``, ``comparison_mesh`` and ``unstructured_plotting``.
    """
    from adf_info import AdfInfo  # pylint: disable=import-outside-toplevel,import-error

    info = AdfInfo.__new__(AdfInfo)
    # The private attributes AdfInfo.__init__ sets for these methods:
    # pylint: disable=protected-access,attribute-defined-outside-init
    info._AdfInfo__mesh_requested = dict(requested)
    info._AdfInfo__native_grid = dict(native)
    info._AdfInfo__base_name = base
    info._AdfInfo__compare_obs = compare_obs
    return {
        "plot_on_mesh": info.plot_on_mesh,
        "comparison_mesh": info.comparison_mesh,
        "unstructured_plotting": info.unstructured_plotting,
    }

"""
Collection of python unit tests
for the "AdfBase" class.
"""

# +++++++++++++++++++++++
# Import required modules
# +++++++++++++++++++++++

import unittest
import sys
import os
import os.path
from contextlib import chdir
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp
from unittest.mock import patch

# Set relevant path variables:
_CURRDIR = os.path.abspath(os.path.dirname(__file__))
_ADF_LIB_DIR = os.path.join(_CURRDIR, os.pardir, os.pardir)

# Add ADF "lib" directory to python path:
sys.path.append(_ADF_LIB_DIR)

# Import AdfBase class
from adf_base import AdfBase  # pylint: disable=import-error
from adf_base import AdfError  # pylint: disable=import-error

# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Main AdfBase testing routine, used when script is run directly
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


class AdfBaseTestRoutine(unittest.TestCase):
    """
    Runs all of the unit tests
    for the AdfBase class.  Ideally
    this set of tests will provide
    complete code coverage for AdfBase.
    """

    def setUp(self):
        """Keep each test's logs separate from other tests and user files."""
        log_dir = mkdtemp()
        self.addCleanup(rmtree, log_dir)
        self.enterContext(chdir(log_dir))

    def test_adfbase_debug_create(self):
        """
        Check that the Adfbase class can
        be initialized properly when the
        debug flag is set, and that a
        debug log file is created.
        """

        # Create AdfBase object with debug setting:
        adf_test = AdfBase(debug=True)

        # Grab debug log name
        debug_fname = adf_test.debug_fname

        # Assert that new object is of the "AdfBase" class:
        self.assertIsInstance(adf_test, AdfBase)

        # Assert that ADF debug log file exists in local directory:
        self.assertTrue(os.path.exists(debug_fname))

    def test_adfbase_bad_debug(self):
        """
        Check that the Adfbase class
        throws the proper error if a bad
        value is passed-in via the "debug" variable.
        """

        # Set error message:
        ermsg = "'debug' must be a boolean type (True or False)"

        # Expect a Type error:
        with self.assertRaises(TypeError) as typerr:

            # Create AdfBase object with bad debug setting:
            AdfBase(debug=5)

        # Check that error message matches what's expected:
        self.assertEqual(ermsg, str(typerr.exception))

    def test_adfbase_debug_nothing(self):
        """
        Check that using the "debug_log" method
        without debugging enabled does nothing.
        """

        # Create AdfBase object with no debug setting:
        adf_test = AdfBase()

        # Call "debug_log" method:
        adf_test.debug_log("test")

        # Grab debug log name
        debug_fname = adf_test.debug_fname

        # Check that no log file exists:
        self.assertFalse(os.path.exists(debug_fname))

    def test_adfbase_debug_write(self):
        """
        Check that using the "debug_log" method
        with debugging enabled properly writes
        a message to the debug log file.
        """

        # Create AdfBase object with debug setting:
        adf_test = AdfBase(debug=True)

        # Grab debug log name
        debug_fname = adf_test.debug_fname

        # Call "debug_log" method:
        adf_test.debug_log("test")

        # Check that debug log exists:
        self.assertTrue(os.path.exists(debug_fname))

        # If debug log exists, then open file:
        if os.path.exists(debug_fname):

            # Open log file:
            with open(debug_fname, encoding="UTF-8") as logfil:

                # Extract file contents:
                log_text = logfil.read()

                # Check that log text matches what was written:
                self.assertEqual("DEBUG:ADF:test\n", log_text)

    def test_debug_log_separate_files(self):
        """Keep both logs usable when the clock ticks between instances."""
        with patch("adf_base.datetime") as clock:
            now = datetime(2026, 1, 1)
            clock.now.side_effect = [now, now.replace(second=1)]
            first = AdfBase(debug=True)
            second = AdfBase(debug=True)

        first.debug_log("one")
        second.debug_log("two")
        first.debug_log("three")

        self.assertEqual(
            Path(first.debug_fname).read_text(encoding="utf-8"),
            "DEBUG:ADF:one\nDEBUG:ADF:three\n",
        )
        self.assertEqual(
            Path(second.debug_fname).read_text(encoding="utf-8"), "DEBUG:ADF:two\n"
        )

    def test_debug_log_same_second(self):
        """Append each message once when both instances name the same file."""
        with patch("adf_base.datetime") as clock:
            now = datetime(2026, 1, 1)
            clock.now.side_effect = [now, now.replace(microsecond=1)]
            first = AdfBase(debug=True)
            first.debug_log("one")
            second = AdfBase(debug=True)

        second.debug_log("two")
        self.assertEqual(first.debug_fname, second.debug_fname)
        self.assertEqual(
            Path(first.debug_fname).read_text(encoding="utf-8"),
            "DEBUG:ADF:one\nDEBUG:ADF:two\n",
        )

    def test_debug_log_configured_root(self):
        """Write to the ADF file without sending messages to a root handler."""
        with self.assertNoLogs(level="DEBUG"):
            adf = AdfBase(debug=True)
            adf.debug_log("test")
        self.assertEqual(
            Path(adf.debug_fname).read_text(encoding="utf-8"), "DEBUG:ADF:test\n"
        )

    def test_debug_log_copy(self):
        """Keep the original log destination when copying an ADF object."""
        original = AdfBase(debug=True)
        duplicate = deepcopy(original)
        duplicate.debug_log("copy")
        self.assertEqual(
            Path(original.debug_fname).read_text(encoding="utf-8"), "DEBUG:ADF:copy\n"
        )

    def test_adfbase_script_end_fail(self):
        """
        Check that using "end_diag_fail" raises
        the correct exception and error message
        """

        # Create AdfBase object:
        adf_test = AdfBase()

        # Expect a Type error:
        with self.assertRaises(AdfError) as adferr:

            # Call "end_diag_fail" method:
            adf_test.end_diag_fail("test")

        # Check that error message matches what's expected:
        self.assertEqual("test", str(adferr.exception))


# ++++++++++++++++++++++++++++++++++++++++++++++++
# Run unit tests if this script is called directly
# ++++++++++++++++++++++++++++++++++++++++++++++++

if __name__ == "__main__":
    unittest.main()

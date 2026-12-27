"""
Base class for the Atmospheric
Diagnostics Framework (ADF).  All
other ADF classes inherit from this
class.

Currently this class only does two things:

1.  Creates a debug logger, if requested.

2.  Defines an ADF-specific function to end
    the diagnostics program, if need be.
"""

# ++++++++++++++++++++++++++++++
# Import standard python modules
# ++++++++++++++++++++++++++++++

import logging
import weakref
from datetime import datetime

# +++++++++++++++++++++++++
# ADF Error-handling class
# +++++++++++++++++++++++++


class AdfError(RuntimeError):
    """Class used to handle ADF value errors
    (e.g., log user errors without backtrace)"""


class _DebugLogger(logging.Logger):
    """Log to one ADF file without registering a shared logger by name."""

    def __init__(self, filename):
        super().__init__("ADF", level=logging.DEBUG)
        self.propagate = False
        self._handler = logging.FileHandler(filename, errors="backslashreplace")
        self._handler.setFormatter(logging.Formatter(logging.BASIC_FORMAT))
        self.addHandler(self._handler)
        weakref.finalize(self, self._handler.close)

    def __reduce__(self):
        # Logger normally restores by name, but this logger belongs to one file.
        return type(self), (self._handler.baseFilename,)


# +++++++++++++++++
# Define base class
# +++++++++++++++++


class AdfBase:
    """
    Base class for the ADF
    """

    def __init__(self, debug=False):
        """
        Initialize CAM diagnostics object.
        """

        # Check that debug is in fact a boolean,
        # in order to avoid accidental boolean evaluation:
        if not isinstance(debug, bool):
            raise TypeError("'debug' must be a boolean type (True or False)")

        # Format the datetime object to a string without microseconds
        self.__debug_fname = (
            f"ADF_debug_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}.log"
        )

        # Create debug log, if requested:
        self.__debug_log = _DebugLogger(self.__debug_fname) if debug else None

    #########

    # Create property needed to return the name of the debug log file (debug_fname) to user:
    @property
    def debug_fname(self):
        """Return the "debug_fname" string to the user."""
        return self.__debug_fname

    def debug_log(self, msg: str):
        """
        Write message to debug log, if enabled.
        """

        # If debug log exists, then write message to log:
        if self.__debug_log:
            self.__debug_log.debug(msg)

    #########

    def end_diag_fail(self, msg: str):
        """
        Prints message to log and screen,
        and then exits program with an
        ADF-specific error.
        """

        # Print message to log, if applicable:
        self.debug_log(msg)

        print("\n")
        raise AdfError(msg)


# ++++++++++++++++++++
# End Class definition
# ++++++++++++++++++++

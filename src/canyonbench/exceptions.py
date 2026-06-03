"""Exception types for expected, user-correctable failures.

Each is raised with a message that names the offending file, field, or value,
so the problem can be fixed in the input rather than debugged in the code.
Catch ``CanyonBenchError`` to handle all of them.
"""


class CanyonBenchError(Exception):
    """Base class for expected CanyonBench failures."""


class DataValidationError(CanyonBenchError):
    """Input data or configuration violates a documented benchmark contract."""


class ExternalToolError(CanyonBenchError):
    """An external executable (ffmpeg, ffprobe, swift) is missing or failed."""


class BudgetExceededError(CanyonBenchError):
    """A run would exceed its configured request or cost cap."""

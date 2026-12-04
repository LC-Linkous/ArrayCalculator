##--------------------------------------------------------------------\
#   ArrayCalculator  arraycalculator/__init__.py
#
#   AntennaCAT-compatible linear antenna array synthesis calculator.
#
#       from arraycalculator import ArrayCalculator, ArrayEvaluator
#       from arraycalculator.binomial_array import BinomialArray
#
#   Command line: `arraycalculator <subcommand> ...` once installed, or
#   `python -m arraycalculator <subcommand> ...`.
##--------------------------------------------------------------------\

# The one place the version is written; pyproject.toml reads it from here.
__version__ = "1.0.0"

from .array_calculator import ArrayCalculator, cli, main  # noqa: E402
from .array_common import ArrayCommon, ArrayWarning, C_LIGHT, MAX_ELEMENTS  # noqa: E402
from .array_evaluator import ArrayEvaluator              # noqa: E402

__all__ = ["ArrayCalculator", "ArrayCommon", "ArrayEvaluator", "ArrayWarning",
           "C_LIGHT", "MAX_ELEMENTS", "cli", "main", "__version__"]

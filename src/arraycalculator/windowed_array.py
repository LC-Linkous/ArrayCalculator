#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  windowed_array.py
#
#   One entry point for all ten closed-form amplitude tapers, selected
#   by name:
#
#       arraycalculator windowed_array --taper hann -N 16
#
#   This is an ALTERNATIVE to the dedicated subcommands (hann_array,
#   kaiser_array, ...), not a replacement for them. It is a selector
#   only: TAPERS maps each taper name to the class that already
#   implements it, and WindowedArray hands the run to that class. No
#   taper formula lives here, so the two ways of running a taper cannot
#   drift apart -- `windowed_array --taper hann` and `hann_array` execute
#   the same code and produce the same output, return value, CSV and
#   plot.
#
#   Meant for a harness (a script, AntennaCAT, an agent) that wants to
#   sweep tapers by changing one argument rather than the subcommand.
#   The names are discoverable with `arraycalculator help --json`.
##--------------------------------------------------------------------\

from .array_common import ArrayCommon
from .uniform_array import UniformArray
from .binomial_array import BinomialArray
from .triangular_array import TriangularArray
from .bartlett_array import BartlettArray
from .cosine_array import CosineArray
from .cosine_squared_array import CosineSquaredArray
from .hann_array import HannArray
from .hamming_array import HammingArray
from .blackman_array import BlackmanArray
from .kaiser_array import KaiserArray


# taper name -> (class, name of its driver method, dedicated subcommand).
# The per-taper classes are the single definition of each distribution.
TAPERS = {
    "uniform": (UniformArray, "uniform_array_calculator", "uniform_array"),
    "binomial": (BinomialArray, "binomial_array_calculator", "binomial_array"),
    "triangular": (TriangularArray, "triangular_array_calculator", "triangular_array"),
    "bartlett": (BartlettArray, "bartlett_array_calculator", "bartlett_array"),
    "cosine": (CosineArray, "cosine_array_calculator", "cosine_array"),
    "cosine_squared": (CosineSquaredArray, "cosine_squared_array_calculator",
                       "cosine_squared_array"),
    "hann": (HannArray, "hann_array_calculator", "hann_array"),
    "hamming": (HammingArray, "hamming_array_calculator", "hamming_array"),
    "blackman": (BlackmanArray, "blackman_array_calculator", "blackman_array"),
    "kaiser": (KaiserArray, "kaiser_array_calculator", "kaiser_array"),
}

# Options that only some tapers understand. Giving one to a taper that
# would ignore it is an error (see the CLI validation), never a no-op.
TAPER_OPTIONS = {
    "beta": ("kaiser",),
    "window_def": ("hann", "hamming", "blackman"),
}


class WindowedArray(ArrayCommon):
    def __init__(self, args, taper=None):
        super().__init__(args)
        self.args = args
        # Passed explicitly, or read from args.taper (the CLI's --taper).
        self.taper = taper or getattr(args, "taper", None)

    def _entry(self, taper=None):
        key = taper or self.taper
        if key not in TAPERS:
            raise ValueError("unknown taper %r; choose from %s"
                             % (key, ", ".join(TAPERS)))
        return TAPERS[key]

    def taper_object(self, taper=None):
        # The dedicated class for this taper, built on the same arguments.
        return self._entry(taper)[0](self.args)

    # --- synthesis (delegated) -------------------------------------------
    def amplitudes(self, N, taper=None):
        return self.taper_object(taper).amplitudes(N)

    def hpbw(self, N, taper=None):
        return self.hpbw_rad(self.amplitudes(N, taper))

    def directivity(self, N, d_over_lambda, amps):
        # Exact pattern-integral directivity: correct for any spacing
        # (including grating lobes) and any --scan angle.
        return self.directivity_integral(amps, d_over_lambda=d_over_lambda)

    # --- driver ------------------------------------------------------------
    def windowed_array_calculator(self):
        cls, driver, _ = self._entry()
        return getattr(cls(self.args), driver)()

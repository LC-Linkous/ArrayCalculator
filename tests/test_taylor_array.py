#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_taylor_array.py
#
#   Tests for the Taylor n-bar synthesis (taylor_array.py): the published
#   coefficient formula, the achieved sidelobe level, and the warning
#   raised when nbar cannot deliver the requested design level.
##--------------------------------------------------------------------\

import math
import warnings

import numpy as np
import pytest

from arraycalculator.array_calculator import ArrayCalculator
from arraycalculator.array_common import ArrayWarning
from arraycalculator.taylor_array import TaylorArray
from test_helpers import make_args


def _reference_taylor(N, sll_db, nbar):
    # Independent statement of the Taylor n-bar distribution (Balanis /
    # Hansen), written with gamma-function-free products in a different
    # order from the implementation.
    A = math.acosh(10.0 ** (sll_db / 20.0)) / math.pi
    s2 = nbar ** 2 / (A ** 2 + (nbar - 0.5) ** 2)
    x = (np.arange(N) - (N - 1) / 2.0) / N
    w = np.ones(N)
    for m in range(1, nbar):
        num = np.prod([1.0 - m ** 2 / (s2 * (A ** 2 + (n - 0.5) ** 2))
                       for n in range(1, nbar)])
        den = 2.0 * np.prod([1.0 - m ** 2 / n ** 2
                             for n in range(1, nbar) if n != m])
        w += 2.0 * (-1) ** (m + 1) * num / den * np.cos(2.0 * math.pi * m * x)
    return w


class TestTaylorSynthesis:
    @pytest.mark.parametrize("N,sll,nbar", [(20, 30, 5), (20, 25, 4), (40, 35, 6),
                                            (33, 30, 5), (16, 20, 3)])
    def test_matches_reference_formula(self, N, sll, nbar):
        t = TaylorArray(make_args(elements=N))
        amps, R, sigma = t.amplitudes(N, sll, nbar)
        ref = _reference_taylor(N, sll, nbar)
        assert np.allclose(amps / amps.max(), ref / ref.max(), atol=1e-12)
        assert R == pytest.approx(10.0 ** (sll / 20.0))
        assert sigma > 1.0

    def test_known_values(self):
        # scipy.signal.windows.taylor(20, nbar=5, sll=30, norm=False),
        # normalised to its peak (first half; the taper is symmetric).
        t = TaylorArray(make_args(elements=20))
        amps, _, _ = t.amplitudes(20, 30, 5)
        half = (amps / amps.max())[:10]
        assert np.allclose(half, [0.255904, 0.299183, 0.380363, 0.488239,
                                  0.607479, 0.723238, 0.825345, 0.908344,
                                  0.968164, 1.0], atol=2e-6)

    @pytest.mark.parametrize("N", range(4, 30))
    def test_symmetric_and_positive(self, N):
        t = TaylorArray(make_args(elements=N))
        amps, _, _ = t.amplitudes(N, 30, 5)
        assert np.allclose(amps, amps[::-1])
        assert np.all(amps > 0)

    def test_nbar_one_is_uniform(self):
        t = TaylorArray(make_args(elements=12))
        amps, _, _ = t.amplitudes(12, 30, 1)
        assert np.allclose(amps, 1.0)

    @pytest.mark.parametrize("N,sll,nbar", [(20, 30, 5), (40, 35, 6), (64, 25, 4),
                                            (100, 40, 8)])
    def test_design_level_met(self, N, sll, nbar):
        t = TaylorArray(make_args(elements=N))
        amps, _, _ = t.amplitudes(N, sll, nbar)
        assert t.achieved_sidelobe_db(amps) == pytest.approx(-sll, abs=0.5)

    def test_far_sidelobes_decay(self):
        # Unlike Dolph, lobes beyond nbar fall away.
        t = TaylorArray(make_args(elements=40))
        amps, _, _ = t.amplitudes(40, 30, 5)
        theta = np.linspace(0.0, 90.0, 20001)
        af = t.array_factor(amps, theta, d_over_lambda=0.5, scan_deg=90.0)
        af_db = 20 * np.log10(np.clip(af / af.max(), 1e-12, None))
        assert af_db[theta < 30.0].max() < -36.0

    def test_bad_arguments(self):
        t = TaylorArray(make_args(elements=10))
        for bad in ((1, 30, 5), (10, 0, 5), (10, 30, 0)):
            with pytest.raises(ValueError):
                t.amplitudes(*bad)

    def test_nbar_minimum(self):
        # nbar >= 2 A^2 + 1/2 with A = arccosh(R) / pi
        assert TaylorArray.nbar_minimum(20) == 3
        assert TaylorArray.nbar_minimum(30) == 4
        assert TaylorArray.nbar_minimum(40) == 7


class TestTaylorDesignLevelWarning:
    def _run(self, argv, capsys):
        shell = ArrayCalculator(argv)
        shell.main(shell.getArgs())
        return capsys.readouterr().out

    def test_good_design_is_quiet(self, capsys):
        out = self._run(["taylor_array", "-N", "20", "-sll", "30", "-nbar", "5"], capsys)
        assert "[!]" not in out

    def test_nbar_too_small_warns(self, capsys):
        # Used to print the 40 dB design level and say nothing while the
        # array actually delivered about -28 dB.
        out = self._run(["taylor_array", "-N", "20", "-sll", "40", "-nbar", "2"], capsys)
        assert "[!] Warning: peak sidelobe is -28.07 dB" in out
        assert "below the minimum of 7" in out

    def test_nbar_too_large_for_n_warns(self, capsys):
        out = self._run(["taylor_array", "-N", "10", "-sll", "30", "-nbar", "50"], capsys)
        assert "[!] Warning: peak sidelobe is" in out
        assert "too large for N=10" in out

    def test_variable_return_raises_python_warning(self, capsys):
        shell = ArrayCalculator(["taylor_array", "-N", "20", "-sll", "40",
                                 "-nbar", "2", "--variable_return"])
        with pytest.warns(ArrayWarning, match="short of the -40 dB design level"):
            shell.main(shell.getArgs())
        assert capsys.readouterr().out == ""        # stdout stays clean
        assert len(shell.getCalcedParams()) == 3

    def test_variable_return_good_design_no_warning(self):
        shell = ArrayCalculator(["taylor_array", "-N", "20", "-sll", "30",
                                 "--variable_return"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            shell.main(shell.getArgs())


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))

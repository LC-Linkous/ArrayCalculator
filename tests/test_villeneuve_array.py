#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_villeneuve_array.py
#
#   Tests for the Villeneuve array (villeneuve_array.py): discrete analog
#   of Taylor. Defining guarantee: the peak sidelobe lands at the design
#   level, with near-in sidelobes held there and the rest decaying.
##--------------------------------------------------------------------\

import numpy as np
import pytest

from arraycalculator.villeneuve_array import VilleneuveArray
from arraycalculator.array_calculator import ArrayCalculator
from test_helpers import make_args, peak_sidelobe_db


class TestVilleneuveSynthesis:
    def test_length_and_symmetry(self):
        v = VilleneuveArray(make_args(elements=20, sidelobe_level=30, nbar=6))
        for N in [16, 20, 24, 30]:
            amps, _, _ = v.amplitudes(N, 30, 6)
            assert len(amps) == N
            assert np.allclose(amps, amps[::-1], atol=1e-6)

    def test_sigma_geq_one(self):
        v = VilleneuveArray(make_args(elements=20, sidelobe_level=30, nbar=6))
        _, _, sigma = v.amplitudes(20, 30, 6)
        assert sigma >= 1.0


class TestVilleneuvePattern:
    @pytest.mark.parametrize("N,sll,nbar", [
        (20, 30, 6), (20, 25, 5), (30, 35, 8), (40, 40, 10),
    ])
    def test_peak_sidelobe_hits_target(self, N, sll, nbar):
        v = VilleneuveArray(make_args(elements=N, sidelobe_level=sll, nbar=nbar))
        amps, _, _ = v.amplitudes(N, sll, nbar)
        assert peak_sidelobe_db(v, amps) == pytest.approx(-sll, abs=0.5)

    def test_main_beam_broadside(self):
        v = VilleneuveArray(make_args(elements=20, sidelobe_level=30, nbar=6))
        amps, _, _ = v.amplitudes(20, 30, 6)
        theta, af, _ = v.pattern_sweep(amps)
        assert theta[np.argmax(af)] == pytest.approx(90.0, abs=0.5)


class TestVilleneuveCLI:
    def test_variable_return(self):
        shell = ArrayCalculator(["villeneuve_array", "-N", "20", "-sll", "30",
                                 "-nbar", "6", "--variable_return"])
        shell.main(shell.getArgs())
        amps, hpbw, d0_db, sll, sigma = shell.getCalcedParams()
        assert sll == pytest.approx(-30.0, abs=0.5) and 1.0 < sigma < 1.1
        assert len(amps) == 20
        assert amps.max() == pytest.approx(1.0)


class TestVilleneuveLargeN:
    # The excitations used to come from np.poly (multiplying out N-1 root
    # factors), which loses precision as N grows: by N=80 a 30 dB design
    # delivered -24 dB, by N=100 -14 dB, with nothing to flag it.
    @pytest.mark.parametrize("N,sll,nbar", [(80, 30, 5), (100, 30, 5), (200, 30, 5),
                                            (513, 25, 4), (1000, 40, 8)])
    def test_sidelobe_level_holds(self, N, sll, nbar):
        v = VilleneuveArray(make_args(elements=N))
        amps, _, _ = v.amplitudes(N, sll, nbar)
        theta = np.linspace(0.0, 180.0, 64 * N + 1)
        af = v.array_factor(amps, theta, d_over_lambda=0.5, scan_deg=90.0)
        af_db = 20 * np.log10(np.clip(af / af.max(), 1e-12, None))
        assert v.peak_sidelobe(theta, af_db) == pytest.approx(-sll, abs=0.5)

    @pytest.mark.parametrize("N", [80, 200, 1000, 20000])
    def test_taper_is_well_conditioned(self, N):
        v = VilleneuveArray(make_args(elements=N))
        amps, _, _ = v.amplitudes(N, 30, 5)
        assert np.all(np.isfinite(amps))
        assert amps[0] == pytest.approx(1.0, abs=1e-6)       # monic polynomial
        assert amps.max() / amps.min() < 10.0
        assert np.allclose(amps, amps[::-1])

    @pytest.mark.parametrize("N,sll,nbar", [(8, 40, 4), (10, 25, 3), (16, 30, 8),
                                            (20, 30, 5), (21, 30, 11)])
    def test_matches_root_expansion_at_small_n(self, N, sll, nbar):
        # Where expanding the roots directly is still accurate, both
        # constructions must agree.
        v = VilleneuveArray(make_args(elements=N))
        amps, R, sigma = v.amplitudes(N, sll, nbar)
        P = N - 1
        psi = 2.0 * np.pi * np.arange(1, N) / N
        x0 = np.cosh(np.arccosh(R) / P)
        m = np.arange(1, P + 1)
        dolph = np.sort(2.0 * np.arccos(np.cos((2 * m - 1) * np.pi / (2 * P)) / x0))
        for k in range(nbar - 1):
            psi[k] = sigma * dolph[k]
            psi[N - 2 - k] = 2.0 * np.pi - sigma * dolph[k]
        ref = np.abs(np.real(np.poly(np.exp(1j * psi))))
        assert np.allclose(amps, ref, rtol=1e-9, atol=1e-9)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))

#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_limits.py
#
#   Upper limits on the design parameters (-sll, -nbar, -beta), and the
#   numerics that have to hold all the way up to them. Before the limits
#   existed, -sll 7000 ended in an OverflowError traceback, -nbar 100000
#   ran for minutes, -nbar 2000 produced NaN amplitudes, and a Kaiser
#   taper was silently wrong from beta of about 300.
##--------------------------------------------------------------------\

import math
import warnings

import numpy as np
import pytest

from arraycalculator.array_calculator import ArrayCalculator
from arraycalculator.array_common import MAX_BETA, MAX_NBAR, MAX_SIDELOBE_DB
from arraycalculator.kaiser_array import KaiserArray, _i0, _log_i0
from arraycalculator.taylor_array import TaylorArray
from test_helpers import make_args


def _run(argv):
    shell = ArrayCalculator(argv + ["--variable_return"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)     # no numpy noise allowed
        shell.main(shell.getArgs())
    return shell.getCalcedParams()


def test_limit_values():
    assert (MAX_SIDELOBE_DB, MAX_NBAR, MAX_BETA) == (500.0, 25000, 1000.0)


@pytest.mark.parametrize("argv,needle", [
    (["dolph_tschebyscheff", "-N", "10", "-sll", "500.1"], "-sll must be at most 500 dB"),
    (["dolph_tschebyscheff", "-N", "10", "-sll", "7000"], "-sll must be at most 500 dB"),
    (["taylor_array", "-N", "20", "-sll", "501"], "-sll must be at most 500 dB"),
    (["villeneuve_array", "-N", "20", "-sll", "501"], "-sll must be at most 500 dB"),
    (["taylor_array", "-N", "100", "-sll", "30", "-nbar", "25001"], "-nbar must be at most 25000"),
    (["taylor_array", "-N", "100", "-sll", "30", "-nbar", "100000"], "-nbar must be at most 25000"),
    (["kaiser_array", "-N", "16", "-beta", "1000.5"], "-beta must be at most 1000"),
    (["kaiser_array", "-N", "16", "-beta", "1e6"], "-beta must be at most 1000"),
    (["windowed_array", "--taper", "kaiser", "-N", "16", "-beta", "1001"],
     "-beta must be at most 1000"),
])
def test_past_the_limit_is_a_clean_error(argv, needle, capsys):
    with pytest.raises(SystemExit) as e:
        ArrayCalculator(argv)
    assert e.value.code == 2 and needle in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["dolph_tschebyscheff", "-N", "2", "-sll", "500"],
    ["dolph_tschebyscheff", "-N", "16", "-sll", "500"],
    ["dolph_tschebyscheff", "-N", "5000", "-sll", "500"],
    ["taylor_array", "-N", "2000", "-sll", "500", "-nbar", "200"],
    ["villeneuve_array", "-N", "2000", "-sll", "500", "-nbar", "200"],
    ["villeneuve_array", "-N", "2001", "-sll", "30", "-nbar", "1001"],
    ["taylor_array", "-N", "100", "-sll", "30", "-nbar", "25000"],
    ["taylor_array", "-N", "20000", "-sll", "30", "-nbar", "2000"],
    ["kaiser_array", "-N", "2", "-beta", "1000"],
    ["kaiser_array", "-N", "16", "-beta", "1000"],
    ["kaiser_array", "-N", "5001", "-beta", "1000"],
    ["windowed_array", "--taper", "kaiser", "-N", "64", "-beta", "1000"],
])
def test_at_the_limit_runs_cleanly(argv):
    out = _run(argv)
    amps = out[0]
    assert np.all(np.isfinite(amps)) and np.all(amps >= 0) and amps.max() > 0
    assert math.isfinite(out[2])                              # directivity (dB)
    assert np.allclose(amps, amps[::-1], rtol=1e-6, atol=1e-12 * amps.max())


def test_classes_refuse_values_past_the_limit_too():
    t = TaylorArray(make_args(elements=20))
    with pytest.raises(ValueError, match="nbar <= 25000"):
        t.amplitudes(20, 30, 25001)
    with pytest.raises(ValueError, match="SLL <= 500"):
        t.amplitudes(20, 501, 5)


# ----------------------------------------------------------------------
# Taylor at large nbar (reference values from 50-digit arithmetic)
# ----------------------------------------------------------------------
def test_taylor_coefficients_at_nbar_300():
    F = TaylorArray(make_args(elements=2000)).coefficients(30, 300)
    assert len(F) == 299
    exact = {0: 0.239327357926498, 1: -0.000183486526323346, 9: 0.0299265548626658,
             99: 0.0255177888363092, 298: -8.33214120443279e-5}
    for i, value in exact.items():
        assert F[i] == pytest.approx(value, rel=1e-10)


def test_taylor_amplitudes_at_nbar_300():
    # The plain products these replaced were already 3 % off here and
    # overflowed to NaN by nbar = 2000.
    amps, _, _ = TaylorArray(make_args(elements=2000)).amplitudes(2000, 30, 300)
    exact = {0: 10.8934150108098, 1: 9.39949768543848, 285: 0.676993143028543,
             666: 1.25167123253878, 1000: 1.46480151759844}
    for n, value in exact.items():
        assert amps[n] == pytest.approx(value, rel=1e-9)


@pytest.mark.parametrize("N,nbar", [(100, 25000), (4000, 900), (2500, 2500), (999, 5000)])
def test_taylor_fft_sum_equals_the_direct_sum(N, nbar):
    # includes nbar > N, where the FFT has to fold m onto m mod N
    t = TaylorArray(make_args(elements=N))
    assert N * (nbar - 1) > 2_000_000                       # FFT branch in use
    amps, _, _ = t.amplitudes(N, 30, nbar)
    F = t.coefficients(30, nbar)
    p = (np.arange(N) - (N - 1) / 2.0) / N
    direct = np.ones(N)
    m = np.arange(1, nbar)
    for i in range(0, nbar - 1, 2000):
        direct += 2.0 * np.cos(2.0 * np.pi * np.outer(p, m[i:i + 2000])) @ F[i:i + 2000]
    assert np.allclose(amps, np.abs(direct), rtol=1e-9, atol=1e-9)


def test_taylor_large_nbar_is_fast():
    import time
    t0 = time.perf_counter()
    TaylorArray(make_args(elements=50000)).amplitudes(50000, 30, 5000)
    assert time.perf_counter() - t0 < 20.0                   # was: minutes, then NaN


# ----------------------------------------------------------------------
# Kaiser at large beta
# ----------------------------------------------------------------------
@pytest.mark.parametrize("beta", [0.0, 0.5, 6.0, 30.0, 30.5, 100.0, 300.0, 700.0])
@pytest.mark.parametrize("N", [2, 9, 64])
def test_kaiser_matches_numpy(beta, N):
    k = KaiserArray(make_args(elements=N, beta=beta)).amplitudes(N, beta)
    ref = np.kaiser(N, beta)
    if ref.max() < 1e-280:
        # N=2 at beta=700: both elements are 1e-302 of the centre value.
        # The taper is rescaled to a peak of 1 there (see amplitudes()).
        assert np.allclose(k, ref / ref.max(), rtol=1e-10)
    else:
        assert np.allclose(k, ref, rtol=1e-10, atol=1e-300)


def test_log_i0_is_continuous_where_the_two_expansions_meet():
    x = np.array([29.999999, 30.0, 30.000001])
    v = _log_i0(x)
    assert np.all(np.diff(v) > 0) and v[2] - v[0] == pytest.approx(2e-6 * (1 - 1 / 60), rel=1e-3)
    assert _i0(0.0) == pytest.approx(1.0) and _i0(1.0) == pytest.approx(1.2660658777520084)


def test_kaiser_beyond_the_float_range_of_i0():
    # I0(1000) is about 1e432. Reference: 50-digit Bessel ratios.
    k = KaiserArray(make_args(elements=64, beta=1000.0)).amplitudes(64, 1000.0)
    for n, value in {32: 0.881684284967079, 33: 0.321787903611925,
                     35: 0.0020520754353402}.items():
        assert k[n] == pytest.approx(value, rel=1e-10)
    k = KaiserArray(make_args(elements=9, beta=800.0)).amplitudes(9, 800.0)
    assert k[4] == 1.0
    assert k[5] == pytest.approx(9.42937784685683e-12, rel=1e-10)
    assert k[7] == pytest.approx(2.89230260255719e-118, rel=1e-10)


def test_kaiser_two_elements_at_max_beta():
    # both elements sit at exp(-993) of the centre value: equal, not zero
    k = KaiserArray(make_args(elements=2, beta=1000.0)).amplitudes(2, 1000.0)
    assert k.tolist() == [1.0, 1.0]

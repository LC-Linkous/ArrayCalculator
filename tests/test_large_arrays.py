#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_large_arrays.py
#
#   Arrays up to MAX_ELEMENTS (50,000). A fixed 40,001-point sweep and a
#   dense N x N directivity matrix worked for small arrays only: the
#   sweep under-resolved the beam from a few thousand elements, memory
#   ran out near 12,000, and Dolph took minutes. These tests pin the
#   FFT sweep, the bounded-memory directivity and the FFT-based
#   syntheses against exact results.
##--------------------------------------------------------------------\

import math
import warnings

import numpy as np
import pytest

from arraycalculator import array_common
from arraycalculator import array_evaluator
from arraycalculator.array_calculator import ArrayCalculator
from arraycalculator.array_common import ArrayCommon, ArrayWarning, FOM_POINTS, MAX_ELEMENTS
from arraycalculator.array_evaluator import ArrayEvaluator
from arraycalculator.binomial_array import BinomialArray
from arraycalculator.dolph_tschebyscheff import DolphTschebyscheff
from arraycalculator.taylor_array import TaylorArray
from arraycalculator.uniform_array import UniformArray
from arraycalculator.woodward_lawson_array import WoodwardLawsonArray
from test_helpers import make_args


def _bisect(f, lo, hi):
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def uniform_hpbw_exact(N, d, scan_deg):
    # Half-power point of sin(N psi/2) / (N sin(psi/2)), mapped to theta.
    psi = _bisect(lambda p: math.sin(N * p / 2) / (N * math.sin(p / 2))
                  - 1 / math.sqrt(2), 1e-12, 2 * math.pi / N)
    c0, x = math.cos(math.radians(scan_deg)), psi / (2 * math.pi * d)
    upper = math.degrees(math.acos(c0 - x))
    lower = -upper if scan_deg == 0 else math.degrees(math.acos(c0 + x))
    return upper - lower


# ----------------------------------------------------------------------
# The limit itself
# ----------------------------------------------------------------------
def test_limit_value():
    assert MAX_ELEMENTS == 50_000


def test_cli_rejects_more_than_the_limit(capsys):
    with pytest.raises(SystemExit) as e:
        ArrayCalculator(["uniform_array", "-N", str(MAX_ELEMENTS + 1)])
    assert e.value.code == 2
    assert "at most 50000" in capsys.readouterr().err


def test_evaluator_rejects_more_than_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(array_evaluator, "MAX_ELEMENTS", 5)
    with pytest.raises(ValueError, match="limit is 5"):
        ArrayEvaluator().evaluate(np.arange(6) * 0.5)
    g = tmp_path / "g.csv"
    g.write_text("position_lambda\n" + "".join("%g\n" % (0.5 * i) for i in range(9)))
    with pytest.raises(ValueError, match="more than 5 elements"):
        ArrayEvaluator.read_geometry_csv(str(g))


@pytest.mark.parametrize("argv", [
    ["uniform_array"], ["dolph_tschebyscheff", "-sll", "30"],
    ["villeneuve_array", "-sll", "30"], ["binomial_array"],
    ["woodward_lawson_array"],
])
def test_every_kind_of_method_runs_at_the_limit(argv):
    shell = ArrayCalculator(argv + ["-N", str(MAX_ELEMENTS), "--variable_return"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shell.main(shell.getArgs())
    out = shell.getCalcedParams()
    assert len(out[0]) == MAX_ELEMENTS and math.isfinite(out[2])       # D0 (dB)


# ----------------------------------------------------------------------
# Figures of merit against exact values
# ----------------------------------------------------------------------
@pytest.mark.parametrize("N,d,scan", [
    (1600, 0.5, 90.0), (5000, 0.5, 90.0), (5000, 0.5, 60.0), (5000, 0.5, 0.0),
    (5000, 0.25, 90.0), (20000, 0.4, 33.3), (50000, 0.5, 90.0), (50000, 0.5, 60.0),
])
def test_uniform_array_figures_are_exact(N, d, scan):
    u = UniformArray(make_args(elements=N, spacing=d, scan=scan))
    amps = u.amplitudes(N)
    assert u.hpbw_deg(amps) == pytest.approx(uniform_hpbw_exact(N, d, scan), rel=1e-5)
    theta, af = u.fom_sweep(amps)
    assert len(theta) > FOM_POINTS                    # FFT sweep in use
    if scan != 0.0:                                    # endfire at d=.5 has a back lobe
        assert u.peak_sidelobe(theta, u.to_db(af)) == pytest.approx(-13.2615, abs=2e-3)
    # independent closed form: D = N^2 / sum_k (N - |k|) sinc(2 k d), broadside
    if scan == 90.0:
        k = np.arange(-(N - 1), N)
        exact = N ** 2 / np.sum((N - np.abs(k)) * np.sinc(2 * k * d))
        assert u.directivity_integral(amps, d_over_lambda=d) == pytest.approx(exact, rel=1e-4)


def test_old_fixed_grid_was_wrong_here():
    # What the 40,001-point sweep reads at N=10,000: 1.3 % off in HPBW.
    N = 10000
    u = UniformArray(make_args(elements=N))
    amps = u.amplitudes(N)
    exact = uniform_hpbw_exact(N, 0.5, 90.0)
    assert u.hpbw_deg(amps, n_points=FOM_POINTS) == pytest.approx(exact, rel=2e-2)
    assert abs(u.hpbw_deg(amps, n_points=FOM_POINTS) - exact) / exact > 1e-2
    assert u.hpbw_deg(amps) == pytest.approx(exact, rel=1e-5)


@pytest.mark.parametrize("d,scan", [(0.5, 90.0), (0.5, 47.0), (0.3, 10.0), (0.8, 120.0),
                                    (1.0, 90.0), (1.7, 60.0)])
def test_fft_sweep_equals_direct_summation(d, scan):
    N = 1800 if d >= 0.5 else 4000
    h = TaylorArray(make_args(elements=N, spacing=d, scan=scan))
    amps, _, _ = h.amplitudes(N, 30, 5)
    theta, af = h.fom_sweep(amps)
    assert len(theta) > FOM_POINTS
    assert theta[0] == 0.0 and theta[-1] == 180.0 and np.all(np.diff(theta) > 0)
    pick = np.unique(np.concatenate((np.arange(0, len(theta), 997),
                                     [0, 1, len(theta) - 2, len(theta) - 1,
                                      int(np.argmax(af))])))
    direct = h.array_factor(amps, theta[pick])
    assert np.allclose(af[pick], direct, rtol=1e-8, atol=1e-8 * af.max())


def test_small_arrays_keep_the_plain_sweep():
    u = UniformArray(make_args(elements=64))
    theta, _ = u.fom_sweep(u.amplitudes(64))
    assert len(theta) == FOM_POINTS
    assert np.allclose(np.diff(theta), 180.0 / (FOM_POINTS - 1))


def test_directivity_paths_agree(monkeypatch):
    # dense matrix, FFT autocorrelation (equally spaced) and chunked sum
    # (any geometry) must give the same denominator.
    N = 700
    taper = np.kaiser(N, 4.0)
    w = taper * np.exp(1j * np.linspace(0.0, 37.0, N))
    c = ArrayCommon(None)
    for d in (0.37, 0.5, 0.9):
        pos = np.arange(N) * d
        dense = c._directivity_denominator(w, pos)
        monkeypatch.setattr(array_common, "DENSE_MATRIX_MAX", 0)
        fft = c._directivity_denominator(w, pos)
        monkeypatch.setattr(ArrayCommon, "uniform_step", staticmethod(lambda p: None))
        chunked = c._directivity_denominator(w, pos)
        monkeypatch.undo()
        assert fft == pytest.approx(dense, rel=1e-10)
        assert chunked == pytest.approx(dense, rel=1e-10)


def test_peak_sidelobe_matches_reference_scan():
    rng = np.random.default_rng(5)

    def reference(af_db, peak=None):
        n = len(af_db)
        if peak is None:
            peak = int(np.argmax(af_db))
        li = peak
        while li > 0 and af_db[li - 1] <= af_db[li]:
            li -= 1
        ri = peak
        while ri < n - 1 and af_db[ri + 1] <= af_db[ri]:
            ri += 1
        lobes = [af_db[i] for i in range(n) if not li <= i <= ri
                 and (i == 0 or af_db[i] >= af_db[i - 1])
                 and (i == n - 1 or af_db[i] >= af_db[i + 1])]
        return float(max(lobes)) if lobes else float("-inf")
    for _ in range(200):
        n = int(rng.integers(1, 60))
        x = np.round(rng.normal(size=n), 1)            # rounding makes plateaus
        assert ArrayCommon.peak_sidelobe(None, x) == reference(x)
    assert ArrayCommon.peak_sidelobe(None, np.zeros(9)) == float("-inf")


# ----------------------------------------------------------------------
# Syntheses
# ----------------------------------------------------------------------
@pytest.mark.parametrize("N,sll", [(2000, 30), (9001, 45), (20000, 30), (50000, 60)])
def test_dolph_sidelobes_at_large_n(N, sll):
    dt = DolphTschebyscheff(make_args(elements=N))
    amps, R, _ = dt.amplitudes(N, sll)
    assert amps.sum() == pytest.approx(R, rel=1e-9)
    assert np.allclose(amps, amps[::-1], rtol=1e-9, atol=1e-12 * amps.max())
    theta, af = dt.fom_sweep(amps)
    assert dt.peak_sidelobe(theta, dt.to_db(af)) == pytest.approx(-sll, abs=0.01)


@pytest.mark.parametrize("N,sll", [(2, 20), (3, 20), (8, 25), (9, 25), (10, 26), (21, 40)])
def test_dolph_dft_solves_the_defining_equation(N, sll):
    # sum_n a_n cos((2n - (N-1)) u) = T_{N-1}(z0 cos u) for all u
    dt = DolphTschebyscheff(make_args(elements=N))
    amps, R, z0 = dt.amplitudes(N, sll)
    u = np.linspace(0.0, np.pi, 501)
    lhs = np.cos(np.outer(2.0 * u, np.arange(N) - (N - 1) / 2.0)) @ amps
    x = z0 * np.cos(u)
    cheb = np.polynomial.chebyshev.Chebyshev.basis(N - 1)(x)
    assert np.allclose(lhs, cheb, rtol=1e-9, atol=1e-9 * R)


@pytest.mark.parametrize("N", [7, 8, 31, 32])
@pytest.mark.parametrize("kw", [
    dict(shape="flat_top", scan=90.0, sector=30.0, floor=0.0),
    dict(shape="flat_top", scan=60.0, sector=25.0, floor=0.1),
    dict(shape="cosecant_squared", scan=80.0, sector=40.0, floor=0.0),
])
def test_woodward_lawson_fft_equals_the_composing_beam_sum(N, kw):
    w = WoodwardLawsonArray(make_args(elements=N, **kw))
    got = w.amplitudes(N, 0.5)
    m = np.arange(N) - (N - 1) / 2.0
    cos_tm = m / (N * 0.5)
    b = np.where(np.abs(cos_tm) <= 1.0,
                 w._target(np.degrees(np.arccos(np.clip(cos_tm, -1.0, 1.0)))), 0.0)
    ref = np.array([np.sum(b * np.exp(-2j * np.pi * m * n / N)) / N for n in m])
    assert np.allclose(got, ref, atol=1e-12)


def test_binomial_beyond_float_range():
    b = BinomialArray(make_args(elements=1100))
    for N in (1002, 1100, 5000, 50000):
        a = b.amplitudes(N)                 # N=1100 raised OverflowError
        assert np.all(np.isfinite(a)) and a.max() == pytest.approx(1.0)
        assert np.allclose(a, a[::-1], rtol=1e-9, atol=1e-300)
    # the log-space row is the exact row, rescaled
    exact = np.array([math.comb(1001, n) for n in range(1002)], dtype=object)
    scaled = np.array([float(c / exact.max()) for c in exact])
    assert np.allclose(b.amplitudes(1002), scaled, rtol=1e-9, atol=1e-300)
    assert b.amplitudes(6).tolist() == [1, 5, 10, 10, 5, 1]


# ----------------------------------------------------------------------
# Unequally spaced apertures, exports, printing
# ----------------------------------------------------------------------
def test_long_nonuniform_aperture_gets_a_denser_sweep():
    rng = np.random.default_rng(2)
    pos = np.cumsum(rng.uniform(0.4, 0.6, 2400))        # ~1200 wavelengths
    e = ArrayEvaluator()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        theta, _ = e.fom_sweep(np.ones(len(pos)), pos, np.zeros(len(pos)))
    L = ArrayCommon.aperture_wavelengths(pos)
    assert len(theta) > FOM_POINTS
    assert ArrayCommon.samples_per_lobe(L, len(theta)) >= 15.9


def test_undersampled_nonuniform_aperture_warns(monkeypatch):
    monkeypatch.setattr(array_common, "SWEEP_WORK_BUDGET", 1000)
    rng = np.random.default_rng(2)
    pos = np.cumsum(rng.uniform(0.4, 0.6, 6000))
    e = ArrayEvaluator()
    with pytest.warns(ArrayWarning, match="points per lobe"):
        e.fom_sweep(np.ones(len(pos)), pos, np.zeros(len(pos)))


def test_too_long_an_aperture_is_an_error():
    u = UniformArray(make_args(elements=50000, spacing=400.0))
    with pytest.raises(ValueError, match="too long to analyse"):
        u.hpbw_deg(u.amplitudes(50000))


@pytest.mark.parametrize("N,expected", [(16, 721), (56, 721)])
def test_export_density_unchanged_for_small_arrays(N, expected):
    u = UniformArray(make_args(elements=N))
    theta, _, _ = u.pattern_sweep(u.amplitudes(N))
    assert len(theta) == expected


@pytest.mark.parametrize("N", [100, 400, 3000])
def test_export_resolves_every_lobe(N):
    # 721 points step over whole lobes of a long array; the exported
    # pattern must still contain the peak and the -13.26 dB first sidelobe.
    u = UniformArray(make_args(elements=N, scan=77.7))
    theta, af_norm, af_db = u.pattern_sweep(u.amplitudes(N))
    assert len(theta) > 721
    assert af_norm.max() == 1.0
    assert u.peak_sidelobe(theta, af_db) == pytest.approx(-13.26, abs=0.05)
    # explicit request is still honoured exactly
    assert len(u.pattern_sweep(u.amplitudes(N), n_points=721)[0]) == 721


def test_hpbw_of_a_long_array_is_printed_with_enough_digits(capsys):
    shell = ArrayCalculator(["uniform_array", "-N", "20000"])
    shell.main(shell.getArgs())
    out = capsys.readouterr().out
    assert "[*] HPBW = 0.00508 deg" in out
    shell = ArrayCalculator(["uniform_array", "-N", "8"])
    shell.main(shell.getArgs())
    assert "[*] HPBW = 12.80 deg" in capsys.readouterr().out

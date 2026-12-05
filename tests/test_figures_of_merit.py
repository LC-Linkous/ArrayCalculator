#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_figures_of_merit.py
#
#   Tests for the shared figure-of-merit helpers in array_common.py
#   (directivity_integral, hpbw_deg, peak_sidelobe) and for the plot
#   fixes: the evaluator plots its own geometry, element-panel phases
#   wrap, and the polar dial draws the mirrored half of the pattern.
##--------------------------------------------------------------------\

import numpy as np
import pytest

from arraycalculator.array_common import ArrayCommon
from arraycalculator.array_evaluator import ArrayEvaluator
from arraycalculator.array_calculator import ArrayCalculator
from arraycalculator.hamming_array import HammingArray
from arraycalculator.uniform_array import UniformArray
from test_helpers import make_args


def _brute_directivity(amps, positions, phases):
    th = np.linspace(1e-6, np.pi - 1e-6, 200001)
    w = np.asarray(amps) * np.exp(1j * np.asarray(phases))
    af = np.abs((w[None, :] * np.exp(1j * 2 * np.pi * np.asarray(positions)[None, :]
                                     * np.cos(th)[:, None])).sum(1)) ** 2
    return 2 * af.max() / np.trapezoid(af * np.sin(th), th)


class TestDirectivity:
    @pytest.mark.parametrize("d", [0.5, 0.7, 1.2])
    def test_matches_brute_force_integral(self, d):
        h = HammingArray(make_args(elements=16, spacing=d))
        amps = h.amplitudes(16)
        pos = np.arange(16) * d
        assert h.directivity_integral(amps, d_over_lambda=d) == pytest.approx(
            _brute_directivity(amps, pos, np.zeros(16)), rel=1e-3)

    def test_grating_lobes_no_longer_inflate_directivity(self):
        # Regression: eff * 2 N d / lambda reported 14.5 dB at d = 1.2 lambda;
        # the grating lobe drops the true value to ~9.7 dB.
        h = HammingArray(make_args(elements=16, spacing=1.2))
        d0_db = 10 * np.log10(h.directivity_integral(h.amplitudes(16), d_over_lambda=1.2))
        assert d0_db == pytest.approx(9.73, abs=0.1)

    def test_uniform_broadside_half_wave_is_N(self):
        u = UniformArray(make_args(elements=10))
        assert u.directivity_integral(u.amplitudes(10), d_over_lambda=0.5) == pytest.approx(
            10.0, rel=1e-6)

    def test_steering_is_accounted_for(self):
        # Endfire (scan 0) directivity is about twice broadside at d = lambda/4.
        bs = UniformArray(make_args(elements=20, spacing=0.25, scan=90.0))
        ef = UniformArray(make_args(elements=20, spacing=0.25, scan=0.0))
        amps = np.ones(20)
        ratio = (ef.directivity_integral(amps, d_over_lambda=0.25)
                 / bs.directivity_integral(amps, d_over_lambda=0.25))
        assert 1.7 < ratio < 2.3

    def test_binomial_off_half_wave_uses_integral(self):
        shell = ArrayCalculator(["binomial_array", "-N", "6", "-d", "0.8",
                                 "--variable_return"])
        shell.main(shell.getArgs())
        _, _, d0_db = shell.getCalcedParams()
        from math import comb
        a = np.array([comb(5, n) for n in range(6)], float)
        brute = 10 * np.log10(_brute_directivity(a, np.arange(6) * 0.8, np.zeros(6)))
        assert d0_db == pytest.approx(brute, abs=0.02)


class TestHPBW:
    def test_endfire_full_width(self):
        # Regression: the walk stopped at theta = 0 and reported only half
        # of an endfire beam. Endfire is symmetric about the axis, so the
        # width is twice the one-sided half-power angle.
        u = UniformArray(make_args(elements=10, spacing=0.25, scan=0.0))
        amps = u.amplitudes(10)
        theta, af, _ = u.pattern_sweep(amps, n_points=40001)
        one_side = theta[np.argmax(af < 1 / np.sqrt(2))]
        assert u.hpbw_deg(amps) == pytest.approx(2 * one_side, abs=0.02)

    def test_broadside_unchanged(self):
        u = UniformArray(make_args(elements=10))
        # Balanis: uniform N=10, d=lambda/2 broadside HPBW ~ 10.2 deg
        assert u.hpbw_deg(u.amplitudes(10)) == pytest.approx(10.2, abs=0.1)

    def test_single_element_has_no_hpbw(self):
        c = ArrayCommon(make_args())
        assert c.hpbw_deg([1.0]) is None


class TestPeakSidelobe:
    def test_grating_lobe_counts(self):
        # Regression: lobes above -0.5 dB were ignored, so a uniform array at
        # d = 1.0 lambda (grating lobes at 0 and 180 deg) scored -13 dB.
        ev = ArrayEvaluator(make_args())
        res = ev.evaluate(np.arange(8) * 1.0)
        assert res["peak_sidelobe_db"] > -0.5

    def test_endpoint_lobe_counts(self):
        # A lobe sitting on theta = 0 must be seen even though the sweep
        # starts there (no interior local maximum).
        theta = np.linspace(0, 180, 181)
        af_db = np.full_like(theta, -40.0)
        af_db[80:101] = -np.abs(theta[80:101] - 90) / 2   # main beam at 90
        af_db[:5] = [-8, -9, -12, -20, -30]              # lobe peaking at 0
        assert ArrayCommon.peak_sidelobe(theta, af_db) == pytest.approx(-8.0)

    def test_normal_array_unchanged(self):
        ev = ArrayEvaluator(make_args())
        res = ev.evaluate(np.arange(16) * 0.5)
        assert res["peak_sidelobe_db"] == pytest.approx(-13.2, abs=0.2)


class TestPlots:
    def _capture(self, monkeypatch):
        seen = {}
        orig = ArrayCommon._rect_axes

        def spy(self, ax, theta, af_db, sll_db, floor):
            seen["theta"], seen["af_db"] = theta, af_db
            return orig(self, ax, theta, af_db, sll_db, floor)
        monkeypatch.setattr(ArrayCommon, "_rect_axes", spy)
        return seen

    def test_evaluator_plots_its_own_geometry(self, monkeypatch, tmp_path):
        # Regression: plot_pattern swept an equally spaced lambda/2 array
        # instead of the CSV geometry (up to ~52 dB off on the example file).
        pytest.importorskip("matplotlib")
        g = tmp_path / "g.csv"
        g.write_text("position_lambda\n0\n0.55\n1.15\n1.85\n2.65\n3.55\n4.55\n5.65\n")
        seen = self._capture(monkeypatch)
        shell = ArrayCalculator(["evaluate", "-g", str(g), "--save",
                                 str(tmp_path / "e.png"), "--plot-style", "rect"])
        shell.main(shell.getArgs())
        pos = np.loadtxt(g, skiprows=1)
        ev = ArrayEvaluator(make_args())
        _, _, truth = ev.pattern_sweep(np.ones(8), positions=pos, phases=np.zeros(8))
        np.testing.assert_allclose(seen["af_db"], np.clip(truth, -60, 0), atol=1e-9)

    def test_polar_draws_mirrored_half(self, tmp_path):
        mpl = pytest.importorskip("matplotlib")
        mpl.use("Agg")
        import matplotlib.pyplot as plt
        u = UniformArray(make_args(elements=8))
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="polar")
        theta, _, af_db = u.pattern_sweep(u.amplitudes(8))
        u._polar_axes(ax, theta, np.clip(af_db, -60, 0), None, -60)
        lo, hi = np.degrees(ax.get_xlim())
        assert hi - lo == pytest.approx(360.0)        # full dial, both halves
        xs = [ln.get_xdata() for ln in ax.get_lines()]
        assert any(np.min(x) < -1.0 for x in xs)      # mirrored trace present
        plt.close(fig)

    def test_element_phases_wrap(self, monkeypatch):
        mpl = pytest.importorskip("matplotlib")
        mpl.use("Agg")
        import matplotlib.pyplot as plt
        u = UniformArray(make_args(elements=8))
        fig, ax = plt.subplots()
        phases = np.radians([0, 170, 190, 360, 540, -200, 725, 90])
        u._element_axes(ax, np.arange(8) * 0.5, np.ones(8), phases)
        colors = ax.collections[-1].get_array()
        np.testing.assert_allclose(colors, [0, 170, -170, 0, -180, 160, 5, 90],
                                   atol=1e-9)
        plt.close(fig)


def test_array_factor_chunking_matches_direct_sum():
    # The chunked array factor must equal the one-shot matrix sum.
    rng = np.random.default_rng(0)
    N = 300
    amps = rng.uniform(0.2, 1.0, N)
    pos = np.sort(rng.uniform(0, 150, N))
    ph = rng.uniform(-np.pi, np.pi, N)
    theta = np.linspace(0, 180, 9001)
    c = ArrayCommon(make_args())
    got = c.array_factor(amps, theta, positions=pos, phases=ph)
    t = np.radians(theta)
    w = amps * np.exp(1j * ph)
    ref = np.abs((w[None, :] * np.exp(1j * 2 * np.pi * pos[None, :]
                                      * np.cos(t)[:, None])).sum(1))
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-9)


# ----------------------------------------------------------------------
# Every figure of merit is read from one dense sweep of the pattern
# ----------------------------------------------------------------------
def _count_sweeps(obj, monkeypatch):
    calls = []
    real = obj.array_factor

    def spy(amps, theta_deg, *a, **k):
        calls.append(np.size(theta_deg))
        return real(amps, theta_deg, *a, **k)
    monkeypatch.setattr(obj, "array_factor", spy)
    return calls


def test_evaluate_sweeps_once(monkeypatch):
    e = ArrayEvaluator()
    calls = _count_sweeps(e, monkeypatch)
    e.evaluate(np.arange(12) * 0.5)
    assert calls == [40001]          # was four sweeps, 200,004 samples


def test_driver_figures_share_one_sweep(monkeypatch):
    u = UniformArray(make_args(elements=16, spacing=0.6, scan=70.0))
    calls = _count_sweeps(u, monkeypatch)
    amps = u.amplitudes(16)
    u.hpbw_deg(amps)
    u.directivity_integral(amps, d_over_lambda=0.6)
    u.warn_grating_lobes(amps)
    assert calls == [40001]


@pytest.mark.parametrize("scan", [90.0, 60.0, 33.3, 5.0, 0.0, 180.0, 171.0])
@pytest.mark.parametrize("d", [0.25, 0.5, 0.8])
def test_hpbw_equals_an_explicit_resweep(d, scan):
    # Reflecting the 0..180 deg sweep must give exactly what evaluating
    # the array factor 180 deg either side of the peak gives.
    u = UniformArray(make_args(elements=10, spacing=d, scan=scan))
    amps = u.amplitudes(10)
    n = 40001
    th0 = np.linspace(0.0, 180.0, n)
    peak_theta = th0[int(np.argmax(u.array_factor(amps, th0)))]
    theta = np.linspace(peak_theta - 180.0, peak_theta + 180.0, 2 * n - 1)
    af = u.array_factor(amps, theta)
    af = af / af.max()
    half, pk = 1 / np.sqrt(2), n - 1
    lo = pk
    while lo > 0 and af[lo] > half:
        lo -= 1
    hi = pk
    while hi < len(af) - 1 and af[hi] > half:
        hi += 1

    def cross(i_out, i_in):
        t = (half - af[i_out]) / (af[i_in] - af[i_out])
        return theta[i_out] + t * (theta[i_in] - theta[i_out])
    expected = cross(hi, hi - 1) - cross(lo, lo + 1)
    assert u.hpbw_deg(amps) == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_changed_geometry_is_not_served_from_the_cache():
    a = make_args(elements=10, spacing=0.5, scan=90.0)
    u = UniformArray(a)
    amps = u.amplitudes(10)
    broadside = u.hpbw_deg(amps)
    a.scan = 30.0                                  # same object, new steering
    assert u.hpbw_deg(amps) > broadside * 1.5
    a.scan = 90.0
    amps[0] = amps[-1] = 0.0                       # mutated in place
    assert u.hpbw_deg(amps) > broadside * 1.2


def test_n_points_reaches_every_figure(monkeypatch):
    e = ArrayEvaluator()
    calls = _count_sweeps(e, monkeypatch)
    pos = np.array([0.0, 0.43, 1.1, 1.52, 2.2, 2.71])
    coarse = e.evaluate(pos, n_points=2001)
    assert calls == [2001] and len(coarse["theta_deg"]) == 2001
    fine = e.evaluate(pos)
    assert coarse["hpbw_deg"] == pytest.approx(fine["hpbw_deg"], rel=5e-3)
    assert coarse["hpbw_deg"] != fine["hpbw_deg"]


# ----------------------------------------------------------------------
# Rounding noise is not a sidelobe
# ----------------------------------------------------------------------
def test_one_ulp_wobble_on_the_main_beam_is_not_a_lobe():
    # a beam that falls monotonically to both ends, with a rounding-size
    # rise planted where it flattens out
    theta = np.linspace(0.0, 180.0, 2001)
    af = 0.6 + 0.4 * np.sin(np.radians(theta)) ** 2
    af[5] += 3e-16
    af[-9] += 3e-16
    assert ArrayCommon.peak_sidelobe(theta, ArrayCommon.to_db(af)) == float("-inf")


def test_a_real_lobe_is_still_found_next_to_noise():
    theta = np.linspace(0.0, 180.0, 4001)
    u = np.cos(np.radians(theta))
    af = np.abs(np.sinc(4 * u))                       # nulls and sidelobes
    af[2000 - 30] += 2e-16                            # noise on the main beam
    sll = ArrayCommon.peak_sidelobe(theta, ArrayCommon.to_db(af))
    assert sll == pytest.approx(-13.26, abs=0.02)


@pytest.mark.parametrize("argv", [
    ["blackman_array", "-N", "3"],                    # used to print -4.62 dB
    ["kaiser_array", "-N", "3", "-beta", "9"],        # -0.03 dB + grating-lobe warning
    ["uniform_array", "-N", "8", "-d", "1e-9"],       # 0.00 dB + grating-lobe warning
    ["uniform_array", "-N", "8", "-d", "1e-6"],
])
def test_patterns_with_no_lobe_report_none(argv, capsys):
    # Each of these falls (or stays flat) monotonically from the peak to
    # 0 and 180 deg. The end of the main beam was being read as a sidelobe.
    from arraycalculator.array_calculator import ArrayCalculator
    shell = ArrayCalculator(argv)
    shell.main(shell.getArgs())
    out = capsys.readouterr().out
    assert "[*] Peak sidelobe = none" in out
    assert "grating lobe" not in out
    shell = ArrayCalculator(argv + ["--variable_return"])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shell.main(shell.getArgs())
    assert shell.getCalcedParams()[3] == float("-inf")

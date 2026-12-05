#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_shared_driver.py
#
#   The ten closed-form tapers run through one driver
#   (ArrayCommon.taper_driver). These tests pin what "shared" has to mean:
#   every taper's figures come from the same two array-factor functions,
#   and never from a class's own hpbw() / directivity(), whose signatures
#   differ and which for BinomialArray are approximations.
##--------------------------------------------------------------------\

import numpy as np
import pytest

from arraycalculator.array_calculator import ArrayCalculator, SIMPLE_ARRAYS
from arraycalculator.array_common import ArrayCommon
from arraycalculator.kaiser_array import KaiserArray

TAPERS = dict(SIMPLE_ARRAYS, kaiser_array=(KaiserArray, "kaiser_array_calculator"))


def _run(argv):
    shell = ArrayCalculator(argv)
    shell.main(shell.getArgs())
    return shell.getCalcedParams()


def test_all_ten_tapers_are_covered():
    assert sorted(TAPERS) == sorted(
        "%s_array" % t for t in ("uniform", "binomial", "triangular", "bartlett",
                                 "cosine", "cosine_squared", "hann", "hamming",
                                 "blackman", "kaiser"))


@pytest.mark.parametrize("name", sorted(TAPERS))
def test_each_taper_goes_through_the_shared_driver(name, monkeypatch):
    seen = []
    real = ArrayCommon.taper_driver

    def spy(self, amps, title, **kw):
        seen.append((type(self).__name__, title))
        return real(self, amps, title, **kw)
    monkeypatch.setattr(ArrayCommon, "taper_driver", spy)
    _run([name, "-N", "12", "--variable_return"])
    assert seen == [(TAPERS[name][0].__name__, seen[0][1])]
    assert "N=12" in seen[0][1]


@pytest.mark.parametrize("name", sorted(TAPERS))
@pytest.mark.parametrize("extra", [[], ["-d", "0.7", "--scan", "55"], ["--scan", "0"]])
def test_figures_come_from_the_array_factor_functions(name, extra, monkeypatch):
    cls = TAPERS[name][0]

    # Make every class's own hpbw() / directivity() return nonsense. The
    # reported figures must not move. (BinomialArray still calls its own,
    # legitimately, for the labelled closed-form reference lines.)
    # Only BinomialArray still has such methods; for the others this plants
    # one, so the test also fails if the driver ever starts calling
    # self.hpbw() / self.directivity() again.
    monkeypatch.setattr(cls, "hpbw", lambda self, *a, **k: 999.0, raising=False)
    monkeypatch.setattr(cls, "directivity", lambda self, *a, **k: 999.0, raising=False)
    amps_norm, hpbw, d0_db = _run([name, "-N", "12", "--variable_return"] + extra)[:3]

    # the same numbers, computed directly
    args = ArrayCalculator([name, "-N", "12"] + extra).getArgs()
    obj = cls(args)
    raw = obj.amplitudes(12) if name != "kaiser_array" else obj.amplitudes(12, args.beta)
    assert np.array_equal(amps_norm, obj.normalize(raw))
    # (rel=1e-12: the driver goes deg -> rad -> deg and uses math.log10)
    assert hpbw == pytest.approx(obj.hpbw_deg(raw), rel=1e-12)
    assert d0_db == pytest.approx(
        10 * np.log10(obj.directivity_integral(raw, d_over_lambda=args.spacing)), rel=1e-12)


def test_binomial_reports_exact_not_closed_form_values():
    # BinomialArray.directivity() is 1.77 sqrt(N) = 6.37 dB at N=6; the
    # driver must report the pattern integral, 6.09 dB.
    _, _, d0_db = _run(["binomial_array", "-N", "6", "--variable_return"])[:3]
    assert d0_db == pytest.approx(6.09, abs=0.01)


def test_kaiser_design_line_and_title(capsys, monkeypatch):
    titles = []
    monkeypatch.setattr(ArrayCommon, "plot_pattern",
                        lambda self, amps, title="", **k: titles.append(title))
    shell = ArrayCalculator(["kaiser_array", "-N", "9", "-beta", "2.5", "--plot"])
    shell.main(shell.getArgs())
    out = capsys.readouterr().out.splitlines()
    assert out[:2] == ["[*] N = 9", "[*] beta = 2.50"]
    assert titles == ["Kaiser Array (N=9, beta=2.5)"]


# ----------------------------------------------------------------------
# What --variable_return hands back: computed values, not echoed inputs
# ----------------------------------------------------------------------
WITH_SIDELOBE = sorted(set(TAPERS) - {"binomial_array"})


@pytest.mark.parametrize("name", WITH_SIDELOBE)
def test_tapers_return_the_achieved_peak_sidelobe(name):
    out = _run([name, "-N", "16", "--variable_return"])
    assert len(out) == 4
    amps, hpbw, d0_db, sll = out
    args = ArrayCalculator([name, "-N", "16"]).getArgs()
    obj = TAPERS[name][0](args)
    theta = np.linspace(0.0, 180.0, 40001)
    af = obj.array_factor(amps, theta)
    assert sll == pytest.approx(obj.peak_sidelobe(theta, obj.to_db(af)), abs=1e-9)
    assert -80.0 < sll < -10.0


@pytest.mark.parametrize("name,expected", [
    ("uniform_array", -13.15), ("hann_array", -31.45), ("hamming_array", -41.2),
    ("blackman_array", -57.8), ("triangular_array", -26.3),
])
def test_known_sidelobe_levels(name, expected):
    assert _run([name, "-N", "16", "--variable_return"])[3] == pytest.approx(expected, abs=0.1)


def test_binomial_returns_three_values_and_prints_no_sidelobe_line(capsys):
    assert len(_run(["binomial_array", "-N", "8", "--variable_return"])) == 3
    _run(["binomial_array", "-N", "8"])
    assert "Peak sidelobe" not in capsys.readouterr().out


def test_sidelobe_line_sits_after_the_hpbw(capsys):
    _run(["hann_array", "-N", "16"])
    out = capsys.readouterr().out.splitlines()
    i = out.index("[*] HPBW = 10.33 deg")
    assert out[i + 1] == "[*] Peak sidelobe = -31.45 dB"


def test_no_sidelobe_is_minus_infinity_and_prints_none(capsys):
    # two elements at lambda/2: one beam, nulls at endfire, nothing else
    assert _run(["uniform_array", "-N", "2", "--variable_return"])[3] == float("-inf")
    _run(["uniform_array", "-N", "2"])
    assert "[*] Peak sidelobe = none" in capsys.readouterr().out
    # a taper that leaves one driven element has no pattern lobes at all
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _run(["bartlett_array", "-N", "3", "--variable_return"])[3] == float("-inf")


def test_grating_lobe_reads_as_a_sidelobe_near_zero_db():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sll = _run(["uniform_array", "-N", "8", "-d", "1.0", "--variable_return"])[3]
    assert sll == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("name", ["taylor_array", "villeneuve_array"])
def test_taylor_family_returns_sidelobe_and_sigma(name, capsys):
    out = _run([name, "-N", "20", "-sll", "30", "--variable_return"])
    assert len(out) == 5
    amps, hpbw, d0_db, sll, sigma = out
    assert sll == pytest.approx(-30.0, abs=0.3)
    assert type(sigma) is float and 1.0 < sigma < 1.2
    _run([name, "-N", "20", "-sll", "30", "--verbose"])
    printed = capsys.readouterr().out
    assert "[*] Peak sidelobe = %.2f dB" % sll in printed
    assert "[*] sigma = %.2f" % sigma in printed


def test_taylor_returned_sidelobe_shows_a_missed_design():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sll = _run(["taylor_array", "-N", "20", "-sll", "40", "-nbar", "2",
                    "--variable_return"])[3]
    assert sll == pytest.approx(-28.07, abs=0.05)


# ----------------------------------------------------------------------
# Dolph-Tschebyscheff, Taylor and Villeneuve use the same driver
# ----------------------------------------------------------------------
from arraycalculator.dolph_tschebyscheff import DolphTschebyscheff   # noqa: E402
from arraycalculator.taylor_array import TaylorArray                 # noqa: E402
from arraycalculator.villeneuve_array import VilleneuveArray         # noqa: E402

PARAMETRIC = {
    "dolph_tschebyscheff": (DolphTschebyscheff, ["-sll", "26"]),
    "taylor_array": (TaylorArray, ["-sll", "30"]),
    "villeneuve_array": (VilleneuveArray, ["-sll", "30"]),
}


@pytest.mark.parametrize("name", sorted(PARAMETRIC))
def test_parametric_methods_go_through_the_shared_driver(name, monkeypatch):
    seen = []
    real = ArrayCommon.taper_driver

    def spy(self, amps, title, **kw):
        seen.append(type(self).__name__)
        return real(self, amps, title, **kw)
    monkeypatch.setattr(ArrayCommon, "taper_driver", spy)
    _run([name, "-N", "12", "--variable_return"] + PARAMETRIC[name][1])
    assert seen == [PARAMETRIC[name][0].__name__]


@pytest.mark.parametrize("name", sorted(PARAMETRIC))
@pytest.mark.parametrize("extra", [[], ["-d", "0.7", "--scan", "55"]])
def test_parametric_figures_come_from_the_array_factor(name, extra, monkeypatch):
    cls, opts = PARAMETRIC[name]
    # DolphTschebyscheff.directivity() is the Balanis closed form; none of
    # these may leak into the reported figures.
    monkeypatch.setattr(cls, "directivity", lambda self, *a, **k: 999.0, raising=False)
    monkeypatch.setattr(cls, "hpbw", lambda self, *a, **k: 999.0, raising=False)
    out = _run([name, "-N", "12", "--variable_return"] + opts + extra)
    args = ArrayCalculator([name, "-N", "12"] + opts + extra).getArgs()
    obj = cls(args)
    raw = obj.amplitudes(12, args.sidelobe_level, *([args.nbar] if hasattr(args, "nbar") else []))[0]
    assert out[1] == pytest.approx(obj.hpbw_deg(raw), rel=1e-12)
    assert out[2] == pytest.approx(
        10 * np.log10(obj.directivity_integral(raw, d_over_lambda=args.spacing)), rel=1e-12)


def test_return_shapes_of_the_parametric_methods():
    dolph = _run(["dolph_tschebyscheff", "-N", "10", "-sll", "26", "--variable_return"])
    assert len(dolph) == 5                                  # amps, hpbw, D, R, z0
    assert dolph[3] == pytest.approx(10 ** (26 / 20)) and dolph[4] > 1.0
    for name in ("taylor_array", "villeneuve_array"):
        out = _run([name, "-N", "20", "-sll", "30", "--variable_return"])
        assert len(out) == 5                                # amps, hpbw, D, sll, sigma
        assert out[3] == pytest.approx(-30.0, abs=0.3) and type(out[4]) is float


def test_dolph_amplitude_line_names_the_normalisation(capsys):
    _run(["dolph_tschebyscheff", "-N", "10", "-sll", "26"])
    assert "[*] Amplitudes (edge-normalized) = " in capsys.readouterr().out
    _run(["dolph_tschebyscheff", "-N", "10", "-sll", "26", "--norm", "center"])
    assert "[*] Amplitudes (center-normalized) = " in capsys.readouterr().out


def test_taylor_design_check_runs_through_the_driver_on_both_paths(capsys):
    from arraycalculator.array_common import ArrayWarning
    argv = ["taylor_array", "-N", "20", "-sll", "40", "-nbar", "2"]
    _run(argv)
    assert "short of the -40 dB design level" in capsys.readouterr().out
    with pytest.warns(ArrayWarning, match="short of the -40 dB design level"):
        _run(argv + ["--variable_return"])


def test_plot_marks_the_design_sidelobe_level(monkeypatch):
    calls = []
    monkeypatch.setattr(ArrayCommon, "plot_pattern",
                        lambda self, amps, **kw: calls.append(kw))
    _run(["dolph_tschebyscheff", "-N", "10", "-sll", "26", "--plot"])
    _run(["taylor_array", "-N", "20", "-sll", "30", "--plot"])
    _run(["hann_array", "-N", "16", "--plot"])
    assert [c["sll_db"] for c in calls] == [26.0, 30.0, None]
    assert calls[0]["title"] == "Dolph-Tschebyscheff (N=10, 26 dB)"
    assert calls[1]["title"] == "Taylor Array (N=20, 30 dB, nbar=5)"


# ----------------------------------------------------------------------
# One meaning per method name
# ----------------------------------------------------------------------
def test_only_closed_forms_are_called_hpbw_or_directivity():
    # Every class used to carry hpbw() and directivity(). On most they were
    # one-line pass-throughs to the exact ArrayCommon functions; on
    # BinomialArray and DolphTschebyscheff the same names are the textbook
    # approximations. The pass-throughs are gone: the exact figures are
    # hpbw_rad() / hpbw_deg() / directivity_integral() on every class, and
    # a class-level hpbw() or directivity() now always means something
    # specific to that method.
    import importlib
    import pkgutil
    import arraycalculator
    owners = {"hpbw": set(), "directivity": set()}
    for mod in pkgutil.iter_modules(arraycalculator.__path__):
        module = importlib.import_module("arraycalculator." + mod.name)
        for obj in vars(module).values():
            if isinstance(obj, type) and obj.__module__ == module.__name__:
                for name in owners:
                    if name in vars(obj):
                        owners[name].add(obj.__name__)
    assert owners["hpbw"] == {"BinomialArray"}
    assert owners["directivity"] == {"BinomialArray", "DolphTschebyscheff"}


@pytest.mark.parametrize("name", sorted(TAPERS))
def test_exact_figures_are_available_on_every_class(name):
    args = ArrayCalculator([name, "-N", "12"]).getArgs()
    obj = TAPERS[name][0](args)
    amps = obj.amplitudes(12)
    assert obj.hpbw_deg(amps) > 0
    assert obj.directivity_integral(amps, d_over_lambda=0.5) > 1.0


# ----------------------------------------------------------------------
# Woodward-Lawson uses the same driver, as a shaped beam
# ----------------------------------------------------------------------
def test_woodward_lawson_goes_through_the_shared_driver(monkeypatch):
    seen = []
    real = ArrayCommon.taper_driver

    def spy(self, amps, title, **kw):
        seen.append((type(self).__name__, kw.get("shaped"), kw.get("phases") is not None))
        return real(self, amps, title, **kw)
    monkeypatch.setattr(ArrayCommon, "taper_driver", spy)
    out = _run(["woodward_lawson_array", "-N", "24", "--variable_return"])
    assert seen == [("WoodwardLawsonArray", True, True)]
    amps, phase_deg, d0_db = out                       # phases where HPBW would be
    assert len(amps) == len(phase_deg) == 24 and amps.max() == 1.0
    assert set(np.unique(phase_deg)) <= {0.0, 180.0}   # symmetric target: real excitation


@pytest.mark.parametrize("extra", [[], ["--shape", "cosecant_squared", "--scan", "80"],
                                   ["-d", "0.4", "--sector", "45", "--floor", "0.1"]])
def test_shaped_beam_figures_use_the_complex_excitation(extra):
    from arraycalculator.woodward_lawson_array import WoodwardLawsonArray
    argv = ["woodward_lawson_array", "-N", "20"] + extra
    amps_norm, phase_deg, d0_db = _run(argv + ["--variable_return"])
    args = ArrayCalculator(argv).getArgs()
    w = WoodwardLawsonArray(args)
    c = w.amplitudes(20, args.spacing)
    exact = w.directivity_integral(np.abs(c), phases=np.angle(c), d_over_lambda=args.spacing)
    assert d0_db == pytest.approx(10 * np.log10(exact), rel=1e-12)
    assert np.allclose(amps_norm * np.exp(1j * np.radians(phase_deg)) * np.abs(c).max(),
                       c, atol=1e-9 * np.abs(c).max())


def test_shaped_beam_prints_no_beamwidth_sidelobe_or_grating_warning(capsys):
    # A flat top is not a grating lobe, and a shaped beam has no single HPBW.
    _run(["woodward_lawson_array", "-N", "24", "-d", "0.9"])
    out = capsys.readouterr().out
    assert "[*] Target shape = flat_top" in out and "[*] Excitation phase (deg) = " in out
    for absent in ("HPBW", "Peak sidelobe", "grating lobe"):
        assert absent not in out
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(["woodward_lawson_array", "-N", "24", "-d", "0.9", "--variable_return"])


def test_phase_degrees_formatting():
    amps = np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    ph = np.radians([0.0, -180.0, 179.9999999999999, 77.0, -1e-13])
    assert ArrayCommon.phase_degrees(amps, ph).tolist() == [0.0, 180.0, 180.0, 0.0, 0.0]


def test_phases_on_a_pencil_beam_keep_the_usual_figures():
    # phases without shaped=True: same figures as the default steering
    u = TAPERS["uniform_array"][0](ArrayCalculator(
        ["uniform_array", "-N", "10", "--scan", "60", "--variable_return"]).getArgs())
    amps = u.amplitudes(10)
    _, steer = u.resolve_geometry(10)
    default = u.taper_driver(amps, "t")
    explicit = u.taper_driver(amps, "t", phases=steer)
    assert explicit[1:] == default[1:]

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
    monkeypatch.setattr(cls, "hpbw", lambda self, *a, **k: 999.0)
    monkeypatch.setattr(cls, "directivity", lambda self, *a, **k: 999.0)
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

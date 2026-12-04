#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_windowed_array.py
#
#   windowed_array --taper <name> is a selector over the ten closed-form
#   tapers. It must be indistinguishable from the taper's own subcommand,
#   and must refuse options the chosen taper would ignore.
##--------------------------------------------------------------------\

import io
import contextlib

import numpy as np
import pytest

from arraycalculator.array_calculator import ArrayCalculator
from arraycalculator.windowed_array import WindowedArray, TAPERS, TAPER_OPTIONS
from test_helpers import make_args

NAMES = ["uniform", "binomial", "triangular", "bartlett", "cosine", "cosine_squared",
         "hann", "hamming", "blackman", "kaiser"]

OPTION_SETS = [
    [], ["-d", "0.4"], ["-d", "0.8", "--scan", "50"], ["--scan", "0"],
    ["-f", "2.4e9", "-u", "inch"], ["--norm", "edge"], ["--verbose"],
]


def _printed(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        shell = ArrayCalculator(argv)
        shell.main(shell.getArgs())
    return buf.getvalue(), shell.getCalcedParams()


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y)
        else:
            assert x == y


def test_the_ten_tapers():
    assert list(TAPERS) == NAMES
    for name, (cls, driver, subcommand) in TAPERS.items():
        assert subcommand == name + "_array" and hasattr(cls, driver)


def test_no_taper_formula_lives_in_the_selector():
    # It delegates; the per-taper classes stay the single definition.
    import inspect
    from arraycalculator import windowed_array
    source = inspect.getsource(windowed_array)
    assert "np." not in source and "import numpy" not in source


@pytest.mark.parametrize("taper", NAMES)
@pytest.mark.parametrize("options", OPTION_SETS)
def test_identical_to_the_dedicated_subcommand(taper, options, tmp_path):
    own = [taper + "_array", "-N", "16"] + options
    sel = ["windowed_array", "--taper", taper, "-N", "16"] + options
    assert _printed(sel)[0] == _printed(own)[0]
    _same(_printed(sel + ["--variable_return"])[1], _printed(own + ["--variable_return"])[1])
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _printed(own + ["--csv", str(a)])
    _printed(sel + ["--csv", str(b)])
    assert a.read_bytes() == b.read_bytes()


@pytest.mark.parametrize("taper,extra", [
    ("kaiser", ["-beta", "2.5"]), ("kaiser", ["-beta", "0"]),
    ("hann", ["--window-def", "symmetric"]), ("hamming", ["--window-def", "symmetric"]),
    ("blackman", ["--window-def", "symmetric"]),
])
def test_taper_specific_options_pass_through(taper, extra):
    own = [taper + "_array", "-N", "16"] + extra
    sel = ["windowed_array", "--taper", taper, "-N", "16"] + extra
    assert _printed(sel)[0] == _printed(own)[0]
    # and they change the result, i.e. they are not being ignored
    assert _printed(sel)[0] != _printed(sel[:5])[0]


@pytest.mark.parametrize("taper", NAMES)
def test_option_a_taper_cannot_use_is_an_error(taper, capsys):
    for attr, flag, value in (("beta", "-beta", "3"), ("window_def", "--window-def", "symmetric")):
        argv = ["windowed_array", "--taper", taper, "-N", "16", flag, value]
        if taper in TAPER_OPTIONS[attr]:
            ArrayCalculator(argv)                       # accepted
            continue
        with pytest.raises(SystemExit) as e:
            ArrayCalculator(argv)
        assert e.value.code == 2
        assert "%s only applies to --taper" % flag in capsys.readouterr().err


@pytest.mark.parametrize("argv,needle", [
    (["windowed_array", "-N", "16"], "--taper"),
    (["windowed_array", "--taper", "nope", "-N", "16"], "invalid choice"),
    (["windowed_array", "--taper", "kaiser", "-N", "16", "-beta", "-1"], "-beta must be >= 0"),
    (["windowed_array", "--taper", "hann", "-N", "1"], "at least 2"),
    (["windowed_array", "--taper", "hann", "-N", "16", "-d", "nan"], "finite"),
])
def test_validation_matches_the_dedicated_subcommands(argv, needle, capsys):
    with pytest.raises(SystemExit) as e:
        ArrayCalculator(argv)
    assert e.value.code == 2 and needle in capsys.readouterr().err


def test_degenerate_taper_error_is_the_same():
    for argv in (["bartlett_array", "-N", "2"],
                 ["windowed_array", "--taper", "bartlett", "-N", "2"]):
        shell = ArrayCalculator(argv)
        with pytest.raises(ValueError, match="zero amplitude"):
            shell.main(shell.getArgs())


def test_plot_goes_to_the_dedicated_class(tmp_path):
    out = tmp_path / "w.png"
    _printed(["windowed_array", "--taper", "hamming", "-N", "12", "--save", str(out),
              "--plot-style", "rect"])
    assert out.stat().st_size > 0


# --- used as a class -------------------------------------------------------
@pytest.mark.parametrize("taper", NAMES)
def test_class_delegates_amplitudes(taper):
    args = make_args(elements=12)
    w = WindowedArray(args, taper=taper)
    assert np.array_equal(w.amplitudes(12), TAPERS[taper][0](args).amplitudes(12))
    assert w.hpbw(12) == w.hpbw_rad(w.amplitudes(12))


def test_class_honours_window_def():
    # the staged version of this module ignored --window-def
    aperture = WindowedArray(make_args(elements=8), taper="hann").amplitudes(8)
    symmetric = WindowedArray(make_args(elements=8, window_def="symmetric"),
                              taper="hann").amplitudes(8)
    assert aperture[0] > 0.01 and symmetric[0] == pytest.approx(0.0, abs=1e-12)


def test_class_unknown_taper():
    with pytest.raises(ValueError, match="unknown taper"):
        WindowedArray(make_args(elements=8), taper="nope").amplitudes(8)
    with pytest.raises(ValueError, match="unknown taper"):
        WindowedArray(make_args(elements=8)).windowed_array_calculator()

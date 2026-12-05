#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_validation.py
#
#   Bad CLI inputs must stop with a clear argparse error (SystemExit 2)
#   rather than crash with ZeroDivisionError / IndexError, print NaN, or
#   silently produce a corrupted array. The evaluator must reject the
#   synthesis-only flags it would otherwise ignore.
##--------------------------------------------------------------------\

import numpy as np
import pytest

from arraycalculator.array_calculator import ArrayCalculator
from arraycalculator.villeneuve_array import VilleneuveArray
from arraycalculator.dolph_tschebyscheff import DolphTschebyscheff
from test_helpers import make_args


BAD = [
    (["binomial_array", "-N", "1"], "at least 2"),
    (["dolph_tschebyscheff", "-N", "1", "-sll", "26"], "at least 2"),
    (["uniform_array", "-N", "8", "-d", "0"], "spacing"),
    (["uniform_array", "-N", "8", "-d", "-0.5"], "spacing"),
    (["uniform_array", "-N", "8", "-f", "0"], "frequency"),
    (["uniform_array", "-N", "8", "--scan", "200"], "scan"),
    (["dolph_tschebyscheff", "-N", "8", "-sll", "0"], "-sll"),
    (["dolph_tschebyscheff", "-N", "8", "-sll", "-20"], "-sll"),
    (["taylor_array", "-N", "16", "-sll", "30", "-nbar", "0"], "nbar"),
    (["villeneuve_array", "-N", "10", "-sll", "30", "-nbar", "6"], "nbar"),
    (["villeneuve_array", "-N", "10", "-sll", "30", "-nbar", "12"], "nbar"),
    (["kaiser_array", "-N", "16", "-beta", "-1"], "beta"),
    (["woodward_lawson_array", "-N", "16", "--sector", "0"], "sector"),
    (["woodward_lawson_array", "-N", "16", "--floor", "-0.1"], "floor"),
    (["woodward_lawson_array", "-N", "16", "--shape", "cosecant_squared"], "scan"),
]


@pytest.mark.parametrize("argv,needle", BAD)
def test_bad_input_is_a_clean_cli_error(argv, needle, capsys):
    with pytest.raises(SystemExit) as e:
        ArrayCalculator(argv)
    assert e.value.code == 2
    assert needle in capsys.readouterr().err


@pytest.mark.parametrize("flag", [["-N", "8"], ["-d", "0.7"], ["--scan", "60"],
                                  ["-f", "3e9"], ["--norm", "edge"]])
def test_evaluate_rejects_ignored_flags(flag, tmp_path):
    g = tmp_path / "g.csv"
    g.write_text("position_lambda\n0\n0.5\n1.0\n")
    with pytest.raises(SystemExit):
        ArrayCalculator(["evaluate", "-g", str(g)] + flag)


def test_no_subcommand_is_an_error():
    with pytest.raises(SystemExit):
        ArrayCalculator([])


def test_good_edge_values_accepted():
    # Boundaries that are legal must still run.
    for argv in (["uniform_array", "-N", "2"],
                 ["villeneuve_array", "-N", "10", "-sll", "30", "-nbar", "5"],
                 ["villeneuve_array", "-N", "11", "-sll", "30", "-nbar", "6"],
                 ["kaiser_array", "-N", "8", "-beta", "0"],
                 ["uniform_array", "-N", "8", "--scan", "0"],
                 ["woodward_lawson_array", "-N", "16", "--shape",
                  "cosecant_squared", "--scan", "80"]):
        shell = ArrayCalculator(argv + ["--variable_return"])
        shell.main(shell.getArgs())
        assert shell.getCalcedParams() is not None


def test_programmatic_guards():
    v = VilleneuveArray(make_args(elements=10))
    with pytest.raises(ValueError):
        v.amplitudes(10, 30, 6)
    d = DolphTschebyscheff(make_args(elements=1))
    with pytest.raises(ValueError):
        d.amplitudes(1, 26)
    with pytest.raises(ValueError):
        d.amplitudes(8, 0)


def test_villeneuve_max_nbar_still_hits_sll():
    v = VilleneuveArray(make_args(elements=11))
    amps, _, _ = v.amplitudes(11, 25, 6)
    theta, _, af_db = v.pattern_sweep(amps, n_points=20001)
    assert v.peak_sidelobe(theta, af_db) < -24.0


# ----------------------------------------------------------------------
# Tapers whose zeros land on the elements
# ----------------------------------------------------------------------
ALL_ZERO = [
    ["bartlett_array", "-N", "2"],
    ["hann_array", "-N", "2", "--window-def", "symmetric"],
    ["blackman_array", "-N", "2", "--window-def", "symmetric"],
]


@pytest.mark.parametrize("argv", ALL_ZERO)
def test_all_zero_taper_raises_clear_error(argv):
    # Used to die inside log10 with "math domain error" (or, for Blackman,
    # normalise 1e-17 of rounding noise into a fake uniform array).
    shell = ArrayCalculator(argv)
    with pytest.raises(ValueError, match="zero amplitude"):
        shell.main(shell.getArgs())


@pytest.mark.parametrize("argv", ALL_ZERO)
def test_all_zero_taper_is_a_clean_cli_error(argv, capsys):
    from arraycalculator.array_calculator import main
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "zero amplitude" in err and "Traceback" not in err


@pytest.mark.parametrize("argv", [
    ["bartlett_array", "-N", "3"],
    ["hann_array", "-N", "3", "--window-def", "symmetric"],
])
def test_single_excited_element_is_reported_not_called_a_grating_lobe(argv, capsys):
    shell = ArrayCalculator(argv)
    shell.main(shell.getArgs())
    out = capsys.readouterr().out
    assert "only one element is excited" in out
    assert "grating lobe" not in out


# ----------------------------------------------------------------------
# Non-finite numbers, output paths, plot-only flags
# ----------------------------------------------------------------------
@pytest.mark.parametrize("argv,needle", [
    (["uniform_array", "-N", "8", "-d", "inf"], "spacing"),
    (["uniform_array", "-N", "8", "-d", "nan"], "spacing"),
    (["uniform_array", "-N", "8", "--scan", "nan"], "scan"),
    (["uniform_array", "-N", "8", "-f", "inf"], "frequency"),
    (["dolph_tschebyscheff", "-N", "8", "-sll", "inf"], "-sll"),
    (["kaiser_array", "-N", "8", "-beta", "inf"], "beta"),
    (["woodward_lawson_array", "-N", "16", "--sector", "inf"], "sector"),
    (["woodward_lawson_array", "-N", "16", "--floor", "nan"], "floor"),
    (["uniform_array", "-N", "8", "--show-elements"], "--show-elements"),
    (["uniform_array", "-N", "8", "--plot-style", "polar"], "--plot-style"),
    (["uniform_array", "-N", "8", "--save", "/no/such/dir/x.png"], "directory does not exist"),
    (["uniform_array", "-N", "8", "--csv", "/no/such/dir/x.csv"], "directory does not exist"),
])
def test_more_bad_input_is_a_clean_cli_error(argv, needle, capsys):
    with pytest.raises(SystemExit) as e:
        ArrayCalculator(argv)
    assert e.value.code == 2
    assert needle in capsys.readouterr().err


def test_output_path_that_is_a_directory(tmp_path, capsys):
    with pytest.raises(SystemExit):
        ArrayCalculator(["uniform_array", "-N", "8", "--csv", str(tmp_path)])
    assert "is a directory" in capsys.readouterr().err


def test_plot_flags_accepted_with_save(tmp_path):
    out = tmp_path / "p.png"
    shell = ArrayCalculator(["uniform_array", "-N", "8", "--save", str(out),
                             "--show-elements", "--plot-style", "rect"])
    shell.main(shell.getArgs())
    assert out.stat().st_size > 0


def test_plot_without_matplotlib_is_an_error(monkeypatch, capsys):
    from arraycalculator import array_calculator
    real = array_calculator.importlib.util.find_spec
    monkeypatch.setattr(array_calculator.importlib.util, "find_spec",
                        lambda name, *a: None if name == "matplotlib" else real(name, *a))
    with pytest.raises(SystemExit) as e:
        ArrayCalculator(["uniform_array", "-N", "8", "--plot"])
    assert e.value.code == 2
    assert "matplotlib" in capsys.readouterr().err


def test_plot_pattern_without_matplotlib_raises(monkeypatch):
    import builtins
    from arraycalculator.uniform_array import UniformArray
    real_import = builtins.__import__

    def no_mpl(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_mpl)
    u = UniformArray(make_args(elements=8))
    with pytest.raises(ImportError, match="plotting needs matplotlib"):
        u.plot_pattern(u.amplitudes(8))


# ----------------------------------------------------------------------
# Warnings reach a --variable_return caller
# ----------------------------------------------------------------------
GRATING = [
    ["uniform_array", "-N", "8", "-d", "1.0"],
    ["binomial_array", "-N", "8", "-d", "1.0"],
    ["hann_array", "-N", "16", "-d", "0.9", "--scan", "20"],
    ["kaiser_array", "-N", "16", "-d", "1.0"],
    ["windowed_array", "--taper", "hamming", "-N", "16", "-d", "1.0"],
    ["dolph_tschebyscheff", "-N", "10", "-sll", "26", "-d", "1.0"],
    ["taylor_array", "-N", "20", "-sll", "30", "-d", "1.0"],
    ["villeneuve_array", "-N", "20", "-sll", "30", "-d", "1.0"],
]


@pytest.mark.parametrize("argv", GRATING)
def test_grating_lobe_warning_is_raised_with_variable_return(argv, capsys):
    # The warning call sat inside each driver's "print the results" block,
    # so a --variable_return caller never heard about a grating lobe.
    from arraycalculator.array_common import ArrayWarning
    shell = ArrayCalculator(argv + ["--variable_return"])
    with pytest.warns(ArrayWarning, match="grating lobe present"):
        shell.main(shell.getArgs())
    assert capsys.readouterr().out == ""            # stdout stays clean
    # and a normal run still prints it, once
    shell = ArrayCalculator(argv)
    shell.main(shell.getArgs())
    assert capsys.readouterr().out.count("[!] Warning: grating lobe present") == 1


def test_evaluate_grating_lobe_warning_with_variable_return(tmp_path, capsys):
    from arraycalculator.array_common import ArrayWarning
    g = tmp_path / "g.csv"
    g.write_text("position_lambda\n" + "".join("%d\n" % i for i in range(8)))
    shell = ArrayCalculator(["evaluate", "-g", str(g), "--variable_return"])
    with pytest.warns(ArrayWarning, match="grating lobe present"):
        shell.main(shell.getArgs())
    assert capsys.readouterr().out == ""


def test_single_element_note_is_raised_with_variable_return(capsys):
    from arraycalculator.array_common import ArrayWarning
    shell = ArrayCalculator(["bartlett_array", "-N", "3", "--variable_return"])
    with pytest.warns(ArrayWarning, match="only one element is excited"):
        shell.main(shell.getArgs())
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("argv", [
    ["uniform_array", "-N", "8"], ["hann_array", "-N", "16", "--scan", "60"],
    ["dolph_tschebyscheff", "-N", "10", "-sll", "26"],
    ["taylor_array", "-N", "20", "-sll", "30"],
    ["villeneuve_array", "-N", "20", "-sll", "30"],
    ["evaluate", "-g", "example_data/geometry.csv"],
])
def test_clean_designs_raise_nothing(argv):
    import warnings
    shell = ArrayCalculator(argv + ["--variable_return"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shell.main(shell.getArgs())


# ----------------------------------------------------------------------
# --verbose explains inputs that are accepted but probably not intended
# ----------------------------------------------------------------------
@pytest.mark.parametrize("argv,needle", [
    (["uniform_array", "-N", "8", "-d", "1e-9"], "aperture is only 8e-09 wavelengths long"),
    (["hann_array", "-N", "8", "-d", "0.05"], "aperture is only 0.4 wavelengths long"),
    (["dolph_tschebyscheff", "-N", "4", "-sll", "20", "-d", "0.01"], "aperture is only 0.04 wavelengths"),
    (["woodward_lawson_array", "-N", "16", "--sector", "500"], "--sector 500 deg is wider than the whole"),
    (["woodward_lawson_array", "-N", "16", "--floor", "5"], "--floor 5 is at or above the shaped beam"),
])
def test_verbose_warns_about_unlikely_inputs(argv, needle, capsys):
    shell = ArrayCalculator(argv + ["--verbose"])
    shell.main(shell.getArgs())
    out = capsys.readouterr().out
    assert "[!] Warning: " in out and needle in out
    # only with --verbose
    shell = ArrayCalculator(argv)
    shell.main(shell.getArgs())
    assert needle not in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["uniform_array", "-N", "8"], ["hann_array", "-N", "8", "-d", "0.25"],
    ["woodward_lawson_array", "-N", "16", "--sector", "180", "--floor", "0.99"],
    ["bartlett_array", "-N", "3"],          # no beamwidth, but not because of -d
])
def test_verbose_stays_quiet_for_ordinary_inputs(argv, capsys):
    shell = ArrayCalculator(argv + ["--verbose"])
    shell.main(shell.getArgs())
    assert "[!] Warning" not in capsys.readouterr().out

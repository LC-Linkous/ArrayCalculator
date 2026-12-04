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

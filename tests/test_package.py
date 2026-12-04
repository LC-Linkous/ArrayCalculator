#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_package.py
#
#   The package layout: one importable name (arraycalculator), a single
#   version string, and the two ways of running the CLI.
##--------------------------------------------------------------------\

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import arraycalculator

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def _run(*argv):
    env = dict(os.environ, PYTHONPATH=str(SRC), MPLBACKEND="Agg")
    return subprocess.run([sys.executable, "-m", "arraycalculator", *argv],
                          capture_output=True, text=True, env=env, cwd=str(ROOT))


def test_public_names():
    from arraycalculator import (ArrayCalculator, ArrayCommon, ArrayEvaluator,
                                 ArrayWarning, C_LIGHT, MAX_ELEMENTS, main)
    assert callable(main) and issubclass(ArrayEvaluator, ArrayCommon)
    assert issubclass(ArrayWarning, UserWarning)
    assert C_LIGHT == 299_792_458.0 and MAX_ELEMENTS == 50_000
    assert ArrayCalculator.__module__ == "arraycalculator.array_calculator"


def test_version_is_written_once():
    assert re.fullmatch(r"\d+\.\d+\.\d+", arraycalculator.__version__)
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in pyproject
    assert not re.search(r'^version\s*=', pyproject, re.M)
    hits = [p for p in (SRC / "arraycalculator").glob("*.py")
            if re.search(r'^__version__\s*=', p.read_text(), re.M)]
    assert [p.name for p in hits] == ["__init__.py"]


def test_python_dash_m_runs_the_cli():
    r = _run("--version")
    assert r.returncode == 0
    assert r.stdout.strip() == "arraycalculator " + arraycalculator.__version__
    r = _run("uniform_array", "-N", "8")
    assert r.returncode == 0 and "[*] HPBW = 12.80 deg" in r.stdout


def test_cli_errors_name_the_command():
    r = _run("bartlett_array", "-N", "2")
    assert r.returncode == 2
    assert r.stderr.startswith("arraycalculator: error: ")
    assert "Traceback" not in r.stderr
    r = _run("uniform_array", "-N", "1")
    assert r.returncode == 2 and "arraycalculator uniform_array: error:" in r.stderr


def test_only_the_package_is_on_the_import_path():
    # The array modules used to be 17 top-level names (array_common,
    # uniform_array, ...). They now live only inside the package.
    names = sorted(p.name for p in SRC.iterdir() if not p.name.startswith((".", "__")))
    assert names == ["arraycalculator"]
    for flat in ("array_common", "binomial_array", "array_calculator"):
        with pytest.raises(ModuleNotFoundError):
            __import__(flat)


# ----------------------------------------------------------------------
# The installed command
# ----------------------------------------------------------------------
def _as_installed_command(*argv):
    # What pip generates for [project.scripts]: sys.exit(<entry point>()).
    entry = re.search(r'^arraycalculator = "([\w.]+):(\w+)"',
                      (ROOT / "pyproject.toml").read_text(), re.M)
    code = ("import sys; from %s import %s as entry; sys.argv[1:] = %r; "
            "sys.exit(entry())" % (entry.group(1), entry.group(2), list(argv)))
    env = dict(os.environ, PYTHONPATH=str(SRC), MPLBACKEND="Agg")
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=env, cwd=str(ROOT))


@pytest.mark.parametrize("argv", [
    ["binomial_array", "-N", "6"],
    ["binomial_array", "-N", "6", "--variable_return"],
    ["evaluate", "-g", "example_data/geometry.csv", "--variable_return"],
    ["help"], ["help", "--json"], ["help", "taylor_array"],
])
def test_installed_command_exits_zero_and_keeps_stderr_clean(argv):
    # The command pointed at main(), which returns the results; a run that
    # returned anything exited with status 1 and dumped it on stderr.
    r = _as_installed_command(*argv)
    assert r.returncode == 0, r.stderr[:300]
    assert r.stderr == ""
    if "--variable_return" in argv:
        assert r.stdout == ""


def test_installed_command_still_fails_properly():
    r = _as_installed_command("bartlett_array", "-N", "2")
    assert r.returncode == 2 and r.stderr.startswith("arraycalculator: error:")


def test_main_still_returns_results_to_python():
    from arraycalculator import cli, main
    assert len(main(["binomial_array", "-N", "6", "--variable_return"])) == 3
    assert cli(["binomial_array", "-N", "6", "--variable_return"]) is None

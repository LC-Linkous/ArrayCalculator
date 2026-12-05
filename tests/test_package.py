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


# ----------------------------------------------------------------------
# One set of pinned versions
# ----------------------------------------------------------------------
def _pins(path):
    pins = {}
    for line in (ROOT / path).read_text().splitlines():
        line = line.split("#")[0].split(";")[0].strip()
        if line:
            name, version = line.split("==")
            pins[name.lower().replace("_", "-")] = version
    return pins


def test_requirement_files_agree_with_the_lockfile():
    # uv.lock is the single source of pinned versions; the requirements
    # files are exports of it. (They used to be written by hand and had
    # drifted: numpy 2.5.4 there, 2.5.5 in the lock.)
    import tomllib
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"] if p["name"] != "arraycalculator"}
    runtime, dev = _pins("requirements.txt"), _pins("requirements-dev.txt")
    assert runtime and set(runtime) < set(dev)
    for name, version in dev.items():
        assert locked.get(name) == version, "%s: %s in requirements, %s in uv.lock" % (
            name, version, locked.get(name))
    assert runtime == {n: dev[n] for n in runtime}
    assert set(dev) == set(locked)                 # nothing locked is left out
    assert {"numpy", "pint"} <= set(runtime)
    assert {"matplotlib", "pytest"} <= set(dev) - set(runtime)


# ----------------------------------------------------------------------
# One registry of subcommands
# ----------------------------------------------------------------------
def test_every_synthesis_subcommand_is_dispatched_from_one_table():
    from arraycalculator.array_calculator import (ArrayCalculator, DRIVERS,
                                                  SIMPLE_ARRAYS, SUBCOMMANDS)
    from arraycalculator.windowed_array import TAPERS
    parsers = set(ArrayCalculator(["help"])._subparsers.choices)
    assert parsers == set(SUBCOMMANDS)
    assert set(DRIVERS) == parsers - {"evaluate", "help"}
    for cls, driver in DRIVERS.values():
        assert callable(getattr(cls, driver))
    # the ten tapers are registered once, in windowed_array.TAPERS
    for taper, (cls, driver, subcommand) in TAPERS.items():
        assert DRIVERS[subcommand] == (cls, driver)
    assert set(SIMPLE_ARRAYS) == {t[2] for t in TAPERS.values()} - {"kaiser_array"}


def test_major_version():
    assert arraycalculator.__version__ == "2.0.0"

#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_help.py
#
#   `arraycalculator help` describes the interface for whoever is driving
#   the calculator (a script, AntennaCAT, an agent): the subcommands,
#   their options and what each returns. The description is read from the
#   argument parsers; these tests check it against actual behaviour so it
#   cannot quietly go stale.
##--------------------------------------------------------------------\

import json
import warnings

import pytest

import arraycalculator
from arraycalculator.array_calculator import ArrayCalculator, SUBCOMMANDS, main
from arraycalculator.windowed_array import TAPERS

# the least each subcommand needs to run
MINIMAL = {
    "dolph_tschebyscheff": ["-sll", "26"], "taylor_array": ["-sll", "30"],
    "villeneuve_array": ["-sll", "30"], "windowed_array": ["--taper", "hann"],
}


def _describe():
    shell = ArrayCalculator(["help", "--json"])
    return shell.describe()


def test_json_output_is_valid_and_complete(capsys):
    assert main(["help", "--json"]) is not None
    d = json.loads(capsys.readouterr().out)
    assert d["program"] == "arraycalculator"
    assert d["version"] == arraycalculator.__version__
    assert d["max_elements"] == 50000
    assert d["limits"] == {"-N": [2, 50000], "-sll": [0, 500.0], "-nbar": [1, 25000],
                           "-beta": [0, 1000.0], "--scan": [0, 180]}
    assert d["tapers"] == list(TAPERS)
    assert d["taper_only_options"] == {"-beta": ["kaiser"],
                                       "--window-def": ["hann", "hamming", "blackman"]}
    assert sorted(d["subcommands"]) == sorted(SUBCOMMANDS)
    assert len(d["subcommands"]) == 17


def test_every_subcommand_is_described():
    d = _describe()
    for name, sub in d["subcommands"].items():
        assert sub["summary"].endswith(".") and sub["returns"]
        for opt in sub["options"]:
            assert set(opt) == {"name", "flags", "type", "required", "default",
                                "choices", "help"}
            assert opt["type"] in ("int", "float", "str", "flag")
            assert opt["help"], "%s %s has no help text" % (name, opt["name"])


def test_options_reflect_the_parsers():
    subs = _describe()["subcommands"]
    by_name = {o["name"]: o for o in subs["kaiser_array"]["options"]}
    assert by_name["elements"] == {
        "name": "elements", "flags": ["-N", "--elements"], "type": "int",
        "required": True, "default": None, "choices": None,
        "help": "Number of array elements (2 to 50000)"}
    assert by_name["beta"]["default"] == 6.0 and by_name["beta"]["type"] == "float"
    assert by_name["variable_return"]["type"] == "flag"
    taper = {o["name"]: o for o in subs["windowed_array"]["options"]}["taper"]
    assert taper["required"] and taper["choices"] == list(TAPERS)
    assert {o["name"]: o for o in subs["dolph_tschebyscheff"]["options"]}["norm"]["default"] == "edge"
    assert "elements" not in {o["name"] for o in subs["evaluate"]["options"]}


@pytest.mark.parametrize("name", [n for n in SUBCOMMANDS
                                  if isinstance(SUBCOMMANDS[n][1], list)])
def test_documented_returns_match_what_is_returned(name):
    argv = [name, "-N", "16", "--variable_return"] + MINIMAL.get(name, [])
    shell = ArrayCalculator(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shell.main(shell.getArgs())
    out = shell.getCalcedParams()
    fields = SUBCOMMANDS[name][1]
    assert len(out) == len(fields)
    assert fields[0] == "amplitudes" and len(out[0]) == 16
    assert fields[2] == "directivity_dB" and isinstance(out[2], float)


def test_evaluate_returns_the_documented_keys():
    shell = ArrayCalculator(["evaluate", "-g", "example_data/geometry.csv",
                             "--variable_return"])
    shell.main(shell.getArgs())
    documented = SUBCOMMANDS["evaluate"][1].split(": ", 1)[1].split(", ")
    assert sorted(shell.getCalcedParams()) == sorted(documented)


def test_overview_text(capsys):
    main(["help"])
    out = capsys.readouterr().out
    for name in SUBCOMMANDS:
        assert "\n  %s " % name in out
    assert ", ".join(TAPERS) in out
    assert "help --json" in out


@pytest.mark.parametrize("topic", sorted(SUBCOMMANDS))
def test_topic_text(topic, capsys):
    main(["help", topic])
    out = capsys.readouterr().out
    assert out.startswith("usage: arraycalculator " + topic)
    assert SUBCOMMANDS[topic][0] in " ".join(out.split())
    assert "returns (--variable_return / getCalcedParams()):" in out


def test_unknown_topic_is_an_error(capsys):
    with pytest.raises(SystemExit) as e:
        ArrayCalculator(["help", "nope"])
    assert e.value.code == 2 and "unknown subcommand 'nope'" in capsys.readouterr().err


def test_help_describes_itself_to_a_program():
    shell = ArrayCalculator(["help"])
    assert shell.getCalcedParams() is None
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        shell.main(shell.getArgs())
    assert shell.getCalcedParams()["tapers"] == list(TAPERS)


# ----------------------------------------------------------------------
# Documented defaults are the values really used
# ----------------------------------------------------------------------
def test_no_default_is_reported_as_null_when_one_is_used():
    subs = _describe()["subcommands"]
    get = lambda sub, name: {o["name"]: o for o in subs[sub]["options"]}[name]["default"]
    # these three were reported as null
    assert get("uniform_array", "plot_style") == "both"
    assert get("windowed_array", "beta") == 6.0
    assert get("windowed_array", "window_def") == "aperture"


@pytest.mark.parametrize("name", [n for n in SUBCOMMANDS if n != "help"])
def test_documented_defaults_match_a_real_run(name, tmp_path):
    # Parse the least each subcommand needs and compare every option that
    # was left out with the default `help --json` reports for it.
    extra = {"windowed_array": ["--taper", "kaiser"], "evaluate": ["-g", "example_data/geometry.csv"],
             "dolph_tschebyscheff": ["-sll", "26"], "taylor_array": ["-sll", "30"],
             "villeneuve_array": ["-sll", "30"]}.get(name, [])
    argv = [name] + ([] if name == "evaluate" else ["-N", "16"]) + extra
    args = ArrayCalculator(argv).getArgs()
    given = {"elements", "taper", "geometry", "sidelobe_level"}
    for opt in _describe()["subcommands"][name]["options"]:
        if opt["name"] in given or opt["required"]:
            continue
        assert getattr(args, opt["name"]) == opt["default"], (name, opt["name"])

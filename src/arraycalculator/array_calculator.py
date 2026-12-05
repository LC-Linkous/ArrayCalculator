#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  array_calculator.py
#
#   This is the main entry point of the array calculator.
#   This project is designed as an AntennaCAT compatible calcuator.
#   Refer to the README for argument formats.
##--------------------------------------------------------------------\


import argparse
import json
import importlib.util
import math
import os
import sys

from . import __version__

from .binomial_array import BinomialArray
from .dolph_tschebyscheff import DolphTschebyscheff
from .uniform_array import UniformArray
from .taylor_array import TaylorArray
from .triangular_array import TriangularArray
from .cosine_array import CosineArray
from .cosine_squared_array import CosineSquaredArray
from .hann_array import HannArray
from .hamming_array import HammingArray
from .blackman_array import BlackmanArray
from .bartlett_array import BartlettArray
from .kaiser_array import KaiserArray
from .villeneuve_array import VilleneuveArray
from .woodward_lawson_array import WoodwardLawsonArray
from .array_evaluator import ArrayEvaluator
from .windowed_array import WindowedArray, TAPERS, TAPER_OPTIONS
from .array_common import MAX_ELEMENTS, MAX_SIDELOBE_DB, MAX_NBAR, MAX_BETA


# Arrays whose only inputs are the common ones (N, spacing, freq, plotting,
# etc.) -- i.e. no method-specific flags like -sll. Maps the subcommand name
# to (class, driver-method-name). The parametric arrays (Dolph, Taylor,
# Villeneuve, Kaiser, Woodward-Lawson, and the evaluator) are built separately
# below because they add their own arguments.
SIMPLE_ARRAYS = {
    "uniform_array": (UniformArray, "uniform_array_calculator"),
    "binomial_array": (BinomialArray, "binomial_array_calculator"),
    "triangular_array": (TriangularArray, "triangular_array_calculator"),
    "bartlett_array": (BartlettArray, "bartlett_array_calculator"),
    "cosine_array": (CosineArray, "cosine_array_calculator"),
    "cosine_squared_array": (CosineSquaredArray, "cosine_squared_array_calculator"),
    "hann_array": (HannArray, "hann_array_calculator"),
    "hamming_array": (HammingArray, "hamming_array_calculator"),
    "blackman_array": (BlackmanArray, "blackman_array_calculator"),
}


_TAPER_RETURNS = ["amplitudes", "hpbw_deg", "directivity_dB", "peak_sidelobe_dB"]
_NBAR_RETURNS = ["amplitudes", "hpbw_deg", "directivity_dB", "peak_sidelobe_dB", "sigma"]

# What each subcommand is and what --variable_return / getCalcedParams()
# hands back, in order. `arraycalculator help` prints this and
# `help --json` emits it, so a harness can discover the interface instead
# of hard-coding it. tests/test_help.py checks every "returns" list
# against what the subcommand really returns.
SUBCOMMANDS = {
    "uniform_array": ("Equal amplitudes on every element.", _TAPER_RETURNS),
    "binomial_array": ("Binomial amplitudes; no sidelobes at d <= lambda/2.",
                       ["amplitudes", "hpbw_deg", "directivity_dB"]),
    "triangular_array": ("Triangular taper with a pedestal (edge elements stay excited).",
                         _TAPER_RETURNS),
    "bartlett_array": ("Triangular taper that reaches zero at the end elements.",
                       _TAPER_RETURNS),
    "cosine_array": ("Cosine taper.", _TAPER_RETURNS),
    "cosine_squared_array": ("Cosine-squared taper.", _TAPER_RETURNS),
    "hann_array": ("Hann (raised-cosine) taper.", _TAPER_RETURNS),
    "hamming_array": ("Hamming taper.", _TAPER_RETURNS),
    "blackman_array": ("Blackman taper.", _TAPER_RETURNS),
    "kaiser_array": ("Kaiser taper; -beta trades sidelobe level for beamwidth.",
                     _TAPER_RETURNS),
    "windowed_array": ("Any closed-form taper, chosen with --taper; identical "
                       "to that taper's own subcommand.",
                       "the same values as the selected taper's own subcommand"),
    "dolph_tschebyscheff": ("Equal sidelobes at a chosen level (-sll).",
                            ["amplitudes", "hpbw_deg", "directivity_dB", "R", "z0"]),
    "taylor_array": ("Taylor n-bar: near-in sidelobes at -sll, the rest decaying.",
                     _NBAR_RETURNS),
    "villeneuve_array": ("Villeneuve n-bar: the discrete-array form of Taylor.",
                         _NBAR_RETURNS),
    "woodward_lawson_array": ("Shaped beam (flat-top or cosecant-squared).",
                              ["amplitudes", "phase_deg", "directivity_dB"]),
    "evaluate": ("Figures of merit for an arbitrary geometry read from a CSV.",
                 "dict: N, positions, amplitudes, phases, theta_deg, af_norm, af_db, "
                 "peak_theta_deg, hpbw_deg, peak_sidelobe_db, directivity, directivity_db"),
    "help": ("Describe the subcommands, their options and what they return.",
             "dict: the description `help --json` prints"),
}


def _add_common_args(p, synthesis=True):
    # The argument set every array subcommand shares. Centralized here so
    # all arrays stay in parity (spacing, steering, units, output, plotting)
    # and new flags only have to be added in one place. synthesis=False
    # (the evaluator) leaves out the geometry/normalization flags, because
    # the geometry CSV supplies positions and phases; accepting them and
    # silently ignoring them would mislead.
    p.add_argument('--help', action='help', default=argparse.SUPPRESS,
                   help='Show this help message and exit')
    p.add_argument('--verbose', action='store_true',
                   help='Also print intermediate design values where a method '
                        'has them (raw amplitudes, R, z0, sigma)')
    if synthesis:
        _add_geometry_args(p)
    p.add_argument('--csv', type=str, required=False,
                   help='Export radiation pattern to CSV file')
    p.add_argument('--plot', action='store_true', required=False, default=False,
                   help='Plot radiation pattern (requires matplotlib)')
    p.add_argument('--plot-style', dest='plot_style', type=str,
                   choices=['polar', 'rect', 'both'], required=False, default=None,
                   help='Plot layout: polar dial, rectangular dB, or both '
                        '(default both; needs --plot or --save)')
    p.add_argument('--show-elements', dest='elements_plot', action='store_true',
                   required=False, default=False,
                   help='Add an element-layout panel (amplitude as stem height, '
                        'phase as marker color) beneath the pattern plot '
                        '(needs --plot or --save)')
    p.add_argument('--save', type=str, required=False, default=None,
                   help='Save the plot to this path instead of opening a window '
                        '(implies --plot; works without a display)')
    p.add_argument('--variable_return', action='store_true', required=False, default=False,
                   help='Return Variables instead of printing')


def _add_geometry_args(p):
    # Flags that describe a synthesized, equally spaced array.
    p.add_argument('-N', '--elements', type=int, required=True,
                   help='Number of array elements (2 to %d)' % MAX_ELEMENTS)
    p.add_argument('-f', '--frequency', type=float, required=False,
                   help='Frequency in Hz (optional; gives physical spacing)')
    p.add_argument('-d', '--spacing', type=float, required=False, default=0.5,
                   help='Element spacing as a fraction of wavelength (default 0.5)')
    p.add_argument('--scan', type=float, required=False, default=90.0,
                   help='Beam steering angle in degrees (default 90 = broadside)')
    p.add_argument('-u', '--unit', type=str,
                   choices=['meter', 'centimeter', 'millimeter', 'inch'],
                   required=False, default='centimeter',
                   help='Unit of measurement')
    p.add_argument('--norm', type=str, choices=['edge', 'center'],
                   required=False, default='center',
                   help='Normalize amplitudes to the edge or center element '
                        '(default center; Dolph-Tschebyscheff conventionally uses edge)')


def _validate(parser, args):
    # Reject inputs the synthesis math cannot handle, with a clear message
    # instead of a NaN, ZeroDivisionError or silently corrupted result.
    name = args.subparser_name

    def need(ok, msg):
        if not ok:
            parser.error(msg)

    # Checks every subcommand shares: output and plotting flags.
    for flag, attr in (('--csv', 'csv'), ('--save', 'save')):
        path = getattr(args, attr, None)
        if path is not None:
            need(path != '', "%s needs a file name" % flag)
            folder = os.path.dirname(os.path.abspath(path))
            need(os.path.isdir(folder),
                 "%s: directory does not exist: %s" % (flag, folder))
            need(not os.path.isdir(path), "%s: %s is a directory" % (flag, path))
    plotting = args.plot or args.save is not None
    # Plot-only flags used to be accepted and ignored without --plot.
    need(plotting or not args.elements_plot,
         "--show-elements has no effect without --plot or --save")
    need(plotting or args.plot_style is None,
         "--plot-style has no effect without --plot or --save")
    if plotting:
        # Fail before doing the work, not after it with no figure written.
        need(importlib.util.find_spec("matplotlib") is not None,
             "--plot/--save need matplotlib, which is not installed "
             "(pip install matplotlib), or use --csv for the pattern data")

    if name == 'evaluate':
        return
    # argparse's float() accepts "nan" and "inf"; none of these may be either.
    for flag, attr in (('-d/--spacing', 'spacing'), ('--scan', 'scan'),
                       ('-f/--frequency', 'frequency'), ('-sll', 'sidelobe_level'),
                       ('-beta', 'beta'), ('--sector', 'sector'), ('--floor', 'floor')):
        value = getattr(args, attr, None)
        if value is not None:
            need(math.isfinite(value), "%s must be a finite number (got %g)" % (flag, value))
    N = args.elements
    need(N >= 2, "-N/--elements must be at least 2 (got %d)" % N)
    need(N <= MAX_ELEMENTS,
         "-N/--elements must be at most %d (got %d)" % (MAX_ELEMENTS, N))
    need(args.spacing > 0, "-d/--spacing must be > 0 (got %g)" % args.spacing)
    need(0.0 <= args.scan <= 180.0, "--scan must be within 0..180 deg (got %g)" % args.scan)
    if args.frequency is not None:
        need(args.frequency > 0, "-f/--frequency must be > 0 (got %g)" % args.frequency)
    if hasattr(args, 'sidelobe_level'):
        need(args.sidelobe_level > 0,
             "-sll must be a positive dB value, e.g. 26 (got %g)" % args.sidelobe_level)
        need(args.sidelobe_level <= MAX_SIDELOBE_DB,
             "-sll must be at most %g dB (got %g)" % (MAX_SIDELOBE_DB, args.sidelobe_level))
    if hasattr(args, 'nbar'):
        need(args.nbar >= 1, "-nbar must be >= 1 (got %d)" % args.nbar)
        need(args.nbar <= MAX_NBAR,
             "-nbar must be at most %d (got %d)" % (MAX_NBAR, args.nbar))
    if name == 'villeneuve_array':
        nmax = (N + 1) // 2
        need(args.nbar <= nmax,
             "-nbar must be <= (N+1)//2 = %d for N=%d (got %d): the inner "
             "zeros would overlap their mirror images" % (nmax, N, args.nbar))
    if name == 'windowed_array':
        # A taper-specific option given to a taper that would ignore it is
        # an error, not a no-op.
        for attr, flag in (('beta', '-beta'), ('window_def', '--window-def')):
            takers = TAPER_OPTIONS[attr]
            need(getattr(args, attr) is None or args.taper in takers,
                 "%s only applies to --taper %s (got --taper %s)"
                 % (flag, " / ".join(takers), args.taper))
        # Not given: fill in the same defaults the dedicated subcommands use.
        if args.beta is None and args.taper == 'kaiser':
            args.beta = 6.0
        if args.window_def is None:
            args.window_def = 'aperture'
    if name == 'kaiser_array' or (name == 'windowed_array' and args.taper == 'kaiser'):
        need(args.beta >= 0, "-beta must be >= 0 (got %g)" % args.beta)
        need(args.beta <= MAX_BETA,
             "-beta must be at most %g (got %g)" % (MAX_BETA, args.beta))
    if name == 'woodward_lawson_array':
        need(args.sector > 0, "--sector must be > 0 deg (got %g)" % args.sector)
        need(args.floor >= 0, "--floor must be >= 0 (got %g)" % args.floor)
        if args.shape == 'cosecant_squared':
            need(abs(args.scan - 90.0) > 1e-9,
                 "cosecant_squared needs --scan away from 90 (the beam peak "
                 "must sit off the horizon, e.g. --scan 80)")


class ArrayCalculator:
    def __init__(self, a=None):
        main_parser = argparse.ArgumentParser(prog='arraycalculator',
                                              description='Array Calculator',
                                              add_help=False)
        main_parser.add_argument('--help', action='help', default=argparse.SUPPRESS,
                                 help='Show this help message and exit')
        main_parser.add_argument('--version', action='version', version='%(prog)s ' + __version__)

        subparsers = main_parser.add_subparsers(help='sub-command help',
                                                dest='subparser_name')
        self._parser, self._subparsers = main_parser, subparsers

        # Arrays that take only the common arguments.
        for name in SIMPLE_ARRAYS:
            sp = subparsers.add_parser(name, add_help=False)
            _add_common_args(sp)

        # Raised-cosine tapers also take --window-def (sampling convention).
        for name in ('hann_array', 'hamming_array', 'blackman_array'):
            subparsers.choices[name].add_argument(
                '--window-def', dest='window_def', type=str,
                choices=['aperture', 'symmetric'], default='aperture',
                help='Taper sampling: aperture = n/N (default; edge elements '
                     'stay excited), symmetric = n/(N-1) (DSP window; Hann '
                     'edge elements go to zero)')

        # DOLPH-TSCHEBYSCHEFF ARRAY (adds -sll and --norm)
        dt = subparsers.add_parser('dolph_tschebyscheff', add_help=False)
        _add_common_args(dt)
        dt.add_argument('-sll', '--sidelobe_level', type=float, required=True,
                        help='Desired sidelobe level in dB (e.g. 26, 30; at most %g)'
                             % MAX_SIDELOBE_DB)
        # Dolph conventionally reports edge-normalized coefficients; override
        # the common default (center) for this subcommand only.
        dt.set_defaults(norm='edge')

        # TAYLOR ARRAY (adds -sll and -nbar)
        ta = subparsers.add_parser('taylor_array', add_help=False)
        _add_common_args(ta)
        ta.add_argument('-sll', '--sidelobe_level', type=float, required=True,
                        help='Desired (near-in) sidelobe level in dB (e.g. 25, 30; '
                             'at most %g)' % MAX_SIDELOBE_DB)
        ta.add_argument('-nbar', '--nbar', type=int, required=False, default=5,
                        help='Number of near-in sidelobes held near the design level '
                             '(default 5; 1 to %d)' % MAX_NBAR)

        # VILLENEUVE ARRAY (discrete Taylor; adds -sll and -nbar)
        vl = subparsers.add_parser('villeneuve_array', add_help=False)
        _add_common_args(vl)
        vl.add_argument('-sll', '--sidelobe_level', type=float, required=True,
                        help='Desired (near-in) sidelobe level in dB (at most %g)'
                             % MAX_SIDELOBE_DB)
        vl.add_argument('-nbar', '--nbar', type=int, required=False, default=5,
                        help='Number of near-in sidelobes held near the design level '
                             '(default 5; 1 to (N+1)//2)')

        # KAISER ARRAY (parametric taper; adds -beta)
        ka = subparsers.add_parser('kaiser_array', add_help=False)
        _add_common_args(ka)
        ka.add_argument('-beta', '--beta', type=float, required=False, default=6.0,
                        help='Kaiser shape parameter (larger = lower sidelobes, '
                             'wider beam; default 6.0; 0 to %g)' % MAX_BETA)

        # WINDOWED ARRAY (any closed-form taper, chosen by name)
        wa = subparsers.add_parser('windowed_array', add_help=False)
        _add_common_args(wa)
        wa.add_argument('--taper', type=str, required=True, choices=list(TAPERS),
                        help='Which taper to run; identical to running '
                             '<taper>_array')
        # default None = "not given", so a value passed to a taper that
        # cannot use it is caught in _validate.
        wa.add_argument('-beta', '--beta', type=float, required=False, default=None,
                        help='Kaiser shape parameter (--taper kaiser only; '
                             'default 6.0; 0 to %g)' % MAX_BETA)
        wa.add_argument('--window-def', dest='window_def', type=str,
                        choices=['aperture', 'symmetric'], default=None,
                        help='Taper sampling (--taper hann / hamming / blackman '
                             'only; default aperture)')

        # WOODWARD-LAWSON ARRAY (shaped beam; adds --shape, --sector, --floor)
        wl = subparsers.add_parser('woodward_lawson_array', add_help=False)
        _add_common_args(wl)
        wl.add_argument('--shape', type=str, choices=['flat_top', 'cosecant_squared'],
                        required=False, default='flat_top',
                        help='Target pattern shape (default flat_top)')
        wl.add_argument('--sector', type=float, required=False, default=30.0,
                        help='Half-width of the shaped sector in degrees (default 30)')
        wl.add_argument('--floor', type=float, required=False, default=0.0,
                        help='Desired linear amplitude outside the sector (default 0)')

        # EVALUATOR (scores an arbitrary geometry from a CSV; not a synthesis)
        ev = subparsers.add_parser('evaluate', add_help=False)
        _add_common_args(ev, synthesis=False)
        ev.add_argument('-g', '--geometry', type=str, required=True,
                        help='Geometry CSV: position_lambda[, amplitude][, phase_deg]')

        # HELP (describe the interface; `help --json` for a harness)
        hp = subparsers.add_parser('help', add_help=False)
        hp.add_argument('--help', action='help', default=argparse.SUPPRESS,
                        help='Show this help message and exit')
        hp.add_argument('topic', nargs='?', default=None,
                        help='A subcommand to describe in full (default: list them all)')
        hp.add_argument('--json', action='store_true',
                        help='Machine-readable description of every subcommand: '
                             'options, defaults, choices, returned values')

        for name, sp in subparsers.choices.items():
            sp.description = SUBCOMMANDS[name][0]

        self.args = main_parser.parse_args(a)
        self.calcedParams = None  # to catch returned vars if they exist
        if self.args.subparser_name is None:
            main_parser.error("choose an array subcommand (see `arraycalculator help`)")
        if self.args.subparser_name == 'help':
            if self.args.topic is not None and self.args.topic not in subparsers.choices:
                hp.error("unknown subcommand %r; choose from %s"
                         % (self.args.topic, ", ".join(subparsers.choices)))
            return
        _validate(subparsers.choices[self.args.subparser_name], self.args)
        # None meant "not given" for validation; the documented default is both.
        if self.args.plot_style is None:
            self.args.plot_style = 'both'
        # --save implies --plot so the user doesn't have to pass both.
        if getattr(self.args, 'save', None):
            self.args.plot = True

    def main(self, args):
        name = args.subparser_name

        if name in SIMPLE_ARRAYS:
            cls, driver = SIMPLE_ARRAYS[name]
            obj = cls(args)
            self.calcedParams = getattr(obj, driver)()

        elif name == 'dolph_tschebyscheff':
            dt = DolphTschebyscheff(args)
            self.calcedParams = dt.dolph_tschebyscheff_calculator()

        elif name == 'taylor_array':
            t = TaylorArray(args)
            self.calcedParams = t.taylor_array_calculator()

        elif name == 'villeneuve_array':
            v = VilleneuveArray(args)
            self.calcedParams = v.villeneuve_array_calculator()

        elif name == 'kaiser_array':
            k = KaiserArray(args)
            self.calcedParams = k.kaiser_array_calculator()

        elif name == 'woodward_lawson_array':
            w = WoodwardLawsonArray(args)
            self.calcedParams = w.woodward_lawson_array_calculator()

        elif name == 'windowed_array':
            w = WindowedArray(args)
            self.calcedParams = w.windowed_array_calculator()

        elif name == 'evaluate':
            e = ArrayEvaluator(args)
            self.calcedParams = e.evaluate_calculator()

        elif name == 'help':
            self.calcedParams = self.describe()
            if args.json:
                print(json.dumps(self.calcedParams, indent=2))
            elif args.topic:
                self._print_topic(args.topic)
            else:
                self._print_overview()

    # --- self-description (the `help` subcommand) -------------------------
    def describe(self):
        # Everything a caller needs to drive the calculator, read straight
        # from the argument parsers so it cannot fall out of step with them:
        # each subcommand's options (flags, type, default, choices, whether
        # required) and what it returns.
        subcommands = {}
        for name, sp in self._subparsers.choices.items():
            options = []
            for act in sp._actions:
                if isinstance(act, argparse._HelpAction):
                    continue
                if isinstance(act, argparse._StoreTrueAction):
                    kind = "flag"
                else:
                    kind = getattr(act.type, "__name__", "str")
                options.append({
                    "name": act.dest,
                    "flags": list(act.option_strings),      # [] = positional
                    "type": kind,
                    "required": bool(act.required),
                    "default": self._effective_default(act),
                    "choices": list(act.choices) if act.choices else None,
                    "help": act.help,
                })
            summary, returns = SUBCOMMANDS[name]
            subcommands[name] = {"summary": summary, "options": options,
                                 "returns": returns}
        return {
            "program": "arraycalculator",
            "version": __version__,
            "usage": "arraycalculator <subcommand> [options]",
            "max_elements": MAX_ELEMENTS,
            "limits": {"-N": [2, MAX_ELEMENTS], "-sll": [0, MAX_SIDELOBE_DB],
                       "-nbar": [1, MAX_NBAR], "-beta": [0, MAX_BETA],
                       "--scan": [0, 180]},
            "tapers": list(TAPERS),
            "taper_only_options": {flag: list(TAPER_OPTIONS[attr]) for attr, flag
                                   in (("beta", "-beta"), ("window_def", "--window-def"))},
            "subcommands": subcommands,
        }

    # Options whose parser default is None only so that validation can tell
    # "not given" from "given"; the value actually used is filled in later.
    _FILLED_IN_DEFAULTS = {"plot_style": "both", "beta": 6.0, "window_def": "aperture"}

    @classmethod
    def _effective_default(cls, act):
        # The value an option really takes when it is left out.
        if act.default is argparse.SUPPRESS:
            return None
        if act.default is None and not act.required:
            return cls._FILLED_IN_DEFAULTS.get(act.dest)
        return act.default

    @staticmethod
    def _returns_text(returns):
        return returns if isinstance(returns, str) else "(" + ", ".join(returns) + ")"

    def _print_overview(self):
        print("arraycalculator %s -- linear antenna array synthesis" % __version__)
        print()
        print("usage: arraycalculator <subcommand> [options]")
        print()
        print("subcommands:")
        for name in self._subparsers.choices:
            print("  %-22s %s" % (name, SUBCOMMANDS[name][0]))
        print()
        print("tapers for `windowed_array --taper`:")
        print("  " + ", ".join(TAPERS))
        print()
        print("arraycalculator help <subcommand>   options and returned values of one subcommand")
        print("arraycalculator help --json         all of it, machine-readable")

    def _print_topic(self, topic):
        print(self._subparsers.choices[topic].format_help().rstrip())
        print()
        print("returns (--variable_return / getCalcedParams()):")
        print("  " + self._returns_text(SUBCOMMANDS[topic][1]))

    def getArgs(self):
        return self.args

    def getCalcedParams(self):
        return self.calcedParams


def main(argv=None):
    # Run the calculator from Python with a list of command-line arguments
    # and get the result back: main(['hann_array', '-N', '16',
    # '--variable_return']). The `arraycalculator` command and `python -m
    # arraycalculator` go through cli() below instead.
    #
    # Problems found while running (a taper with no excited elements, an
    # unreadable geometry file, an unwritable output path, ...) are reported
    # the same way argparse reports bad arguments: one line on stderr and
    # exit status 2, rather than a traceback. Code that drives the
    # ArrayCalculator class directly still gets the original exception.
    shell = ArrayCalculator(argv)
    try:
        shell.main(shell.getArgs())
    except (ValueError, OSError, ImportError) as e:
        print("arraycalculator: error: %s" % e, file=sys.stderr)
        raise SystemExit(2)
    return shell.getCalcedParams()


def cli(argv=None):
    # Entry point of the `arraycalculator` command and of `python -m
    # arraycalculator`. An installed command is run as sys.exit(entry()),
    # and sys.exit(<anything but None or an int>) prints that object on
    # stderr and exits with status 1. Pointing the command at main(), which
    # returns the results, did exactly that for every --variable_return
    # run. cli() runs the same thing and returns nothing, so a successful
    # run exits 0 with nothing on stderr.
    main(argv)

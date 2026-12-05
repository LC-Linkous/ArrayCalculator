# ArrayCalculator

<p align="center"> <img src="media/example_hamming_steered.png" height="300"><br></p>


A CLI-based, AntennaCAT-compatible array calculator, synthesizer, and evaluation tool. The ArrayCalculator is written as an [AntennaCAT](https://github.com/LC-Linkous/AntennaCalculationAutotuningTool) compatible tool, similar to the CLI interface of the [AntennaCalculator](https://github.com/Dollarhyde/AntennaCalculator). 

This tool is capable of calculating the radiation pattern and beam characteristics (half-power beamwidth, peak sidelobe level, and directivity) of a linear array from its element geometry and excitation. Complementary to that, the synthesis subcommands solve the inverse problem: given a design goal (sidelobe level, taper, or beam shape), they compute the excitation coefficients. The evaluate mode is the direct/analysis tool; given known inputs (positions, amplitudes, phases), it reports the resulting pattern. Both command paths share one array-factor engine, so synthesized designs are also analyzed before their beam characteristics are reported. 


The calculator features the following synthesis methods:
* Uniform array (reference case: equal excitation, ~ -13.2 dB sidelobes)
* Binomial array (no sidelobes, amplitudes from Pascal's triangle)
* Dolph-Tschebyscheff array (narrowest beam for a specified, equal sidelobe level)
* Taylor n-bar array (near-in sidelobes held near a design level, decaying tails)
* Villeneuve n-bar array (discrete-element analog of Taylor; more accurate near-in
  sidelobes for small/moderate N)
* Triangular taper (~ -26 dB first sidelobe; the square of the uniform pattern)
* Bartlett taper (zero-endpoint triangular, ~ -26 dB)
* Cosine taper (~ -23 dB)
* Cosine-squared taper (~ -31 dB)
* Hann taper (~ -31 dB; identical to cosine-squared with the default
  `--window-def aperture` sampling)
* Hamming taper (~ -41 dB; pedestal tuned to cancel the nearest sidelobe)
* Blackman taper (~ -58 dB; three-term cosine, lowest sidelobes of the set)
* Kaiser taper (parametric; one shape parameter beta trades beamwidth against
  sidelobe level continuously)
* Woodward-Lawson shaped-beam synthesis (approximates a desired pattern shape --
  flat-top or cosecant-squared -- rather than a pencil beam)

It also provides an **evaluator** that scores an arbitrary array geometry
(element positions, and optionally per-element amplitudes and phases) rather than
synthesizing one, which is the intended hook for an external optimizer.


Supported outputs:
* Excitation coefficients (edge- or center-normalized), HPBW, directivity
* Radiation-pattern export to CSV
* Radiation-pattern plot (optional, requires matplotlib): polar, rectangular,
  or both; shown in a window or saved to a file with `--save`


The synthesis methods are based on the standard formulations (see [references](#references)). The
parametric designs (Dolph-Tschebyscheff, Taylor, Villeneuve) are verified
numerically to place their pattern sidelobes at the requested level, and the
Woodward-Lawson designs are checked to approximate the requested pattern shape.


## Table of Contents
* [Requirements](#requirements)
* [Building and Installing](#building-and-installing)
* [File Structure](#file-structure)
* [Usage](#usage)
    * [Common arguments](#common-arguments)
    * [CLI vs Scripting Comparison](#cli-vs-scripting-comparison)
* [Examples](#examples)
    * [Beam steering and endfire](#beam-steering-and-endfire)
    * [Closed-form taper arrays](#closed-form-taper-arrays)
    * [Dolph-Tschebyscheff Usage](#dolph-tschebyscheff-usage)
    * [Taylor Array Usage](#taylor-array-usage)
    * [Villeneuve Array Usage](#villeneuve-array-usage)
    * [Kaiser Array Usage](#kaiser-array-usage)
    * [Woodward-Lawson Usage](#woodward-lawson-usage)
    * [Evaluating an arbitrary geometry](#evaluating-an-arbitrary-geometry)
    * [Matplotlib Visualization](#matplotlib-visualization)
* [Tests](#tests)
* [Architecture and Flow](#architecture-and-flow)
* [Development and future work](#development-and-future-work)
* [References](#references)

## Requirements

This project requires numpy and pint. matplotlib is optional and only needed
for the `--plot` and `--save` flags; everything else runs without it. Asking
for a plot without matplotlib installed is an error, not a skipped step.

Tested on Python 3.12 and 3.13.

Exact versions are pinned in one place, `uv.lock`. `requirements.txt` (runtime)
and `requirements-dev.txt` (runtime plus matplotlib and pytest) are exports of
that lockfile for use with pip, including the transitive dependencies:

```
pip install -r requirements.txt        # run the calculator
pip install -r requirements-dev.txt    # ...plus plots and tests
uv sync                                # the same environment, with uv
```

The two requirements files are generated, not edited: after changing a
dependency run `uv lock` and the two `uv export` commands given at the top of
`requirements.txt`. A test fails if either file disagrees with `uv.lock`.

The package metadata itself only requires `numpy>=2.0` and `pint>=0.24`;
matplotlib comes with the `plot` extra (`pip install "arraycalculator[plot]"`).



## Building and Installing

The code is one Python package, `arraycalculator`. For development, install
it in place from the ArrayCalculator directory:

```
pip install -e .            # add ".[plot]" for matplotlib
```

or build a wheel with [uv](https://docs.astral.sh/uv/) and install that:

```python
# install uv
pip install uv
# navigate to the ArrayCalculator directory
cd .\ArrayCalculator
# build the package
# a 'dist' directory should be created in ArrayCalculator
uv build
# install the package locally (matches whatever version was just built)
uv pip install dist/arraycalculator-*.whl
```

Either way you get an `arraycalculator` command, and the same thing as a
module:

```
arraycalculator binomial_array -N 6 -f 3e9
# equivalent to
python -m arraycalculator binomial_array -N 6 -f 3e9
```

The examples in this README use the `python -m arraycalculator` form. Without
installing anything, it also runs from a checkout with `src` on the path
(`PYTHONPATH=src python -m arraycalculator ...`).

From Python, everything is imported from the package:

```python
from arraycalculator import ArrayCalculator, ArrayEvaluator
from arraycalculator.binomial_array import BinomialArray
```

The array modules are no longer importable as top-level names
(`from binomial_array import BinomialArray` and `python src/array_calculator.py`
were the layout before the package existed).

**Version 2.0.0** marks the interface changes since 1.0.0, for anything written
against the old one: the code is a package (`python -m arraycalculator` or the
`arraycalculator` command; `from arraycalculator...` imports); `--variable_return`
tuples are longer (see the table of returned values); warnings under
`--variable_return` arrive as `ArrayWarning`; and the per-class `hpbw()` /
`directivity()` pass-throughs are gone in favour of `hpbw_rad()`, `hpbw_deg()`
and `directivity_integral()`, which every class has. `arraycalculator help
--json` describes the current interface.



## File Structure

```python

ArrayCalculator/
├── pyproject.toml
├── uv.lock                    (the pinned versions)
├── requirements.txt           (export of uv.lock: runtime)
├── requirements-dev.txt       (export of uv.lock: + matplotlib, pytest)
├── README.md
├── LICENSE
├── .gitignore
├── .github/workflows/tests.yml
├── example_data/
├── media/
├── src/
│   └── arraycalculator/
│       ├── __init__.py        (version; exports ArrayCalculator, ArrayEvaluator, main)
│       ├── __main__.py        (python -m arraycalculator)
│       ├── array_calculator.py
│       ├── array_common.py
│       ├── array_evaluator.py
│       ├── uniform_array.py
│       ├── binomial_array.py
│       ├── dolph_tschebyscheff.py
│       ├── taylor_array.py
│       ├── villeneuve_array.py
│       ├── triangular_array.py
│       ├── bartlett_array.py
│       ├── cosine_array.py
│       ├── cosine_squared_array.py
│       ├── hann_array.py
│       ├── hamming_array.py
│       ├── blackman_array.py
│       ├── kaiser_array.py
│       ├── woodward_lawson_array.py
│       └── windowed_array.py  (windowed_array --taper <name>: selector over the ten tapers)
└── tests/
    ├── conftest.py            (puts src/ on sys.path so the package imports from a checkout)
    ├── test_helpers.py        (shared fixtures only; collects no tests)
    ├── test_array_calculator.py (cross-cutting: array factor, CSV, CLI, edge cases)
    ├── test_array_evaluator.py
    ├── test_figures_of_merit.py (shared directivity / HPBW / sidelobe helpers, plot geometry)
    ├── test_validation.py     (CLI input validation)
    ├── test_large_arrays.py   (N up to 50,000: FFT sweep, directivity, syntheses)
    ├── test_package.py        (package layout, version, python -m)
    ├── test_shared_driver.py  (the shared driver; returned values)
    ├── test_windowed_array.py (windowed_array --taper equals each taper's own subcommand)
    ├── test_help.py           (help / help --json agree with real behaviour)
    ├── test_window_def.py     (--window-def sampling for Hann / Hamming / Blackman)
    ├── test_normalization.py
    ├── test_uniform_array.py
    ├── test_binomial_array.py
    ├── test_dolph_tschebyscheff.py
    ├── test_taylor_array.py
    ├── test_villeneuve_array.py
    ├── test_triangular_array.py
    ├── test_bartlett_array.py
    ├── test_cosine_array.py
    ├── test_cosine_squared_array.py
    ├── test_hann_array.py
    ├── test_hamming_array.py
    ├── test_kaiser_array.py
    ├── test_woodward_lawson_array.py
    └── test_blackman_array.py
```

```
__init__.py               Package version and the public names
                          (ArrayCalculator, ArrayEvaluator, main, ...).
__main__.py               `python -m arraycalculator`.
array_calculator.py       Builds the CLI, validates the arguments and
                          dispatches to the synthesis classes
                          (ArrayCalculator class, main()).
array_common.py           Shared base class (ArrayCommon): printing helpers,
                          frequency/spacing reporting, array-factor
                          computation, CSV export, and plotting (polar/rect).
array_evaluator.py        ArrayEvaluator: scores an arbitrary geometry
                          (positions, amplitudes, phases) rather than
                          synthesizing one. The optimizer hook -- exposes
                          evaluate(...) and an `evaluate` CLI subcommand.
uniform_array.py          UniformArray class. Equal excitation reference case.
binomial_array.py         BinomialArray class. Pascal's-triangle amplitudes,
                          HPBW, and directivity.
dolph_tschebyscheff.py    DolphTschebyscheff class. Coefficient synthesis for
                          a specified sidelobe level, with edge/center
                          normalization.
taylor_array.py           TaylorArray class. n-bar line-source distribution.
villeneuve_array.py       VilleneuveArray class. Discrete-element analog of
                          Taylor (stretched Dolph zeros, decaying tails).
triangular_array.py       TriangularArray class. Linear taper, ~ -26 dB.
bartlett_array.py         BartlettArray class. Zero-endpoint triangular,
                          ~ -26 dB (contrast with triangular_array's nonzero
                          edges).
cosine_array.py           CosineArray class. Half-cosine taper, ~ -23 dB.
cosine_squared_array.py   CosineSquaredArray class. Raised cosine, ~ -31 dB.
hann_array.py             HannArray class. Identical to cosine-squared.
hamming_array.py          HammingArray class. 0.54/0.46 raised cosine, ~ -41 dB.
blackman_array.py         BlackmanArray class. Three-term cosine, ~ -58 dB.
kaiser_array.py           KaiserArray class. Parametric taper; shape parameter
                          beta trades beamwidth vs. sidelobe level.
woodward_lawson_array.py  WoodwardLawsonArray class. Shaped-beam synthesis
                          (flat-top, cosecant-squared) via composing beams.
windowed_array.py         WindowedArray class and the `windowed_array --taper`
                          subcommand: a selector that hands the run to the
                          taper's own class. It holds no formulas; the
                          per-taper files remain the source of truth.
```

All array classes inherit from `ArrayCommon`, so each method only supplies its
excitation amplitudes; the shared pattern, output, and plotting machinery lives
in one place.

## Usage

```
usage: arraycalculator [--help] [--version]
                       {uniform_array,binomial_array,triangular_array,
                        bartlett_array,cosine_array,cosine_squared_array,
                        hann_array,hamming_array,blackman_array,kaiser_array,
                        dolph_tschebyscheff,taylor_array,villeneuve_array,
                        windowed_array,woodward_lawson_array,evaluate,help}
                       ...

Array Calculator

positional arguments:
  {uniform_array, binomial_array, triangular_array, bartlett_array,
   cosine_array, cosine_squared_array, hann_array, hamming_array,
   blackman_array, kaiser_array, dolph_tschebyscheff, taylor_array,
   villeneuve_array, woodward_lawson_array, evaluate}
                        sub-command help

optional arguments:
  --help                Show this help message and exit
  --version             show program's version number and exit
```

### Common arguments

Every synthesis subcommand accepts the same base arguments below; the
parametric methods add a few of their own on top of these. `evaluate` takes
only the output and plotting arguments (`--verbose`, `--csv`, `--plot`,
`--plot-style`, `--show-elements`, `--save`, `--variable_return`), because its
geometry CSV defines the array; passing `-N`, `-d`, `--scan`, `-f`, `-u` or
`--norm` to it is an error.

Inputs are checked up front: `-N` must be between 2 and 50,000, `-d` and `-f`
positive, `--scan` within 0..180, `-sll` positive and at most 500 dB, `-nbar`
between 1 and 25,000 (and at most `(N+1)//2` for Villeneuve), `-beta` between
0 and 1000, and the Woodward-Lawson
`--sector` positive with a non-negative `--floor`; `nan` and `inf` are refused
everywhere. The directory of a `--csv` or `--save` path must exist,
`--show-elements` and `--plot-style` need `--plot` or `--save`, and plotting
needs matplotlib installed. Bad values stop with an argparse error rather than
a crash or a NaN.

Anything that goes wrong while running -- an unreadable geometry file, a
taper that leaves no excited element at this `-N` (e.g. `bartlett_array -N 2`),
an aperture too long to analyse -- is reported the same way: one
`arraycalculator: error: ...` line on stderr and exit status 2, never a
traceback. Code that calls the `ArrayCalculator` class directly gets the
underlying `ValueError` / `OSError` instead.

`hann_array`, `hamming_array` and `blackman_array` also take
`--window-def {aperture,symmetric}` (see Examples).

```
  --help                Show this help message and exit
  --verbose             Print extra synthesis detail (raw amplitudes, etc.)
  -N, --elements N      Number of array elements (required; 2 to 50000)
  -f, --frequency F     Frequency in Hz (optional; gives physical spacing)
  -d, --spacing D       Element spacing as a fraction of wavelength (default 0.5)
  --scan SCAN           Beam steering angle in degrees (default 90 = broadside)
  -u, --unit {meter,centimeter,millimeter,inch}
                        Unit of measurement (default centimeter)
  --csv CSV             Export radiation pattern to CSV file
  --plot                Plot radiation pattern (requires matplotlib)
  --plot-style {polar,rect,both}
                        Plot layout: polar dial, rectangular dB, or both
                        (default both; needs --plot or --save)
  --show-elements       Add an element-layout panel beneath the pattern plot
                        (amplitude as stem height, per-element phase as marker
                        color); composes with --plot-style; needs --plot or
                        --save
  --save SAVE           Save the plot to this path instead of opening a window
                        (implies --plot; works without a display)
  --variable_return     Return variables instead of printing
  --norm {edge,center}  Normalize amplitudes to the edge or center element
                        (default center; dolph_tschebyscheff defaults to edge)
```

A warning (`[!] Warning: ...`) is printed when a result should not be taken
at face value:

* the pattern has a grating lobe (a second lobe within 3 dB of the main beam),
  typically from wide spacing combined with steering;
* a Taylor design misses its sidelobe level by more than 1 dB, because `-nbar`
  is below the minimum for that level or too large for `-N`;
* an unequally spaced aperture is too long for its pattern to be sampled
  finely.

With `--variable_return` nothing is printed, so the same warnings are raised
through Python's `warnings` module as `arraycalculator.ArrayWarning` (shown on
stderr by default; a caller can capture them or turn them into errors).

**Choosing a taper by name.** `windowed_array --taper <name>` runs any of the
ten closed-form tapers (`uniform`, `binomial`, `triangular`, `bartlett`,
`cosine`, `cosine_squared`, `hann`, `hamming`, `blackman`, `kaiser`) through
one subcommand, which is convenient when a script sweeps tapers:

```
python -m arraycalculator windowed_array --taper hann -N 16
python -m arraycalculator windowed_array --taper kaiser -N 16 -beta 4
```

It is an alternative to the dedicated subcommands, not a different
implementation: it hands the run to the same class, so
`windowed_array --taper hann` and `hann_array` give identical output, return
values, CSV and plots. `-beta` is accepted only with `--taper kaiser` and
`--window-def` only with `hann`, `hamming` and `blackman`; given to any other
taper they are an error rather than being ignored.

**Discovering the interface.** For a harness driving the calculator (a script,
AntennaCAT, an agent):

```
python -m arraycalculator help                  # subcommands and taper names
python -m arraycalculator help taylor_array     # one subcommand: options + returned values
python -m arraycalculator help --json           # everything, machine-readable
```

`help --json` prints one JSON object: `version`, `max_elements`, `tapers`,
`limits`, `taper_only_options`, and under `subcommands` each subcommand's `summary`,
`returns` (the values `--variable_return` hands back, in order) and `options`
(for each: `name`, `flags`, `type` -- `int`, `float`, `str` or `flag` --
`required`, `default`, `choices`, `help`). It is generated from the argument
parsers themselves, so it always matches what the command accepts. From Python
the same dictionary is `ArrayCalculator(['help']).describe()`.

**Array size.** Up to 50,000 elements are accepted. Equally spaced arrays of
any size up to that limit run in about a second: once an aperture passes
roughly 800 wavelengths the pattern is swept with an FFT rather than by direct
summation, so the beam stays resolved (a 50,000-element array has a 0.002
degree beam). An unequally spaced geometry given to `evaluate` has no such
shortcut; several thousand elements take tens of seconds, and beyond that the
figures come with the warning above.

**`--verbose` and unlikely inputs.** Some inputs are legal but probably not
what was meant, and `--verbose` says so with a `[!] Warning:` line: an
aperture under one wavelength (`N x d < 1`, usually `-d` given in the wrong
units) that leaves no half-power beam, a Woodward-Lawson `--sector` wider than
180 degrees, or a `--floor` of 1 or more. Without `--verbose` the run is
unchanged and these lines are not printed.

**Upper limits.** `-sll` 500 dB, `-nbar` 25,000 and `-beta` 1000 are far
beyond what a physical array uses; they are there so that no input can
overflow or run for minutes, and every method has been run at them. Two
things to know at the extremes: sidelobes designed below about -240 dB are
under the floor of the pattern measurement, so the achieved level prints as
`Peak sidelobe = none`; and a Kaiser taper with a very large `-beta` leaves
only the few centre elements excited (the rest underflow to zero).

**Units.** Wavelength and physical spacing are printed in the `-u` unit and
use the exact speed of light, `C_LIGHT = 299 792 458 m/s` (defined once in
`array_common.py`).


### CLI vs Scripting Comparison

This section has example comparisons of what the CLI and scripting input 
look like. This is typically used when integrating the calculator 
into other programs without losing the CLI functionality or heavily adapting
existing code. This is also common for manual unit testing. The script
snippets assume `from arraycalculator import ArrayCalculator`.

**Uniform array (reference case), physical spacing from frequency**

CLI input: `python -m arraycalculator uniform_array -N 10 -f 3e9`

Script:
```Python
shell = ArrayCalculator(['uniform_array', '-N', '10', '-f', '3e9'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 10
[*] Amplitudes (normalized) = [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000]
[*] Wavelength = 9.99 centimeter
[*] Element spacing d = 5.00 centimeter
[*] HPBW = 10.21 deg
[*] Peak sidelobe = -12.97 dB
[*] Directivity = 10
[*] Directivity = 10.00 dB
```
    

**Binomial array, verbose (also prints raw Pascal-triangle amplitudes)**

CLI input: `python -m arraycalculator binomial_array -N 6 -f 3e9 --verbose`

Script:
```Python
shell = ArrayCalculator(['binomial_array', '-N', '6', '-f', '3e9', '--verbose'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 6
[*] Amplitudes (raw) = [1.000, 5.000, 10.000, 10.000, 5.000, 1.000]
[*] Amplitudes (normalized) = [0.100, 0.500, 1.000, 1.000, 0.500, 0.100]
[*] Wavelength = 9.99 centimeter
[*] Element spacing d = 5.00 centimeter
[*] HPBW = 27.10 deg
[*] Directivity = 4.06
[*] Directivity = 6.09 dB
[*] HPBW (closed-form approx.) = 27.16 deg
[*] Directivity (closed-form approx.) = 6.37 dB
```

**Dolph-Tschebyscheff, -26 dB sidelobes, edge-normalized**

CLI input: `python -m arraycalculator dolph_tschebyscheff -N 10 -sll 26 --norm edge`

Script:
```Python
shell = ArrayCalculator(['dolph_tschebyscheff', '-N', '10', '-sll', '26', '--norm', 'edge'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 10
[*] Sidelobe level = 26.00 dB
[*] Amplitudes (edge-normalized) = [1.000, 1.355, 1.968, 2.479, 2.769, 2.769, 2.479, 1.968, 1.355, 1.000]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 12.35 deg
[*] Directivity = 8.93
[*] Directivity = 9.51 dB
[*] Directivity (closed-form approx.) = 9.63 dB
```

**Dolph-Tschebyscheff, center-normalized variant**

CLI input: `python -m arraycalculator dolph_tschebyscheff -N 12 -sll 30 --norm center`

Script:
```Python
shell = ArrayCalculator(['dolph_tschebyscheff', '-N', '12', '-sll', '30', '--norm', 'center'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 12
[*] Sidelobe level = 30.00 dB
[*] Amplitudes (center-normalized) = [0.264, 0.377, 0.572, 0.763, 0.915, 1.000, 1.000, 0.915, 0.763, 0.572, 0.377, 0.264]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 10.78 deg
[*] Directivity = 10.23
[*] Directivity = 10.10 dB
[*] Directivity (closed-form approx.) = 10.19 dB
```

**Triangular taper, save a polar plot with the element-layout panel (headless-safe)**

CLI input: `python -m arraycalculator triangular_array -N 16 --save tri.png --plot-style polar --show-elements`

Script:
```Python
shell = ArrayCalculator(['triangular_array', '-N', '16', '--save', 'tri.png', '--plot-style', 'polar', '--show-elements'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 16
[*] Amplitudes (normalized) = [0.125, 0.250, 0.375, 0.500, 0.625, 0.750, 0.875, 1.000, 1.000, 0.875, 0.750, 0.625, 0.500, 0.375, 0.250, 0.125]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 8.65 deg
[*] Peak sidelobe = -26.32 dB
[*] Directivity = 12.71
[*] Directivity = 11.04 dB
```

`--show-elements` adds a panel beneath the pattern showing the element layout:
each element as a stem at its position (in wavelengths) with height equal to its
normalized amplitude, so the taper shape is visible directly. When any element
carries a nonzero excitation phase (e.g. a steered array), the markers are
colored by phase. The flag is purely additive and off by default; without it the
plot is just the pattern. It composes with `--plot-style`, so `--plot-style both
--show-elements` puts the polar and rectangular patterns on top and the element
panel across the bottom.

**Steer the beam to 60 degrees (works on any array)**

CLI input: `python -m arraycalculator dolph_tschebyscheff -N 8 -sll 25 --scan 60 --verbose`

Script:
```Python
shell = ArrayCalculator(['dolph_tschebyscheff', '-N', '8', '-sll', '25', '--scan', '60', '--verbose'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 8
[*] Sidelobe level = 25.00 dB
[*] R (voltage ratio) = 17.78
[*] z0 = 1.13
[*] Amplitudes (raw) = [1.198, 1.852, 2.671, 3.170, 3.170, 2.671, 1.852, 1.198]
[*] Amplitudes (edge-normalized) = [1.000, 1.546, 2.230, 2.647, 2.647, 2.230, 1.546, 1.000]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 17.89 deg
[*] Directivity = 7.17
[*] Directivity = 8.56 dB
```

(The directivity is integrated from the pattern at every scan angle. The
Balanis closed form, which applies only at broadside with `d = lambda/2`, is
printed there as an extra "closed-form approx." line.)

**Ordinary endfire: steer to the array axis (use closer spacing)**

CLI input: `python -m arraycalculator uniform_array -N 10 -d 0.25 --scan 0`

Script:
```Python
shell = ArrayCalculator(['uniform_array', '-N', '10', '-d', '0.25', '--scan', '0'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 10
[*] Amplitudes (normalized) = [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000]
[*] Element spacing d = 0.25 lambda
[*] HPBW = 69.42 deg
[*] Peak sidelobe = -12.97 dB
[*] Directivity = 10
[*] Directivity = 10.00 dB
```

**Export the radiation pattern to CSV (with steering)**

CLI input: `python -m arraycalculator dolph_tschebyscheff -N 8 -sll 25 --csv pattern.csv --scan 60`

Script:
```Python
shell = ArrayCalculator(['dolph_tschebyscheff', '-N', '8', '-sll', '25', '--csv', 'pattern.csv', '--scan', '60'])
shell.main(shell.getArgs())
```
Results:

```sh
[*] N = 8
[*] Sidelobe level = 25.00 dB
[*] Amplitudes (edge-normalized) = [1.000, 1.546, 2.230, 2.647, 2.647, 2.230, 1.546, 1.000]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 17.89 deg
[*] Directivity = 7.17
[*] Directivity = 8.56 dB
[*] Pattern CSV generated: pattern.csv
```

The output `pattern.csv` has the columns `theta_deg`, `AF_linear`, `AF_dB`.

**Return variables instead of printing, then read them back**

CLI input: `python -m arraycalculator binomial_array -N 6 --variable_return`

Script:
```Python
shell = ArrayCalculator(['binomial_array', '-N', '6', '--variable_return'])
shell.main(shell.getArgs())
amps, hpbw_deg, directivity_db = shell.getCalcedParams()
print("done!")

```
Results:

```sh
done!
```

There is no print out of the variables `amps`, `hpbw_deg`, `directivity_db`, unless they are explicitly printed out by the user. 
The typical parameters from the calculator are not displayed. 


**Example of how evaluate returns a results dict, not a tuple**

This example uses the provided `example_data/geometry.csv` file. 


CLI input: `python -m arraycalculator evaluate -g ./example_data/geometry.csv --variable_return`

Script:
```Python
shell = ArrayCalculator(['evaluate', '-g', './example_data/geometry.csv', '--variable_return'])
shell.main(shell.getArgs())
results = shell.getCalcedParams()        # results['peak_sidelobe_db'], etc.
print(results)
```
Results:

```sh
{'N': 8, 'positions': array([0. , 0.5, 1. , 1.5, 2. , 2.5, 3. , 3.5]), 'amplitudes': array([1., 1., 1., 1., 1., 1., 1., 1.]), 'phases': array([0., 0., 0., 0., 0., 0., 0., 0.]), 'theta_deg': array([0.000000e+00, 4.500000e-03, 9.000000e-03, ..., 1.799910e+02,
       1.799955e+02, 1.800000e+02], shape=(40001,)), 'af_norm': array([6.12323400e-17, 4.84473090e-09, 1.93789229e-08, ...,
       1.93789229e-08, 4.84473090e-09, 6.12323400e-17], shape=(40001,)), 'af_db': array([-240.        , -166.29460682, -154.25340732, ..., -154.25340732,
       -166.29460682, -240.        ], shape=(40001,)), 'peak_theta_deg': 90.0, 'hpbw_deg': 12.8025253358295, 'peak_sidelobe_db': -12.79734783921733, 'directivity': 8.0, 'directivity_db': 9.030899869919436}
```

 The resulting dict contains all data and the parameters that are typically printed out in the display.


## Examples


### Beam steering and endfire

Every array accepts `--scan`, the angle (in degrees) the main beam is steered
to. The default is `90` (broadside, beam perpendicular to the array axis).
Steering is applied as a uniform progressive phase across the elements,
`beta = -2*pi*(d/lambda)*cos(scan)`, so the same excitation amplitudes work at
any scan angle: the synthesis method (binomial, Dolph, the tapers, Taylor) sets
the *shape* of the beam, and `--scan` sets *where it points*.

```
# broadside (default)
python -m arraycalculator uniform_array -N 10

# steered to 60 degrees
python -m arraycalculator dolph_tschebyscheff -N 8 -sll 25 --scan 60

# ordinary endfire: steer all the way to the array axis
python -m arraycalculator uniform_array -N 10 -d 0.25 --scan 0
```

**Endfire is just `--scan 0` (or `--scan 180`).** There is no separate "endfire
array" mode, because endfire is not a separate kind of array -- it is the
broadside synthesis steered to the array axis. Setting `--scan 0` (or `180`)
applies the ordinary-endfire progressive phase automatically, and any of the
amplitude distributions can be steered to endfire this way. For a usable endfire
beam you will generally want closer element spacing (`-d 0.25` or so); at
`d = lambda/2` the steered beam cannot fully reach the axis without its mirror
image at `180 - scan` merging into it, which distorts the pattern near endfire.

**Directivity is the exact array-factor (isotropic-element) value at any scan
angle and spacing.** It is integrated from the pattern, so it follows the beam
to endfire (ordinary endfire comes out near `4 N d / lambda`, about twice
broadside) and drops correctly when grating lobes appear. HPBW is read from the
pattern; at or near endfire it is the full width of the beam in the plane cut
(the pattern is mirror-symmetric about the array axis). This holds for every
array, so the reported values never jump as `-d` or `--scan` change. The
binomial and Dolph-Tschebyscheff textbook closed forms (`HPBW = 1.06/sqrt(N-1)`,
`D0 = 1.77 sqrt(N)`, and the Balanis beam-broadening formula) are approximations
that only apply at `d = lambda/2` broadside. There they are printed after the
exact values, labelled "closed-form approx.":

```
[*] HPBW = 27.10 deg
[*] Directivity = 4.06
[*] Directivity = 6.09 dB
[*] HPBW (closed-form approx.) = 27.16 deg
[*] Directivity (closed-form approx.) = 6.37 dB
```

(`binomial_array -N 6`; Dolph-Tschebyscheff prints the directivity line only,
as it has no closed-form HPBW.) At any other spacing or scan angle the closed
forms do not exist and those lines are left out. `--variable_return` always
returns the exact values.

**Real element patterns are not modeled** -- this one is left to the user, by
design. The tool computes the array factor only, treating every element as
isotropic. A real element radiates less toward endfire, which in practice
reduces scanned directivity. If you need scan-loss or true scanned gain, fold
in your element pattern separately.

The Hansen-Woodyard increased-directivity endfire condition is **not** provided
and is not reachable through `--scan` alone: it adds an extra phase increment
beyond the geometric endfire condition (`beta = -(2*pi*d/lambda + delta)`, with
`delta` on the order of `2.94/N`), deliberately over-steering past the axis to
trade higher sidelobes for greater directivity. That is a distinct synthesis
choice rather than a steering angle, so it is out of scope here; apply the extra
phase increment to the excitations yourself if you need it.

### Closed-form taper arrays

`uniform_array`, `binomial_array`, `triangular_array`, `bartlett_array`,
`cosine_array`, `cosine_squared_array`, `hann_array`, `hamming_array`, and
`blackman_array` take only the common arguments. For example:

```
python -m arraycalculator triangular_array -N 16
python -m arraycalculator bartlett_array -N 16
python -m arraycalculator blackman_array -N 20 --plot --plot-style polar
python -m arraycalculator hamming_array -N 16 --save hamming.png
python -m arraycalculator hamming_array -N 16 --save hamming.png --show-elements
```

### Dolph-Tschebyscheff Usage

Adds `-sll` (required) to the common arguments. The shared `--norm` flag still
applies, but unlike the other arrays it defaults to `edge` here, since
Dolph-Tschebyscheff coefficients are conventionally reported edge-normalized.

```
usage: arraycalculator dolph_tschebyscheff [common args]
                                               -sll SIDELOBE_LEVEL
                                               [--norm {edge,center}]

  -sll, --sidelobe_level SIDELOBE_LEVEL
                        Desired sidelobe level in dB (e.g. 26, 30) (required)
  --norm {edge,center}  Normalize to edge or center element (default edge for
                        this subcommand; common arg, see above)
```

### Taylor Array Usage

Adds `-sll` (required) and `-nbar` to the common arguments.

```
usage: arraycalculator taylor_array [common args]
                                        -sll SIDELOBE_LEVEL [-nbar NBAR]

  -sll, --sidelobe_level SIDELOBE_LEVEL
                        Desired (near-in) sidelobe level in dB (required)
  -nbar, --nbar NBAR    Number of near-in sidelobes held near the design level
                        (default 5)
```

### Villeneuve Array Usage

Same arguments as Taylor (`-sll` required, `-nbar` optional). Villeneuve is the
discrete-element analog of Taylor: rather than sampling a continuous line-source
distribution, it places the pattern zeros directly for a finite N (stretched
Dolph-Tschebyscheff zeros inside `nbar`, uniform-array zeros beyond). For small
and moderate N this lands the near-in sidelobes on the design level more
accurately than sampled Taylor; the two converge as N grows.

```
usage: arraycalculator villeneuve_array [common args]
                                            -sll SIDELOBE_LEVEL [-nbar NBAR]

  -sll, --sidelobe_level SIDELOBE_LEVEL
                        Desired (near-in) sidelobe level in dB (required)
  -nbar, --nbar NBAR    Number of near-in sidelobes held near the design level
                        (default 5)
```

### Kaiser Array Usage

Adds `-beta` to the common arguments. The single shape parameter `beta` trades
main-beam width against sidelobe level continuously: `beta = 0` is uniform
(highest sidelobes, narrowest beam) and larger `beta` lowers the sidelobes at the
cost of a wider beam. It is the closed-form taper closest to the prolate-
spheroidal optimum, and a useful bridge between the fixed tapers and the
parametric synthesis methods.

```
usage: arraycalculator kaiser_array [common args] [-beta BETA]

  -beta, --beta BETA    Kaiser shape parameter (larger = lower sidelobes, wider
                        beam; default 6.0)
```

### Woodward-Lawson Usage

Woodward-Lawson is different from every other method here: instead of producing a
pencil beam with controlled sidelobes, it designs the array to *approximate a
desired pattern shape*. Two target shapes are built in -- `flat_top` (uniform
amplitude across a sector, zero outside) and `cosecant_squared` (the classic
radar ground-coverage pattern).

* `flat_top`: the sector is centered on `--scan` and `--sector` is its
  half-width.
* `cosecant_squared`: one-sided. Broadside (theta = 90) is treated as the
  horizon, so a direction's elevation is `90 - theta`. The beam peaks at
  `--scan`, which must be off broadside, and the amplitude falls as
  `cos(scan) / cos(theta)` (power ~ csc^2 of elevation) across a fill region
  `--sector` degrees wide on the side away from the horizon:
  `[scan - sector, scan]` for `--scan` below 90 (looking up), or
  `[scan, scan + sector]` above 90 (looking down). The other side of broadside
  gets only `--floor`.

```
usage: arraycalculator woodward_lawson_array [common args]
                                                 [--shape {flat_top,cosecant_squared}]
                                                 [--sector SECTOR] [--floor FLOOR]

  --shape {flat_top,cosecant_squared}
                        Target pattern shape (default flat_top)
  --sector SECTOR       flat_top: half-width of the sector; cosecant_squared:
                        width of the fill region (degrees, default 30)
  --floor FLOOR         Desired linear amplitude outside the sector (default 0)
```

The excitations are generally complex, so the per-element excitation phase is
always printed, and the CSV export, plot and directivity all use the full
complex excitation (for a target symmetric about broadside the phases are 0 or
180 deg). The in-sector ripple is an inherent (Gibbs-like)
feature of the composing-beam method and decreases as N grows.

### Evaluating an arbitrary geometry

The `evaluate` subcommand is not a synthesis method -- it *scores* an array you
already have. Given a geometry CSV with element positions (and optionally
per-element amplitudes and phases), it runs the full analysis pipeline (pattern
sweep, main-beam angle, HPBW, peak sidelobe, directivity-by-integral) and can
export or plot the result like any other array. This is the intended boundary
with an external optimizer: the optimizer proposes a geometry, the evaluator
scores it. No optimizer lives in the calculator.

```
usage: arraycalculator evaluate [output/plot args] -g GEOMETRY_CSV

  -g, --geometry GEOMETRY_CSV
                        Geometry CSV with columns:
                        position_lambda[, amplitude][, phase_deg]
                        (amplitude defaults to 1.0, phase_deg to 0.0)
```

The geometry CSV looks like:

```
position_lambda,amplitude,phase_deg
0.0,1.0,0
0.5,1.0,0
1.0,1.0,0
...
```

Programmatically (for an optimizer's fitness call), use the method directly:

```python
from array_evaluator import ArrayEvaluator
ev = ArrayEvaluator()
result = ev.evaluate(positions, amplitudes=None, phases=None)
# result is a dict: peak_theta_deg, hpbw_deg, peak_sidelobe_db,
# directivity, directivity_db, plus the raw pattern arrays.
```

Directivity here is computed from the pattern integral (valid for non-uniform
spacing), not the `2 N d / lambda` closed form, which only applies to equally
spaced arrays. `peak_sidelobe_db` is the highest lobe outside the main beam,
*including* grating lobes and lobes at 0 or 180 deg, so an optimizer using it as
a fitness term is penalized for grating lobes (it reaches about 0 dB when one
is present). The plot (`--plot` / `--save`) draws the pattern of the CSV
geometry itself.

Each synthesis method is its own subcommand. The examples below show
representative output; element amplitudes, HPBW, and directivity are printed
for every array, with method-specific extras (sidelobe level, voltage ratio,
etc.) where they apply. Add `--verbose` to any command for the raw,
un-normalized amplitudes and intermediate quantities.

**Uniform array (reference case), 10 elements at 3 GHz:**
```
python -m arraycalculator uniform_array -N 10 -f 3e9

[*] N = 10
[*] Amplitudes (normalized) = [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000]
[*] Wavelength = 9.99 centimeter
[*] Element spacing d = 5.00 centimeter
[*] HPBW = 10.21 deg
[*] Peak sidelobe = -12.97 dB
[*] Directivity = 10
[*] Directivity = 10.00 dB
```

At d = lambda/2 the uniform array's directivity is simply N, and its first
sidelobe sits at the classic -13.2 dB -- the narrowest beam and highest
sidelobes of the distributions here, making it the natural baseline.

**Binomial array, 6 elements at 3 GHz:**
```
python -m arraycalculator binomial_array -N 6 -f 3e9 --verbose

[*] N = 6
[*] Amplitudes (raw) = [1.000, 5.000, 10.000, 10.000, 5.000, 1.000]
[*] Amplitudes (normalized) = [0.100, 0.500, 1.000, 1.000, 0.500, 0.100]
[*] Wavelength = 9.99 centimeter
[*] Element spacing d = 5.00 centimeter
[*] HPBW = 27.10 deg
[*] Directivity = 4.06
[*] Directivity = 6.09 dB
[*] HPBW (closed-form approx.) = 27.16 deg
[*] Directivity (closed-form approx.) = 6.37 dB
```

**Dolph-Tschebyscheff, 10 elements, -26 dB sidelobes:**
```
python -m arraycalculator dolph_tschebyscheff -N 10 -sll 26 --norm edge

[*] N = 10
[*] Sidelobe level = 26.00 dB
[*] Amplitudes (edge-normalized) = [1.000, 1.355, 1.968, 2.479, 2.769, 2.769, 2.479, 1.968, 1.355, 1.000]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 12.35 deg
[*] Directivity = 8.93
[*] Directivity = 9.51 dB
[*] Directivity (closed-form approx.) = 9.63 dB
```



**Triangular taper, 10 elements at 3 GHz:**
```
python -m arraycalculator triangular_array -N 10 -f 3e9

[*] N = 10
[*] Amplitudes (normalized) = [0.200, 0.400, 0.600, 0.800, 1.000, 1.000, 0.800, 0.600, 0.400, 0.200]
[*] Wavelength = 9.99 centimeter
[*] Element spacing d = 5.00 centimeter
[*] HPBW = 13.46 deg
[*] Peak sidelobe = -26.02 dB
[*] Directivity = 8.18
[*] Directivity = 9.13 dB
```

**Taylor n-bar array, 20 elements, -30 dB near-in sidelobes, nbar = 6:**
```
python -m arraycalculator taylor_array -N 20 -sll 30 -nbar 6 --verbose

[*] N = 20
[*] Sidelobe level = 30.00 dB
[*] nbar = 6
[*] R (voltage ratio) = 31.62
[*] sigma = 1.06
[*] Amplitudes (raw) = [0.414, 0.468, 0.586, 0.757, 0.945, 1.119, 1.273, 1.403, 1.495, 1.541, 1.541, 1.495, 1.403, 1.273, 1.119, 0.945, 0.757, 0.586, 0.468, 0.414]
[*] Amplitudes (normalized) = [0.269, 0.304, 0.380, 0.492, 0.613, 0.726, 0.826, 0.910, 0.970, 1.000, 1.000, 0.970, 0.910, 0.826, 0.726, 0.613, 0.492, 0.380, 0.304, 0.269]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 6.41 deg
[*] Peak sidelobe = -30.04 dB
[*] Directivity = 17.17
[*] Directivity = 12.35 dB
```

Unlike Dolph-Tschebyscheff, whose sidelobes are all equal, the Taylor
distribution holds only the first `nbar` sidelobes near the design level and
lets the rest decay -- trading a slightly wider beam for better aperture
efficiency.

**Villeneuve n-bar array, 20 elements, -30 dB near-in sidelobes, nbar = 6:**
```
python -m arraycalculator villeneuve_array -N 20 -sll 30 -nbar 6

[*] N = 20
[*] Sidelobe level = 30.00 dB
[*] nbar = 6
[*] Amplitudes (normalized) = [0.266, 0.301, 0.378, 0.490, 0.612, 0.725, 0.826, 0.910, 0.970, 1.000, 1.000, 0.970, 0.910, 0.826, 0.725, 0.612, 0.490, 0.378, 0.301, 0.266]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 6.42 deg
[*] Peak sidelobe = -30.12 dB
[*] Directivity = 17.15
[*] Directivity = 12.34 dB
```

Villeneuve is the discrete analog of Taylor; for this N the two distributions are
nearly identical (compare the amplitudes with the Taylor example above), but
Villeneuve places the near-in sidelobes on the design level more precisely as N
shrinks.

**Bartlett taper, 16 elements:**
```
python -m arraycalculator bartlett_array -N 16

[*] N = 16
[*] Amplitudes (normalized) = [0.000, 0.143, 0.286, 0.429, 0.571, 0.714, 0.857, 1.000, 1.000, 0.857, 0.714, 0.571, 0.429, 0.286, 0.143, 0.000]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 9.81 deg
[*] Peak sidelobe = -26.26 dB
[*] Directivity = 11.20
[*] Directivity = 10.49 dB
```

Bartlett is the zero-endpoint triangular taper: note the edge elements go to
exactly 0, unlike `triangular_array`, which keeps them nonzero.

**Kaiser taper, 16 elements, beta = 8:**
```
python -m arraycalculator kaiser_array -N 16 -beta 8

[*] N = 16
[*] beta = 8
[*] Amplitudes (normalized) = [0.002, 0.027, 0.096, 0.231, 0.430, 0.663, 0.874, 1.000, 1.000, 0.874, 0.663, 0.430, 0.231, 0.096, 0.027, 0.002]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 12.13 deg
[*] Peak sidelobe = -57.93 dB
[*] Directivity = 9.01
[*] Directivity = 9.55 dB
```

Raising `beta` lowers the sidelobes and widens the beam; lowering it toward 0
approaches the uniform array.

**Woodward-Lawson flat-top beam, 20 elements, +/-30 deg sector:**
```
python -m arraycalculator woodward_lawson_array -N 20 --shape flat_top --sector 30

[*] N = 20
[*] Target shape = flat_top
[*] Amplitudes (normalized) = [0.079, 0.081, 0.085, 0.092, 0.103, 0.121, 0.150, 0.205, 0.336, 1.000, 1.000, 0.336, 0.205, 0.150, 0.121, 0.103, 0.092, 0.085, 0.081, 0.079]
[*] Excitation phase (deg) = [0.000, 0.000, 180.000, 180.000, 0.000, 0.000, 180.000, 180.000, 0.000, 0.000, 0.000, 0.000, 180.000, 180.000, 0.000, 0.000, 180.000, 180.000, 0.000, 0.000]
[*] Element spacing d = 0.50 lambda
[*] Directivity = 2.72
[*] Directivity = 4.35 dB
```

Woodward-Lawson approximates a *shape* rather than a pencil beam; here the
pattern is held roughly flat across a 60-degree sector and suppressed outside it
(hence the low directivity: the beam covers about half the sphere). The
180-degree phases are essential; an array built from the amplitudes alone gives
a pencil beam. For the radar ground-coverage pattern use, for example,
`--shape cosecant_squared --scan 80 --sector 40`.

**Evaluate an arbitrary geometry from a CSV:**
```
python -m arraycalculator evaluate -g example_data/geometry.csv

[*] N = 8
[*] Positions (lambda) = [0.000, 0.500, 1.000, 1.500, 2.000, 2.500, 3.000, 3.500]
[*] Amplitudes = [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000]
[*] Main beam at = 90.00 deg
[*] HPBW = 12.80 deg
[*] Peak sidelobe = -12.80 dB
[*] Directivity = 8
[*] Directivity = 9.03 dB
```

**Hamming taper, 16 elements:**
```
python -m arraycalculator hamming_array -N 16

[*] N = 16
[*] Amplitudes (normalized) = [0.090, 0.159, 0.287, 0.454, 0.635, 0.803, 0.931, 1.000, 1.000, 0.931, 0.803, 0.635, 0.454, 0.287, 0.159, 0.090]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 9.35 deg
[*] Peak sidelobe = -41.20 dB
[*] Directivity = 11.74
[*] Directivity = 10.70 dB
```

**Blackman taper, 16 elements:**
```
python -m arraycalculator blackman_array -N 16

[*] N = 16
[*] Amplitudes (normalized) = [0.004, 0.035, 0.113, 0.253, 0.451, 0.678, 0.880, 1.000, 1.000, 0.880, 0.678, 0.451, 0.253, 0.113, 0.035, 0.004]
[*] Element spacing d = 0.50 lambda
[*] HPBW = 11.79 deg
[*] Peak sidelobe = -57.78 dB
[*] Directivity = 9.27
[*] Directivity = 9.67 dB
```

The remaining tapers -- `cosine_array`, `cosine_squared_array`, and
`hann_array` -- take the same arguments and print output in the same form.
(Cosine-squared and Hann are the same distribution and produce identical
results with the default sampling; see their module docstrings.)

**Window sampling for Hann, Hamming and Blackman (`--window-def`).** These
three tapers are defined on a normalized coordinate `x` and can sample it two
ways:

* `aperture` (default): `x = n/N`, with `n` centered on the array. This samples
  a continuous window spanning the full aperture `N d` at the element centers,
  so the edge elements sit `d/2` inside the window's end and stay excited. It
  is the usual antenna convention and makes Hann identical to cosine-squared.
* `symmetric`: `x = n/(N-1)`, the DSP "symmetric" window. The edge elements
  land on the window's endpoints, so Hann (and, to within 1e-17, Blackman)
  feeds them at zero: effectively an `(N-2)`-element array, with lower
  sidelobes and a wider beam than the same `N` in `aperture` mode. Hamming's
  edges sit on its 0.08 pedestal. Use this to match DSP-style window tables.

```
python -m arraycalculator hann_array -N 16 --window-def symmetric
```

**Return variables instead of printing** (for use as a library):
```
python -m arraycalculator binomial_array -N 6 --variable_return
```

With `--variable_return` the calculator suppresses printing and the
`ArrayCalculator` object exposes the computed values via `getCalcedParams()`
-- handy when driving the synthesis from other code rather than the terminal.

What comes back:

| Subcommand | `getCalcedParams()` |
|---|---|
| `uniform_array`, `triangular_array`, `bartlett_array`, `cosine_array`, `cosine_squared_array`, `hann_array`, `hamming_array`, `blackman_array`, `kaiser_array` | `(amplitudes, hpbw_deg, directivity_dB, peak_sidelobe_dB)` |
| `binomial_array` | `(amplitudes, hpbw_deg, directivity_dB)` -- it has no sidelobes to report |
| `windowed_array` | whatever the selected taper's own subcommand returns |
| `taylor_array`, `villeneuve_array` | `(amplitudes, hpbw_deg, directivity_dB, peak_sidelobe_dB, sigma)` |
| `dolph_tschebyscheff` | `(amplitudes, hpbw_deg, directivity_dB, R, z0)` |
| `woodward_lawson_array` | `(amplitudes, phase_deg, directivity_dB)` -- a shaped beam has no single HPBW; the per-element phases are part of the design |
| `evaluate` | a dict (see above) |

The rule is that a run returns what it computed, not what it was given: `beta`,
`nbar` and the design sidelobe level are inputs and are not echoed back.

* `amplitudes` are normalized per `--norm`.
* `hpbw_deg` is `None` if the pattern has no half-power crossing.
* `peak_sidelobe_dB` is the *achieved* peak sidelobe at the spacing and scan
  angle of the run, in dB relative to the main beam (negative). It is `-inf`
  when the pattern has no lobe outside the main beam (printed as
  `Peak sidelobe = none`), and close to 0 when a grating lobe is present. For
  Taylor it is the number to check against the design level.
* `R` is the Dolph-Tschebyscheff main-beam to sidelobe voltage ratio and `z0`
  its Tschebyscheff scaling point; `sigma` is the Taylor / Villeneuve dilation
  factor.

The same values are printed in a normal run (`[*] Peak sidelobe = -31.45 dB`
follows the HPBW line).


**Export the pattern to CSV and steer the beam to 60 degrees:**
```
python -m arraycalculator dolph_tschebyscheff -N 8 -sll 25 --csv pattern.csv --scan 60
```

The CSV contains three columns: `theta_deg`, `AF_linear`, and `AF_dB`:

```
theta_deg,AF_linear,AF_dB
0.000,0.000000,-240.0000
0.250,0.000000,-130.8449
0.500,0.000001,-118.8037
...
90.000,1.000000,0.0000
...
```


### Matplotlib Visualization


The polar view is a full 360 deg dial: the swept 0-180 deg pattern on the top
half and its mirror image on the bottom (theta is measured from the array axis,
which runs left-right, so a broadside beam points both up and down, as it does
in any plane containing the axis). Angle labels give theta from the axis on
both halves. The rectangular view plots normalized |AF| in dB
against theta. When a sidelobe level applies (Dolph, Taylor), it is drawn as a
dashed reference line.

## Visualization

**Matplotlib visualization:**
The `--plot` flag renders the radiation pattern; `--plot-style` selects the
layout and `--save` writes it to a file (which also works on a headless machine,
where opening a window would otherwise fail):

```sh
# open an interactive window with both polar and rectangular views
python -m arraycalculator dolph_tschebyscheff -N 10 -sll 26 --plot
# just the polar dial
python -m arraycalculator hamming_array -N 20 --plot --plot-style polar
# save a rectangular dB plot to a file, no display needed
python -m arraycalculator blackman_array -N 24 --save blackman.png --plot-style rect
```

The polar view is a full 360 deg dial: the swept 0-180 deg pattern on the top
half and its mirror image on the bottom (theta is measured from the array axis,
which runs left-right, so a broadside beam points both up and down, as it does
in any plane containing the axis). Angle labels give theta from the axis on
both halves. The rectangular view plots normalized |AF| in dB
against theta. When a sidelobe level applies (Dolph, Taylor), it is drawn as a
dashed reference line.


**Element layout panel (`--show-elements`):**
Adding `--show-elements` places an element-layout panel beneath the pattern. Each
element is drawn as a stem at its position along the array axis (in wavelengths)
with height equal to its normalized amplitude, so the excitation taper is visible
directly; when any element carries a nonzero phase (e.g. a steered or
evaluator-supplied array), the markers are colored by phase. The flag is purely
additive and off by default, and it composes with any `--plot-style`:


```sh
# taper shape under the pattern
python -m arraycalculator hamming_array -N 16 --save hamming_elements.png --show-elements
# both views on top, element panel (with phase coloring) across the bottom
python -m arraycalculator hamming_array -N 16 --scan 60 --save steered.png --plot-style both --show-elements
# evaluator geometry: the panel exposes the (possibly non-uniform) spacing
python -m arraycalculator evaluate -g example_data/geometry_nonuniform.csv --save geom.png --plot-style polar --show-elements
```

For an equally spaced broadside array the panel is a simple even row of stems;
its value shows for tapered, steered, or non-uniformly spaced geometries, where
the amplitude shape, phase progression, or spacing irregularity would otherwise
be invisible in the pattern alone.


<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="media/example_tri_polar.png" height="260"><br>
      <em>Triangular array, polar</em>
    </td>
    <td align="center" width="50%">
      <img src="media/example_evaluated_nonuniform_geometry.png" height="260"><br>
      <em>Evaluated non-uniform geometry: pattern (top) + stem plot (bottom)</em>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="media/example_hamming_steered.png" height="300"><br>
      <em>Steered Hamming array, N=16 — polar + cartesian (top), stem plot with phase (bottom)</em>
    </td>
  </tr>
</table>


## Tests

The test suite uses `pytest` and is split one file per array
(`test_uniform_array.py`, `test_binomial_array.py`, `test_dolph_tschebyscheff.py`,
and so on), with shared fixtures in `test_helpers.py` and cross-cutting checks
(array factor / steering, CSV export, CLI dispatch, edge cases) in
`test_array_calculator.py`. It checks the synthesis math against the worked
examples and verifies the computed patterns physically (e.g. that
a Dolph-Tschebyscheff design's sidelobes actually land at the requested level,
and that a binomial array has none).

`test_helpers.py` defines only the shared helpers (`make_args`,
`peak_sidelobe_db`) and is imported by the other files; despite the `test_`
prefix it collects no tests of its own.

Run the full suite with:

```
pytest -v
```

Or a single array's tests directly:

```
pytest -v tests/test_triangular_array.py
```

Coverage includes:
* Binomial amplitudes (Pascal's triangle), HPBW, and directivity
* Dolph-Tschebyscheff z0, R, and coefficient synthesis for even and odd N
* Villeneuve: peak sidelobe lands on the design level across N/sll/nbar
* Edge- vs. center-normalization: the `--norm` toggle changes only the printed
  scale, never the ordering or the radiation pattern (sidelobe level invariant)
* Dolph-Tschebyscheff directivity tracks the directivity integrated from the
  actual pattern (guards against the broadside-length scaling bug)
* Closed-form tapers: symmetry, center peak, and the characteristic peak
  sidelobe level of each (triangular / Bartlett ~ -26 dB, cosine ~ -23 dB,
  cosine-squared / Hann ~ -31 dB, Hamming ~ -41 dB, Blackman ~ -58 dB)
* Kaiser: I0 series vs. reference values; sidelobes fall monotonically with beta
* The Hann / cosine-squared equivalence (identical amplitudes across N, in the
  default `--window-def aperture` mode) and the `symmetric` alternative
* Woodward-Lawson: the realized and the exported pattern approximate the
  requested shape (flat-top holds its sector and drops outside; cosecant-squared
  follows its csc law and is one-sided); steered sectors land on the scan side
* Shared figures of merit: pattern-integral directivity vs. brute force
  (including grating lobes and endfire), full endfire HPBW, grating lobes and
  0/180 deg lobes counted in the peak sidelobe
* Plots: the evaluator plots its own geometry, element phases wrap to
  +/-180 deg, and the polar dial draws the mirrored half
* Evaluator round-trip: a uniform geometry scored by the evaluator matches the
  dedicated UniformArray; phase steers the beam; non-uniform spacing runs cleanly
* Physical pattern checks: target sidelobe level, equiripple sidelobes,
  no-sidelobe binomial behavior, and beam steering
* CSV export format (pattern export and geometry import)
* CLI dispatch, defaults, `--variable_return`, and argument validation
  (out-of-range inputs, and flags `evaluate` does not use)

Running `pytest` requires `pytest` and `matplotlib` in addition to the
project's `numpy` and `pint` dependencies (`pip install -r requirements-dev.txt`).
It works from a plain checkout; the package does not have to be installed.
The same suite runs on GitHub Actions for Python 3.12 and 3.13, against both
the pinned and the latest dependency versions, along with a build-and-run
check of the wheel (`.github/workflows/tests.yml`).


## Architecture and Flow
 
Addition for future work and integration with other software. This project is primarily a calculator, but the evaluator is useful for recreating and comparing results with the same suite. 

There's two ways to input data, and a shared engine for the output. The **synthesis** path *generates* an
excitation from a design goal; the **evaluator** path *accepts* an arbitrary geometry from outside (e.g. an optimizer). Both feed the same `ArrayCommon`
pipeline that turns excitations into a pattern, figures of merit, and output.
 
```
                              ┌───────────────────────────┐
                              │         USER / CLI         │
                              │   array_calculator.py      │
                              │   (argparse dispatch)      │
                              └─────────────┬─────────────┘
                                            │
                ┌───────────────────────────┴───────────────────────────┐
                │                                                         │
                ▼                                                         ▼
   ════════ SYNTHESIS PATH ════════                          ════════ EVALUATE PATH ════════
   "design an array from a goal"                             "score a geometry I already have"
                │                                                         │
                ▼                                                         ▼
   ┌─────────────────────────────┐                          ┌─────────────────────────────┐
   │  one synthesis subcommand   │                          │   evaluate  -g geometry.csv │
   │ ─────────────────────────── │                          │ ─────────────────────────── │
   │ uniform   binomial          │                          │  ArrayEvaluator             │
   │ dolph_t.  taylor            │                          │  read_geometry_csv()        │
   │ villeneuve                  │                          │   position_lambda           │
   │ triangular bartlett         │                          │   amplitude   (opt)         │
   │ cosine  cosine_squared      │                          │   phase_deg   (opt)         │
   │ hann  hamming  blackman     │                          └──────────────┬──────────────┘
   │ kaiser                      │                                         │
   │ woodward_lawson             │            (optimizer can call)         │
   └──────────────┬──────────────┘            evaluate(positions,          │
                  │                            amplitudes, phases) ───────►│
                  ▼                                                         │
   ┌─────────────────────────────┐                                         │
   │ amplitudes()  [+ phases]    │   produces excitation                   │
   │ (per-method synthesis math) │   (amps, and phases for                 │
   └──────────────┬──────────────┘    woodward_lawson)                     │
                  │                                                         │
                  │   excitation = positions + amplitudes + phases          │
                  └─────────────────────────┬───────────────────────────────┘
                                            │
                                            ▼
                       ┌─────────────────────────────────────┐
                       │            ArrayCommon              │
                       │   (shared engine — one source of    │
                       │        truth for the physics)       │
                       │ ─────────────────────────────────── │
                       │  array_factor(amps, theta,          │
                       │               positions, phases)    │
                       │        AF(θ) = Σ aₙ e^{j(2π xₙcosθ  │
                       │                        + φₙ)}        │
                       │                 │                   │
                       │                 ▼                   │
                       │  pattern_sweep()  → |AF| over θ     │
                       │                 │                   │
                       │      ┌──────────┼──────────┐        │
                       │      ▼          ▼          ▼        │
                       │   HPBW    peak sidelobe  directivity│
                       │           (−3 dB)   (local maxima) (∫ or 2Nd/λ)│
                       └─────────────────────┬───────────────┘
                                            │
                       ┌─────────────────────┼───────────────────┐
                       ▼                     ▼                   ▼
              ┌────────────────┐   ┌──────────────────┐  ┌────────────────┐
              │  print to CLI  │   │  export CSV      │  │  plot pattern  │
              │  [*] N, amps,  │   │  theta_deg,      │  │  polar / rect  │
              │  HPBW, D, ...  │   │  AF_linear,AF_dB │  │  (matplotlib)  │
              └────────────────┘   └──────────────────┘  └────────────────┘
                       │
                       │  --variable_return
                       ▼
              ┌────────────────────────────┐
              │ getCalcedParams()          │
              │  synthesis → tuple         │
              │  evaluate  → results dict ─┼──►  external optimizer
              └────────────────────────────┘     (proposes next geometry,
                                                   loops back to EVALUATE PATH)
```


## Development and future work

* **Non-uniform / thinned / aperiodic synthesis** is intentionally *not* built in.
  Those are optimization problems and belong in the companion optimizer project;
  the `evaluate` subcommand is the hook for it (the optimizer proposes element
  positions, this calculator scores them). Statistical thinning and minimum-
  redundancy placement can be layered on top of the evaluator later without
  changing it.
* **Hansen-Woodyard** increased-directivity endfire is not provided as a mode
  (see [Beam steering and endfire](#beam-steering-and-endfire)); it can still be
  *evaluated* by passing the appropriate per-element phases to the evaluator.
* **Grating lobes and HPBW.** When a grating lobe is exactly as high as the
  main beam (e.g. `d = lambda` at broadside), HPBW is measured on whichever of
  the equal lobes comes first in the sweep; the grating-lobe warning is the
  signal that the figures no longer describe a single beam.
* **Woodward-Lawson defaults** (sector, floor, the in-sector ripple vs. N
  tradeoff) are reasonable but not yet tuned against worked teaching examples.
* Every synthesis method runs through one shared driver,
  `ArrayCommon.taper_driver`; each class supplies its amplitudes and the lines
  specific to it. Woodward-Lawson passes its per-element phases and is treated
  as a shaped beam (no HPBW, sidelobe level or grating-lobe check). The
  subcommands are registered in one table, `array_calculator.DRIVERS`, which
  takes the ten tapers from `windowed_array.TAPERS`.

## References

[1]: C. A. Balanis, Antenna Theory: Analysis and Design, 4th ed. Hoboken, NJ, USA: Wiley, 2016.

[2]: V. Anand, "Antenna array factor calculations and plot," Vinoth.org. [Online]. Available: https://www.vinoth.org/rf-theory/antenna-array-factor-calculations-plot. Accessed: Jun. 4, 2026.

[3]: P. Delos, B. Broughton, and J. Kraft, "Phased array antenna patterns—Part 1: Linear array beam characteristics and array factor," Analog Dialogue, Analog Devices, 2020. [Online]. Available: https://www.analog.com/en/resources/analog-dialogue/articles/phased-array-antenna-patterns-part1.html. Accessed: Jun. 4, 2026.

[4]: "Uniform linear arrays," Antenna-Theory.com. [Online]. Available: https://www.antenna-theory.com/arrays/weights/uniform.php. Accessed: Jun. 4, 2026.

[5]: S. W. Ellingson, "100: Angle-of-arrival estimation (Bartlett)," YouTube, 2022. [Online video]. Available: https://www.youtube.com/watch?v=GC4ETN3Lhzk. Accessed: Jun. 4, 2026.

[6]: I. Berrios, "Introduction to beamforming, Part 2: The Bartlett beamformer," Medium, Sep. 30, 2024. [Online]. Available: https://medium.com/@itberrios6/introduction-to-beamforming-part-2-68db43c073b6. Accessed: Jun. 4, 2026. (and some of the other parts, but mostly this one)

[7]: "Antenna design and analysis, Session 32," Centurion University of Technology and Management, Courseware. [Online]. Available: https://courseware.cutm.ac.in/wp-content/uploads/2020/05/Antenna-Design-Analysis-Session-32-1.pdf. Accessed: Jun. 4, 2026.

[8]: Engineering Funda, "Binomial array (basics, pattern multiplication, Pascal's triangle & parameters) explained," YouTube. [Online video]. Available: https://youtu.be/tOkUtxvjvXA?list=PLgwJf8NK-2e6xvkHGQDZhqvHIW2BV0EpN. Accessed: Jun. 4, 2026.

[9]: S. V. Hum, "Antenna arrays II," ECE422 course notes, Univ. of Toronto, Toronto, ON, Canada. [Online]. Available: https://www.waves.utoronto.ca/prof/svhum/ece422/notes/15-arrays2.pdf. Accessed: Jun. 4, 2026.

[10]: "Array pattern synthesis," MathWorks Phased Array System Toolbox Documentation, The MathWorks, Inc. [Online]. Available: https://www.mathworks.com/help/phased/ug/array-pattern-synthesis.html. Accessed: Jun. 4, 2026.

[11]: H. Mistialustina, Chairunnisa, and A. Munir, "Evaluation of Kaiser function-based linear array performance in suppressing SLL and its experimental approach," IEEE Access, vol. 12, pp. 94712–94732, 2024, doi: 10.1109/ACCESS.2024.3424237.

[12]: A. Kumar, "Lecture 2 | Woodward-Lawson method | Array synthesis | Antenna and wave propagation," YouTube, Dr. Ashok Kumar. [Online video]. Available: https://www.youtube.com/watch?v=7uHRTEsYqe0. Accessed: Jun. 4, 2026.

[13]: H. Mistialustina, Chairunnisa, and A. Munir, "Analytical approach to parameter determination in Kaiser function for power-weighted antenna array design," J. ICT Res. Appl., vol. 17, no. 1, pp. 113–127, 2023, doi: 10.5614/itbj.ict.res.appl.2023.17.1.8.
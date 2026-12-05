#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  array_evaluator.py
#
#   Evaluator (not a synthesis method): given an arbitrary array geometry
#   -- element POSITIONS (in wavelengths), and optionally per-element
#   AMPLITUDES and PHASES -- it runs the full analysis pipeline (pattern
#   sweep, HPBW, peak sidelobe level, directivity-by-integral) and can
#   export/plot the result, exactly like the synthesis classes.
#
#   This is the boundary between this calculator and an external optimizer:
#   the optimizer PROPOSES positions/amplitudes/phases, the evaluator SCORES
#   them. No optimizer lives here. Two entry points:
#
#     * evaluate(positions, amplitudes=None, phases=None) -> dict
#         A pure method for programmatic use (the optimizer's fitness call).
#         amplitudes default to uniform, phases to zero (broadside, no steer).
#
#     * CLI subcommand `evaluate` that reads a geometry CSV with columns
#         position_lambda[, amplitude][, phase_deg]
#       and prints / plots / re-exports the analysis.
#
#   Directivity is the array-factor (isotropic-element) value from the
#   pattern integral (ArrayCommon.directivity_integral), valid for
#   arbitrary (non-uniform) geometries; the simple 2 N d / lambda closed
#   form does not apply once spacing is unequal, so it is not used here.
##--------------------------------------------------------------------\

import csv as _csv
from math import log10, radians
import numpy as np

from .array_common import ArrayCommon, FOM_POINTS, MAX_ELEMENTS


class ArrayEvaluator(ArrayCommon):
    def __init__(self, args=None):
        super().__init__(args)
        self.args = args

    # --- core scoring --------------------------------------------------
    def evaluate(self, positions, amplitudes=None, phases=None,
                 n_points=None):
        """Score an arbitrary linear-array geometry.

        positions : element positions in wavelengths (array-like, length N)
        amplitudes: per-element excitation magnitude (default all ones)
        phases    : per-element excitation phase in RADIANS (default zeros)
        n_points  : angle samples in the sweep every figure is read from.
                    Default (None) is 40,001, or denser for apertures too
                    long for that to resolve (see ArrayCommon.fom_sweep).
                    Pass a smaller number to trade accuracy for speed in
                    an optimizer loop: 10,001 is about 4x faster and holds
                    HPBW to ~0.02 % for arrays up to ~100 wavelengths.

        Returns a dict with the realized pattern and its key figures:
          N, positions, amplitudes, phases,
          theta_deg, af_norm, af_db,
          peak_theta_deg, hpbw_deg (None if no clean single peak),
          peak_sidelobe_db, directivity, directivity_db
        """
        positions = np.atleast_1d(np.asarray(positions, dtype=float))
        N = len(positions)
        if N < 1:
            raise ValueError("geometry has no elements")
        if N > MAX_ELEMENTS:
            raise ValueError("geometry has %d elements; the limit is %d"
                             % (N, MAX_ELEMENTS))
        if amplitudes is None:
            amplitudes = np.ones(N)
        amplitudes = np.atleast_1d(np.asarray(amplitudes, dtype=float))
        if phases is None:
            phases = np.zeros(N)
        phases = np.atleast_1d(np.asarray(phases, dtype=float))
        # Reject what would otherwise come back as NaN figures of merit.
        for label, arr in (("positions", positions), ("amplitudes", amplitudes),
                           ("phases", phases)):
            if arr.shape != (N,):
                raise ValueError("%s must have one value per element (%d), got "
                                 "shape %s" % (label, N, arr.shape))
            if not np.all(np.isfinite(arr)):
                raise ValueError("%s must be finite numbers (found nan or inf)" % label)
        if not np.any(amplitudes):
            raise ValueError("every element amplitude is zero, so there is no "
                             "array to evaluate")

        # One sweep serves every figure below (see ArrayCommon.fom_sweep),
        # and n_points sets its resolution for all of them.
        theta, af = self.fom_sweep(amplitudes, positions, phases, n_points)
        af_norm = af / af.max()
        af_db = self.to_db(af)

        peak = int(np.argmax(af_norm))
        peak_theta = float(theta[peak])
        hpbw = self.hpbw_deg(amplitudes, positions=positions, phases=phases,
                             n_points=n_points)
        sll = self.peak_sidelobe(theta, af_db, peak)
        D0 = self.directivity_integral(amplitudes, positions=positions,
                                       phases=phases, n_points=n_points)

        return {
            "N": N,
            "positions": positions,
            "amplitudes": amplitudes,
            "phases": phases,
            "theta_deg": theta,
            "af_norm": af_norm,
            "af_db": af_db,
            "peak_theta_deg": peak_theta,
            "hpbw_deg": hpbw,
            # Includes grating lobes and lobes at 0/180 deg: an optimizer
            # using this as a fitness term is penalized for grating lobes.
            "peak_sidelobe_db": sll,
            "directivity": D0,
            "directivity_db": (10.0 * log10(D0) if D0 > 0 else float("nan")),
        }

    # --- CSV geometry I/O ---------------------------------------------
    @staticmethod
    def read_geometry_csv(filename):
        """Read a geometry CSV: position_lambda[, amplitude][, phase_deg].

        amplitude defaults to 1.0, phase_deg to 0.0 when columns are absent.
        Returns (positions, amplitudes, phases_radians).
        """
        positions, amps, phases = [], [], []
        # utf-8-sig: Excel's "CSV UTF-8" starts the file with a byte-order
        # mark, which would otherwise be glued to the first column name.
        with open(filename, newline="", encoding="utf-8-sig") as f:
            reader = _csv.DictReader(f)
            header = reader.fieldnames or []
            cols = {(c or "").lower().strip(): c for c in header}
            pcol = cols.get("position_lambda") or cols.get("position")
            acol = cols.get("amplitude")
            qcol = cols.get("phase_deg") or cols.get("phase")
            if pcol is None:
                hint = ""
                if len(header) == 1 and any(ch in header[0] for ch in ";\t"):
                    hint = " (columns must be separated by commas)"
                raise ValueError("geometry CSV %s needs a 'position_lambda' "
                                 "header column%s" % (filename, hint))

            def number(row, col, default, line):
                text = row.get(col) if col else None
                if text is None or text.strip() == "":
                    if default is None:
                        raise ValueError("geometry CSV %s line %d: missing %s"
                                         % (filename, line, col))
                    return default
                try:
                    value = float(text)
                except ValueError:
                    raise ValueError("geometry CSV %s line %d: %s is not a "
                                     "number: %r" % (filename, line, col, text)) from None
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError("geometry CSV %s line %d: %s must be finite, "
                                     "got %r" % (filename, line, col, text))
                return value

            for row in reader:
                if len(positions) > MAX_ELEMENTS:
                    raise ValueError("geometry CSV %s has more than %d elements"
                                     % (filename, MAX_ELEMENTS))
                if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
                    continue                      # blank line
                line = reader.line_num
                positions.append(number(row, pcol, None, line))
                amps.append(number(row, acol, 1.0, line))
                phases.append(radians(number(row, qcol, 0.0, line)))
        if len(positions) < 1:
            raise ValueError("geometry CSV %s has no element rows" % filename)
        if len(set(positions)) != len(positions):
            raise ValueError("geometry CSV %s has duplicate element positions"
                             % filename)
        if not any(amps):
            raise ValueError("geometry CSV %s: every amplitude is zero" % filename)
        return (np.array(positions), np.array(amps), np.array(phases))

    # --- driver (CLI) --------------------------------------------------
    def evaluate_calculator(self):
        geom = self.args.geometry
        positions, amps, phases = self.read_geometry_csv(geom)
        res = self.evaluate(positions, amps, phases)

        if not self.args.variable_return:
            self.value_print("N", res["N"])
            self.list_print("Positions (lambda)", positions)
            self.list_print("Amplitudes", amps)
            if np.any(phases):
                self.list_print("Phases (deg)", np.degrees(phases))
            self.value_print("Main beam at", res["peak_theta_deg"], "deg")
            if res["hpbw_deg"] is not None:
                self.value_print_small("HPBW", res["hpbw_deg"], "deg")
            else:
                print("[*] HPBW = n/a (no half-power crossing)")
            self.value_print("Peak sidelobe", res["peak_sidelobe_db"], "dB")
            if res["peak_sidelobe_db"] > -3.0:
                print("[!] Warning: grating lobe present (a second lobe within "
                      "3 dB of the main beam).")
            self.value_print("Directivity", res["directivity"])
            self.value_print("Directivity", res["directivity_db"], "dB")
        elif res["peak_sidelobe_db"] > -3.0:
            # --variable_return: same warning, raised instead of printed.
            self.warn("grating lobe present (a second lobe within 3 dB of "
                      "the main beam).")

        if getattr(self.args, "csv", None):
            self.export_pattern_csv(self.args.csv, amps, positions=positions,
                                    phases=phases,
                                    n_points=(FOM_POINTS if len(res["theta_deg"]) == FOM_POINTS
                                              else None))
        if getattr(self.args, "plot", False):
            self.plot_pattern(amps, title="Evaluated geometry (N=%d)" % res["N"],
                              style=getattr(self.args, "plot_style", "both"),
                              positions=positions, phases=phases)

        if self.args.variable_return:
            return res
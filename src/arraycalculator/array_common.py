#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator    array_common.py
#
#   Shared helpers for the linear-array synthesis classes
#   (BinomialArray, DolphTschebyscheff). Keeps the printing style
#   consistent with the rest of the calculator and holds the common
#   array-factor / pattern-export machinery so the two methods only
#   have to supply excitation amplitudes.
##--------------------------------------------------------------------\

import csv as _csv
import warnings
from math import log10, cos, sqrt, pi, radians, degrees
import numpy as np
from pint import UnitRegistry  # pip install pint
ureg = UnitRegistry()

# Largest array the calculator accepts. Every method is O(N log N) or
# better up to here for equally spaced arrays.
MAX_ELEMENTS = 50_000

# Upper limits on the design parameters. Each is far beyond anything a
# physical array uses; they exist so that no input can overflow a float
# or run for minutes. Every method has been run at these limits.
MAX_SIDELOBE_DB = 500.0   # -sll  (Dolph-Tschebyscheff, Taylor, Villeneuve)
MAX_NBAR = 25_000         # -nbar (Taylor; Villeneuve is also held to (N+1)//2)
MAX_BETA = 1000.0         # -beta (Kaiser)

# Angle samples (0..180 deg inclusive) in the sweep the figures of merit
# are read from: 0.0045 deg steps.
FOM_POINTS = 40001
# Samples per sidelobe a sweep should have (a lobe is 1/L rad wide at
# broadside for an aperture of L wavelengths), and the least it may have
# before its figures are flagged as approximate.
LOBE_SAMPLES = 16
LOBE_SAMPLES_MIN = 8
# Direct summation costs (angles x elements) complex exponentials; a
# non-uniform geometry's sweep is densified up to this much work.
SWEEP_WORK_BUDGET = 2_000_000_000
# FFT sweep for equally spaced arrays: samples per lobe, and the most
# visible-region samples it may produce.
FFT_OVERSAMPLE = 64
FFT_MAX_SAMPLES = 1 << 25
# Above this many elements the directivity denominator is not formed as a
# dense N x N matrix.
DENSE_MATRIX_MAX = 2048
# Default sample count of an exported / plotted pattern.
PATTERN_POINTS = 721

# Amplitudes at or below this are numerical noise, not an excitation (raw
# tapers here are O(1) or larger at their peak).
ZERO_AMPLITUDE = 1e-12

# Speed of light in vacuum, m/s (exact, SI definition). Every frequency ->
# wavelength conversion goes through this one constant.
C_LIGHT = 299_792_458.0


class ArrayWarning(UserWarning):
    """A result was produced but should not be taken at face value."""


class ArrayCommon:
    def __init__(self, args):
        self.args = args

    def warn(self, message):
        # Never drop a warning. Normal runs print it with the results. With
        # --variable_return stdout must stay clean for the caller, so it is
        # raised through the warnings module instead (stderr by default;
        # callers can capture or escalate ArrayWarning). The same goes for
        # objects built without CLI arguments, e.g. ArrayEvaluator().
        if self.args is None or getattr(self.args, "variable_return", False):
            warnings.warn(message, ArrayWarning, stacklevel=3)
        else:
            print("[!] Warning: " + message)

    # --- printing helpers ---------------------------------------------
    def unit_print(self, name, value, unit=None):
        # Length quantities. `value` is in meters; it is shown in `unit`
        # (any pint length unit) or, with no unit, in whichever SI prefix
        # reads best.
        if unit is not None:
            print("[*]", name, "= {:.2f}".format((value * ureg.meter).to(unit)))
        else:
            print("[*]", name, "= {:.2f}".format((value * ureg.meter).to_compact()))

    def value_print(self, name, value, unit=None):
        # Dimensionless / non-length quantities (deg, dB, ratios, counts).
        if unit is not None:
            print("[*]", name, "= {:.2f} {}".format(value, unit))
        else:
            if isinstance(value, (int,)) or float(value).is_integer():
                print("[*]", name, "=", int(value))
            else:
                print("[*]", name, "= {:.2f}".format(value))

    def list_print(self, name, values):
        formatted = ", ".join("{:.3f}".format(v) for v in values)
        print("[*]", name, "= [" + formatted + "]")

    # --- normalization ------------------------------------------------
    def normalize(self, amps, mode=None, eps=1e-9):
        # Scale amplitudes by a single positive factor; never reorders or
        # reshapes. 'center' -> peak element becomes 1.0; 'edge' -> smallest
        # significant element becomes 1.0. Edge mode guards against the
        # near-zero edge samples some tapers produce (e.g. Blackman), which
        # would otherwise divide by ~0. Both modes describe the same physical
        # array and produce an identical radiation pattern; only the printed
        # scale differs.
        amps = np.asarray(amps, dtype=float)
        if amps.size == 0 or not np.all(np.isfinite(amps)):
            raise ValueError("element amplitudes must be finite numbers")
        if amps.max() <= ZERO_AMPLITUDE:
            # e.g. Bartlett at N=2, or a symmetric Hann/Blackman window at
            # N=2: every element lands on a zero of the taper.
            hint = ""
            if getattr(self.args, "window_def", None) == "symmetric":
                hint = " or use --window-def aperture"
            raise ValueError("this taper drives every element at zero amplitude "
                             "for N=%d, so there is no array to analyse; "
                             "raise -N%s" % (amps.size, hint))
        if mode is None:
            mode = getattr(self.args, "norm", "center")
        if mode == "edge":
            sig = amps[amps > eps]
            ref = sig.min() if sig.size else amps.max()
        else:  # center
            ref = amps.max()
        return amps / ref

    @staticmethod
    def excited_count(amps, rel=1e-9):
        # Number of elements carrying a significant excitation (relative to
        # the strongest element). Tapers with zeros at the aperture ends can
        # leave fewer driven elements than N.
        mag = np.abs(np.asarray(amps))
        if mag.size == 0 or mag.max() <= 0:
            return 0
        return int(np.count_nonzero(mag > rel * mag.max()))

    # --- window sampling (Hann / Hamming / Blackman) -------------------
    def window_x(self, N, mode=None):
        # Normalized element coordinate x_n fed to the raised-cosine tapers,
        # with n = -(N-1)/2 .. (N-1)/2 centered on the array:
        #   'aperture'  (default): x = n / N. Samples a continuous window
        #       spanning the full aperture L = N d at the element centers, so
        #       the edge elements sit d/2 inside the window's end and keep a
        #       small nonzero excitation. This is the usual antenna convention
        #       (and makes Hann identical to cosine-squared).
        #   'symmetric': x = n / (N - 1). The DSP "symmetric" window: the edge
        #       elements land on the window's endpoints, so Hann (and, nearly,
        #       Blackman) drive them at zero -- effectively an (N-2)-element
        #       array with a wider beam and lower sidelobes.
        if mode is None:
            mode = getattr(self.args, "window_def", "aperture") or "aperture"
        n = np.arange(N) - (N - 1) / 2.0
        if mode == "symmetric":
            return n / (N - 1) if N > 1 else np.zeros(N)
        if mode != "aperture":
            raise ValueError("window_def must be 'aperture' or 'symmetric'")
        return n / N

    # --- frequency / spacing ------------------------------------------
    def wavelength(self):
        if getattr(self.args, "frequency", None):
            return C_LIGHT / self.args.frequency
        return None

    def report_spacing(self, d_over_lambda):
        # If a frequency was supplied, print wavelength and physical spacing.
        lam = self.wavelength()
        if lam is not None:
            unit = getattr(self.args, "unit", None)
            self.unit_print("Wavelength", lam, unit)
            self.unit_print("Element spacing d", d_over_lambda * lam, unit)
        else:
            self.value_print("Element spacing d", d_over_lambda, "lambda")

    # --- array factor / pattern ---------------------------------------
    def array_factor(self, amps, theta_deg, d_over_lambda=None, scan_deg=None,
                     positions=None, phases=None):
        # |AF(theta)| for a linear array along one axis. The general form is
        #   AF(theta) = sum_n a_n exp( j [ 2 pi x_n cos(theta) + phi_n ] )
        # where x_n is the element position in wavelengths and phi_n is the
        # per-element excitation phase (radians).
        #
        # Backward-compatible defaults reproduce the equally-spaced, linearly
        # -steered case exactly: if positions is None the elements sit at
        # x_n = n * (d/lambda); if phases is None a progressive steering phase
        # phi_n = -2 pi x_n cos(scan) points the beam at scan_deg (broadside =>
        # scan_deg = 90 => phi_n = 0). Pass positions and/or phases explicitly
        # to evaluate an arbitrary (non-uniform, individually phased) geometry.
        # Complex amplitudes are accepted: their phase adds to phi_n.
        amps = np.asarray(amps)
        N = len(amps)
        if d_over_lambda is None:
            d_over_lambda = getattr(self.args, "spacing", 0.5)
        if scan_deg is None:
            scan_deg = getattr(self.args, "scan", 90.0)

        if positions is None:
            positions = np.arange(N) * float(d_over_lambda)
        else:
            positions = np.asarray(positions, dtype=float)
        if phases is None:
            # progressive phase that steers a uniform array to scan_deg
            phases = -2.0 * pi * positions * cos(radians(scan_deg))
        else:
            phases = np.asarray(phases, dtype=float)

        theta = np.radians(np.asarray(theta_deg, dtype=float))
        # Complex weight per element, then the spatial phase per (angle,
        # element). Angles are processed in chunks so memory stays bounded
        # (~16 MB per chunk) for large N and fine sweeps.
        w = amps * np.exp(1j * phases)
        cos_t = np.cos(theta)
        chunk = max(1, (1 << 20) // max(N, 1))
        af = np.empty(cos_t.shape, dtype=float)
        for i in range(0, len(cos_t), chunk):
            arg = 2.0 * pi * positions[None, :] * cos_t[i:i + chunk, None]
            af[i:i + chunk] = np.abs(np.exp(1j * arg) @ w)
        return af

    def pattern_sweep(self, amps, n_points=None, positions=None, phases=None,
                      theta_range=(0.0, 180.0)):
        # Pattern for export / plotting: (theta_deg, |AF| normalised to its
        # peak, the same in dB). With n_points given, exactly that many
        # equally spaced angles. Left at None, PATTERN_POINTS (721) while
        # that still puts LOBE_SAMPLES_MIN points on every lobe, and a
        # denser sweep once the aperture is too long for it: a fixed
        # 721-point grid steps over whole lobes (and can miss the main
        # beam) from roughly 60 elements at half-wavelength spacing.
        amps = np.asarray(amps)
        positions, phases = self.resolve_geometry(len(amps), positions, phases)
        if n_points is None and tuple(theta_range) == (0.0, 180.0):
            L = self.aperture_wavelengths(positions)
            if self.samples_per_lobe(L, PATTERN_POINTS) >= LOBE_SAMPLES_MIN:
                n_points = PATTERN_POINTS
            elif int(np.ceil(LOBE_SAMPLES * pi * L)) + 1 <= FOM_POINTS:
                n_points = int(np.ceil(LOBE_SAMPLES * pi * L)) + 1
            else:
                theta, af = self.fom_sweep(amps, positions, phases)
                af_norm = af / af.max()
                return theta, af_norm, self.to_db(af)
        elif n_points is None:
            n_points = PATTERN_POINTS
        theta = np.linspace(theta_range[0], theta_range[1], n_points)
        af = self.array_factor(amps, theta, positions=positions, phases=phases)
        af_norm = af / af.max()
        af_db = 20.0 * np.log10(np.clip(af_norm, 1e-12, None))
        return theta, af_norm, af_db

    @staticmethod
    def to_db(af):
        # |AF| -> dB relative to its own peak, floored at -240 dB.
        af = np.asarray(af, dtype=float)
        return 20.0 * np.log10(np.clip(af / af.max(), 1e-12, None))

    def resolve_geometry(self, N, positions=None, phases=None):
        # The (positions, phases) array_factor would use for these inputs:
        # equally spaced at args.spacing with the progressive --scan phase
        # unless given explicitly.
        if positions is None:
            positions = np.arange(N) * float(getattr(self.args, "spacing", 0.5))
        positions = np.asarray(positions, dtype=float)
        if phases is None:
            scan = getattr(self.args, "scan", 90.0)
            phases = -2.0 * pi * positions * cos(radians(scan))
        return positions, np.asarray(phases, dtype=float)

    # --- figures of merit (shared by every array) -----------------------
    @staticmethod
    def uniform_step(positions):
        # Element spacing if the positions are equally spaced, else None.
        positions = np.asarray(positions, dtype=float)
        N = len(positions)
        if N < 2:
            return None
        d = (positions[-1] - positions[0]) / (N - 1)
        if not d > 0:
            return None
        if np.max(np.abs(positions - (positions[0] + d * np.arange(N)))) > 1e-9 * d:
            return None
        return float(d)

    @staticmethod
    def aperture_wavelengths(positions):
        # Aperture length L in wavelengths, counting half a cell beyond each
        # end element (N d for an equally spaced array). The array factor
        # has about 2 L lobes across the visible region.
        positions = np.asarray(positions, dtype=float)
        if len(positions) < 2:
            return 0.0
        span = float(positions.max() - positions.min())
        return span + span / (len(positions) - 1)

    @staticmethod
    def samples_per_lobe(L, n_points):
        # Points an n_points sweep of 0..180 deg puts on one broadside lobe.
        return float("inf") if L <= 0 else (n_points - 1) / (pi * L)

    def _fft_sweep(self, w, d):
        # Dense sweep of an equally spaced array by FFT. With q = d cos(theta)
        # the array factor is G(q) = sum_n w_n exp(j 2 pi n q), periodic in q
        # with period 1, so an M-point inverse FFT of the zero-padded weights
        # gives it at q = k / M: FFT_OVERSAMPLE points on every lobe, for
        # O(M log M) work instead of (angles x elements). The samples are
        # equally spaced in cos(theta); theta = 0 and 180 deg are added
        # exactly if they fall between samples.
        N = len(w)
        M = 1 << int(np.ceil(np.log2(FFT_OVERSAMPLE * N)))
        while 2.0 * d * M > FFT_MAX_SAMPLES and M > LOBE_SAMPLES_MIN * N:
            M >>= 1
        if 2.0 * d * M > 2 * FFT_MAX_SAMPLES:
            raise ValueError(
                "%d elements at %g wavelengths spacing is a %.0f-wavelength "
                "aperture, too long to analyse (its pattern has about %.0f "
                "million lobes); reduce -N or the spacing" %
                (N, d, N * d, 2.0 * N * d / 1e6))
        if M < LOBE_SAMPLES_MIN * N:
            self.warn("the pattern of this %.0f-wavelength aperture is sampled "
                      "at only %.1f points per lobe; HPBW and sidelobe figures "
                      "are approximate" % (N * d, M / N))
        G = np.fft.ifft(w, M) * M
        kmax = int(np.floor(d * M + 1e-9))
        k = np.arange(kmax, -kmax - 1, -1)          # descending k: ascending theta
        u = np.clip(k / (M * d), -1.0, 1.0)
        theta = np.degrees(np.arccos(u))
        af = np.abs(G[k % M])
        n = np.arange(N)
        if theta[0] > 0.0:
            theta = np.concatenate(([0.0], theta))
            af = np.concatenate(([abs(np.sum(w * np.exp(2j * pi * d * n)))], af))
        if theta[-1] < 180.0:
            theta = np.concatenate((theta, [180.0]))
            af = np.concatenate((af, [abs(np.sum(w * np.exp(-2j * pi * d * n)))]))
        return theta, af

    def fom_sweep(self, amps, positions=None, phases=None, n_points=None):
        # The one dense sweep every figure of merit is read from: returns
        # (theta_deg, |AF|) with theta ascending over 0..180 deg, |AF| not
        # normalised. HPBW, peak sidelobe, the directivity peak and the
        # grating-lobe check each used to run their own sweep of the same
        # pattern (about 200,000 angle samples per array); the last result
        # is kept so they share one. The arrays are read-only.
        #
        # Resolution. With n_points given, exactly that many equally spaced
        # angles. Left at None:
        #   * FOM_POINTS (40,001) equally spaced angles while that puts at
        #     least LOBE_SAMPLES points on every lobe -- apertures up to
        #     about 800 wavelengths, i.e. every array of ordinary size;
        #   * beyond that, an FFT sweep if the elements are equally spaced
        #     (theta then equally spaced in cos(theta), not in degrees);
        #   * otherwise direct summation on a grid densified as far as
        #     SWEEP_WORK_BUDGET allows, with a warning if that still leaves
        #     the lobes under-sampled.
        # A fixed 40,001-point grid cannot resolve a long array: at N=10,000
        # (lambda/2) it has 2.5 points per lobe and reads the HPBW 1.3 % and
        # the peak sidelobe 0.8 dB off.
        amps = np.asarray(amps)
        positions, phases = self.resolve_geometry(len(amps), positions, phases)
        key = (None if n_points is None else int(n_points), amps.dtype.str,
               amps.tobytes(), positions.tobytes(), phases.tobytes())
        cached = getattr(self, "_fom_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        N = len(amps)
        L = self.aperture_wavelengths(positions)
        even_in_theta = True
        if n_points is not None or \
                self.samples_per_lobe(L, FOM_POINTS) >= LOBE_SAMPLES:
            theta = np.linspace(0.0, 180.0, n_points or FOM_POINTS)
            af = self.array_factor(amps, theta, positions=positions, phases=phases)
        else:
            d = self.uniform_step(positions)
            if d is not None:
                theta, af = self._fft_sweep(amps * np.exp(1j * phases), d)
                even_in_theta = False
            else:
                n = int(min(np.ceil(LOBE_SAMPLES * pi * L) + 1,
                            max(FOM_POINTS, SWEEP_WORK_BUDGET // N)))
                if self.samples_per_lobe(L, n) < LOBE_SAMPLES_MIN:
                    per_lobe = self.samples_per_lobe(L, n)
                    self.warn("the pattern of this %.0f-wavelength, unequally "
                              "spaced aperture is sampled at only %.1f points "
                              "per lobe; HPBW and sidelobe figures are %s"
                              % (L, per_lobe, "approximate" if per_lobe >= 3
                                 else "not reliable"))
                theta = np.linspace(0.0, 180.0, n)
                af = self.array_factor(amps, theta, positions=positions, phases=phases)
        theta.setflags(write=False)
        af.setflags(write=False)
        self._fom_cache = (key, theta, af, even_in_theta)
        return theta, af

    def _directivity_denominator(self, w, positions):
        # sum_mn w_m w_n* sinc(2 (x_m - x_n)), i.e. half of
        # int_0^pi |AF|^2 sin(theta) dtheta, without ever holding more than
        # a few million terms in memory.
        N = len(w)
        if N <= DENSE_MATRIX_MAX:
            dx = positions[:, None] - positions[None, :]
            return float(np.real(np.sum(np.outer(w, np.conj(w)) * np.sinc(2.0 * dx))))
        d = self.uniform_step(positions)
        if d is not None:
            # Equally spaced: the double sum collapses onto the lag k = m - n,
            #   sum_k r_k sinc(2 k d),  r_k = sum_n w_{n+k} w_n*,
            # and the autocorrelation r comes from one FFT.
            size = 1 << int(np.ceil(np.log2(2 * N - 1)))
            r = np.fft.ifft(np.abs(np.fft.fft(w, size)) ** 2)[:N]
            k = np.arange(1, N)
            return float(r[0].real + 2.0 * np.sum(r[1:].real * np.sinc(2.0 * k * d)))
        wc = np.conj(w)
        rows = max(1, (1 << 22) // N)
        total = 0.0
        for i in range(0, N, rows):
            dx = positions[i:i + rows, None] - positions[None, :]
            total += float(np.real(np.sum(
                (w[i:i + rows, None] * wc[None, :]) * np.sinc(2.0 * dx))))
        return total

    def directivity_integral(self, amps, positions=None, phases=None,
                             d_over_lambda=None, n_points=None):
        # Exact array-factor directivity (isotropic elements) for any
        # positions, amplitudes and phases, including steered beams and
        # spacings with grating lobes:
        #   D = 2 |AF|max^2 / int_0^pi |AF|^2 sin(theta) dtheta
        # The denominator has a closed form. With w_n = a_n exp(j phi_n),
        #   int_0^pi |AF|^2 sin = sum_mn w_m w_n* 2 sinc(2 (x_m - x_n))
        # (numpy sinc), so D = |AF|max^2 / sum_mn w_m w_n* sinc(2 dx).
        # Only the peak |AF| is read from the sweep.
        amps = np.asarray(amps)
        if d_over_lambda is not None and positions is None:
            positions = np.arange(len(amps)) * float(d_over_lambda)
        positions, phases = self.resolve_geometry(len(amps), positions, phases)
        denom = self._directivity_denominator(amps * np.exp(1j * phases), positions)
        if denom <= 0:
            return 0.0
        _, af = self.fom_sweep(amps, positions, phases, n_points)
        return float(np.max(af) ** 2 / denom)

    def hpbw_deg(self, amps, positions=None, phases=None, n_points=None):
        # -3 dB width of the main beam, read from the pattern. AF depends on
        # theta only through cos(theta), so it continues past 0 and 180 deg
        # as a mirror image. Looking 180 deg either side of the peak means
        # the half-power walk never runs off the end, so endfire and
        # near-endfire beams get their full width in the plane cut. Returns
        # None if there is no half-power crossing (e.g. a single element).
        #
        # The mirror image is built by reflecting the 0..180 deg sweep, not
        # by evaluating the array factor again: the reflected angles are
        # the same grid points, so the samples are identical.
        amps = np.asarray(amps)
        positions, phases = self.resolve_geometry(len(amps), positions, phases)
        theta, af = self.fom_sweep(amps, positions, phases, n_points)
        even_in_theta = self._fom_cache[3]
        n = len(theta)
        top = float(np.max(af))
        if not top > 0:
            return None
        p = int(np.argmax(af))
        # theta from p-180 .. p+180 deg: [mirror below 0 | sweep | mirror above 180]
        ext_theta = np.concatenate((-theta[:0:-1], theta, 360.0 - theta[-2::-1]))
        ext_af = np.concatenate((af[:0:-1], af, af[-2::-1]))
        peak = (n - 1) + p
        theta = ext_theta[peak - (n - 1):peak + n]
        af = ext_af[peak - (n - 1):peak + n] / top
        half = 1.0 / sqrt(2.0)
        peak = n - 1
        left = peak
        while left > 0 and af[left] > half:
            left -= 1
        right = peak
        while right < len(af) - 1 and af[right] > half:
            right += 1
        if af[left] > half or af[right] > half:
            return None

        def cross(i_out, i_in):
            t_out, t_in = theta[i_out], theta[i_in]
            if even_in_theta:
                # Linear interpolation between the bracketing samples.
                a0, a1 = af[i_out], af[i_in]
                t = (half - a0) / (a1 - a0) if a1 != a0 else 0.0
                return t_out + t * (t_in - t_out)
            # FFT sweep: its samples are far apart in theta near endfire,
            # so close in on the crossing with the exact array factor
            # instead (O(N) per step).
            for _ in range(60):
                mid = 0.5 * (t_out + t_in)
                value = self.array_factor(amps, [mid], positions=positions,
                                          phases=phases)[0] / top
                if value > half:
                    t_in = mid
                else:
                    t_out = mid
            return 0.5 * (t_out + t_in)
        return float(cross(right, right - 1) - cross(left, left + 1))

    def hpbw_rad(self, amps, positions=None, phases=None):
        # hpbw_deg in radians (None if undefined), for the synthesis drivers.
        h = self.hpbw_deg(amps, positions=positions, phases=phases)
        return None if h is None else radians(h)

    def print_hpbw(self, hpbw_rad):
        if hpbw_rad is None:
            print("[*] HPBW = n/a (no half-power crossing)")
            if getattr(self.args, "verbose", False):
                # Why there is no beamwidth, for someone who asked for detail.
                N = getattr(self.args, "elements", None)
                d = getattr(self.args, "spacing", None)
                if N and d and N * d < 1.0:
                    print("[!] Warning: the aperture is only %.3g wavelengths long "
                          "(N x d = %d x %g), too short for the pattern to fall "
                          "3 dB anywhere; the array is close to isotropic. Check "
                          "-d (it is in wavelengths)." % (N * d, N, d))
        else:
            self.value_print_small("HPBW", degrees(hpbw_rad), "deg")

    def value_print_small(self, name, value, unit):
        # Two decimals cannot show the beamwidth of a long array (N=50,000
        # is 0.002 deg): below 1, print three significant figures instead.
        if value != 0 and abs(value) < 1.0:
            print("[*]", name, "= {:.3g} {}".format(value, unit))
        else:
            self.value_print(name, value, unit)

    @staticmethod
    def hpbw_out(hpbw_rad):
        # Value returned by --variable_return: degrees, or None if undefined.
        return None if hpbw_rad is None else degrees(hpbw_rad)

    @staticmethod
    def phase_degrees(amps, phases):
        # Per-element excitation phase for display: degrees in (-180, 180],
        # rounded to 1e-9 so that -0.0 and 179.9999999999 do not appear, and
        # 0 for an element with no amplitude (its phase means nothing).
        amps = np.asarray(amps, dtype=float)
        phase_deg = np.round(np.degrees(phases), 9) + 0.0
        phase_deg[phase_deg <= -180.0] += 360.0
        phase_deg[amps < 1e-12 * max(amps.max(), 1e-300)] = 0.0
        return phase_deg

    # --- shared driver for every synthesis method -----------------------
    def taper_driver(self, amps, title, design=(), reference=(), show_raw=False,
                     sidelobe=True, norm_label="normalized", plot_sll=None,
                     checks=(), extra_returns=(), phases=None, shaped=False):
        # The run every real-amplitude synthesis performs: normalise, read
        # HPBW, peak sidelobe and directivity off the array factor, print /
        # warn / export / plot / return. Every synthesis class carried a
        # copy of this; they now differ only in what they pass in:
        #   amps          : raw amplitudes (magnitudes) from the class's own
        #                   amplitudes()
        #   title         : plot title
        #   design        : lines printed after N: (name, value[, unit])
        #                   tuples (sidelobe level, nbar, beta, R, z0,
        #                   sigma ...) or ready-made strings
        #   reference     : (name, value[, unit]) lines printed after the
        #                   directivity (closed-form approximations)
        #   show_raw      : also print the un-normalised amplitudes
        #   sidelobe      : report the achieved peak sidelobe (printed after
        #                   the HPBW and returned as a fourth value)
        #   norm_label    : wording of the amplitude line
        #   plot_sll      : design sidelobe level to mark on the plot
        #   checks        : callables run after the grating-lobe check, on
        #                   every path (Taylor's design-level warning)
        #   extra_returns : method-specific values appended to the result
        #   phases        : per-element excitation phases in radians, for a
        #                   synthesis whose excitation is complex. Default:
        #                   the progressive phase that steers to --scan.
        #                   When given they are printed with the amplitudes.
        #   shaped        : the pattern is a shaped beam (Woodward-Lawson),
        #                   not a pencil beam. A shaped beam has no single
        #                   beamwidth or sidelobe level and its flat top is
        #                   not a grating lobe, so HPBW, peak sidelobe and
        #                   the grating-lobe check are all skipped, and the
        #                   phases take the HPBW's place in the result.
        #
        # Returns under --variable_return:
        #   (amplitudes, hpbw_deg, directivity_dB[, peak_sidelobe_dB]
        #    [, *extra_returns])
        #   (amplitudes, phase_deg, directivity_dB[, *extra_returns])  shaped
        #
        # HPBW and directivity deliberately come from hpbw_rad() and
        # directivity_integral() here, never from a class's own hpbw() /
        # directivity(): those take different arguments from class to
        # class, and BinomialArray's and DolphTschebyscheff's are the
        # textbook approximations, not the exact values.
        amps = np.asarray(amps, dtype=float)
        N = len(amps)
        d_over_lambda = self.args.spacing
        if shaped:
            sidelobe = False
        phase_deg = None if phases is None else self.phase_degrees(amps, phases)

        amps_norm = self.normalize(amps)
        hpbw_rad = None if shaped else self.hpbw_rad(amps, phases=phases)
        D0 = self.directivity_integral(amps, phases=phases, d_over_lambda=d_over_lambda)
        D0_db = 10.0 * log10(D0) if D0 > 0 else float("nan")
        sll_db = self.peak_sidelobe_db(amps, phases=phases) if sidelobe else None

        if not self.args.variable_return:
            self.value_print("N", N)
            for line in design:
                if isinstance(line, str):
                    print(line)
                else:
                    self.value_print(*line)
            if show_raw:
                self.list_print("Amplitudes (raw)", amps)
            self.list_print("Amplitudes (%s)" % norm_label, amps_norm)
            if phase_deg is not None:
                self.list_print("Excitation phase (deg)", phase_deg)
            self.report_spacing(d_over_lambda)   # wavelength + d when -f is given
            if not shaped:
                self.print_hpbw(hpbw_rad)
            if sidelobe:
                self.print_sidelobe(sll_db)
            self.value_print("Directivity", D0)
            self.value_print("Directivity", D0_db, "dB")
            for line in reference:
                self.value_print(*line)
        # Outside the print block on purpose: a --variable_return caller
        # must hear about a grating lobe (and any other check) too.
        if not shaped:
            self.warn_grating_lobes(amps, phases=phases)
        for check in checks:
            check()

        # The pattern is the same whichever scaling of the amplitudes it is
        # computed from, to rounding. Each method keeps the scaling it has
        # always exported (normalised for the real tapers, raw magnitudes
        # for a complex excitation) so that existing CSV output does not
        # change in its last digit.
        pattern_amps = amps_norm if phases is None else amps
        if getattr(self.args, "csv", None):
            self.export_pattern_csv(self.args.csv, pattern_amps, phases=phases)
        if getattr(self.args, "plot", False):
            self.plot_pattern(pattern_amps, title=title, sll_db=plot_sll, phases=phases)

        if self.args.variable_return:
            second = phase_deg if shaped else self.hpbw_out(hpbw_rad)
            result = (amps_norm, second, D0_db)
            if sidelobe:
                result += (sll_db,)
            return result + tuple(extra_returns)

    def closed_form_valid(self):
        # The textbook closed-form HPBW / directivity expressions used by the
        # binomial and Dolph-Tschebyscheff classes assume d = lambda/2 and a
        # broadside beam. Outside that, use the pattern-derived values.
        return (abs(float(getattr(self.args, "spacing", 0.5)) - 0.5) < 1e-9
                and abs(float(getattr(self.args, "scan", 90.0)) - 90.0) < 1e-9)

    @staticmethod
    def peak_sidelobe(theta, af_db, peak=None):
        # Highest lobe outside the main beam, in dB. The main beam is the
        # region between the nulls either side of the peak. Every other local
        # maximum counts, including grating lobes (which reach 0 dB) and lobes
        # sitting on the 0/180 deg ends of the sweep (the pattern is mirror-
        # symmetric there, so an end sample at least as high as its neighbour
        # is a lobe maximum). Returns -inf if there is no other lobe.
        #
        # Walking down the main beam, a rise of less than 1e-12 of the peak
        # amplitude is rounding noise, not the far side of a null. Without
        # that tolerance a nearly flat stretch of the main beam (a pattern
        # that is almost isotropic, or the flat bottom of a beam that ends
        # at 0 / 180 deg) could stop the walk early on a one-ulp wobble,
        # and the rest of the main beam was then reported as a "sidelobe"
        # a fraction of a dB down, with a grating-lobe warning to match.
        af_db = np.asarray(af_db, dtype=float)
        n = len(af_db)
        if peak is None:
            peak = int(np.argmax(af_db))
        lin = 10.0 ** ((af_db - af_db[peak]) / 20.0)      # peak = 1
        noise = 1e-12
        li = peak
        while li > 0 and lin[li - 1] <= lin[li] + noise:
            li -= 1
        ri = peak
        while ri < n - 1 and lin[ri + 1] <= lin[ri] + noise:
            ri += 1
        left_ok = np.ones(n, dtype=bool)
        left_ok[1:] = af_db[1:] >= af_db[:-1]
        right_ok = np.ones(n, dtype=bool)
        right_ok[:-1] = af_db[:-1] >= af_db[1:]
        lobe = left_ok & right_ok
        lobe[li:ri + 1] = False
        return float(af_db[lobe].max()) if lobe.any() else float("-inf")

    def peak_sidelobe_db(self, amps, positions=None, phases=None):
        # Achieved peak sidelobe of this excitation at its actual spacing
        # and scan angle, in dB relative to the main beam (negative), read
        # from the same sweep as the HPBW. -inf if the pattern has no lobe
        # outside the main beam. A grating lobe counts: with one present
        # this reads near 0 dB, which is the truth about that pattern.
        if self.excited_count(amps) < 2:
            return float("-inf")
        theta, af = self.fom_sweep(amps, positions, phases)
        return self.peak_sidelobe(theta, self.to_db(af))

    def print_sidelobe(self, sll_db):
        if sll_db == float("-inf"):
            print("[*] Peak sidelobe = none")
        else:
            self.value_print("Peak sidelobe", sll_db, "dB")

    def warn_grating_lobes(self, amps, positions=None, phases=None):
        # Print a warning when a second lobe reaches within 3 dB of the main
        # beam (a grating lobe), since every figure of merit is then suspect.
        #
        # Called on every run, printing or not: with --variable_return the
        # message goes out as an ArrayWarning (see warn()).
        if self.excited_count(amps) < 2:
            # One driven element has an isotropic array factor: there is no
            # beam, so no grating lobe either. Say what actually happened.
            note = ("only one element is excited (this taper drives the others "
                    "at zero), so the array factor is isotropic; raise -N for "
                    "a usable taper.")
            if self.args is None or getattr(self.args, "variable_return", False):
                self.warn(note)
            else:
                print("[!] Note: " + note)
            return
        theta, af = self.fom_sweep(amps, positions, phases)
        if self.peak_sidelobe(theta, self.to_db(af)) > -3.0:
            self.warn("grating lobe present (a second lobe within "
                      "3 dB of the main beam); reduce the spacing or the scan angle.")

    def export_pattern_csv(self, filename, amps, positions=None, phases=None,
                           n_points=None):
        theta, af_norm, af_db = self.pattern_sweep(amps, n_points=n_points,
                                                   positions=positions,
                                                   phases=phases)
        with open(filename, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["theta_deg", "AF_linear", "AF_dB"])
            # A long array's lobes are far narrower than 0.001 deg.
            angle = "{:.3f}" if len(theta) <= FOM_POINTS else "{:.7f}"
            for t, a, d in zip(theta, af_norm, af_db):
                w.writerow([angle.format(t), "{:.6f}".format(a), "{:.4f}".format(d)])
        if len(theta) > FOM_POINTS:
            print("[*] Pattern CSV generated: %s (%d rows, equally spaced in "
                  "cos(theta) to resolve every lobe)" % (filename, len(theta)))
        else:
            print("[*] Pattern CSV generated: " + filename)

    # --- plotting (matplotlib imported lazily) ------------------------
    # Color/style constants shared by both plot styles.
    _ACCENT = "#1f6feb"   # main beam trace
    _SLLCOL = "#d1495b"   # sidelobe-level reference
    _GRID = "#c9ced6"     # grid lines

    def _polar_axes(self, ax, theta, af_db, sll_db, floor):
        # theta is measured from the array axis, and a linear array's pattern
        # depends on it only through cos(theta), so the cut through any plane
        # containing the axis is mirror-symmetric about that axis. Draw the
        # swept 0..180 deg half on the top of the dial and its mirror image
        # (theta -> -theta) on the bottom: the array axis runs left-right
        # (0 deg on the right, 180 deg on the left) and broadside points up
        # and down. Angle labels show theta from the axis on both halves.
        th = np.radians(theta)
        ax.plot(th, af_db, color=self._ACCENT, lw=1.8, zorder=3)
        ax.plot(-th, af_db, color=self._ACCENT, lw=1.8, zorder=3)
        ax.set_theta_zero_location("E")
        ax.set_theta_direction(1)
        ticks = np.arange(0, 360, 30)
        ax.set_thetagrids(ticks, ["%d\u00b0" % (t if t <= 180 else 360 - t)
                                  for t in ticks])
        # dB labels along a diagonal, clear of the 0/180 deg angle labels and
        # of broadside/endfire beams. The rim is 0 dB, the center is `floor`;
        # neither needs its own label.
        ax.set_rlabel_position(22.5)
        ax.set_ylim(floor, 0)
        ax.set_rticks(list(range(floor, 1, 10)))
        ax.set_yticklabels(["" if r in (floor, 0) else str(r)
                            for r in range(floor, 1, 10)], fontsize=7)
        ax.grid(True, color=self._GRID, lw=0.6)
        if sll_db is not None:
            ring = np.linspace(0.0, 2.0 * pi, 361)
            ax.plot(ring, np.full_like(ring, -abs(sll_db)), color=self._SLLCOL,
                    ls="--", lw=1.0, label="SLL %g dB" % -abs(sll_db))
            ax.legend(loc="lower center", fontsize=8,
                      bbox_to_anchor=(0.5, -0.12), frameon=False)

    def _rect_axes(self, ax, theta, af_db, sll_db, floor):
        ax.plot(theta, af_db, color=self._ACCENT, lw=1.8, zorder=3, label="AF")
        ax.set_xlim(0, 180)
        ax.set_ylim(floor, 1)
        ax.set_xticks(range(0, 181, 30))
        ax.set_xlabel("theta (deg)")
        ax.set_ylabel("normalized |AF| (dB)")
        ax.grid(True, color=self._GRID, lw=0.6)
        ax.axhline(0, color="#888888", lw=0.6)
        if sll_db is not None:
            ax.axhline(-abs(sll_db), color=self._SLLCOL, ls="--", lw=1.0,
                       label="SLL %g dB" % -abs(sll_db))
        ax.legend(loc="upper right", fontsize=8)

    def _element_axes(self, ax, positions, amps, phases=None):
        # Element layout along the array axis: stem height = |amplitude|,
        # x = element position in wavelengths. If any element carries a
        # nonzero excitation phase, color the markers by phase on a cyclic
        # colormap, with phases wrapped into [-180, 180) deg so a steered
        # array's progressive phase cycles through the colormap instead of
        # saturating at its ends. Dull for a uniform array; informative for
        # tapered, steered, or non-uniform geometries. Complex amplitudes are
        # split into magnitude (stem height) and phase (added to phases).
        amps = np.asarray(amps)
        if np.iscomplexobj(amps):
            extra = np.angle(amps)
            phases = extra if phases is None else np.asarray(phases, dtype=float) + extra
            amps = np.abs(amps)
        amps = np.asarray(amps, dtype=float)
        positions = np.asarray(positions, dtype=float)
        a = amps / amps.max() if amps.max() > 0 else amps
        ax.vlines(positions, 0, a, color=self._GRID, lw=1.2, zorder=1)
        ph = None
        if phases is not None:
            ph = np.degrees(np.asarray(phases, dtype=float))
            ph = (ph + 180.0) % 360.0 - 180.0          # wrap to [-180, 180)
        if ph is not None and np.max(np.abs(ph)) > 1e-6:
            sc = ax.scatter(positions, a, c=ph, cmap="twilight", s=38, zorder=3,
                            vmin=-180, vmax=180, edgecolor="k", linewidth=0.4)
            cb = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label("phase (deg)", fontsize=8)
            cb.ax.tick_params(labelsize=7)
        else:
            ax.scatter(positions, a, color=self._ACCENT, s=34, zorder=3,
                       edgecolor="k", linewidth=0.4)
        ax.set_xlabel("element position (wavelengths)")
        ax.set_ylabel("|amplitude|")
        ax.set_ylim(0, 1.08)
        if len(positions) > 1:
            pad = 0.3
            ax.set_xlim(positions.min() - pad, positions.max() + pad)
        ax.grid(True, color=self._GRID, lw=0.5, axis="y")
        ax.set_axisbelow(True)

    def plot_pattern(self, amps, title="Array Factor", sll_db=None,
                     style=None, floor=-60, savepath=None,
                     positions=None, phases=None, show_elements=None):
        # Lazy import keeps matplotlib an optional dependency: the core
        # calculator runs without it installed unless --plot is used.
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            # A requested plot that cannot be drawn is a failure, not
            # something to skip past with exit status 0.
            raise ImportError("plotting needs matplotlib, which is not installed "
                              "(pip install matplotlib); use --csv for the "
                              "pattern data instead") from e
        # Fall back to the CLI flags when the caller doesn't override them,
        # so --plot-style and --save work for every array without each
        # driver having to forward them explicitly.
        if style is None:
            style = getattr(self.args, "plot_style", "both") or "both"
        if savepath is None:
            savepath = getattr(self.args, "save", None)
        if show_elements is None:
            show_elements = getattr(self.args, "elements_plot", False)
        # The plotted pattern must come from the same geometry the caller
        # describes: explicit positions/phases (evaluator, Woodward-Lawson)
        # when given, else equally spaced at --spacing with the --scan phase.
        theta, af_norm, af_db = self.pattern_sweep(amps, positions=positions,
                                                   phases=phases)
        af_db = np.clip(af_db, floor, 0)
        if len(theta) > FOM_POINTS:
            # Too many samples to draw: keep the highest in each of 20,000
            # angle bins, which preserves every lobe peak on the page.
            edges = np.linspace(0, len(theta), 20001).astype(int)[:-1]
            af_db = np.maximum.reduceat(af_db, edges)
            theta = theta[edges]

        # Element panel uses the same resolved geometry.
        if show_elements:
            positions, phases = self.resolve_geometry(len(np.asarray(amps)),
                                                      positions, phases)

        # Figure layout: the pattern panel(s) on top, optional element row below.
        pattern_cols = 2 if style == "both" else 1
        if style == "polar":
            base = (5.4, 5.4)
        elif style == "rect":
            base = (6.6, 4.2)
        else:
            base = (10.6, 4.8)

        if show_elements:
            fig = plt.figure(figsize=(base[0], base[1] + 2.6))
            gs = fig.add_gridspec(2, pattern_cols, height_ratios=[base[1], 2.4])
            if style == "polar":
                self._polar_axes(fig.add_subplot(gs[0, 0], projection="polar"),
                                 theta, af_db, sll_db, floor)
            elif style == "rect":
                self._rect_axes(fig.add_subplot(gs[0, 0]), theta, af_db, sll_db, floor)
            else:
                self._polar_axes(fig.add_subplot(gs[0, 0], projection="polar"),
                                 theta, af_db, sll_db, floor)
                self._rect_axes(fig.add_subplot(gs[0, 1]), theta, af_db, sll_db, floor)
            # element panel spans the full width on the bottom row
            self._element_axes(fig.add_subplot(gs[1, :]), positions, amps, phases)
        elif style == "polar":
            fig = plt.figure(figsize=base)
            self._polar_axes(fig.add_subplot(111, projection="polar"),
                             theta, af_db, sll_db, floor)
        elif style == "rect":
            fig = plt.figure(figsize=base)
            self._rect_axes(fig.add_subplot(111), theta, af_db, sll_db, floor)
        else:  # both
            fig = plt.figure(figsize=base)
            self._polar_axes(fig.add_subplot(121, projection="polar"),
                             theta, af_db, sll_db, floor)
            self._rect_axes(fig.add_subplot(122), theta, af_db, sll_db, floor)

        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        if savepath is not None:
            fig.savefig(savepath, dpi=110, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
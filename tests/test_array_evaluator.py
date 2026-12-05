#! /usr/bin/python3

##--------------------------------------------------------------------\
#   ArrayCalculator  test_array_evaluator.py
#
#   Tests for the evaluator (array_evaluator.py): the optimizer hook that
#   scores an arbitrary geometry. The defining guarantee is the
#   round-trip -- a uniform geometry scored by the evaluator must match
#   what the dedicated UniformArray produces -- plus correct response to
#   per-element phase (steering) and non-uniform spacing.
##--------------------------------------------------------------------\

import numpy as np
import pytest

from arraycalculator.array_evaluator import ArrayEvaluator
from arraycalculator.uniform_array import UniformArray
from arraycalculator.array_calculator import ArrayCalculator
from test_helpers import make_args


class TestEvaluatorRoundTrip:
    def test_uniform_geometry_matches_uniform_array(self):
        N, d = 10, 0.5
        ev = ArrayEvaluator(make_args())
        res = ev.evaluate(np.arange(N) * d, np.ones(N), np.zeros(N))
        u = UniformArray(make_args(elements=N))
        assert res["directivity"] == pytest.approx(
            u.directivity_integral(u.amplitudes(N), d_over_lambda=d), rel=1e-3)
        assert res["peak_theta_deg"] == pytest.approx(90.0, abs=0.5)
        assert res["peak_sidelobe_db"] == pytest.approx(-13.0, abs=0.5)

    def test_defaults_uniform_amps_zero_phase(self):
        ev = ArrayEvaluator(make_args())
        res = ev.evaluate(np.arange(8) * 0.5)  # amps/phases default
        assert np.allclose(res["amplitudes"], 1.0)
        assert np.allclose(res["phases"], 0.0)


class TestEvaluatorPhaseSteering:
    def test_phase_steers_beam(self):
        N, d = 10, 0.5
        ev = ArrayEvaluator(make_args())
        pos = np.arange(N) * d
        beta = -2 * np.pi * pos * np.cos(np.radians(60.0))
        res = ev.evaluate(pos, np.ones(N), beta)
        assert res["peak_theta_deg"] == pytest.approx(60.0, abs=1.0)


class TestEvaluatorNonUniform:
    def test_nonuniform_runs_and_is_sane(self):
        ev = ArrayEvaluator(make_args())
        pos = np.array([0, 0.4, 0.9, 1.5, 2.2, 3.0, 3.9, 4.9])
        res = ev.evaluate(pos)
        assert res["N"] == 8
        assert 0 < res["directivity"] < 16
        assert res["peak_sidelobe_db"] < 0


class TestEvaluatorCSV:
    def test_read_geometry_csv_defaults(self, tmp_path):
        # amplitude/phase columns optional; should default to 1.0 / 0.0.
        p = tmp_path / "geom.csv"
        p.write_text("position_lambda\n0.0\n0.5\n1.0\n")
        pos, amps, ph = ArrayEvaluator.read_geometry_csv(str(p))
        assert np.allclose(pos, [0.0, 0.5, 1.0])
        assert np.allclose(amps, 1.0)
        assert np.allclose(ph, 0.0)

    def test_read_geometry_csv_full(self, tmp_path):
        p = tmp_path / "g.csv"
        p.write_text("position_lambda,amplitude,phase_deg\n0.0,1.0,0\n0.5,0.5,90\n")
        pos, amps, ph = ArrayEvaluator.read_geometry_csv(str(p))
        assert np.allclose(amps, [1.0, 0.5])
        assert np.allclose(ph, [0.0, np.pi / 2])

    def test_cli_evaluate(self, tmp_path):
        p = tmp_path / "g.csv"
        p.write_text("position_lambda,amplitude,phase_deg\n"
                     + "\n".join("%g,1.0,0" % (i * 0.5) for i in range(8)) + "\n")
        shell = ArrayCalculator(["evaluate", "-g", str(p), "--variable_return"])
        shell.main(shell.getArgs())
        res = shell.getCalcedParams()
        assert res["N"] == 8
        assert res["peak_theta_deg"] == pytest.approx(90.0, abs=0.5)


class TestGeometryInputErrors:
    def _write(self, tmp_path, text, name="g.csv", encoding="utf-8"):
        p = tmp_path / name
        p.write_bytes(text.encode(encoding))
        return str(p)

    def test_excel_utf8_bom_is_accepted(self, tmp_path):
        # Excel's "CSV UTF-8" prefixes a byte-order mark; the header used to
        # be read as "\ufeffposition_lambda" and rejected.
        g = self._write(tmp_path, "position_lambda,amplitude\n0,1\n0.5,1\n",
                        encoding="utf-8-sig")
        pos, amps, ph = ArrayEvaluator.read_geometry_csv(g)
        assert pos.tolist() == [0.0, 0.5] and amps.tolist() == [1.0, 1.0]

    def test_blank_lines_are_skipped(self, tmp_path):
        g = self._write(tmp_path, "position_lambda,amplitude\n0,1\n\n,\n0.5,2\n\n")
        pos, amps, _ = ArrayEvaluator.read_geometry_csv(g)
        assert pos.tolist() == [0.0, 0.5] and amps.tolist() == [1.0, 2.0]

    @pytest.mark.parametrize("body,needle", [
        ("position_lambda,amplitude\n0,1\n0.5,abc\n", "line 3: amplitude is not a number"),
        ("position_lambda,amplitude\nx,1\n", "line 2: position_lambda is not a number"),
        ("position_lambda,amplitude\n0,1\n,1\n", "line 3: missing position_lambda"),
        ("position_lambda,amplitude\n0,1\nnan,1\n", "must be finite"),
        ("position_lambda,phase_deg\n0,0\n0.5,inf\n", "must be finite"),
        ("position_lambda,amplitude\n0,0\n0.5,0\n", "every amplitude is zero"),
        ("position_lambda;amplitude\n0;1\n0.5;1\n", "separated by commas"),
        ("0,1\n0.5,1\n", "needs a 'position_lambda' header"),
        ("position_lambda\n", "no element rows"),
    ])
    def test_bad_file_gives_specific_error(self, tmp_path, body, needle):
        g = self._write(tmp_path, body)
        with pytest.raises(ValueError, match=needle):
            ArrayEvaluator.read_geometry_csv(g)

    @pytest.mark.parametrize("body", [
        "position_lambda,amplitude\n0,1\n0.5,abc\n",
        "position_lambda,amplitude\n0,0\n0.5,0\n",
        None,                                  # file does not exist
    ])
    def test_cli_reports_without_traceback(self, tmp_path, body, capsys):
        from arraycalculator.array_calculator import main
        g = str(tmp_path / "missing.csv") if body is None else self._write(tmp_path, body)
        with pytest.raises(SystemExit) as e:
            main(["evaluate", "-g", g])
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert "error:" in err and "Traceback" not in err

    @pytest.mark.parametrize("kwargs,needle", [
        (dict(positions=[]), "no elements"),
        (dict(positions=[0, 0.5, 1], amplitudes=[0, 0, 0]), "amplitude is zero"),
        (dict(positions=[0, float("nan"), 1]), "positions must be finite"),
        (dict(positions=[0, 0.5], amplitudes=[1, float("inf")]), "amplitudes must be finite"),
        (dict(positions=[0, 0.5], phases=[0.0]), "one value per element"),
    ])
    def test_evaluate_rejects_bad_arrays(self, kwargs, needle):
        # These used to return NaN figures of merit (with numpy warnings).
        with pytest.raises(ValueError, match=needle):
            ArrayEvaluator().evaluate(**kwargs)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))

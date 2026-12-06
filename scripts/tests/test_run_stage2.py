import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "run_stage2.py"
spec = importlib.util.spec_from_file_location("stage2", SCRIPT)
stage2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage2)


class Stage2Synthetic(unittest.TestCase):
    def test_official_failing_result_qualifies_for_trace(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "a16.v2_int6.timing.1.log").write_text("RESULT case=a16 status=WA err=1 time_ms=2 limit_ms=5\n")
            row = {"case":"a16", "mode":"v2_int6"}
            status, log = stage2.execute(row, "trace", Path("case"), out, "/tmp/lock", 270, False)
            self.assertEqual(status, "planned")
            self.assertIsNotNone(log)

    def test_clear_timeout_has_no_trace(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "a16.v2_int6.timing.1.log").write_text("TIME LIMIT\n")
            status, log = stage2.execute({"case":"a16","mode":"v2_int6"}, "trace", Path("case"), out, "/tmp/lock", 270, False)
            self.assertIsNone(log)
            self.assertIn("timed out", status)

    def test_intended_trace_is_exact_and_fallback_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            trace = Path(d) / "trace"
            trace.write_text("PP_GEMM path=v2_int8_6\n")
            self.assertTrue(stage2.target_ok("v2_int6", trace)[0])
            trace.write_text("PP_GEMM path=v2_fallback_fp64\n")
            self.assertFalse(stage2.target_ok("v2_int6", trace)[0])

    def test_integer_gate_contains_reg_and_all_widths(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); exp = root / "exp"; (exp / "testcases").mkdir(parents=True)
            (exp / "testcases/a16.case").write_text("M=1\n")
            config = root / "config.tsv"
            config.write_text("category\tmode\tcase\tpath\ninteger\tv2_int6\ta16\ttestcases/a16.case\ninteger\tv2_int7\ta16\ttestcases/a16.case\ninteger\tv2_int8\ta16\ttestcases/a16.case\n")
            out = root / "out"
            out.mkdir()
            (out / "targeted.complete").write_text("done\n")
            stage2.run(config, out, exp, str(root / "lock"), 270, False, "integer-gate")
            planned = [line for line in out.joinpath("index.tsv").read_text().splitlines() if line]
            # Dry-run leaves index header only; confirm config selection without GPU by inspecting plans.
            from unittest.mock import patch
            with patch("builtins.print") as emit:
                stage2.run(config, out, exp, str(root / "lock"), 270, False, "integer-gate")
            output = "\n".join(str(call) for call in emit.call_args_list)
            self.assertIn("v2_int6", output)
            self.assertIn("v2_int7", output)
            self.assertIn("v2_int8", output)
            self.assertTrue(planned)

    def test_auto2_blocked_until_split_phase(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); out = root / "out"
            rc = stage2.run(stage2.CONFIG, out, root, str(root / "lock"), 270, False, "auto2")
            self.assertEqual(rc, 0)
            self.assertTrue((out / "skipped.tsv").is_file())

    def test_repeats_require_ac_intended_path_and_improved_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            row = {"case":"a03", "mode":"v2_splitmixed"}
            timing = out / "a03.v2_splitmixed.timing.1.log"
            trace = out / "a03.v2_splitmixed.trace.1.log"
            timing.write_text("RESULT case=a03 status=AC err=0 time_ms=4 limit_ms=5\n")
            trace.write_text("PP_GEMM path=v2_mixed3 split=4\n")
            self.assertTrue(stage2.target_ok("v2_splitmixed", trace)[0])
            self.assertTrue(stage2.repeat_eligible(row, out, "AC", 5.0))
            self.assertFalse(stage2.repeat_eligible(row, out, "WA", 5.0))
            self.assertFalse(stage2.repeat_eligible(row, out, "AC", 3.0))
            trace.write_text("PP_GEMM path=v2_mixed3 split=1\n")
            self.assertFalse(stage2.target_ok("v2_splitmixed", trace)[0])
    def test_repeat_uses_arbitrary_case_and_explicit_baseline_status(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            row = {"case":"a03", "mode":"v2_int6"}
            (out / "a03.v2_int6.timing.1.log").write_text("RESULT case=a03 status=AC err=0 time_ms=4 limit_ms=5\n")
            (out / "a03.v2_int6.trace.1.log").write_text("PP_GEMM path=v2_int8_6\n")
            self.assertTrue(stage2.repeat_eligible(row, out, "AC", 5.0))
            self.assertFalse(stage2.repeat_eligible(row, out, "WA", 5.0))

    def test_splitmixed_requires_split_count_greater_than_one(self):
        with tempfile.TemporaryDirectory() as d:
            trace = Path(d) / "trace"
            trace.write_text("PP_GEMM path=v2_mixed3 split=1\n")
            self.assertFalse(stage2.target_ok("v2_splitmixed", trace)[0])
            trace.write_text("PP_GEMM path=v2_mixed3 split=2\n")
            self.assertTrue(stage2.target_ok("v2_splitmixed", trace)[0])


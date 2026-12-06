import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "run_stage2_batch.py"
spec = importlib.util.spec_from_file_location("stage2_batch", SCRIPT)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class BatchSynthetic(unittest.TestCase):
    def test_no_srun_and_keeps_timing_trace_separate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            exp = root / "exp"
            exp.mkdir()
            fake = exp / "fake"
            fake.write_text("#!/bin/sh\nprintf 'RESULT case=a01 status=AC err=0 time_ms=1 limit_ms=5\\n'\nprintf 'PP_GEMM path=v2_native32\\n' >&2\n")
            fake.chmod(0o755)
            case = exp / "a01.case"
            case.write_text("ignored\n")
            row = {"category":"native", "mode":"v2_native32", "case":"a01", "path":"a01.case"}
            out = root / "out"
            deadline = batch.time.monotonic() + 20
            from unittest.mock import patch
            with patch.object(batch.subprocess, "run", wraps=batch.subprocess.run) as call:
                status, log = batch.direct_run(row, "timing", case, out, fake, deadline, 1, True)
                self.assertEqual(status, "completed")
                self.assertTrue(log.exists())
                self.assertEqual(Path(call.call_args.args[0][0]).name, "fake")
                self.assertNotIn("srun", call.call_args.args[0])
            status, trace_log = batch.direct_run(row, "trace", case, out, fake, deadline, 1, True)
            self.assertEqual(status, "completed")
            self.assertNotEqual(log, trace_log)
            self.assertIn("PP_GEMM path", trace_log.read_text())

    def test_preserves_unknown_and_never_reruns_started(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); out = root / "out"; out.mkdir()
            row = {"case":"a01", "mode":"v2_native32"}
            case = root / "case"; case.write_text("")
            fake = root / "fake"; fake.write_text("#!/bin/sh\nexit 0\n"); fake.chmod(0o755)
            log = out / "a01.v2_native32.timing.1.log"
            log.write_text("unknown status\n")
            status, _ = batch.direct_run(row, "timing", case, out, fake, batch.time.monotonic()+10, 1, True)
            self.assertEqual(status, "existing")
            self.assertEqual(log.read_text(), "unknown status\n")
            started = out / "a01.v2_native32.trace.1.log.started"
            started.write_text("started\n")
            status, _ = batch.direct_run(row, "trace", case, out, fake, batch.time.monotonic()+10, 1, True)
            self.assertEqual(status, "existing")

    def test_deadline_timeout_is_recorded_and_remainder_stops(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); out = root / "out"; out.mkdir()
            row = {"case":"a01", "mode":"v2_native32"}
            case = root / "case"; case.write_text("")
            fake = root / "slow"; fake.write_text("#!/bin/sh\nsleep 3\n"); fake.chmod(0o755)
            status, log = batch.direct_run(row, "timing", case, out, fake, batch.time.monotonic()+1.2, 1, True)
            self.assertIn("budget exhausted", status)
            self.assertIsNone(log)
            self.assertFalse((out / "a01.v2_native32.timing.1.log.started").exists())

    def test_followup_selects_small_then_large_per_width(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = root / "config.tsv"
            config.write_text("category\tmode\tcase\tpath\ninteger\tv2_int6\ta16\ttestcases/a16.case\ninteger\tv2_int6\ta13\ttestcases/a13.case\ninteger\tv2_int6\ta17\ttestcases/a17.case\n")
            selected = batch.rows_for_phase(config, "integer-followup")
            self.assertEqual([(r["mode"],r["case"]) for r in selected], [("reg","a13"),("reg","a17"),("v2_int6","a13"),("v2_int6","a17")])


if __name__ == "__main__":
    unittest.main()

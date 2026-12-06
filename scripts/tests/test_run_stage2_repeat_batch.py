import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "run_stage2_batch.py"
spec = importlib.util.spec_from_file_location("stage2_batch_repeat", SCRIPT)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class RepeatBatchSynthetic(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.cases = self.root / "cases"
        (self.cases / "testcases").mkdir(parents=True)
        self.config = self.root / "cases.tsv"
        self.config.write_text("category\tmode\tcase\tpath\n"
                               "native\tv2_native32\ta01\ttestcases/a01.case\n"
                               "integrated\tauto2\ta01\ttestcases/a01.case\n"
                               "split\tv2_splitmixed\ta24\ttestcases/a24.case\n")
        for case in ("a01", "a24"):
            (self.cases / "testcases" / f"{case}.case").write_text("fixture\n")
        self.exe = self.root / "fake"
        self.exe.write_text("#!/bin/sh\nprintf 'RESULT case=%s status=AC err=0 time_ms=2 limit_ms=10\\n' \"$(basename \"$1\" .case)\"\n")
        self.exe.chmod(0o755)

    def tearDown(self):
        self.temp.cleanup()

    def test_stage2_auto_baseline_preferred_and_three_trials_persist(self):
        (self.out / "a01.auto.timing.1.log").write_text("RESULT case=a01 status=AC err=0 time_ms=5 limit_ms=10\n")
        for mode, path in (("v2_native32", "v2_native32"), ("auto2", "v2_int8_8")):
            (self.out / f"a01.{mode}.timing.1.log").write_text("RESULT case=a01 status=TLE err=0 time_ms=4 limit_ms=10\n")
            (self.out / f"a01.{mode}.trace.1.log").write_text(f"PP_GEMM path={path}\n")
        stage1 = self.root / "stage1.csv"
        stage1.write_text("case,status,time_ms\na01,AC,1\n")
        status, ms, source = batch.repeat_baseline({"case":"a01"}, self.out, stage1)
        self.assertEqual((status, ms), ("AC", 5.0))
        self.assertIn("a01.auto", source)
        deadline = batch.time.monotonic() + 30
        batch.run_repeat_batch(self.config, self.cases, self.out, self.exe, deadline, 1, True, stage1)
        for mode in ("v2_native32", "auto2"):
            for trial in range(2, 5):
                log = self.out / f"a01.{mode}.timing.{trial}.log"
                self.assertTrue(log.exists(), log)
                self.assertIn("RESULT", log.read_text())
        self.assertFalse((self.out / "a24.v2_splitmixed.timing.2.log").exists())

    def test_stage1_csv_fallback_and_unmeasurable_exclusion(self):
        csv_path = self.root / "stage1.csv"
        csv_path.write_text("case,status,time_ms\na01,TLE,7\na24,WA,2\n")
        self.assertEqual(batch.stage1_baseline(csv_path, "a01"), ("TLE", 7.0))
        self.assertEqual(batch.stage1_baseline(csv_path, "a24"), ("WA", 2.0))
        self.assertEqual(batch.stage1_baseline(csv_path, "missing"), ("", None))

    def test_existing_repeat_artifact_is_not_overwritten(self):
        (self.out / "a01.auto.timing.1.log").write_text("RESULT case=a01 status=AC err=0 time_ms=5 limit_ms=10\n")
        (self.out / "a01.v2_native32.timing.1.log").write_text("RESULT case=a01 status=AC err=0 time_ms=3 limit_ms=10\n")
        (self.out / "a01.v2_native32.trace.1.log").write_text("PP_GEMM path=v2_native32\n")
        (self.out / "a01.v2_native32.timing.2.log.started").write_text("unknown\n")
        stage1 = self.root / "stage1.csv"
        stage1.write_text("case,status,time_ms\na01,AC,8\n")
        batch.run_repeat_batch(self.config, self.cases, self.out, self.exe,
                               batch.time.monotonic() + 20, 1, True, stage1)
        self.assertEqual((self.out / "a01.v2_native32.timing.2.log.started").read_text(), "unknown\n")
        self.assertTrue((self.out / "a01.v2_native32.timing.3.log").exists())

    def test_repeat_requires_correct_result_and_intended_splitmixed_trace(self):
        self.assertFalse(batch.common.target_ok("v2_splitmixed", self._trace("PP_GEMM path=v2_mixed3 split=1\n"))[0])
        self.assertTrue(batch.common.target_ok("auto2", self._trace("PP_GEMM path=v2_mixed3\n"))[0])
        self.assertFalse(batch.common.target_ok("auto2", self._trace("PP_GEMM path=v2_fallback_fp64\n"))[0])

    def _trace(self, text):
        path = self.root / "trace"
        path.write_text(text)
        return path


if __name__ == "__main__":
    unittest.main()

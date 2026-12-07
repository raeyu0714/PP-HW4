#!/usr/bin/env python3
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("stage4", SCRIPTS / "run_stage4_batch.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import run_stage4_repeats as repeats

class Stage4Tests(unittest.TestCase):
    def test_order_and_exact_auto4_manifest(self):
        allrows = list(m.rows())
        self.assertEqual([w for w, *_ in m.WORKLOADS], ["W4W5", "W1", "W2", "W3", "W6", "W7", "W8", "W9"])
        self.assertEqual([r["case"] for r in allrows if r["mode"] == "auto4"], [f"a{i:02d}" for i in range(1, 33)])

    def test_resume_accepts_completed_started_marker_but_retains_failed_and_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td); case = "a03"; mode = "v4_native64x32"
            timing = out / f"{case}.{mode}.timing.1.log"
            trace = out / f"{case}.{mode}.trace.1.log"
            timing.write_text("RESULT case=a03 status=AC err=0 time_ms=3 limit_ms=5\n")
            trace.write_text("PP_GEMM path=v4_native64x32\n")
            for suffix in (".started", ".exit"): Path(str(timing) + suffix).write_text("ok\n")
            self.assertFalse(m.candidate_stopped(out, case, mode))
            trace.write_text("PP_GEMM path=v4_fallback_fp64\n")
            self.assertTrue(m.candidate_stopped(out, case, mode))
            trace.unlink(); Path(str(timing) + ".exit").unlink()
            self.assertTrue(m.candidate_stopped(out, case, mode))
            timing.write_text("RESULT case=a03 status=WA err=1 time_ms=1 limit_ms=5\n")
            self.assertTrue(m.candidate_stopped(out, case, mode))

    def test_auto_paths_record_fallback_but_forced_v4_rejects_it(self):
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "trace"
            trace.write_text("PP_GEMM path=v4_fallback_fp64\n")
            self.assertTrue(m.intended("auto3", trace)[0])
            self.assertTrue(m.intended("auto4", trace)[0])
            self.assertFalse(m.intended("v4_gemv_vec", trace)[0])

    def test_gate_requires_correct_target_trace_and_faster_fixed_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            for mode, ms in (("v3_int7", 10), ("v3_adaptive_int", 11), ("v4_int7", 5)):
                (out / f"a16.{mode}.timing.1.log").write_text(f"RESULT case=a16 status=AC err=0 time_ms={ms} limit_ms=50\n")
            trace = out / "a16.v4_int7.trace.1.log"; trace.write_text("PP_GEMM path=v4_int7\n")
            self.assertTrue(m.gate_ok(out, "W4W5", "v4_int7", "a16")[0])
            trace.write_text("PP_GEMM path=v4_fallback_fp64\n")
            self.assertFalse(m.gate_ok(out, "W4W5", "v4_int7", "a16")[0])

    def test_split_count_and_specialized_trace_labels(self):
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "t"
            for mode, split, expected in (("v4_longk64",64,True),("v4_longk128",64,False),("v4_longk256",256,True)):
                trace.write_text(f"PP_GEMM path=v4_longk_split split={split}\n")
                self.assertEqual(m.intended(mode, trace)[0], expected)
            trace.write_text("PP_GEMM path=v4_fused_int7\n")
            self.assertTrue(m.intended("v4_fused_int", trace)[0])

    def test_pair_names_are_candidate_baseline_role_specific(self):
        a = repeats.pair_stem("a16", "v4_int7", "v3_int7", 2, "baseline")
        b = repeats.pair_stem("a16", "v4_fused_int", "v3_adaptive_int", 2, "baseline")
        c = repeats.pair_stem("a16", "v4_int7", "v3_int7", 2, "candidate")
        self.assertEqual(len({a,b,c}), 3)

    def test_trace_crash_invalid_and_ac_tle_status_policy(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "log"
            for text in ("RESULT case=a01 status=WA err=1 time_ms=2 limit_ms=5\n", "RESULT case=a01 status=AC err=0 time_ms=0 limit_ms=5\n", "TIMEOUT\n", "RESULT case=a01 status=AC err=0 time_ms=2 limit_ms=5\nsegmentation fault\n"):
                p.write_text(text); self.assertFalse(m.parse(p)[0])
            p.write_text("RESULT case=a01 status=TLE err=0 time_ms=2 limit_ms=1\n")
            self.assertTrue(m.parse(p)[0])

if __name__ == "__main__": unittest.main()

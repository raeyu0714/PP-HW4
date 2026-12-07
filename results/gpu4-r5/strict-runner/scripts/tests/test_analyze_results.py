"""Synthetic-only tests for actual case/log layouts and driver classifications."""
import importlib.util,tempfile,unittest
from pathlib import Path
S=Path(__file__).resolve().parents[1]/"analyze_results.py";spec=importlib.util.spec_from_file_location("analyzer",S);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Offline(unittest.TestCase):
 def test_experiment_case_dir_sibling_results_and_32_rows(self):
  with tempfile.TemporaryDirectory() as d:
   exp=Path(d)/"experiment";cs=exp/"testcases";cs.mkdir(parents=True);rd=exp.parent/"results"/"auto";rd.mkdir(parents=True)
   for i in range(1,33):(cs/f"a{i:02}.case").write_text("M=1\nN=1\nK=1\ntypeAB=fp32\ntypeC=fp32\ntol=1e-5\ntime_limit_ms=5\ncategory=scalar\n")
   (rd/"a01-timing.log").write_text("RESULT case=a01 status=AC err=9e-9 at=(0,0,0) time_ms=.01 limit_ms=5\n")
   (rd/"a01-trace.log").write_text("PP_GEMM path=skinny_dot_fp64 split=1\n")
   rows=m.case_rows(cs,rd);self.assertEqual(len(rows),32);self.assertEqual(rows[0]["accuracy"],"pass");self.assertEqual(rows[1]["status"],"MISSING")
 def test_wa_is_overall_check_failure_not_error_comparison(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"t.log";p.write_text("RESULT case=a01 status=WA err=0 time_ms=1 limit_ms=5\n")
   r=m.analyze("a01",{"tol":"1"},p,None);self.assertEqual((r["status"],r["accuracy"],r["max_error"]),("WA","fail","0"))
 def test_explicit_official_tle_pass_vs_timeout_without_result_unknown(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"t.log";p.write_text("RESULT case=a01 status=TLE err=0 time_ms=6 limit_ms=5\n")
   r=m.analyze("a01",{},p,None);self.assertEqual((r["status"],r["accuracy"]),("TLE","pass"))
   p.write_text("TIME LIMIT\n");r=m.analyze("a01",{},p,None);self.assertEqual((r["status"],r["accuracy"]),("TLE","unknown"))
 def test_distinct_dispatches_are_mixed_and_ablation_has_mode_trial(self):
  with tempfile.TemporaryDirectory() as d:
   t=Path(d)/"x.reg.timing.2.log";q=Path(d)/"x.reg.trace.2.log";t.write_text("RESULT case=x status=AC err=0 time_ms=1 limit_ms=3\n");q.write_text("PP_GEMM path=reg_fp64 split=1\nPP_GEMM path=tensor_half split=1\n")
   r=m.log_rows([t,q])[0];self.assertEqual((r["mode"],r["trial"]),("reg","2"));self.assertIn("mixed",r["dispatch_uncertainty"])
if __name__=="__main__":unittest.main()

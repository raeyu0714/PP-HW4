#!/usr/bin/env python3
import importlib.util,tempfile,unittest
from pathlib import Path
S=Path(__file__).resolve().parents[1]/"run_stage3_batch.py";spec=importlib.util.spec_from_file_location("stage3",S);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
 def test_manifest_exact_32_and_malformed_rejected(self):
  rows=m.load_rows(m.CONFIG);self.assertEqual([r['case'] for r in rows if r['phase']=='auto3'],[f'a{i:02d}' for i in range(1,33)])
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.tsv';p.write_text('phase\tmode\tcase\tpath\nauto3\tauto3\ttestcases/a10.case\n')
   with self.assertRaises(ValueError):m.load_rows(p)
 def test_tle_is_correct_wa_unknown_timeout_and_fallback_are_not(self):
  with tempfile.TemporaryDirectory() as d:
   o=Path(d);r={'case':'a03','mode':'v3_ptx_scalar'};t=o/'a03.v3_ptx_scalar.timing.1.log';tr=o/'a03.v3_ptx_scalar.trace.1.log'
   t.write_text('RESULT case=a03 status=TLE err=0 time_ms=10 limit_ms=5\n');tr.write_text('PP_GEMM path=v3_ptx_scalar\n');self.assertTrue(m.outcome(r,o)[0])
   for s in ('WA','RE'):
    t.write_text(f'RESULT case=a03 status={s} err=1 time_ms=1 limit_ms=5\n');self.assertFalse(m.outcome(r,o)[0])
   t.write_text('TIMEOUT\n');self.assertFalse(m.outcome(r,o)[0]);t.write_text('RESULT case=a03 status=AC err=0 time_ms=1 limit_ms=5\n');tr.write_text('PP_GEMM path=v3_fallback_fp64\n');self.assertFalse(m.outcome(r,o)[0])
 def test_v2_native32_is_an_exact_accepted_target(self):
  self.assertEqual(m.TARGETS['v2_native32'],{'v2_native32'})
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'trace';p.write_text('PP_GEMM path=v2_native32\n');self.assertTrue(m.path_ok('v2_native32',p)[0])
 def test_existing_wa_artifact_fails_validation_and_is_preserved(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x';p.write_text('RESULT case=a status=WA err=1 time_ms=1 limit_ms=5\n');self.assertFalse(m.valid(p,'a'));self.assertIn('WA',p.read_text())
 def test_repeats_accept_tle_and_reject_bad_trace_or_slow_candidate(self):
  with tempfile.TemporaryDirectory() as d:
   o=Path(d);r={'case':'a03','mode':'v3_ptx_scalar'};b=o/'base';b.write_text('RESULT case=a03 status=TLE err=0 time_ms=10 limit_ms=5\n');t=o/'a03.v3_ptx_scalar.timing.1.log';tr=o/'a03.v3_ptx_scalar.trace.1.log';t.write_text('RESULT case=a03 status=TLE err=0 time_ms=8 limit_ms=5\n');tr.write_text('PP_GEMM path=v3_ptx_scalar\n');self.assertTrue(m.repeat_ok(r,o,b));tr.write_text('PP_GEMM path=v3_fallback_fp64\n');self.assertFalse(m.repeat_ok(r,o,b));tr.write_text('PP_GEMM path=v3_ptx_scalar\n');t.write_text('RESULT case=a03 status=TLE err=0 time_ms=11 limit_ms=5\n');self.assertFalse(m.repeat_ok(r,o,b))
 def test_existing_artifact_status_is_validated_and_not_rerun(self):
  with tempfile.TemporaryDirectory() as d:
   o=Path(d);r={'case':'a03','mode':'v3_ptx_scalar'};t=o/'a03.v3_ptx_scalar.timing.1.log';t.write_text('RESULT case=a03 status=AC err=0 time_ms=1 limit_ms=5\n');s,p=m.execute(r,'timing',Path('unused'),o,Path('/missing'),m.time.monotonic()+10,1,True);self.assertEqual((s,p),('existing',t))
 def test_integer_gate_requires_reg_performance_and_tle_allowed(self):
  with tempfile.TemporaryDirectory() as d:
   o=Path(d);reg=o/'a16.reg.timing.1.log';cand=o/'a16.v3_int7.timing.1.log';reg.write_text('RESULT case=a16 status=TLE err=0 time_ms=9 limit_ms=5\n');cand.write_text('RESULT case=a16 status=TLE err=0 time_ms=4 limit_ms=5\n');self.assertTrue(m.valid(reg,'a16'));self.assertLess(m.common.result(cand)[2],m.common.result(reg)[2])
 def test_ptx_gate_source_labels_and_baseline_row(self):
  rows=m.load_rows(m.CONFIG);ptx=[r for r in rows if r['phase']=='ptx'];self.assertEqual({r['case'] for r in ptx if r['mode']=='v2_native32'},{'a01','a03','a26'})
  self.assertTrue(all(r['mode']=='v2_native32' or r['mode'] in m.TARGETS for r in ptx))
if __name__=='__main__':unittest.main()

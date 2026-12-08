"""CPU-only synthetic tests for R6 stop policy and result parsing."""
import importlib.util
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import r6_bench as r6
import integration_bench as integration

class ExecutionTests(unittest.TestCase):
    def test_pair_shell_baseline_tle_continues_candidate_tle_stops_before_trace(self):
        import os, subprocess
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); exe=root/"fake"
            exe.write_text('#!/bin/sh\necho "RESULT case=a01 status=TLE err=0 time_ms=4 limit_ms=5 workspace_mib=2"\necho "PP_GEMM path=testmode"\n')
            exe.chmod(0o755)
            cmd=["bash","-c",integration.PAIR,"_",str(exe),str(exe),"base","candidate",str(root/"a01.case"),"1"]
            p=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,"PP_GEMM_MODE":"base"})
            self.assertIn("@@RUN TIMING new",p.stdout)
            self.assertIn("@@PAIR_STOP candidate_timing_TLE_exit_0",p.stdout)
            self.assertNotIn("@@RUN TRACE",p.stdout)
            self.assertIn("RESULT case=a01 status=TLE",p.stdout)

    def test_regression_attempts_all_32_and_preserves_partial_tle(self):
        import json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cases=root/"cases";cases.mkdir()
            for i in range(1,33):(cases/f"a{i:02d}.case").write_text("synthetic\n")
            base=root/"base";new=root/"new";base.write_text("b");new.write_text("n")
            out=root/"out"
            def fake_run(cmd,log,timeout=None,cwd=None):
                case=Path(cmd[-1]).stem
                status="TLE" if case=="a01" else "AC"
                log.parent.mkdir(parents=True,exist_ok=True)
                log.write_text(f"RESULT case={case} status={status} err=0 time_ms=4 limit_ms=5 workspace_mib=2\n")
                log.with_suffix(log.suffix+".exit").write_text("0\n")
                return 0
            argv=["r6_bench.py","--stage","regression","--baseline",str(base),"--candidate",str(new),"--candidate-sha","synthetic","--case-dir",str(cases),"--out",str(out)]
            with patch.object(r6,"run",side_effect=fake_run),patch.object(sys,"argv",argv):
                self.assertEqual(r6.main(),0)
            rows=list(csv.DictReader((out/"regression.csv").open()))
            summary=json.loads((out/"regression.json").read_text())
            self.assertEqual(len(rows),32);self.assertEqual(rows[0]["status"],"TLE")
            self.assertEqual(summary["rows"],32);self.assertFalse(summary["complete_32_ac"])
            self.assertTrue((out/"regression/a32.log").is_file())

    def test_candidate_wa_tle_fallback_exit_and_invalid_stop_but_baseline_tle_does_not(self):
        base={"new":{"status":"AC","trace_status":"AC","trace_exit":0},"valid":True,"exit":0}
        self.assertEqual(r6.candidate_stop_reason(base),"")
        for status in ("WA","TLE"):
            row={**base,"new":{**base["new"],"status":status}}
            self.assertEqual(r6.candidate_stop_reason(row),"candidate-"+status)
        self.assertEqual(r6.candidate_stop_reason({**base,"guard_fallback":True}),"fallback/path-guard")
        self.assertEqual(r6.candidate_stop_reason({**base,"exit":124}),"candidate-exit")
        self.assertEqual(r6.candidate_stop_reason({**base,"new":{**base["new"],"trace_status":"TLE"}}),"trace-TLE")
        self.assertEqual(r6.candidate_stop_reason({**base,"new":{}}),"missing/invalid candidate result")
        # Baseline TLE is intentionally excluded from candidate stop decision.
        self.assertEqual(r6.candidate_stop_reason({**base,"base":{"status":"TLE"}}),"")

    def test_parse_pair_preserves_trace_status_and_invalid_partial_rejected(self):
        block="@@RUN {kind} {label}\nRESULT case=a01 status={status} err=0 time_ms=1 limit_ms=5 workspace_mib=2\nPP_GEMM path={path}\n@@EXIT 0\n"
        good="".join(block.format(kind=k,label=l,status=("TLE" if k=="TRACE" and l=="new" else "AC"),path=("base" if l=="base" else "candidate")) for k in ("TIMING","TRACE") for l in ("base","new"))
        b,n,numeric,trace=integration.parse_pair(good)
        self.assertTrue(numeric and trace);self.assertEqual(n["trace_status"],"TLE")
        self.assertEqual(n["trace_exit"],0)
        with self.assertRaises(ValueError):integration.parse_pair(good.rsplit("@@RUN",1)[0])

    def test_quota_text_detected(self):
        for text in r6.QUOTA:self.assertTrue(r6.quota_output("SLURM: "+text.upper()))
        self.assertFalse(r6.quota_output("ordinary compiler failure"))

    def test_independent_regression_spec_is_32_cases_and_no_stop_filter(self):
        source=(ROOT/"scripts/r6_bench.py").read_text()
        self.assertIn("for i in range(1,33)",source)
        self.assertIn('PP_GEMM_MODE=r6_keep',source)
        self.assertIn('log=out/"regression"/(c+".log")',source)
        self.assertNotIn('if not selected(c,"r6_keep"):continue',source)

    def test_stage_outputs_require_unique_directories_and_protect_partial(self):
        source=(ROOT/"scripts/r6_bench.py").read_text()
        self.assertIn('out.mkdir(parents=True,exist_ok=False)',source)
        self.assertIn('dest.mkdir(parents=True,exist_ok=False)',source)
        self.assertIn('(out/"pairs.json").write_text(json.dumps(rows,indent=2)',source)

    def test_profiler_runs_only_after_trace_gate_and_ac_trace(self):
        source=(ROOT/"scripts/r6_bench.py").read_text()
        gate=source.index('if rc==0 and paths and all(re.fullmatch(pat,x) for x in paths) and len(found)==1 and found[0][1] == "AC":')
        profile=source.index('if not profile(c,mode,kernel,k): break',gate)
        self.assertLess(gate,profile)
        self.assertIn('"trace-"+found[0][1]',source)

    def test_profile_capture_tle_rc_zero_with_report_stops_before_next_profiler(self):
        import json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cases=root/"cases";cases.mkdir()
            for case in ("a04","a08","a09","a17","a21","a22","a28","a29"):
                (cases/(case+".case")).write_text("synthetic\n")
            base=root/"base";new=root/"new";base.write_text("b");new.write_text("n")
            out=root/"out";calls=[]
            def fake_run(cmd,log,timeout=None,cwd=None):
                calls.append((list(cmd),Path(log)))
                Path(log).parent.mkdir(parents=True,exist_ok=True)
                joined=" ".join(cmd)
                mode=next((x.split("=",1)[1] for x in cmd if x.startswith("PP_GEMM_MODE=")),"r5_workspace")
                case=next((x.split("/")[-1].removesuffix(".case") for x in cmd if x.endswith(".case")),"a17")
                status="TLE" if "nsys" in cmd else "AC"
                text=f"RESULT case={case} status={status} err=0 time_ms=4 limit_ms=5 workspace_mib=2\nPP_GEMM path={mode}\n"
                if mode=="r6_native":text=text.replace("path=r6_native", "path=r6_native64")
                if mode=="r6_skinny":text=text.replace("path=r6_skinny", "path=gemv_ilp")
                if mode=="r6_split":text=text.replace("path=r6_split", "path=r6_split32")
                if mode=="r6_batch":text=text.replace("path=r6_batch", "path=r6_batch32")
                Path(log).write_text(text)
                if Path(log).name=="build.log":
                    exe=Path(cmd[cmd.index("-o")+1]);exe.write_text("synthetic executable")
                if "nsys" in cmd:Path(log).parent.joinpath("capture.nsys-rep").write_text("synthetic report")
                if "ncu" in cmd:Path(log).parent.joinpath("capture.ncu-rep").write_text("synthetic report")
                Path(log).with_suffix(Path(log).suffix+".exit").write_text("0\n")
                return 0
            (root/"gemm.cu").write_text('extern "C" int pp_gemm(const pp_gemm_desc* desc,const void* A,const void* B,void* C,cudaStream_t st) {\n}\n')
            argv=["r6_bench.py","--stage","profile","--baseline",str(base),"--candidate",str(new),"--candidate-sha","synthetic","--case-dir",str(cases),"--out",str(out),"--case","a17"]
            with patch.object(r6,"run",side_effect=fake_run),patch.object(sys,"argv",argv):
                self.assertEqual(r6.main(),0)
            states=json.loads((out.parent/"stopped_modes.json").read_text())
            self.assertEqual(states["r5_workspace"]["reason"],"capture-TLE")
            status=(out/"profile_status.csv").read_text()
            self.assertIn("capture-TLE",status)
            profiler=[cmd for cmd,_ in calls if any(x in ("nsys","ncu") for x in cmd)]
            same_mode=[cmd for cmd in profiler if "PP_GEMM_MODE=r6_addr" in cmd]
            self.assertEqual(len(same_mode),1)
            self.assertIn("nsys",same_mode[0])
            self.assertFalse(any("ncu" in cmd for cmd in same_mode),"TLE capture must stop before NCU")
            self.assertTrue(any("r6_addr" in str(log) for _,log in calls),"next mode should continue after r5_workspace stops")

    def test_profile_failure_does_not_break_outer_mode_iteration(self):
        source=(ROOT/"scripts/r6_bench.py").read_text()
        loop=source[source.index('elif stage=="profile":'):source.index('elif stage=="regression":')]
        self.assertIn("if not selected(c,mode):continue",loop)
        self.assertIn("if not profile(c,mode,kernel,k): break",loop)
        self.assertNotIn("if mode in stopped: break",loop)
        self.assertIn("if stopped_mode(mode):break",source[source.index('elif stage=="stability":'):source.index('elif stage=="profile":')])

    def test_stability_tle_stops_remaining_repeats_and_later_same_mode_case(self):
        import json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cases=root/"cases";cases.mkdir()
            for case in ("a04","a14","a17"):(cases/(case+".case")).write_text("synthetic\n")
            base=root/"base";new=root/"new";base.write_text("b");new.write_text("n")
            out=root/"out";calls=[]
            def fake_run(cmd,log,timeout=None,cwd=None):
                calls.append(str(log));Path(log).parent.mkdir(parents=True,exist_ok=True)
                case="a14" if "a14" in str(log) else "a04"
                mode="r5_workspace" if "r5_workspace" in str(log) else "r5_native" if "r5_native" in str(log) else "r6_native64"
                Path(log).write_text(f"@@RUN TIMING new\nRESULT case={case} status=TLE err=0 time_ms=4 limit_ms=5 workspace_mib=2\nPP_GEMM path={mode}\n@@EXIT 0\n@@PAIR_STOP candidate_timing_TLE_exit_0\n")
                return 0
            argv=["r6_bench.py","--stage","stability","--baseline",str(base),"--candidate",str(new),"--candidate-sha","synthetic","--case-dir",str(cases),"--out",str(out),"--repeat","3"]
            with patch.object(r6,"run",side_effect=fake_run),patch.object(sys,"argv",argv):
                self.assertEqual(r6.main(),0)
            self.assertEqual(len(calls),3)
            ws=[x for x in calls if "r5_workspace" in x]
            self.assertEqual(len(ws),1)
            self.assertIn("a14/r5_workspace/1/pair1.log",ws[0])
            self.assertNotIn("a17/r5_workspace", " ".join(calls))
            self.assertEqual(json.loads((out.parent/"stopped_modes.json").read_text())["r5_workspace"]["reason"],"candidate-TLE")

    def test_integration_parser_baseline_tle_keeps_numeric_data_but_not_ac(self):
        block="@@RUN {kind} {label}\nRESULT case=a01 status={status} err=0 time_ms=1 limit_ms=5 workspace_mib=2\nPP_GEMM path={path}\n@@EXIT 0\n"
        fixture="".join(block.format(kind=k,label=l,status=("TLE" if l=="base" and k=="TIMING" else "AC"),path=l) for k in ("TIMING","TRACE") for l in ("base","new"))
        b,n,num,tr=integration.parse_pair(fixture)
        self.assertTrue(num and tr);self.assertEqual(b["status"],"TLE");self.assertEqual(n["status"],"AC")
        self.assertFalse(r6.summarize([{"valid":True,"base":b,"new":n}])["all_ac"])

if __name__=="__main__":unittest.main()

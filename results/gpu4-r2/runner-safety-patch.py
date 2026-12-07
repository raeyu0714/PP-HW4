from pathlib import Path
r=Path.home()/'hw4-r2-f414999/runner/scripts'
p=r/'integration_bench.py';s=p.read_text();needle='            (out/"pairs.json").write_text(json.dumps(rows,indent=2)+"\\n")\n';add='''            text=log.read_text(errors="replace").lower()
            if any(x in text for x in ("qosmax", "job violates accounting", "quota exceeded", "disk quota")):
                print("STOP quota restriction; raw pair preserved", file=sys.stderr, flush=True)
                return 42
            if not row.get("valid") or any(row.get(k,{}).get("status") != "AC" for k in ("base","new")):
                print("STOP failed, fallback, TLE or WA pair; raw pair preserved", file=sys.stderr, flush=True)
                return 1
''';assert s.count(needle)==1;s=s.replace(needle,needle+add);p.write_text(s)
p=r/'r2_bench.py';s=p.read_text();needle='            rows.append(row);write_rows(out/"screen_repeat.csv",rows)\n';add='''            if rc==42 or (improved and rc2==42):
                print("STOP quota restriction",file=sys.stderr,flush=True);return 42
''';assert s.count(needle)==1;s=s.replace(needle,needle+add)
needle='            write_rows(out/"profile_status.csv",status)\n';add='''            text=(d/"capture.log").read_text(errors="replace").lower()
            if any(x in text for x in ("qosmax","job violates accounting","quota exceeded","disk quota")):
                print("STOP quota restriction during profile",file=sys.stderr,flush=True);sys.exit(42)
''';assert s.count(needle)==1;s=s.replace(needle,needle+add);p.write_text(s)
print('test-runner only: stop immediately on failure or quota; no kernel edits')

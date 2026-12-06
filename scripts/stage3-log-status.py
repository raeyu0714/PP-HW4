#!/usr/bin/env python3
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(errors="replace")
case = Path(sys.argv[2]).stem
match = re.search(r"^RESULT\s+(.+)$", text, re.M)
if not match:
    print("UNKNOWN")
    raise SystemExit(0)
fields = dict(part.split("=", 1) for part in match.group(1).split() if "=" in part)
print(fields.get("status", "UNKNOWN") if fields.get("case") == case else "MISMATCH")

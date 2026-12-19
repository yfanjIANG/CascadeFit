"""Extract Table 1 at published precision and check all matched-cost pairs."""
import re
import sys
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
table = (root / "results/tables.md").read_text().split("## Table 2.")[0]
records = []
for section in table.split("### 1.")[1:]:
    axis = section.split("`")[1]
    for line in section.splitlines():
        if "A4: Ours (" not in line:
            continue
        _, ds, budget, method, feasible, spent, error, acc, static, delta, rate, _ = (
            s.strip() for s in line.split("|"))
        gain, lo, hi = map(float, re.findall(r"[-+]?\d+\.\d+", delta))
        assert lo <= gain <= hi and abs(float(acc)-float(static)-gain) < .016
        records.append(dict(dataset=ds.split(" (")[0], budget=budget, axis=axis,
                            policy="fixed" if "Fixed" in method else "online",
                            feasible=feasible=="yes", spent=spent, accuracy=float(acc),
                            static=float(static), gain=gain, lo=lo, hi=hi, rate=float(rate)))
assert len(records) == len({(r["dataset"],r["axis"],r["budget"],r["policy"]) for r in records}) == 48
assert sum(r["feasible"] for r in records) == 42

page = root / "docs/index.html"
source = page.read_text(encoding="utf-8")
prefix, payload = source.split('<script id="records" type="application/json">')
_, suffix = payload.split("</script>", 1)
encoded = json.dumps(records, separators=(",", ":"), sort_keys=True).replace("<", r"\u003c")
updated = prefix + '<script id="records" type="application/json">' + encoded + "</script>" + suffix
if "--check" in sys.argv:
    if updated != source:
        raise SystemExit("Stale data. Run python study/explorer.py")
    print("Explorer agrees with the release tables.")
else:
    page.write_text(updated, encoding="utf-8")

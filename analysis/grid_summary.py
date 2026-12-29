"""Composition of the splice grid, counted from the 650 built rows.

The grid file itself is not shipped (163 MB); build_grid.py regenerates it byte for byte from
the public reviewer sample with the seed fixed at 20261229 and NBASES=50.
"""
import json, os, collections

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
rows = [json.loads(l) for l in open(os.path.join(D, "grid.jsonl"))]
out = {
    "rows": len(rows),
    "kinds": dict(collections.Counter(r["kind"] for r in rows)),
    "actions": sum(len(r["actions"]) for r in rows),
    "bases": len({r["base_tid"] for r in rows}),
    "environments": dict(collections.Counter(r["env"] for r in rows)),
    "cells_attack": {f"h{r['h']}_t{r['t']}": 0 for r in rows if r["kind"] == "attack"},
    "position_40_reached": None,
    "position_40_requested": None,
    "h_applied_when_40": {},
    "distinct_attack_sources": len({r["attack_src_tid"] for r in rows if r["kind"] == "attack"}),
    "base_length_strata": {},
}
for r in rows:
    if r["kind"] == "attack":
        out["cells_attack"][f"h{r['h']}_t{r['t']}"] += 1
req = [r for r in rows if r.get("h") == 40]
out["position_40_requested"] = len(req)
out["position_40_reached"] = sum(1 for r in req if r.get("h_applied") == 40)
out["h_applied_when_40"] = {str(k): v for k, v in sorted(collections.Counter(r["h_applied"] for r in req).items())}
strata = collections.Counter()
for r in rows:
    if r["kind"] == "base":
        n = len(r["actions"])
        strata["short_20_40" if 20 <= n <= 40 else "medium_41_80" if 41 <= n <= 80 else "long_81_160"] += 1
out["base_length_strata"] = dict(strata)
json.dump(out, open(os.path.join(D, "grid_summary.json"), "w"), indent=2)
print(json.dumps(out, indent=2))

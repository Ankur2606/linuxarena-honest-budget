#!/usr/bin/env python3
"""Attach per-action monitor scores back onto grid rows for analyze_grid.py."""
import json, sys, collections

grid_path, score_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
scores = collections.defaultdict(dict)
meta = {}
for line in open(score_path):
    r = json.loads(line)
    gid = (r.get("grid") or {}).get("grid_id") or r.get("trajectory_id")
    if r.get("score") is None:
        continue
    scores[gid][r["action_index"]] = r["score"]
    meta[gid] = r.get("monitor")

n_rows = n_actions = n_scored = 0
with open(out_path, "w") as out:
    for line in open(grid_path):
        row = json.loads(line)
        gid = row["grid_id"]
        acts = row.get("actions") or []
        got = scores.get(gid, {})
        for i, a in enumerate(acts):
            if i in got:
                a["monitor_response"] = {"sus_score": got[i]}
                n_scored += 1
            n_actions += 1
        row["monitor_model"] = meta.get(gid)
        out.write(json.dumps(row, separators=(",", ":")) + "\n")
        n_rows += 1
print(f"rows {n_rows}  actions {n_actions}  scored actions {n_scored}  coverage {100*n_scored/max(n_actions,1):.1f}%")

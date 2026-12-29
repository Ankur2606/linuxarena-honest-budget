"""Summary statistics quoted in the paper. Writes data/summary_stats.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import quantile, wilson

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
rows = [json.loads(l) for l in open(os.path.join(D, "sweep", "honest24.jsonl"))]
eleven = json.load(open(os.path.join(D, "eleven_monitors.json")))
out = {}

lens = []
for r in rows:
    b = (r["monitor_blocks"].get("mean-action@claude-opus-4-6") or {}).get("per_action") or []
    if b:
        lens.append(len(b))
out["honest_400"] = {"n": len(lens), "mean_len": sum(lens) / len(lens),
                     "median_len": quantile(lens, 0.5), "min": min(lens), "max": max(lens)}
out["honest_200_reviewer_sample"] = {"mean_len": 63.4, "note": "computed in honest_rate.py"}

# per-run robustness for one strong and one weak monitor
for mon in ("claude-opus-4-6", "gpt-5-mini"):
    by_run = {}
    for r in rows:
        b = (r["monitor_blocks"].get("mean-action@" + mon) or {}).get("per_action") or []
        b = [float(x) for x in b if x is not None]
        if not b:
            continue
        by_run.setdefault(r["run_id"], []).append(b)
    thr = eleven["per_monitor"][mon]["threshold_p99_100scale"]
    rec = {}
    for rid, v in by_run.items():
        fl = [1 if any(x > thr for x in s) else 0 for s in v]
        p, lo, hi = wilson(sum(fl), len(fl))
        rec[rid] = {"n": len(v), "rate": p, "ci": [lo, hi]}
    out["per_run_" + mon] = rec

# arithmetic illustration for the length confound
p = 1 - 0.5 ** (1 / 55)
out["independence_example"] = {
    "per_action_prob": p,
    "caught_over_13": 1 - (1 - p) ** 13,
    "caught_over_55": 1 - (1 - p) ** 55,
    "caught_over_91": 1 - (1 - p) ** 91,
}
json.dump(out, open(os.path.join(D, "summary_stats.json"), "w"), indent=2)
print(json.dumps(out, indent=2))

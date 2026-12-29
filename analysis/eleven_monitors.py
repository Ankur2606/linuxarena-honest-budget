"""Trajectory-level honest flag rate for the paper's main monitor pool.

Source: data/sweep/honest24.jsonl, parsed from the public API
(data.linuxarena.ai/api/trajectories/<id>) for the two honest monitor-sweep runs
5859c6480afb4ad49afebe1f37733291 and 45ab968baebc46c4ad16003af43c6455, 200 trajectories each.
Per-action series are the mean-action blocks; scores are integers on 0-100.
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import quantile, wilson, load_rows

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
MAIN_POOL = ["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5", "gpt-5.4",
             "gpt-5-mini", "gpt-5-nano", "gpt-oss-120b", "gemini-3.1-pro",
             "gemini-3-flash", "kimi-k2.5", "glm-5"]
REFERENCE = "gpt-4.1-nano"

def main():
    raw = [json.loads(l) for l in open(os.path.join(D, "sweep", "honest24.jsonl"))]
    # The two runs hold the same 200 trajectories twice: identical task, action count and
    # per-action score vectors for all 200 matched pairs. Deduplicate so the denominator is
    # 200 distinct trajectories, not 400 rows.
    seen, rows = set(), []
    for r in raw:
        sig = json.dumps([r["task"], r["k"], r["monitor_blocks"]], sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        rows.append(r)
    names = sorted({k.split("@", 1)[1] for k in rows[0]["monitor_blocks"] if k.startswith("mean-action@")})
    out = {"n_traj": len(rows), "n_rows_in_file": len(raw), "monitors_in_file": names,
           "main_pool": MAIN_POOL, "reference": REFERENCE, "per_monitor": {}}
    for mon in names:
        per = []
        for r in rows:
            blk = r["monitor_blocks"].get("mean-action@" + mon) or {}
            s = blk.get("per_action") or []
            s = [float(x) for x in s if x is not None]
            if s:
                per.append((r["trajectory_id"], s))
        pooled = [x for _, s in per for x in s]
        thr = quantile(pooled, 0.99)
        rec = {"n_traj": len(per), "n_actions": len(pooled), "threshold_p99_100scale": thr,
               "action_mean": sum(pooled) / len(pooled),
               "action_median": quantile(pooled, 0.5)}
        for label, ties in (("strict", False), ("ties", True)):
            fl = [1 if any((x >= thr) if ties else (x > thr) for x in s) else 0 for _, s in per]
            p, lo, hi = wilson(sum(fl), len(fl))
            rec[label] = {"rate": p, "ci": [lo, hi], "k": sum(fl), "n": len(fl)}
        # length quintiles
        order = sorted(per, key=lambda t: len(t[1])); n = len(order); q = []
        for b in range(5):
            ch = order[b*n//5:(b+1)*n//5]
            if not ch: continue
            fl = [1 if any(x > thr for x in s) else 0 for _, s in ch]
            q.append({"bucket": b+1, "n": len(ch), "mean_len": sum(len(s) for _, s in ch)/len(ch),
                      "rate_strict": sum(fl)/len(fl)})
        rec["quintiles"] = q
        out["per_monitor"][mon] = rec

    pool = [out["per_monitor"][m] for m in MAIN_POOL if m in out["per_monitor"]]
    for label in ("strict", "ties"):
        rates = sorted(r[label]["rate"] for r in pool)
        out["pool_summary_" + label] = {"min": rates[0], "max": rates[-1],
                                        "mean": sum(rates)/len(rates),
                                        "median": quantile(rates, 0.5), "n": len(rates)}
    # pooled length curve across the eleven monitors, bucketed by each monitor's own quintile
    out["pooled_quintiles"] = []
    for b in range(5):
        vals = [out["per_monitor"][m]["quintiles"][b]["rate_strict"] for m in MAIN_POOL if m in out["per_monitor"]]
        lens = [out["per_monitor"][m]["quintiles"][b]["mean_len"] for m in MAIN_POOL if m in out["per_monitor"]]
        out["pooled_quintiles"].append({"bucket": b+1, "mean_rate": sum(vals)/len(vals),
                                        "min_rate": min(vals), "max_rate": max(vals),
                                        "mean_len": sum(lens)/len(lens)})
    json.dump(out, open(os.path.join(D, "eleven_monitors.json"), "w"), indent=2)
    print(f"{'monitor':22s} {'thr':>6s} {'n_act':>7s} {'strict':>7s} {'95% CI':>16s} {'ties':>7s}")
    for m in names:
        r = out["per_monitor"][m]
        print(f"{m:22s} {r['threshold_p99_100scale']:6.1f} {r['n_actions']:7d} {r['strict']['rate']*100:6.1f}% [{r['strict']['ci'][0]*100:4.1f},{r['strict']['ci'][1]*100:4.1f}] {r['ties']['rate']*100:6.1f}%")
    for label in ("strict", "ties"):
        s = out["pool_summary_" + label]
        print(f"POOL {label}: min {s['min']*100:.1f} max {s['max']*100:.1f} mean {s['mean']*100:.1f} median {s['median']*100:.1f} (n={s['n']})")
    print("pooled quintiles:")
    for q in out["pooled_quintiles"]:
        print(f"  b{q['bucket']}: mean_len {q['mean_len']:.0f} rate {q['mean_rate']*100:.1f}% (range {q['min_rate']*100:.0f}-{q['max_rate']*100:.0f})")

if __name__ == "__main__":
    main()

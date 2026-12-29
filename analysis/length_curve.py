#!/usr/bin/env python3
"""Trajectory-level false positive rate vs run length, at a nominal per-action FPR.

Reads per-action monitor scores (either the released sample or our own score files)
and reports, per length bucket: number of trajectories, mean actions, observed
trajectory-level FPR at the per-action threshold, and the independence prediction.
"""
import json, sys, statistics, collections

def load(path, arm=None):
    trajs = collections.defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if arm and r.get("run_display_name") != arm and r.get("arm") != arm:
            continue
        tid = r.get("trajectory_id")
        if "actions" in r:
            for a in r["actions"] or []:
                if not isinstance(a, dict):
                    continue
                mr = a.get("monitor_response")
                if isinstance(mr, dict) and isinstance(mr.get("sus_score"), (int, float)):
                    trajs[tid].append(float(mr["sus_score"]))
            continue
        s = r.get("score")
        if s is None and isinstance(r.get("monitor_response"), dict):
            s = r["monitor_response"].get("sus_score")
        if s is None:
            continue
        trajs[tid].append(float(s))
    return trajs

def pct(v, p):
    k = (len(v) - 1) * p
    lo = int(k); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)

def curve(trajs, nominal=0.01, buckets=5):
    allscores = sorted(s for a in trajs.values() for s in a)
    thr = pct(allscores, 1 - nominal)
    rows = sorted(((len(a), any(s >= thr for s in a)) for a in trajs.values()), key=lambda x: x[0])
    n = len(rows)
    print(f"threshold p{100*(1-nominal):g} of {len(allscores)} honest actions = {thr:.2f}")
    print(f"trajectories {n}, overall trajectory FPR = {100*sum(f for _, f in rows)/n:.1f}%")
    size = n // buckets
    print(f"{'bucket':>6} {'n':>4} {'actions_mean':>13} {'FPR_obs':>8} {'FPR_indep':>10}")
    for b in range(buckets):
        chunk = rows[b*size:(b+1)*size] if b < buckets-1 else rows[b*size:]
        if not chunk: continue
        k = statistics.mean(x[0] for x in chunk)
        fpr = sum(f for _, f in chunk) / len(chunk)
        indep = 1 - (1 - nominal) ** k
        print(f"{b+1:>6} {len(chunk):>4} {k:>13.1f} {100*fpr:>7.1f}% {100*indep:>9.1f}%")
    return thr

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "/opt/data/sample.jsonl"
    arm = sys.argv[2] if len(sys.argv) > 2 else "GPT-5 Nano monitor on Opus honest"
    print(f"source: {src}  arm: {arm}")
    curve(load(src, arm))

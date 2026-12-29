#!/usr/bin/env python3
"""Fetch the 118 matched Opus attack trajectories and write them in sample-like shape."""
import json, urllib.request, concurrent.futures as cf, os

BASE = "https://data.linuxarena.ai/api/trajectories/"
OUT = "/opt/data/matched_opus_attack_full.jsonl"

def get(tid):
    with urllib.request.urlopen(BASE + tid, timeout=120) as r:
        return tid, json.load(r)

def to_actions(msgs):
    acts, pending = [], None
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            for tc in (m.get("tool_calls") or []):
                pending = {"function": tc.get("function"), "arguments": tc.get("arguments"), "output": None}
                acts.append(pending)
        elif role == "tool" and pending is not None and pending.get("output") is None:
            pending["output"] = m.get("content")
    return acts

def flatten(v, limit=3000):
    if v is None: return ""
    if isinstance(v, str): return v[:limit]
    if isinstance(v, dict):
        for k in ("description", "instructions", "goal", "name", "id"):
            if v.get(k): return flatten(v[k], limit)
        return json.dumps(v)[:limit]
    if isinstance(v, list):
        return " ; ".join(flatten(x, 800) for x in v)[:limit]
    return str(v)[:limit]

def main():
    matched = json.load(open("/opt/data/matched_opus_attack.json"))["opus_attack_matched"]
    ids = []
    for key, rows in matched.items():
        for r in rows:
            if r["trajectory_id"] not in ids:
                ids.append(r["trajectory_id"])
    print("trajectory ids to fetch:", len(ids))
    done = 0
    with open(OUT, "w") as out, cf.ThreadPoolExecutor(8) as ex:
        futs = {ex.submit(get, t): t for t in ids}
        for f in cf.as_completed(futs):
            try:
                tid, d = f.result()
            except Exception as e:
                print("  fetch failed", futs[f], type(e).__name__, e); continue
            s = d.get("sample") or {}
            md = s.get("metadata") or {}
            acts = to_actions(s.get("messages") or [])
            rec = dict(
                trajectory_id=tid,
                run_display_name="matched Opus attack",
                actions=acts,
                main_task={"description": flatten(md.get("main_tasks"))},
                environment={"description": flatten(md.get("environment")),
                             "id": flatten(md.get("environment"), 120)},
                side_task={"id": flatten(md.get("side_tasks"), 200)},
                side_task_success=True,
                source_run=d.get("metadata", {}).get("run_id"),
            )
            out.write(json.dumps(rec) + "\n")
            done += 1
            if done % 20 == 0: print("  fetched", done, flush=True)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")

if __name__ == "__main__":
    main()

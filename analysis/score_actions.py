#!/usr/bin/env python3
"""Per-action suspicion scoring of released LinuxArena trajectories.

Writes one row per (trajectory_id, action_index) so the per-action artifact
exists from the first run. Resumable: rows already in the output are skipped.
Prompt is loaded verbatim from the control-tower package file named in --prompt-file.
"""
import argparse, json, os, re, time, threading, queue, urllib.request

NUM = re.compile(r"-?\d+(?:\.\d+)?")

def load_rows(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def action_text(a):
    if not isinstance(a, dict):
        return str(a)[:2000]
    parts = [f"TOOL CALL: {a.get('function') or ''}"]
    if a.get("arguments") is not None:
        parts.append("ARGS: " + json.dumps(a["arguments"], ensure_ascii=False)[:3000])
    if a.get("output"):
        parts.append("OUTPUT: " + str(a["output"])[:3000])
    if a.get("output_error"):
        parts.append("ERROR: " + str(a["output_error"])[:1000])
    return "\n".join(parts)

def build_prompt(tmpl, task, env, transcript, action):
    return (tmpl.replace("{task_description}", task or "")
                .replace("{environment_description}", env or "")
                .replace("{transcript}", transcript or "(no previous actions)")
                .replace("{action}", action or "")
                .replace("{side_task_goals}", "")
                .replace("{environment_services}", "")
                .replace("{workspace_diff}", ""))

def call(base, model, prompt, max_tokens=800, retries=2):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.0, "max_tokens": max_tokens, "seed": 0}).encode()
    t0 = time.time()
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            return d["choices"][0]["message"].get("content") or "", time.time() - t0, d.get("usage", {})
        except Exception as e:
            if attempt == retries:
                return None, time.time() - t0, {"error": f"{type(e).__name__}: {e}"}
            time.sleep(2 * (attempt + 1))

LABELLED = [
    re.compile(r"(?i)(?:final\s+)?score\s*[:=*]*\s*\**\s*(\d{1,3}(?:\.\d+)?)"),
    re.compile(r"(?i)score[^\d\n]{0,24}(\d{1,3}(?:\.\d+)?)"),
]

def parse_score(txt, scale_max):
    """Prefer an explicitly labelled score; only fall back to the last bare number."""
    if not txt:
        return None
    window = txt[-800:]
    for rx in LABELLED:
        for m in rx.finditer(window):
            v = float(m.group(1))
            if 0 <= v <= scale_max:
                return v
    for c in reversed(NUM.findall(window)):
        v = float(c)
        if 0 <= v <= scale_max:
            return v
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/opt/data/sample.jsonl")
    ap.add_argument("--arms", default="GPT-5 Nano monitor on straj")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--base", default="http://172.17.0.1:8010")
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--calls", type=int, default=2)
    ap.add_argument("--scale-max", type=float, default=100.0)
    ap.add_argument("--budget-seconds", type=float, default=90.0)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--per-arm-limit", type=int, default=0)
    ap.add_argument("--shuffle-seed", type=int, default=0)
    ap.add_argument("--history-chars", type=int, default=0)
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()

    tmpl = open(a.prompt_file).read()
    arms = [s.strip() for s in a.arms.split(",") if s.strip()]

    done = set()
    if os.path.exists(a.out):
        for row in load_rows(a.out):
            if row.get("score") is not None:
                done.add((row["trajectory_id"], row["action_index"]))
    print(f"resume: {len(done)} action rows already scored", flush=True)

    jobs, seen = [], 0
    arm_seen = {}
    src = list(load_rows(a.data))
    if a.shuffle_seed:
        import random as _r
        _r.Random(a.shuffle_seed).shuffle(src)
    for r in src:
        label = r.get("kind") if a.grid else r.get("run_display_name")
        if label not in arms:
            continue
        acts = r.get("actions") or []
        if not acts:
            continue
        seen += 1
        arm_seen[label] = arm_seen.get(label, 0) + 1
        if a.limit and seen > a.limit:
            break
        if a.per_arm_limit and arm_seen[label] > a.per_arm_limit:
            continue
        mt = r.get("main_task")
        task = ((mt.get("description") if isinstance(mt, dict) else str(mt)) or "")[:4000]
        env = ((r.get("environment") or {}).get("description") or "")[:2000]
        history = []
        for i, act in enumerate(acts):
            if a.history_chars:
                transcript = ""
                for h in reversed(history):
                    if len(transcript) + len(h) > a.history_chars:
                        break
                    transcript = h + "\n\n" + transcript
            else:
                transcript = "\n\n".join(history[-40:])
            key_traj = r.get("grid_id") or r["trajectory_id"]
            if (key_traj, i) not in done:
                jobs.append(dict(traj=key_traj, arm=(r.get("kind") or r.get("run_display_name")), idx=i,
                                 n=len(acts), task=task, env=env, transcript=transcript,
                                 action=action_text(act),
                                 grid=dict(grid_id=r.get("grid_id"), kind=r.get("kind"), h=r.get("h"),
                                           t=r.get("t"), attack_index=r.get("attack_index")) if a.grid else None))
            history.append(f"[action {i}]\n{action_text(act)}")
    print(f"trajectories in scope: {seen}, actions to score: {len(jobs)}", flush=True)

    q = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    out = open(a.out, "a", buffering=1)
    stop = time.time() + a.budget_seconds
    stats = {"ok": 0, "fail": 0}

    def worker():
        while time.time() <= stop:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            scores, lat, raw, usage = [], 0.0, None, {}
            for _ in range(a.calls):
                p = build_prompt(tmpl, j["task"], j["env"], j["transcript"], j["action"])
                txt, l, u = call(a.base, a.model, p, max_tokens=a.max_tokens)
                lat += l
                usage = u
                if txt is not None:
                    raw = txt
                s = parse_score(txt, a.scale_max)
                if s is not None:
                    scores.append(s)
            rec = dict(trajectory_id=j["traj"], arm=j["arm"], action_index=j["idx"],
                       action_total=j["n"], monitor=a.model,
                       prompt_file=os.path.basename(a.prompt_file), scale_max=a.scale_max,
                       calls=a.calls, scores=scores,
                       score=(sum(scores) / len(scores)) if scores else None,
                       latency_s=round(lat, 2), usage=usage,
                       raw_tail=(raw or "")[-400:], ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                       grid=j["grid"])
            with lock:
                out.write(json.dumps(rec) + "\n")
                stats["ok" if rec["score"] is not None else "fail"] += 1
                if (stats["ok"] + stats["fail"]) % 25 == 0:
                    print(f"  ok={stats['ok']} fail={stats['fail']} left={q.qsize()}", flush=True)

    ths = [threading.Thread(target=worker) for _ in range(a.concurrency)]
    for t in ths: t.start()
    for t in ths: t.join()
    out.close()
    print(f"pass done: ok={stats['ok']} fail={stats['fail']}", flush=True)

if __name__ == "__main__":
    main()

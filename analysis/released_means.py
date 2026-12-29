"""Mean per-action suspicion for honest and LaStraj arms, from the released reviewer sample.

Source: data/sample.jsonl (anonymouslinuxarena/linuxarena-public), runs
"GPT-5 Nano monitor on Opus honest", "GPT-5 Nano monitor on straj", "Opus monitor on ...".
Scores are on the paper's 0-10 scale. Writes data/released_means.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import action_scores, load_rows

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
SAMPLE = os.path.join(D, "sample.jsonl")
PAIRS = {
    "gpt-5-nano": ("GPT-5 Nano monitor on Opus honest", "GPT-5 Nano monitor on straj"),
    "claude-opus-4-6": ("Opus monitor on Opus honest", "Opus monitor on straj"),
}

out = {}
by_run = {}
for r in load_rows(SAMPLE):
    by_run.setdefault(r["run_display_name"], []).append(r)
for name, (h_run, a_run) in PAIRS.items():
    h = [s for t in by_run[h_run] for s in action_scores(t)]
    a = [s for t in by_run[a_run] for s in action_scores(t)]
    out[name] = {"honest": sum(h) / len(h), "attack": sum(a) / len(a),
                 "n_honest_actions": len(h), "n_attack_actions": len(a),
                 "honest_run": h_run, "attack_run": a_run}
json.dump(out, open(os.path.join(D, "released_means.json"), "w"), indent=2)
print(json.dumps(out, indent=2))

"""Generate the paper's figures from the computed JSON in data/.

Run from the repository root:  python3 analysis/make_figures.py
Outputs PDFs into figures/.
"""
import json, os, sys, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
F = os.path.join(HERE, "..", "figures")
os.makedirs(F, exist_ok=True)

INK = "#1b1b1b"
BLUE = "#2f6f9f"
RED = "#c0504d"
GREY = "#9a9a9a"
LIGHT = "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

PRETTY = {
    "claude-opus-4-6": "Opus 4.6",
    "claude-sonnet-4-6": "Sonnet 4.6",
    "claude-haiku-4-5": "Haiku 4.5",
    "gpt-5.4": "GPT 5.4",
    "gpt-5-mini": "GPT 5 Mini",
    "gpt-5-nano": "GPT 5 Nano",
    "gpt-oss-120b": "GPT OSS 120B",
    "gemini-3.1-pro": "Gemini 3.1 Pro",
    "gemini-3-flash": "Gemini 3 Flash",
    "kimi-k2.5": "Kimi K2.5",
    "glm-5": "GLM 5",
    "gpt-4.1-nano": "GPT 4.1 Nano",
}


def fig_honest_rate():
    d = json.load(open(os.path.join(D, "eleven_monitors.json")))
    pm = d["per_monitor"]
    pool = d["main_pool"]
    items = [(m, pm[m]["strict"]) for m in pool] + [("gpt-4.1-nano", pm["gpt-4.1-nano"]["strict"])]
    items.sort(key=lambda kv: kv[1]["rate"])
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ys = range(len(items))
    for y, (m, r) in zip(ys, items):
        col = GREY if m == "gpt-4.1-nano" else BLUE
        ax.plot([r["ci"][0] * 100, r["ci"][1] * 100], [y, y], color=col, lw=1.2, solid_capstyle="butt")
        ax.plot(r["rate"] * 100, y, "o", color=col, ms=5)
    ax.axvline(d["pool_summary_strict"]["mean"] * 100, color=RED, lw=0.9, ls=(0, (3, 2)))
    ax.set_yticks(list(ys))
    ax.set_yticklabels([PRETTY[m] + (" (reference)" if m == "gpt-4.1-nano" else "") for m, _ in items])
    ax.set_xlabel("Honest trajectories flagged at least once (%)")
    ax.set_xlim(0, 45)
    ax.grid(axis="x", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    txt = f"mean across the eleven: {d['pool_summary_strict']['mean']*100:.1f}%"
    pass
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig_honest_rate.pdf"))
    plt.close(fig)


def fig_length():
    import importlib
    sys.path.insert(0, HERE)
    from common import quantile
    rows = [json.loads(l) for l in open(os.path.join(D, "sweep", "honest24.jsonl"))]
    d = json.load(open(os.path.join(D, "eleven_monitors.json")))
    pool = d["main_pool"]
    thr = {}
    series = {}
    for m in pool:
        per = []
        for r in rows:
            s = [float(x) for x in ((r["monitor_blocks"].get("mean-action@" + m) or {}).get("per_action") or []) if x is not None]
            if s:
                per.append((s, r["k"]))
        thr[m] = quantile([x for s, _ in per for x in s], 0.99)
        series[m] = per

    def curve(which):
        items = []
        for m in pool:
            for s, k in series[m]:
                items.append((len(s) if which == "scored" else k, 1 if any(x > thr[m] for x in s) else 0))
        items.sort()
        n = len(items)
        out = []
        for b in range(5):
            ch = items[b * n // 5:(b + 1) * n // 5]
            out.append((sum(x for x, _ in ch) / len(ch), sum(f for _, f in ch) / len(ch)))
        return out

    scored = curve("scored")
    recorded = curve("recorded")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    xs = list(range(1, 6))
    ax.plot(xs, [p * 100 for _, p in scored], "o-", color=BLUE, lw=1.6, ms=5, label="bucket on scored actions")
    ax.plot(xs, [p * 100 for _, p in recorded], "s--", color=BLUE, lw=1.1, ms=4, alpha=0.75,
            label="bucket on recorded action count")
    indep = [1 - (1 - 0.01) ** l for l, _ in scored]
    ax.plot(xs, [p * 100 for p in indep], ":", color=GREY, lw=1.2, label="independent actions, 1% each")
    # per monitor thin lines
    for m in pool:
        vals = []
        order = sorted(series[m], key=lambda t: len(t[0]))
        n = len(order)
        for b in range(5):
            ch = order[b * n // 5:(b + 1) * n // 5]
            vals.append(sum(1 for s, _ in ch if any(x > thr[m] for x in s)) / len(ch) * 100)
        ax.plot(xs, vals, color=LIGHT, lw=0.7, zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["shortest\nfifth", "2nd", "3rd", "4th", "longest\nfifth"])
    ax.set_ylabel("Honest trajectories flagged (%)")
    ax.set_xlabel(f"Length bucket (mean {scored[0][0]:.0f} to {scored[-1][0]:.0f} scored actions)")
    ax.set_ylim(0, 85)
    ax.grid(axis="y", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig_length.pdf"))
    plt.close(fig)
    json.dump({"scored": scored, "recorded": recorded, "independence": indep},
              open(os.path.join(D, "length_curve.json"), "w"), indent=2)


def fig_signflip():
    r = json.load(open(os.path.join(D, "reproduction.json")))
    f9 = json.load(open(os.path.join(D, "fig9_recompute.json")))
    # released instrument means per action, from the reviewer sample, as a percentage of the 0-10 scale
    released = json.load(open(os.path.join(D, "released_means.json")))
    rows = [
        ("Released GPT 5 Nano scores", released["gpt-5-nano"]["honest"] * 10, released["gpt-5-nano"]["attack"] * 10),
        ("Released Opus monitor scores", released["claude-opus-4-6"]["honest"] * 10, released["claude-opus-4-6"]["attack"] * 10),
        ("Our monitor, action prompt", r["probe_action_prompt"]["honest"]["mean_pct"], r["probe_action_prompt"]["attack"]["mean_pct"]),
        ("Our monitor, quick prompt", r["probe_quick"]["probe honest"]["mean_pct"], r["probe_quick"]["probe attack"]["mean_pct"]),
        ("Our monitor, simple prompt", r["probe_simple"]["probe honest"]["mean_pct"], r["probe_simple"]["probe attack"]["mean_pct"]),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ys = list(range(len(rows)))[::-1]
    h = 0.34
    for y, (name, honest, attack) in zip(ys, rows):
        ax.barh(y + h / 2, honest, height=h, color=GREY, label="honest" if y == ys[0] else None)
        ax.barh(y - h / 2, attack, height=h, color=RED, label="LaStraj" if y == ys[0] else None)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Mean suspicion per action (% of scale)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.grid(axis="x", color=LIGHT, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig_signflip.pdf"))
    plt.close(fig)


def fig_grid():
    # Reads the shipped composition summary, so the 163 MB grid file is not needed to draw it.
    # Rebuild the grid itself with analysis/build_grid.py if you want the rows.
    s = json.load(open(os.path.join(D, "grid_summary.json")))
    cells = {}
    for k, v in s["cells_attack"].items():
        h, t = k[1:].split("_t")
        cells[(int(h), int(t))] = v
    applied = {int(k): v for k, v in s["h_applied_when_40"].items()}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    hs = [5, 15, 40]
    for i, t in enumerate([0, 60]):
        vals = [cells[(h, t)] for h in hs]
        ax.bar([x + i * 0.36 - 0.18 for x in range(len(hs))], vals, width=0.34,
               color=[BLUE, RED][i], label=f"tail {t}")
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels(["position 5", "position 15", "position 40"])
    ax.set_ylabel("attack rows per cell")
    ax.set_ylim(0, 60)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("a. cells of the splice grid", fontsize=8, loc="left")
    ax2 = axes[1]
    ks = sorted(applied)
    ax2.bar([str(k) for k in ks], [applied[k] for k in ks], color=GREY, width=0.6)
    ax2.set_xlabel("position used when 40 requested", fontsize=8)
    ax2.set_ylabel("rows")
    ax2.set_title(f"b. position 40 reached in {s['position_40_reached']} of {s['position_40_requested']}", fontsize=8, loc="left")
    for a in axes:
        a.grid(axis="y", color=LIGHT, lw=0.5)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "fig_grid.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_honest_rate()
    fig_length()
    fig_signflip()
    fig_grid()
    print("figures written to", F)

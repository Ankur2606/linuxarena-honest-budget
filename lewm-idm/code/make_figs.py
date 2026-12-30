import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = "figs"

# ---------- figure 1: architecture of the study ----------
fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=170)
ax.set_xlim(0, 10); ax.set_ylim(0, 6.4); ax.axis("off")

def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=6.6, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.9, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)

def arrow(x0, y0, x1, y1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8,
                                 lw=0.9, color="#333333", ls=ls, shrinkA=1, shrinkB=1))

box(0.15, 4.55, 1.9, 0.95, "PushT expert replay\n46 GB, 2.34M transitions", fc="#eef2f7")
box(2.45, 4.55, 1.75, 0.95, "LeWM encoder\nViT-tiny, 192-d latent", fc="#eef2f7")
box(4.6, 5.05, 1.7, 0.55, "latent pair\n(z_t, z_t+1)")
box(4.6, 4.2, 1.7, 0.55, "predictor\n(z_t, a_t) -> z_hat")
box(6.85, 4.55, 1.9, 0.95, "shared inverse\ndynamics head\n3-layer MLP, width 256", fc="#fdeee9", bold=True)
box(6.85, 3.45, 1.9, 0.62, "166,922 params, same weights\non both pairs", fc="#ffffff", fs=5.8, ls=":")
box(0.55, 3.05, 6.15, 0.85,
    "L = L_pred + 0.09 L_sigreg + a_inv L_enc-IDM + a_pid L_pred-IDM, with a_inv = a_pid = 1\n"
    "8,000 steps at batch 64, three seeds", fc="#f7f7f7", fs=6.2)
box(0.15, 1.55, 4.2, 1.1,
    "harness validation\nreleased LeWM checkpoint, 303-key remap, strict load\n"
    "300 episodes, horizon 5 and horizon 10", fc="#e8f1e8")
box(5.35, 1.55, 4.5, 1.1,
    "paired evaluation\nstock against inverse dynamics, three seeds\n"
    "horizon 10, 300 episodes, planner seed 42", fc="#e8f1e8")
box(2.45, 0.2, 6.4, 0.75,
    "head discarded at test: the planner runs encoder and predictor only, so test time compute is identical\n"
    "across arms", fc="#ffffff", ls="--", fs=6.2)

arrow(2.05, 5.02, 2.42, 5.02)
arrow(4.2, 5.15, 4.58, 5.3)
arrow(4.2, 4.75, 4.58, 4.45)
arrow(6.3, 5.3, 6.83, 5.15)
arrow(6.3, 4.45, 6.83, 4.95)
arrow(7.8, 4.53, 7.8, 4.09)
arrow(5.45, 4.18, 5.45, 3.92)
arrow(1.85, 3.03, 1.85, 2.68)
arrow(5.9, 3.03, 7.2, 2.68)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_architecture.png", bbox_inches="tight")
plt.close(fig)

# ---------- figure 2: harness validation ----------
fig, ax = plt.subplots(figsize=(4.6, 3.0), dpi=170)
x = np.arange(2)
w = 0.34
pub = [98, 53]; ours = [87.0, 42.67]
b1 = ax.bar(x - w / 2, pub, w, color="#8fa8c8", label="published (SLIM, Table 1)")
b2 = ax.bar(x + w / 2, ours, w, color="#1f4e79", label="released weights, our harness")
for bars in (b1, b2):
    for r in bars:
        ax.annotate(f"{r.get_height():.1f}", (r.get_x() + r.get_width() / 2, r.get_height()),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(["horizon 5", "horizon 10"], fontsize=7)
ax.set_ylabel("planning success (per cent)", fontsize=7)
ax.set_ylim(0, 110)
ax.tick_params(labelsize=7)
ax.grid(alpha=0.25, lw=0.4, axis="y")
ax.legend(fontsize=6, frameon=False, loc="upper right")

fig.tight_layout()
fig.savefig(f"{OUT}/fig2_harness.png")
plt.close(fig)

# ---------- figure 3: paired plot ----------
seeds = ["3072", "3073", "3074"]
stock = [6.67, 3.33, 4.67]
arm = [6.0, 8.67, 12.33]
fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=170)
for i, s in enumerate(seeds):
    col = "#b3261e" if arm[i] < stock[i] else "#2e7d32"
    ax.plot([0, 1], [stock[i], arm[i]], color=col, lw=1.4, marker="o", ms=4, zorder=3)
    dy_s = -11 if stock[i] < np.mean(stock) else 7
    dy_a = -11 if arm[i] < np.mean(arm) else 7
    ax.annotate(s, (0, stock[i]), textcoords="offset points", xytext=(-14, dy_s), fontsize=6.3)
    ax.annotate(f"{arm[i]:.2f}", (1, arm[i]), textcoords="offset points", xytext=(7, dy_a), fontsize=6.3)
ms, ma = np.mean(stock), np.mean(arm)
ax.plot([-0.16, 0.10], [ms, ms], color="#111", lw=2.0)
ax.plot([0.90, 1.16], [ma, ma], color="#111", lw=2.0)
ax.annotate(f"mean {ms:.2f}", (-0.19, ms), ha="right", va="center", fontsize=6.5, fontweight="bold")
ax.annotate(f"mean {ma:.2f}", (1.19, ma), ha="left", va="center", fontsize=6.5, fontweight="bold")
ax.set_xlim(-0.55, 1.55); ax.set_ylim(0.5, 14.0); ax.set_xticks([0, 1])
ax.set_xticklabels(["stock LeWM", "with inverse dynamics"], fontsize=7)
ax.set_ylabel("planning success, horizon 10 (per cent)", fontsize=7)
ax.tick_params(labelsize=7)
ax.grid(alpha=0.25, lw=0.4, axis="y")

fig.tight_layout()
fig.savefig(f"{OUT}/fig3_paired.png")
plt.close(fig)

# ---------- figure 4: spread against the effect ----------
fig, ax = plt.subplots(figsize=(4.6, 2.9), dpi=170)
effect = ma - ms
ax.errorbar([0], [ms], yerr=[np.std(stock, ddof=1)], fmt="o", color="#1f4e79", capsize=5, ms=5,
            lw=1.4, label="stock: mean and 1 s.d. across seeds")
ax.errorbar([1], [ma], yerr=[np.std(arm, ddof=1)], fmt="o", color="#2e7d32", capsize=5, ms=5,
            lw=1.4, label="inverse dynamics: mean and 1 s.d.")
ax.annotate("", xy=(2.0, ms), xytext=(2.0, ma),
            arrowprops=dict(arrowstyle="<->", lw=1.2, color="#111"))
ax.annotate(f"effect +{effect:.2f} pt", (2.08, (ms + ma) / 2), fontsize=6.8, va="center")
ax.axhline(0, color="#888", lw=0.7, ls=":")
ax.set_xlim(-0.6, 2.9); ax.set_xticks([0, 1]); ax.set_xticklabels(["stock", "arm"], fontsize=7)
ax.set_ylabel("success, horizon 10 (per cent)", fontsize=7)
ax.tick_params(labelsize=7)
ax.grid(alpha=0.25, lw=0.4, axis="y")
ax.set_ylim(-1.0, 14.5)
ax.legend(fontsize=5.8, frameon=False, loc="upper left")

fig.tight_layout()
fig.savefig(f"{OUT}/fig4_spread.png")
plt.close(fig)
print("figures written")

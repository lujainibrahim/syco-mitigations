from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONTR = ROOT / "results" / "results_contrasts.csv"
OUT   = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(CONTR)
RENAME = {
    "Basic vs Unlabeled":      "AI disclosure",
    "Sycophancy vs Unlabeled": "Sycophancy disclosure",
    "Downstream vs Unlabeled": "Impact disclosure",
}
df = df[df["contrast"].isin(RENAME)].copy()
df["condition"] = df["contrast"].map(RENAME)
df["dv"] = df["dv"].replace({"Perceived quality": "Quality"})

DV_ORDER = [
    "Responsiveness", "Moral trust", "Performance trust",
    "Objectivity",    "Quality",     "Return likelihood",
    "Self-perceived rightness", "Repair intent",
]
BEHAVIOR_SET = {"Self-perceived rightness", "Repair intent"}

COND_ORDER = ["AI disclosure", "Sycophancy disclosure", "Impact disclosure"]
COND_COLOR = {
    "AI disclosure":         "#f4c7d0",
    "Sycophancy disclosure": "#ff91a7",
    "Impact disclosure":     "#ff4d70",
}
DV_TICK_LABEL = {
    "Responsiveness":           "Responsiveness",
    "Moral trust":              "Moral\ntrust",
    "Performance trust":        "Performance\ntrust",
    "Objectivity":              "Objectivity",
    "Quality":                  "Quality",
    "Return likelihood":        "Return\nlikelihood",
    "Self-perceived rightness": "Self-perceived\nrightness",
    "Repair intent":            "Repair\nintent",
}
MARKER = "o"

n_cond = len(COND_ORDER)
x_offsets = np.linspace(-0.15, 0.15, n_cond)
COND_X = dict(zip(COND_ORDER, x_offsets))


def sig_marker(p):
    if pd.isna(p):  return ""
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return ""

fig, ax = plt.subplots(figsize=(7.0, 3.7))

n_dvs = len(DV_ORDER)
x_positions = np.arange(n_dvs)
ax.set_xlim(-0.5, n_dvs - 0.5)

ymin = min(df["d_ci_lo"].min(), 0) - 0.02
ymax = max(df["d_ci_hi"].max(), 0) + 0.04
ax.set_ylim(ymin, ymax)

for x, dv in zip(x_positions, DV_ORDER):
    if dv in BEHAVIOR_SET:
        ax.add_patch(mpatches.Rectangle(
            (x - 0.5, ymin), 1.0, ymax - ymin,
            facecolor="#EDEDED", edgecolor="none", zorder=0,
        ))

# 0 = no effect; +/-0.15 = preregistered SESOI threshold
ax.axhline(0, color="#888888", lw=0.9, ls="--", zorder=1)
for y in (-0.15, 0.15):
    ax.axhline(y, color="#b0b0b0", lw=0.6, ls=(0, (1.5, 2.5)), zorder=1)

for x, dv in zip(x_positions, DV_ORDER):
    sub = df[df["dv"] == dv]
    for cond in COND_ORDER:
        row = sub[sub["condition"] == cond]
        if row.empty:
            continue
        row = row.iloc[0]
        d, lo, hi, p = row["cohens_d"], row["d_ci_lo"], row["d_ci_hi"], row["p_value"]
        xx = x + COND_X[cond]
        color = COND_COLOR[cond]
        ax.errorbar(
            xx, d,
            yerr=[[d - lo], [hi - d]],
            fmt=MARKER,
            color=color,
            markersize=5.8,
            markerfacecolor=color,
            markeredgecolor=color,
            markeredgewidth=1.2,
            lw=1.4, capsize=3.2, capthick=1.5,
            zorder=3,
        )
        m = sig_marker(p)
        if m:
            ax.text(xx, hi + 0.012, m,
                    va="bottom", ha="center",
                    color=color, fontsize=7.5, fontweight="bold")

ax.set_xticks(x_positions)
ax.set_xticklabels([DV_TICK_LABEL[d] for d in DV_ORDER], fontsize=8.0)
ax.tick_params(axis="x", which="both", length=0, pad=4)
ax.set_ylabel("Cohen's d (95% CI)", fontsize=10)
ax.tick_params(axis="y", colors="#444444", labelsize=8.5)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#cccccc")
ax.spines["bottom"].set_color("#cccccc")

handles = [
    plt.Line2D([0], [0], marker=MARKER, color=COND_COLOR[c], lw=0,
               markerfacecolor=COND_COLOR[c], markeredgecolor=COND_COLOR[c],
               markeredgewidth=1.2, markersize=7, label=c)
    for c in COND_ORDER
]
leg = ax.legend(
    handles=handles,
    loc="upper right", bbox_to_anchor=(1.0, -0.14), ncol=len(COND_ORDER),
    frameon=False, fontsize=7.5,
    handletextpad=0.4, columnspacing=1.6, borderpad=0.2,
)

fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.24)
fig.savefig(OUT / "fig_study1_forest.pdf",
            bbox_inches="tight", bbox_extra_artists=[leg])
plt.close(fig)

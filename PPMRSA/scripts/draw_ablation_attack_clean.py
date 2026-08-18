from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "ndss_all_experiment_figures"
COPY_DIR = ROOT / "artifacts" / "main_experiment_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
COPY_DIR.mkdir(parents=True, exist_ok=True)


methods = [
    "Self-select\nonly",
    "Round k-cover\nonly",
    "No fairness",
    "No task-adaptive\nadapter",
    "Full PP-MRSA",
]

attack1_adv = np.array([0.0883, 0.0883, 0.0687, 0.0779, 0.0779])
attack2_rate = np.array([0.00596, 0.00596, 0.0, 0.0, 0.0])


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.linewidth": 1.0,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=300)
x = np.arange(len(methods))
width = 0.26

bars1 = ax.bar(
    x - width / 2,
    attack1_adv,
    width,
    label="Attack 1 advantage",
    color="#cc78a8",
    edgecolor="#5c2f4f",
    linewidth=0.7,
)
bars2 = ax.bar(
    x + width / 2,
    attack2_rate,
    width,
    label="Attack 2 singleton rate",
    color="#d95f02",
    edgecolor="#6b3308",
    linewidth=0.7,
)

ax.set_ylabel("Attack metric")
ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.set_ylim(0, 0.13)
ax.set_yticks(np.arange(0, 0.131, 0.025))
ax.grid(axis="y", color="#d9dee7", linewidth=0.8, alpha=0.9)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, loc="upper left", ncol=1)

for bars, values in [(bars1, attack1_adv), (bars2, attack2_rate)]:
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0025,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#333333",
        )

fig.tight_layout(pad=1.0)

for suffix in ("png", "pdf"):
    out = OUT_DIR / f"fig7_ablation_attack_resistance.{suffix}"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    shutil.copy2(out, COPY_DIR / out.name)

csv_out = OUT_DIR / "fig7_ablation_attack_resistance.csv"
csv_out.write_text(
    "Method,Attack1 advantage,Attack2 singleton rate\n"
    + "\n".join(
        f"{m.replace(chr(10), ' ')},{a1:.4f},{a2:.6f}"
        for m, a1, a2 in zip(methods, attack1_adv, attack2_rate)
    )
    + "\n",
    encoding="utf-8",
)
shutil.copy2(csv_out, COPY_DIR / csv_out.name)

print(OUT_DIR / "fig7_ablation_attack_resistance.png")

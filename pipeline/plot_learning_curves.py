"""Learning curves in the classic U orientation (accuracy over training).

Reads tables written by analyze.py and writes results/figures/h3_learning_curves.png:
  left:  share of irregular items where the correct form beats the overregularised one
  right: the two verbs with a U-shape in at least 2 of 3 seeds (simple past, Model A)
"""
import pandas as pd

import analyze as A

plt = A.plt
rate = pd.read_csv(A.TABLES / "h3_overregularisation_rate_curves.csv")
traj = pd.read_csv(A.TABLES / "h3_trajectories.csv")
TEST_COLOR = {"simple_past": "#6250d6", "participle": "#2a78d6"}
TEST_NAME = {"simple_past": "simple past (liep vs loopte)", "participle": "participle (gelopen vs geloopt)"}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.3, 1, 1]})
ax = axes[0]
rate["accuracy"] = 1 - rate["overregularisation_rate"]
for test_name in ["simple_past", "participle"]:
    for condition in ["speech_only", "speech_and_books"]:
        table = rate[(rate["test"] == test_name) & (rate["condition"] == condition)]
        A.mean_band(ax, table, "epoch", "accuracy", TEST_COLOR[test_name], A.CONDITION_STYLE[condition],
                    f"{TEST_NAME[test_name]}, {A.CONDITION_LABEL[condition]}")
ax.axvspan(0, 0.05, color=A.GRID, alpha=0.5, linewidth=0)
ax.text(0.025, 0.03, "near-untrained:\nlength / -en bias", fontsize=7, color=A.MUTED, ha="center")
A.x_axis(ax)
ax.set_ylim(0, 1.02)
ax.set_ylabel("irregular items: correct form preferred")
ax.set_title("All irregular verbs (mean of 3 seeds)", loc="left")
ax.legend(fontsize=7, loc="lower right")

for ax, lemma, forms in [(axes[1], "blijven", "bleef vs blijfde"), (axes[2], "helpen", "hielp vs helpte")]:
    sub = traj[(traj["test"] == "simple_past") & (traj["condition"] == "speech_only") & (traj["lemma"] == lemma)]
    for i, (seed, rows) in enumerate(sub.groupby("seed")):
        rows = rows.sort_values("step")
        ax.plot(rows["epoch"], rows["margin"], color="#6250d6", alpha=0.18, linewidth=1)
        ax.plot(rows["epoch"], rows["margin"].rolling(A.SMOOTHING, center=True, min_periods=1).median(),
                color="#6250d6", alpha=0.55 + 0.15 * i, linewidth=1.8, label=f"seed {seed}")
    ax.axhline(0, color=A.MUTED, linewidth=1)
    ax.axhspan(-A.U_THRESHOLD, A.U_THRESHOLD, color=A.GRID, alpha=0.5, linewidth=0)
    A.x_axis(ax)
    ax.set_title(f"{lemma}: {forms} (Model A)", loc="left")
    ax.set_ylabel("margin correct - overregularised (nats)\nbelow 0: overregularised form preferred")
    ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(A.FIGURES / "h3_learning_curves.png", dpi=150)
print("wrote", A.FIGURES / "h3_learning_curves.png")

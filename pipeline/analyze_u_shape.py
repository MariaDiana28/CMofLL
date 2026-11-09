"""H3 follow-up: does age-ordered input or longer training give U-shaped learning?

Compares three versions of the speech-only model (Model A), all with the same
architecture and settings:
  speech_only               shuffled, 11 epochs, seeds 11/22/33 (main results)
  speech_only_age_ordered   same updates, speech presented by child age, seeds 11/22/33
  speech_only_30_epochs     shuffled, 30 epochs, seed 11

Criteria are fixed before looking at the follow-up runs and are the same as in
analyze.py:
- per verb and seed: strict U and dip on the smoothed correct-minus-error margin
  (U_THRESHOLD, DIP_THRESHOLD, SMOOTHING), from 0.05 epochs on; regular
  participles (gemaakt vs gemaken) are the false-positive control;
- group level: the irregular overregularisation rate (share of items where the
  overregularised form beats the correct one), averaged over seeds and smoothed,
  counts as U-shaped if it rises at least GROUP_DELTA above its first value
  after 0.05 epochs and then falls at least GROUP_DELTA from its peak by the end.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

import analyze as A

plt = A.plt
RUNS = A.ROOT / "results" / "runs"
SOURCES = {"speech_only": RUNS / "final", "speech_only_age_ordered": RUNS / "curriculum",
           "speech_only_30_epochs": RUNS / "long"}
LABEL = {"speech_only": "shuffled, 11 epochs (Model A)", "speech_only_age_ordered": "age-ordered, 11 epochs",
         "speech_only_30_epochs": "shuffled, 30 epochs (1 seed)"}
COLOR = {"speech_only": "#2a78d6", "speech_only_age_ordered": "#eb6834", "speech_only_30_epochs": "#1baf7a"}
STYLE = {"speech_only": "-", "speech_only_age_ordered": "--", "speech_only_30_epochs": ":"}
GROUP_DELTA = 0.05
AGE_LABELS = ["2;0", "2;6", "3;0", "3;6", "4;0", "5;0"]
TABLES, FIGURES = A.TABLES, A.FIGURES


def load():
    frames, tests = [], []
    for condition, folder in SOURCES.items():
        if not list((folder / condition).glob("seed*/test_loss.json")):
            print("no finished runs yet:", condition)
            continue
        A.RUNS = folder
        data, _, test, _ = A.load_runs()
        frames.append(data[data["condition"] == condition])
        tests.append(test[test["condition"] == condition])
    return A.add_choices(pd.concat(frames, ignore_index=True)), pd.concat(tests, ignore_index=True)


def stage_boundaries():
    settings = RUNS / "curriculum" / "speech_only_age_ordered" / "seed11" / "settings.json"
    if not settings.exists():
        return []
    s = json.loads(settings.read_text())
    return [end / s["steps_per_epoch"] for end in s["curriculum_stage_ends"][:-1]]


def mark_stages(ax, boundaries, labels=True):
    for epoch, age in zip(boundaries, AGE_LABELS):
        ax.axvline(epoch, color=A.GRID, linewidth=1.2, zorder=0)
        if labels:
            ax.text(epoch, 0.99, age, transform=ax.get_xaxis_transform(), fontsize=7, color=A.MUTED,
                    ha="right", va="top", rotation=90)


def shapes(data):
    rows, trajectories = [], []
    for test_name, context in [("participle", "perfect"), ("simple_past", "past")]:
        subset = data[(data["test"] == test_name) & (data["intro"] == 0) & (data["context"] == context)
                      & data["verb_class"].isin(["irregular", "regular"]) & (data["epoch"] >= 0.05)]
        if test_name == "simple_past":
            subset = subset[subset["verb_class"] == "irregular"]
        margins = subset.groupby(["condition", "seed", "verb_class", "lemma", "step"]).agg(
            epoch=("epoch", "first"), margin=("correct_vs_error", "mean")).reset_index()
        margins["test"] = test_name
        trajectories.append(margins)
        for key, group in margins.groupby(["condition", "seed", "verb_class", "lemma"]):
            group = group.sort_values("step")
            smoothed = group["margin"].rolling(A.SMOOTHING, center=True, min_periods=1).median()
            u_shape, depth, middle = A.detect_shapes(smoothed.reset_index(drop=True))
            rows.append({"test": test_name, "condition": key[0], "seed": key[1], "verb_class": key[2],
                         "lemma": key[3], "u_shape": int(u_shape), "dip": int(depth >= A.DIP_THRESHOLD),
                         "dip_depth": depth,
                         "dip_epoch": group["epoch"].iloc[middle] if middle is not None else np.nan,
                         "final_margin": group["margin"].iloc[-1]})
    return pd.DataFrame(rows), pd.concat(trajectories, ignore_index=True)


def shape_summary(table):
    summary = table.groupby(["test", "condition", "verb_class"]).agg(
        verb_seed_runs=("u_shape", "size"), u_shape_rate=("u_shape", "mean"),
        dip_rate=("dip", "mean")).reset_index()
    counts = table.groupby(["test", "condition", "verb_class", "lemma"])["u_shape"].sum().reset_index()
    seeds = table.groupby("condition")["seed"].nunique()
    counts["needed"] = counts["condition"].map(lambda c: 2 if seeds[c] > 1 else 1)
    repeat = counts[counts["u_shape"] >= counts["needed"]].groupby(["test", "condition", "verb_class"])["lemma"] \
        .apply(lambda s: ", ".join(sorted(s))).rename("u_in_2plus_seeds_or_single_seed_run").reset_index()
    summary = summary.merge(repeat, how="left", on=["test", "condition", "verb_class"])
    tests = []
    for condition, group in table[table["test"] == "participle"].groupby("condition"):
        row = {"test": "participle", "condition": condition}
        for flag in ["u_shape", "dip"]:
            t = [[group[group.verb_class == c][flag].sum(), (group[group.verb_class == c][flag] == 0).sum()]
                 for c in ["irregular", "regular"]]
            row[f"fisher_p_{flag}_irregular_vs_regular"] = stats.fisher_exact(t)[1]
        tests.append(row)
    # Simple past: does age ordering change the U rate for irregular verbs? (vs shuffled baseline)
    sp = table[(table["test"] == "simple_past")]
    base = sp[sp["condition"] == "speech_only"]["u_shape"]
    for condition in sp["condition"].unique():
        if condition == "speech_only":
            continue
        other = sp[sp["condition"] == condition]["u_shape"]
        t = [[other.sum(), (other == 0).sum()], [base.sum(), (base == 0).sum()]]
        tests.append({"test": "simple_past", "condition": condition,
                      "fisher_p_u_shape_vs_shuffled_11_epochs": stats.fisher_exact(t)[1]})
    return summary.merge(pd.DataFrame(tests), how="left", on=["test", "condition"])


def group_rate(data):
    rate = data[(data["intro"] == 0) & (data["verb_class"] == "irregular") &
                ((data["test"] == "participle") |
                 ((data["test"] == "simple_past") & (data["context"] == "past")))].copy()
    rate["error_beats_correct"] = (rate["correct_vs_error"] < 0).astype(int)
    curve = rate.groupby(["condition", "test", "seed", "step"]).agg(
        epoch=("epoch", "first"), rate=("error_beats_correct", "mean")).reset_index()
    rows = []
    for (condition, test_name), group in curve[curve["epoch"] >= 0.05].groupby(["condition", "test"]):
        mean = group.groupby("step").agg(epoch=("epoch", "first"), rate=("rate", "mean")).sort_index()
        smooth = mean["rate"].rolling(A.SMOOTHING, center=True, min_periods=1).median().values
        peak = int(np.argmax(smooth))
        rise, fall = smooth[peak] - smooth[0], smooth[peak] - smooth[-1]
        rows.append({"condition": condition, "test": test_name, "early_rate": smooth[0],
                     "peak_rate": smooth[peak], "peak_epoch": mean["epoch"].iloc[peak], "final_rate": smooth[-1],
                     "rise": rise, "fall": fall,
                     "group_u_shape": bool(rise >= GROUP_DELTA and fall >= GROUP_DELTA)})
    return curve, pd.DataFrame(rows)


def h4(data):
    irregular = data[(data["intro"] == 0) & (data["verb_class"] == "irregular") & (data["epoch"] >= 0.05) &
                     ((data["test"] == "participle") |
                      ((data["test"] == "simple_past") & (data["context"] == "past")))].copy()
    irregular["p_error"] = 1 / (1 + np.exp(irregular["correct_vs_error"]))
    model = irregular.groupby(["condition", "lemma", "test"])["p_error"].mean().unstack("test")
    model["model"] = model.mean(axis=1)
    model = model.reset_index()
    child = pd.read_csv(A.CORPUS / "child_overregularisation_by_verb_typical.csv")
    child = child[child["scored_tokens"] >= A.MIN_CHILD_TOKENS]
    rows = []
    for condition, group in model.groupby("condition"):
        merged = group.merge(child, on="lemma")
        rho, p = stats.spearmanr(merged["model"], merged["child_overregularisation_rate"])
        rows.append({"condition": condition, "verbs": len(merged), "spearman_typical_children": rho, "p": p})
    return pd.DataFrame(rows)


def figure_group(curve, boundaries):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (test_name, title) in zip(axes, [("simple_past", "Simple past: loopte beats liep"),
                                             ("participle", "Participle: geloopt beats gelopen")]):
        for condition in SOURCES:
            table = curve[(curve["test"] == test_name) & (curve["condition"] == condition)]
            if len(table):
                A.mean_band(ax, table, "epoch", "rate", COLOR[condition], STYLE[condition], LABEL[condition])
        mark_stages(ax, boundaries)
        A.x_axis(ax)
        ax.set_ylim(0, 0.7)
        ax.set_title(title, loc="left", pad=14)
        ax.set_ylabel("share of irregular items overregularised")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.text(0.5, -0.02, "grey lines: start of each age stage in the age-ordered run (age of the addressed child)",
             ha="center", fontsize=8, color=A.MUTED)
    fig.tight_layout()
    fig.savefig(FIGURES / "u_followup_group_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_verbs(table, trajectories, boundaries, condition="speech_only_age_ordered"):
    t = table[(table["condition"] == condition) & (table["verb_class"] == "irregular")]
    ranked = t.groupby(["test", "lemma"]).agg(u=("u_shape", "sum"), dip=("dip_depth", "mean")) \
        .reset_index().sort_values(["u", "dip"], ascending=False).head(12)
    if ranked.empty:
        return
    fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True, sharey=True)
    for ax, row in zip(axes.ravel(), ranked.itertuples()):
        for condition_name, color in [("speech_only", "#b9b8b3"), (condition, COLOR[condition])]:
            sub = trajectories[(trajectories["condition"] == condition_name) & (trajectories["test"] == row.test)
                               & (trajectories["lemma"] == row.lemma)]
            for _, seed_rows in sub.groupby("seed"):
                ax.plot(seed_rows["epoch"], seed_rows["margin"].rolling(A.SMOOTHING, center=True, min_periods=1)
                        .median(), color=color, linewidth=1.3, alpha=0.9)
        mark_stages(ax, boundaries, labels=False)
        ax.axhline(0, color=A.MUTED, linewidth=1)
        name = "past" if row.test == "simple_past" else "participle"
        ax.set_title(f"{row.lemma}, {name}  (U in {row.u}/3 seeds)", loc="left", fontsize=9)
        A.x_axis(ax, "")
        ax.set_xlabel("")
    for ax in axes.ravel()[len(ranked):]:
        ax.axis("off")
    fig.supylabel("margin correct - overregularised (nats, smoothed)\nbelow 0 = overregularised form preferred")
    fig.supxlabel("training epochs (symlog). Orange: age-ordered; grey: shuffled Model A; one line per seed")
    fig.tight_layout()
    fig.savefig(FIGURES / "u_followup_verbs_age_ordered.png", dpi=150)
    plt.close(fig)


def main():
    data, tests = load()
    boundaries = stage_boundaries()
    table, trajectories = shapes(data)
    table.to_csv(TABLES / "u_followup_shapes_by_verb_seed.csv", index=False)
    summary = shape_summary(table)
    summary.to_csv(TABLES / "u_followup_summary.csv", index=False)
    curve, group = group_rate(data)
    curve.to_csv(TABLES / "u_followup_group_rate_curves.csv", index=False)
    group.to_csv(TABLES / "u_followup_group_level.csv", index=False)
    children = h4(data)
    children.to_csv(TABLES / "u_followup_h4.csv", index=False)
    losses = tests.groupby("condition")[["speech_test_loss", "books_test_loss"]].agg(["mean", "std"])
    losses.to_csv(TABLES / "u_followup_test_losses.csv")
    figure_group(curve, boundaries)
    figure_verbs(table, trajectories, boundaries)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name, value in [("stage boundaries (epochs)", np.round(boundaries, 2)), ("shapes", summary),
                        ("group level", group), ("H4", children), ("test loss", losses)]:
        print(f"\n===== {name}\n{value}")
    u = table[table["u_shape"] == 1].groupby(["test", "condition", "verb_class", "lemma"]).size()
    print("\n===== U-shaped verbs (seeds)\n", u.to_string())


if __name__ == "__main__":
    main()

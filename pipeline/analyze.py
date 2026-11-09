"""Analyse the final runs for hypotheses H1-H4 and novel-verb generalisation.

Reads results/runs/final/<condition>/seed*/ and results/corpus/, writes tables
to results/tables/ and figures to results/figures/, and prints a summary that
REPORT.md is written from.

Conventions
- Margins are differences in summed log probability (nats) of candidate + boundary.
- "Verb-level" numbers average a verb's frames (and seeds) first, so each verb
  counts once in tests; frames of one verb are not independent.
- The primary analysis uses prompts without the introduction sentence (intro=0);
  the intro=1 variant is reported as a robustness check.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs" / "final"
ITEMS = ROOT / "results" / "items" / "evaluation_items.csv"
CORPUS = ROOT / "results" / "corpus"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

COLORS = {"irregular": "#2a78d6", "regular": "#eb6834", "novel_nonce": "#1baf7a"}
CONDITION_STYLE = {"speech_only": "-", "speech_and_books": "--"}
CONDITION_LABEL = {"speech_only": "speech only (Model A)", "speech_and_books": "speech + books (Model B)"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
U_THRESHOLD = 1.0    # nats (relative probability ~0.73); a candidate "wins" only by this margin
DIP_THRESHOLD = 2.0  # nats; size of a drop and recovery for the weaker dip criterion
SMOOTHING = 5        # checkpoints in the centred rolling median; late checkpoints jitter by ~3 nats
MIN_CHILD_TOKENS = 10

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
})

report = {}


def load_runs():
    items = pd.read_csv(ITEMS, keep_default_na=False)
    frames, histories, tests = [], [], []
    run_dirs = [d for d in sorted(RUNS.glob("*/seed*")) if (d / "test_loss.json").exists()]  # finished runs only
    for run_dir in run_dirs:
        condition, seed = run_dir.parent.name, int(run_dir.name[4:])
        scores = pd.read_csv(run_dir / "probe_scores.csv.gz")
        wide = scores.pivot_table(index=["step", "item_id"], columns="candidate_type",
                                  values="log_prob").reset_index()
        wide["condition"], wide["seed"] = condition, seed
        frames.append(wide)
        history = pd.read_csv(run_dir / "history.csv")
        history["condition"], history["seed"] = condition, seed
        histories.append(history)
        test = json.loads((run_dir / "test_loss.json").read_text())
        tests.append({"condition": condition, "seed": seed, **{f"{k}_test_loss": v for k, v in test.items()}})
    data = pd.concat(frames, ignore_index=True)
    data = data.merge(items[["item_id", "pair_id", "lemma", "verb_class", "test", "frame", "intro", "context"]],
                      on="item_id")
    history = pd.concat(histories, ignore_index=True)
    steps_per_epoch = {}
    for run_dir in run_dirs:
        settings = json.loads((run_dir / "settings.json").read_text())
        steps_per_epoch[run_dir.parent.name] = settings["steps_per_epoch"]
    data["epoch"] = data["step"] / data["condition"].map(steps_per_epoch)
    return data, history, pd.DataFrame(tests), steps_per_epoch


def add_choices(data):
    candidates = [c for c in ["correct", "present", "error", "error2"] if c in data]
    data["winner"] = data[candidates].idxmax(axis=1)
    data["correct_vs_present"] = data["correct"] - data["present"]
    data["correct_vs_error"] = data["correct"] - data["error"]
    return data


def final_step(table):
    return table[table["step"] == table.groupby(["condition", "seed"])["step"].transform("max")]


def mean_band(ax, table, x, y, color, style, label=None):
    """Plot the mean over seeds with a min-max band across seeds."""
    by_seed = table.groupby(["seed", x])[y].mean().unstack(0)
    xs = by_seed.index.values
    ax.fill_between(xs, by_seed.min(axis=1), by_seed.max(axis=1), color=color, alpha=0.15, linewidth=0)
    ax.plot(xs, by_seed.mean(axis=1), style, color=color, label=label)


def x_axis(ax, label="training epochs"):
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_xlim(left=0)
    ax.set_xlabel(label + " (symlog: linear below 0.05)")


# ------------------------------------------------------------------- H1
def h1_tense(data):
    sp = data[(data["test"] == "simple_past") & (data["intro"] == 0)]
    past = sp[sp["context"] == "past"].set_index(["condition", "seed", "step", "pair_id"])
    present = sp[sp["context"] == "present"].set_index(["condition", "seed", "step", "pair_id"])
    pairs = past[["lemma", "verb_class", "frame", "epoch"]].copy()
    pairs["cue_shift"] = past["correct_vs_present"] - present["correct_vs_present"]
    pairs["past_correct"] = (past["winner"] == "correct").astype(int)
    pairs["present_correct"] = (present["winner"] == "present").astype(int)
    pairs["both_correct"] = pairs["past_correct"] * pairs["present_correct"]
    pairs["past_overregularised"] = (past["winner"] == "error").astype(int)
    pairs = pairs.reset_index()
    curve = pairs.groupby(["condition", "verb_class", "seed", "step"]).agg(
        epoch=("epoch", "first"), cue_shift=("cue_shift", "mean"),
        positive_shift_rate=("cue_shift", lambda s: (s > 0).mean()),
        past_accuracy=("past_correct", "mean"), present_accuracy=("present_correct", "mean"),
        both_correct=("both_correct", "mean")).reset_index()
    curve.to_csv(TABLES / "h1_simple_past_curves.csv", index=False)

    last = final_step(pairs)
    verbs = last.groupby(["condition", "verb_class", "lemma"]).agg(
        cue_shift=("cue_shift", "mean"), past_accuracy=("past_correct", "mean"),
        both_correct=("both_correct", "mean")).reset_index()
    verbs.to_csv(TABLES / "h1_final_by_verb.csv", index=False)
    rows = []
    for (condition, verb_class), group in verbs.groupby(["condition", "verb_class"]):
        test = stats.wilcoxon(group["cue_shift"]) if len(group) > 5 else None
        rows.append({"condition": condition, "verb_class": verb_class, "verbs": len(group),
                     "mean_cue_shift": group["cue_shift"].mean(),
                     "verbs_with_positive_shift": (group["cue_shift"] > 0).mean(),
                     "wilcoxon_p": test.pvalue if test else np.nan,
                     "past_context_accuracy": group["past_accuracy"].mean(),
                     "verbs_majority_correct_in_past": (group["past_accuracy"] > 0.5).mean(),
                     "both_contexts_correct": group["both_correct"].mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES / "h1_summary.csv", index=False)
    report["h1"] = summary

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (condition, verb_class), group in curve.groupby(["condition", "verb_class"]):
        label = f"{verb_class}, {CONDITION_LABEL[condition]}"
        mean_band(axes[0], group, "epoch", "cue_shift", COLORS[verb_class], CONDITION_STYLE[condition], label)
        mean_band(axes[1], group, "epoch", "past_accuracy", COLORS[verb_class], CONDITION_STYLE[condition], label)
    axes[0].axhline(0, color=MUTED, linewidth=1)
    axes[0].set_ylabel("past-cue shift (nats)\n>0: 'gisteren' favours the past form")
    axes[0].set_title("Does the time cue move preference toward the past?", loc="left")
    axes[1].set_ylabel("correct past wins in past context")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("Raw choice in past contexts (length-confounded)", loc="left")
    for ax in axes:
        x_axis(ax)
    axes[1].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "h1_simple_past.png", dpi=160)
    plt.close(fig)
    return pairs


# ------------------------------------------------------------------- H2
def h2_regularity_frequency(data, pairs):
    part = data[(data["test"] == "participle") & (data["intro"] == 0)].copy()
    part["correct_wins"] = (part["correct_vs_error"] > 0).astype(int)
    curve = part.groupby(["condition", "verb_class", "seed", "step"]).agg(
        epoch=("epoch", "first"), accuracy=("correct_wins", "mean"),
        margin=("correct_vs_error", "mean")).reset_index()
    curve.to_csv(TABLES / "h2_participle_curves.csv", index=False)

    last = final_step(part).groupby(["condition", "verb_class", "lemma"]).agg(
        participle_margin=("correct_vs_error", "mean"), participle_accuracy=("correct_wins", "mean")).reset_index()
    sp_last = final_step(pairs).groupby(["condition", "lemma"])["cue_shift"].mean().rename("cue_shift").reset_index()
    verbs = last.merge(sp_last, on=["condition", "lemma"], how="left")

    freq = pd.read_csv(CORPUS / "verb_frequencies.csv")
    source = {"speech_only": "speech_only_train", "speech_and_books": "speech_and_books_train"}
    frames = []
    for condition, source_name in source.items():
        f = freq[freq["source"] == source_name][["lemma", "participle", "simple_past_tokens", "lemma_total"]].copy()
        f["condition"] = condition
        frames.append(f)
    verbs = verbs.merge(pd.concat(frames), on=["condition", "lemma"], how="left")
    verbs["log_participle_freq"] = np.log10(verbs["participle"] + 1)
    verbs["log_past_freq"] = np.log10(verbs["simple_past_tokens"] + 1)
    verbs["log_lemma_freq"] = np.log10(verbs["lemma_total"] + 1)
    verbs.to_csv(TABLES / "h2_final_by_verb.csv", index=False)

    rows = []
    for condition, group in verbs.groupby("condition"):
        irregular = group[group["verb_class"] == "irregular"]
        regular = group[group["verb_class"] == "regular"]
        mw_participle = stats.mannwhitneyu(regular["participle_margin"], irregular["participle_margin"])
        mw_shift = stats.mannwhitneyu(regular["cue_shift"], irregular["cue_shift"])
        row = {"condition": condition,
               "participle_accuracy_regular": regular["participle_accuracy"].mean(),
               "participle_accuracy_irregular": irregular["participle_accuracy"].mean(),
               "participle_margin_regular": regular["participle_margin"].mean(),
               "participle_margin_irregular": irregular["participle_margin"].mean(),
               "mannwhitney_p_participle_margin": mw_participle.pvalue,
               "cue_shift_regular": regular["cue_shift"].mean(),
               "cue_shift_irregular": irregular["cue_shift"].mean(),
               "mannwhitney_p_cue_shift": mw_shift.pvalue}
        for name, subset in [("irregular", irregular), ("all", group)]:
            rho, p = stats.spearmanr(subset["log_participle_freq"], subset["participle_margin"])
            row[f"spearman_participle_freq_margin_{name}"] = rho
            row[f"spearman_participle_freq_margin_{name}_p"] = p
            rho, p = stats.spearmanr(subset["log_past_freq"], subset["cue_shift"])
            row[f"spearman_past_freq_cue_shift_{name}"] = rho
            row[f"spearman_past_freq_cue_shift_{name}_p"] = p
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES / "h2_summary.csv", index=False)
    report["h2"] = summary

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (condition, verb_class), group in curve.groupby(["condition", "verb_class"]):
        mean_band(axes[0], group, "epoch", "accuracy", COLORS[verb_class], CONDITION_STYLE[condition],
                  f"{verb_class}, {CONDITION_LABEL[condition]}")
    axes[0].axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("correct participle preferred")
    axes[0].set_title("Participles: gelopen vs geloopt, gemaakt vs gemaken", loc="left")
    x_axis(axes[0])
    axes[0].legend(fontsize=8)
    speech = verbs[verbs["condition"] == "speech_only"]
    for verb_class, group in speech.groupby("verb_class"):
        axes[1].scatter(group["log_participle_freq"], group["participle_margin"], s=36,
                        color=COLORS[verb_class], edgecolor="#fcfcfb", linewidth=1, label=verb_class, zorder=3)
    for _, row in speech[speech["verb_class"] == "irregular"].iterrows():
        if row["participle_margin"] < 0 or row["log_participle_freq"] > 2.2:
            axes[1].annotate(row["lemma"], (row["log_participle_freq"], row["participle_margin"]),
                             fontsize=7, color=MUTED, xytext=(3, 3), textcoords="offset points")
    axes[1].axhline(0, color=MUTED, linewidth=1)
    axes[1].set_xlabel("log10(participle tokens + 1) in Model A training")
    axes[1].set_ylabel("final margin correct - error (nats)")
    axes[1].set_title("Frequency and final participle preference (Model A)", loc="left")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "h2_participles_frequency.png", dpi=160)
    plt.close(fig)
    return verbs


# ------------------------------------------------------------------- H3
def detect_shapes(series):
    """series: margins (correct - error) ordered by step, smoothed. Returns flags."""
    values = series.values
    n = len(values)
    u_shape, dip_depth, best = False, 0.0, None
    # prefix max and suffix max let us test every middle point in O(n).
    prefix_max = np.maximum.accumulate(values)
    suffix_max = np.maximum.accumulate(values[::-1])[::-1]
    for middle in range(1, n - 1):
        before, after = prefix_max[middle - 1], suffix_max[middle + 1]
        if before >= U_THRESHOLD and values[middle] <= -U_THRESHOLD and after >= U_THRESHOLD:
            u_shape = True
        depth = min(before - values[middle], after - values[middle])
        if depth > dip_depth:
            dip_depth, best = depth, middle
    return u_shape, dip_depth, best


def h3_u_shape(data):
    # Skip the first steps where a near-uniform model's length bias dominates:
    # start at the first evaluation after 5% of an epoch.
    rows, trajectories = [], []
    for test_name, context in [("participle", "perfect"), ("simple_past", "past")]:
        subset = data[(data["test"] == test_name) & (data["intro"] == 0) & (data["context"] == context)
                      & (data["verb_class"].isin(["irregular", "regular"])) & (data["epoch"] >= 0.05)]
        if test_name == "simple_past":
            subset = subset[subset["verb_class"] == "irregular"]  # regular simple past has no error form
        margins = subset.groupby(["condition", "seed", "verb_class", "lemma", "step"]).agg(
            epoch=("epoch", "first"), margin=("correct_vs_error", "mean")).reset_index()
        margins["test"] = test_name
        trajectories.append(margins)
        for key, group in margins.groupby(["condition", "seed", "verb_class", "lemma"]):
            group = group.sort_values("step")
            smoothed = group["margin"].rolling(SMOOTHING, center=True, min_periods=1).median()
            u_shape, depth, middle = detect_shapes(smoothed.reset_index(drop=True))
            rows.append({"test": test_name, "condition": key[0], "seed": key[1], "verb_class": key[2],
                         "lemma": key[3], "u_shape": int(u_shape), "dip_depth": depth,
                         "dip": int(depth >= DIP_THRESHOLD),
                         "dip_epoch": group["epoch"].iloc[middle] if middle is not None else np.nan,
                         "final_margin": group["margin"].iloc[-1],
                         "error_ever_wins": int((smoothed <= -U_THRESHOLD).any())})
    shapes = pd.DataFrame(rows)
    shapes.to_csv(TABLES / "h3_shapes_by_verb_seed.csv", index=False)
    trajectories = pd.concat(trajectories, ignore_index=True)
    trajectories.to_csv(TABLES / "h3_trajectories.csv", index=False)

    summary = shapes.groupby(["test", "condition", "verb_class"]).agg(
        verb_seed_runs=("u_shape", "size"), u_shape_rate=("u_shape", "mean"), dip_rate=("dip", "mean"),
        error_ever_wins_rate=("error_ever_wins", "mean")).reset_index()
    consistent = shapes.groupby(["test", "condition", "verb_class", "lemma"])["u_shape"].sum().reset_index()
    consistent = consistent[consistent["u_shape"] >= 2].groupby(["test", "condition", "verb_class"])["lemma"] \
        .apply(lambda s: ", ".join(sorted(s))).rename("u_shape_in_2plus_seeds").reset_index()
    summary = summary.merge(consistent, how="left", on=["test", "condition", "verb_class"])
    # Fisher test: are U-shapes more common for irregular than regular participles?
    fisher = []
    for condition in shapes["condition"].unique():
        p = shapes[(shapes["test"] == "participle") & (shapes["condition"] == condition)]
        table = [[p[(p.verb_class == "irregular")]["u_shape"].sum(), (p[(p.verb_class == "irregular")]["u_shape"] == 0).sum()],
                 [p[(p.verb_class == "regular")]["u_shape"].sum(), (p[(p.verb_class == "regular")]["u_shape"] == 0).sum()]]
        dips = [[p[(p.verb_class == "irregular")]["dip"].sum(), (p[(p.verb_class == "irregular")]["dip"] == 0).sum()],
                [p[(p.verb_class == "regular")]["dip"].sum(), (p[(p.verb_class == "regular")]["dip"] == 0).sum()]]
        fisher.append({"test": "participle", "condition": condition,
                       "fisher_p_irregular_vs_regular_u": stats.fisher_exact(table)[1],
                       "fisher_p_irregular_vs_regular_dip": stats.fisher_exact(dips)[1]})
    summary = summary.merge(pd.DataFrame(fisher), on=["test", "condition"], how="left")
    summary.to_csv(TABLES / "h3_summary.csv", index=False)
    report["h3"] = summary

    # Overregularisation rate over training (model analogue of child error rate).
    rate = data[(data["intro"] == 0) & (data["verb_class"] == "irregular") &
                (((data["test"] == "participle")) | ((data["test"] == "simple_past") & (data["context"] == "past")))].copy()
    rate["error_beats_correct"] = (rate["correct_vs_error"] < 0).astype(int)
    rate_curve = rate.groupby(["condition", "test", "seed", "step"]).agg(
        epoch=("epoch", "first"), overregularisation_rate=("error_beats_correct", "mean")).reset_index()
    rate_curve.to_csv(TABLES / "h3_overregularisation_rate_curves.csv", index=False)

    # Figure: per-verb participle trajectories for verbs with the most U-shapes.
    part = trajectories[(trajectories["test"] == "participle") & (trajectories["verb_class"] == "irregular")
                        & (trajectories["condition"] == "speech_only")]
    ranking = shapes[(shapes.test == "participle") & (shapes.condition == "speech_only") &
                     (shapes.verb_class == "irregular")].groupby("lemma").agg(
        u=("u_shape", "sum"), depth=("dip_depth", "mean")).sort_values(["u", "depth"], ascending=False)
    top = ranking.index[:12].tolist()
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.5), sharex=True, sharey=True)
    for ax, lemma in zip(axes.ravel(), top):
        for seed, group in part[part["lemma"] == lemma].groupby("seed"):
            ax.plot(group["epoch"], group["margin"], color=COLORS["irregular"], alpha=0.35 + 0.2 * (seed % 3),
                    linewidth=1.5)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(f"{lemma}  (U in {int(ranking.loc[lemma, 'u'])}/3 seeds)", loc="left", fontsize=9)
        ax.set_xscale("symlog", linthresh=0.05)
        ax.set_xlim(left=0)
    fig.supylabel("participle margin: correct - overregularised (nats)\nbelow 0 = overregularised form preferred")
    fig.supxlabel("training epochs (symlog); one line per seed; Model A")
    fig.tight_layout()
    fig.savefig(FIGURES / "h3_u_shapes_per_verb.png", dpi=160)
    plt.close(fig)
    return shapes, rate_curve


# ------------------------------------------------------------------- H4
def h4_children(data, rate_curve):
    irregular = data[(data["intro"] == 0) & (data["verb_class"] == "irregular") & (data["epoch"] >= 0.05) &
                     ((data["test"] == "participle") | ((data["test"] == "simple_past") & (data["context"] == "past")))].copy()
    irregular["p_error"] = 1 / (1 + np.exp(irregular["correct_vs_error"]))  # P(error | {correct, error})
    model = irregular.groupby(["condition", "lemma", "test"])["p_error"].mean().unstack("test")
    model["model_overregularisation"] = model.mean(axis=1)
    model = model.reset_index()

    freq = pd.read_csv(CORPUS / "verb_frequencies.csv")
    adult_freq = freq[freq["source"] == "speech_only_train"].set_index("lemma")["lemma_total"]
    rows, merged_all = [], []
    for subset in ["typical", "all"]:
        child = pd.read_csv(CORPUS / f"child_overregularisation_by_verb_{subset}.csv")
        child = child[child["scored_tokens"] >= MIN_CHILD_TOKENS]
        for condition, group in model.groupby("condition"):
            merged = group.merge(child[["lemma", "child_overregularisation_rate", "scored_tokens", "all_errors"]],
                                 on="lemma")
            merged["log_adult_freq"] = np.log10(merged["lemma"].map(adult_freq) + 1)
            merged["child_subset"] = subset
            merged_all.append(merged)
            rho, p = stats.spearmanr(merged["model_overregularisation"], merged["child_overregularisation_rate"])
            rho_part, p_part = stats.spearmanr(merged["participle"], merged["child_overregularisation_rate"])
            rho_past, p_past = stats.spearmanr(merged["simple_past"], merged["child_overregularisation_rate"])
            # Partial Spearman controlling for adult lemma frequency (rank residuals).
            ranks = merged[["model_overregularisation", "child_overregularisation_rate", "log_adult_freq"]].rank()
            def residual(column):
                slope, intercept = np.polyfit(ranks["log_adult_freq"], ranks[column], 1)
                return ranks[column] - (slope * ranks["log_adult_freq"] + intercept)
            partial, partial_p = stats.pearsonr(residual("model_overregularisation"),
                                                residual("child_overregularisation_rate"))
            rho_child_freq, p_child_freq = stats.spearmanr(merged["log_adult_freq"], merged["child_overregularisation_rate"])
            k = min(10, len(merged) // 2)
            top_model = set(merged.nlargest(k, "model_overregularisation")["lemma"])
            top_child = set(merged.nlargest(k, "child_overregularisation_rate")["lemma"])
            overlap = len(top_model & top_child)
            p_overlap = stats.hypergeom.sf(overlap - 1, len(merged), k, k)
            rows.append({"child_subset": subset, "condition": condition, "verbs": len(merged),
                         "spearman_combined": rho, "p_combined": p,
                         "spearman_participle_only": rho_part, "p_participle_only": p_part,
                         "spearman_simple_past_only": rho_past, "p_simple_past_only": p_past,
                         "partial_spearman_given_frequency": partial, "p_partial": partial_p,
                         "child_rate_vs_frequency_spearman": rho_child_freq, "p_child_frequency": p_child_freq,
                         "top_k": k, "top_k_overlap": overlap, "hypergeometric_p": p_overlap,
                         "shared_top_verbs": ", ".join(sorted(top_model & top_child))})
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES / "h4_summary.csv", index=False)
    merged_all = pd.concat(merged_all, ignore_index=True)
    merged_all.to_csv(TABLES / "h4_model_vs_children_by_verb.csv", index=False)
    report["h4"] = summary

    # Robustness: the same correlation for each seed separately.
    per_seed_model = irregular.groupby(["condition", "seed", "lemma", "test"])["p_error"].mean().unstack("test")
    per_seed_model["model_overregularisation"] = per_seed_model.mean(axis=1)
    per_seed_model = per_seed_model.reset_index()
    seed_rows = []
    for subset in ["typical", "all"]:
        child = pd.read_csv(CORPUS / f"child_overregularisation_by_verb_{subset}.csv")
        child = child[child["scored_tokens"] >= MIN_CHILD_TOKENS]
        for (condition, seed), group in per_seed_model.groupby(["condition", "seed"]):
            merged = group.merge(child, on="lemma")
            rho, p = stats.spearmanr(merged["model_overregularisation"], merged["child_overregularisation_rate"])
            seed_rows.append({"child_subset": subset, "condition": condition, "seed": seed,
                              "verbs": len(merged), "spearman": rho, "p": p})
    per_seed = pd.DataFrame(seed_rows)
    per_seed.to_csv(TABLES / "h4_per_seed.csv", index=False)
    report["h4_per_seed"] = per_seed

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    plot = merged_all[(merged_all["child_subset"] == "typical") & (merged_all["condition"] == "speech_only")]
    axes[0].scatter(plot["model_overregularisation"], plot["child_overregularisation_rate"],
                    s=np.clip(plot["scored_tokens"], 10, 300) / 2 + 10, color=COLORS["irregular"],
                    edgecolor="#fcfcfb", linewidth=1, zorder=3)
    for _, row in plot.iterrows():
        if row["child_overregularisation_rate"] < 0.15 and row["model_overregularisation"] < 0.12:
            continue  # keep the dense low-error cluster unlabelled
        axes[0].annotate(row["lemma"], (row["model_overregularisation"], row["child_overregularisation_rate"]),
                         fontsize=7, color=MUTED, xytext=(3, 2), textcoords="offset points")
    stat = summary[(summary.child_subset == "typical") & (summary.condition == "speech_only")].iloc[0]
    axes[0].set_title(f"Per verb: Model A vs typical children\nSpearman rho = {stat.spearman_combined:.2f} "
                      f"(p = {stat.p_combined:.2g}, n = {int(stat.verbs)})", loc="left")
    axes[0].set_xlabel("model: mean P(overregularised | correct, overreg.)")
    axes[0].set_ylabel("children: overregularised / (overreg. + correct)")

    ages = pd.read_csv(CORPUS / "child_overregularisation_by_age_typical.csv")
    axes[1].bar(range(len(ages)), ages["overregularisation_rate"], color=COLORS["irregular"], width=0.6)
    for i, row in ages.iterrows():
        axes[1].annotate(f"n={int(row['tokens'])}", (i, row["overregularisation_rate"]), ha="center",
                         xytext=(0, 3), textcoords="offset points", fontsize=7, color=MUTED)
    axes[1].set_xticks(range(len(ages)), ages["age_band"], rotation=30, fontsize=8)
    axes[1].set_ylabel("overregularisation rate")
    axes[1].set_title("Children (typical) by age", loc="left")
    axes[1].grid(axis="x", visible=False)

    for (condition, test_name), group in rate_curve.groupby(["condition", "test"]):
        color = COLORS["irregular"] if test_name == "participle" else "#6250d6"
        mean_band(axes[2], group, "epoch", "overregularisation_rate", color, CONDITION_STYLE[condition],
                  f"{test_name.replace('_', ' ')}, {CONDITION_LABEL[condition]}")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_ylabel("overregularised form beats correct")
    axes[2].set_title("Model by training (irregular verbs)", loc="left")
    x_axis(axes[2])
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "h4_children_vs_model.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------- novel verbs
def novel(data):
    part = data[data["test"] == "novel_participle"].copy()
    part["weak_preferred"] = (part[["correct", "error2"]].max(axis=1) > part["error"]).astype(int)
    part["voicing_correct"] = (part["correct"] > part["error2"]).astype(int)
    sp = data[data["test"] == "novel_simple_past"]
    past = sp[sp["context"] == "past"].set_index(["condition", "seed", "step", "pair_id"])
    present = sp[sp["context"] == "present"].set_index(["condition", "seed", "step", "pair_id"])
    pairs = past[["lemma", "intro", "epoch"]].copy()
    pairs["cue_shift"] = past["correct_vs_present"] - present["correct_vs_present"]
    pairs["voicing_correct"] = (past["correct"] > past["error"]).astype(int)
    pairs = pairs.reset_index()

    curve_part = part.groupby(["condition", "intro", "seed", "step"]).agg(
        epoch=("epoch", "first"), weak_preferred=("weak_preferred", "mean"),
        voicing_correct=("voicing_correct", "mean")).reset_index()
    curve_sp = pairs.groupby(["condition", "intro", "seed", "step"]).agg(
        epoch=("epoch", "first"), cue_shift=("cue_shift", "mean"),
        past_voicing_correct=("voicing_correct", "mean")).reset_index()
    curve_part.to_csv(TABLES / "novel_participle_curves.csv", index=False)
    curve_sp.to_csv(TABLES / "novel_simple_past_curves.csv", index=False)

    known = data[(data["test"] == "simple_past") & (data["verb_class"] == "regular")]
    kpast = known[known["context"] == "past"].set_index(["condition", "seed", "step", "pair_id"])
    kpres = known[known["context"] == "present"].set_index(["condition", "seed", "step", "pair_id"])
    kpairs = kpast[["lemma", "intro"]].copy()
    kpairs["cue_shift"] = kpast["correct_vs_present"] - kpres["correct_vs_present"]
    kpairs = kpairs.reset_index()

    rows = []
    for (condition, intro), group in final_step(part).groupby(["condition", "intro"]):
        verbs = group.groupby("lemma")[["weak_preferred", "voicing_correct"]].mean()
        sp_verbs = final_step(pairs[(pairs.condition == condition) & (pairs.intro == intro)]) \
            .groupby("lemma")[["cue_shift", "voicing_correct"]].mean()
        known_verbs = final_step(kpairs[(kpairs.condition == condition) & (kpairs.intro == intro)]) \
            .groupby("lemma")["cue_shift"].mean()
        rows.append({"condition": condition, "intro": intro, "nonce_verbs": len(verbs),
                     "participle_weak_over_strong": verbs["weak_preferred"].mean(),
                     "binomial_p_weak": stats.binomtest(int((verbs["weak_preferred"] > 0.5).sum()), len(verbs)).pvalue,
                     "participle_voicing_accuracy": verbs["voicing_correct"].mean(),
                     "past_voicing_accuracy": sp_verbs["voicing_correct"].mean(),
                     "nonce_cue_shift": sp_verbs["cue_shift"].mean(),
                     "nonce_cue_shift_wilcoxon_p": stats.wilcoxon(sp_verbs["cue_shift"]).pvalue,
                     "known_regular_cue_shift": known_verbs.mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES / "novel_summary.csv", index=False)
    report["novel"] = summary

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for condition in curve_part["condition"].unique():
        group = curve_part[(curve_part.condition == condition) & (curve_part.intro == 1)]
        mean_band(axes[0], group, "epoch", "weak_preferred", COLORS["novel_nonce"], CONDITION_STYLE[condition],
                  f"weak (ge-blimp-t) over strong (ge-blimp-en), {CONDITION_LABEL[condition]}")
        mean_band(axes[0], group, "epoch", "voicing_correct", "#6250d6", CONDITION_STYLE[condition],
                  f"correct 't kofschip voicing, {CONDITION_LABEL[condition]}")
        group = curve_sp[(curve_sp.condition == condition) & (curve_sp.intro == 1)]
        mean_band(axes[1], group, "epoch", "cue_shift", COLORS["novel_nonce"], CONDITION_STYLE[condition],
                  CONDITION_LABEL[condition])
    axes[0].axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("share of nonce verbs")
    axes[0].set_title("Nonce participles (with introduction)", loc="left")
    axes[0].legend(fontsize=7)
    axes[1].axhline(0, color=MUTED, linewidth=1)
    axes[1].set_ylabel("past-cue shift (nats)")
    axes[1].set_title("Nonce simple past: cue shift (with introduction)", loc="left")
    axes[1].legend(fontsize=8)
    for ax in axes:
        x_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "novel_verbs.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------- robustness & losses
def robustness(data):
    """Repeat the headline numbers with the introduction sentence."""
    rows = []
    last = final_step(data[data["verb_class"].isin(["irregular", "regular"])])
    for (condition, intro, verb_class), group in last.groupby(["condition", "intro", "verb_class"]):
        part = group[group["test"] == "participle"]
        past = group[(group["test"] == "simple_past") & (group["context"] == "past")]
        rows.append({"condition": condition, "intro": intro, "verb_class": verb_class,
                     "participle_accuracy": (part["correct_vs_error"] > 0).mean(),
                     "simple_past_past_context_accuracy": (past["winner"] == "correct").mean(),
                     "simple_past_overregularised_wins": (past["winner"] == "error").mean()})
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "robustness_intro.csv", index=False)
    report["robustness"] = table


def losses(history, tests):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (condition, domain), color in [(("speech_only", "speech"), COLORS["irregular"]),
                                       (("speech_and_books", "speech"), COLORS["irregular"]),
                                       (("speech_only", "books"), COLORS["regular"]),
                                       (("speech_and_books", "books"), COLORS["regular"])]:
        group = history[history["condition"] == condition]
        mean_band(ax, group, "epoch", f"{domain}_validation_loss", color, CONDITION_STYLE[condition],
                  f"{domain} validation, {CONDITION_LABEL[condition]}")
    ax.set_xlabel("training epochs")
    ax.set_ylabel("cross-entropy (nats / character)")
    ax.set_title("Validation loss", loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "validation_loss.png", dpi=160)
    plt.close(fig)
    tests.to_csv(TABLES / "test_losses.csv", index=False)
    report["test_loss"] = tests.groupby("condition")[["speech_test_loss", "books_test_loss"]].agg(["mean", "std"])


def main():
    global RUNS, TABLES, FIGURES
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    RUNS, TABLES, FIGURES = args.runs, args.out / "tables", args.out / "figures"
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    data, history, tests, _ = load_runs()
    data = add_choices(data)
    losses(history, tests)
    pairs = h1_tense(data)
    h2_regularity_frequency(data, pairs)
    shapes, rate_curve = h3_u_shape(data)
    h4_children(data, rate_curve)
    novel(data)
    robustness(data)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    for key, value in report.items():
        print(f"\n===== {key}")
        print(value.to_string() if hasattr(value, "to_string") else value)


if __name__ == "__main__":
    main()

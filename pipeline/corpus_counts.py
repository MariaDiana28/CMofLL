"""Corpus counts for the proposal's data questions and the child benchmark (H4).

1. Simple past vs present perfect in adult training speech (and books): for
   every inventory verb, tokens of the simple past and of the participle.
2. Per-verb training frequencies for each model condition (for H2).
3. Children's (TARGET_CHILD) overregularisations per verb and by age, compared
   with their correct irregular forms. Children's speech is never used in
   training; this is the human benchmark.

Matching is on whole lowercase words. Participles may carry a separable
particle (opgegeten, weggelopen), so ge- forms also match after a particle.
"""
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from verbs import all_known_rows, child_error_variants, past_forms_for_counting

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "two_model_outputs"
OUT = ROOT / "results" / "corpus"

ADULT_REAL_WORD_THRESHOLD = 3
AGE_EDGES = [0, 24, 30, 36, 42, 48, 60, 200]
AGE_LABELS = ["<2;0", "2;0-2;5", "2;6-2;11", "3;0-3;5", "3;6-3;11", "4;0-4;11", "5;0+"]
KINDS = ["correct_past", "correct_participle", "overregularised_past", "overregularised_participle", "hybrid"]
# Clinical (SLI, BiSLI, DS, HL) and bilingual (DutchArabic, DeHouwer, BiSLI)
# corpora. The "typical" benchmark excludes them; "all" keeps every target child.
NON_TYPICAL_CORPORA = {"SLI", "BiSLI", "DS", "HL", "DutchArabic-AarssenBos", "DeHouwer"}

PARTICLES = ["op", "af", "weg", "uit", "in", "aan", "mee", "terug", "om", "door", "over", "na",
             "toe", "neer", "binnen", "buiten", "langs", "voorbij", "rond", "kapot", "vast",
             "los", "dicht", "open", "thuis", "bij", "achter", "voor", "tegen", "omhoog", "omlaag"]


def tokenise(texts):
    counts = Counter()
    for text in texts:
        counts.update(re.findall(r"[^\W\d_]+", str(text).lower()))
    return counts


def count_form(counts, form, allow_particle):
    total = counts.get(form, 0)
    if allow_particle and form.startswith("ge"):
        for particle in PARTICLES:
            total += counts.get(particle + form, 0)
    return total


def verb_form_counts(counts, row):
    past_forms = past_forms_for_counting(row)
    result = {
        "present": count_form(counts, row["present"], False),
        "infinitive": count_form(counts, row["lemma"], False),
        "simple_past_tokens": sum(count_form(counts, form, False) for form in past_forms),
        "participle": count_form(counts, row["participle"], True),
        "past_counted_forms": "|".join(past_forms),
    }
    result["lemma_total"] = (result["present"] + result["infinitive"] + result["simple_past_tokens"]
                             + result["participle"])
    return result


def age_in_months(age):
    match = re.match(r"(\d+);(\d+)", str(age))
    if not match:
        return None
    return int(match.group(1)) * 12 + int(match.group(2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    verbs = all_known_rows()

    sources = {
        "speech_only_train": pd.read_csv(DATA / "speech_only_training_sequences.csv", keep_default_na=False)["text_clean"],
        "speech_and_books_train": pd.read_csv(DATA / "speech_and_books_training_sequences.csv", keep_default_na=False)["text_clean"],
    }
    child = pd.read_csv(DATA / "child_utterances_raw.csv", keep_default_na=False)
    adult_all = pd.read_csv(DATA / "adult_utterances_raw.csv", keep_default_na=False)
    sources["children_all"] = child["text"]
    sources["adults_all_raw"] = adult_all["text"]

    # Candidate error spellings, minus any that adults use repeatedly: those
    # are real words (e.g. wees + t -> geweest, the participle of zijn).
    adult_counts = tokenise(adult_all["text"])
    error_variants, dropped = {}, []
    for row in verbs:
        if row["verb_class"] != "irregular":
            continue
        kept = {}
        for form, kind in child_error_variants(row).items():
            if count_form(adult_counts, form, True) >= ADULT_REAL_WORD_THRESHOLD:
                dropped.append({"lemma": row["lemma"], "form": form, "kind": kind,
                                "adult_count": count_form(adult_counts, form, True)})
            else:
                kept[form] = kind
        error_variants[row["lemma"]] = kept
    pd.DataFrame(dropped).to_csv(OUT / "error_forms_dropped_as_real_words.csv", index=False)
    print("Error spellings dropped because adults use them:", dropped)

    # ---- 1 & 2: form frequencies per source
    rows = []
    source_counts = {}
    for source, texts in sources.items():
        counts = tokenise(texts)
        source_counts[source] = counts
        total_words = sum(counts.values())
        for row in verbs:
            forms = verb_form_counts(counts, row)
            variants = error_variants.get(row["lemma"], {})
            forms["overregularised"] = sum(count_form(counts, f, True) for f, k in variants.items() if k != "hybrid")
            forms["hybrid"] = sum(count_form(counts, f, True) for f, k in variants.items() if k == "hybrid")
            rows.append({"source": source, "lemma": row["lemma"], "verb_class": row["verb_class"],
                         "total_words_in_source": total_words, **forms})
    freq = pd.DataFrame(rows)
    freq["simple_past_share_of_past_reference"] = freq["simple_past_tokens"] / (
        freq["simple_past_tokens"] + freq["participle"]).replace(0, pd.NA)
    freq.to_csv(OUT / "verb_frequencies.csv", index=False)

    summary = freq.groupby(["source", "verb_class"])[["simple_past_tokens", "participle", "present",
                                                       "overregularised", "hybrid"]].sum()
    summary["simple_past_share"] = summary["simple_past_tokens"] / (summary["simple_past_tokens"] + summary["participle"])
    summary.to_csv(OUT / "simple_past_vs_perfect_summary.csv")
    print(summary)

    # ---- 3: children's errors by verb and age
    child = child.copy()
    child["age_months"] = child["age_estimate"].map(age_in_months)
    child["words"] = child["text"].map(lambda t: re.findall(r"[^\W\d_]+", str(t).lower()))
    # One lookup table: word form -> (lemma, kind). Real forms take priority.
    lookup = {}
    for row in [v for v in verbs if v["verb_class"] == "irregular"]:
        for form, kind in error_variants[row["lemma"]].items():
            lookup[form] = (row["lemma"], kind)
        lookup[row["participle"]] = (row["lemma"], "correct_participle")
        for form in past_forms_for_counting(row):
            lookup[form] = (row["lemma"], "correct_past")
    error_rows = []
    for index, words in child["words"].items():
        for word in words:
            match = lookup.get(word)
            if match is None and "ge" in word:
                # Separable particle + participle: opgegeten, weggeloopt.
                for particle in PARTICLES:
                    if word.startswith(particle + "ge"):
                        candidate = lookup.get(word[len(particle):])
                        if candidate and candidate[1] in ("correct_participle", "overregularised_participle", "hybrid"):
                            match = candidate
                        break
            if match:
                error_rows.append({"lemma": match[0], "kind": match[1], "form": word,
                                   "record_id": child.at[index, "record_id"],
                                   "corpus": child.at[index, "record_id"].split("/")[0],
                                   "age_months": child.at[index, "age_months"],
                                   "utterance": child.at[index, "text"]})
    tokens = pd.DataFrame(error_rows)

    tokens["typical"] = ~tokens["corpus"].isin(NON_TYPICAL_CORPORA)
    tokens["age_band"] = pd.cut(tokens["age_months"], AGE_EDGES, labels=AGE_LABELS)
    tokens["is_error"] = tokens["kind"].str.startswith("overregularised")
    tokens.to_csv(OUT / "child_irregular_tokens.csv", index=False)
    irregular_lemmas = [v["lemma"] for v in verbs if v["verb_class"] == "irregular"]
    for subset, table in [("all", tokens), ("typical", tokens[tokens["typical"]])]:
        per_verb = table.pivot_table(index="lemma", columns="kind", values="form", aggfunc="size", fill_value=0)
        per_verb = per_verb.reindex(index=irregular_lemmas, columns=KINDS, fill_value=0)
        per_verb["past_errors"] = per_verb["overregularised_past"]
        per_verb["participle_errors"] = per_verb["overregularised_participle"]
        per_verb["all_errors"] = per_verb["past_errors"] + per_verb["participle_errors"]
        per_verb["all_correct"] = per_verb["correct_past"] + per_verb["correct_participle"]
        per_verb["scored_tokens"] = per_verb["all_errors"] + per_verb["all_correct"]
        per_verb["child_overregularisation_rate"] = per_verb["all_errors"] / per_verb["scored_tokens"].where(per_verb["scored_tokens"] > 0)
        per_verb.to_csv(OUT / f"child_overregularisation_by_verb_{subset}.csv")
        print("Children,", subset)
        print(per_verb.sort_values("all_errors", ascending=False).head(12)[["correct_past", "correct_participle", "past_errors", "participle_errors", "hybrid", "child_overregularisation_rate"]])

        scored = table[table["kind"] != "hybrid"]
        by_age = scored.groupby("age_band", observed=False).agg(
            tokens=("is_error", "size"), errors=("is_error", "sum"),
            corpora=("corpus", "nunique"), sessions=("record_id", "nunique"))
        by_age["overregularisation_rate"] = by_age["errors"] / by_age["tokens"]
        by_age.to_csv(OUT / f"child_overregularisation_by_age_{subset}.csv")
        print(by_age)

    per_corpus = tokens[tokens["kind"] != "hybrid"].groupby("corpus").agg(
        tokens=("is_error", "size"), errors=("is_error", "sum"),
        median_age_months=("age_months", "median"))
    per_corpus["overregularisation_rate"] = per_corpus["errors"] / per_corpus["tokens"]
    per_corpus.to_csv(OUT / "child_overregularisation_by_corpus.csv")

    utterances_by_age = child.groupby(pd.cut(child["age_months"], AGE_EDGES, labels=AGE_LABELS), observed=False).size()
    utterances_by_age.to_csv(OUT / "child_utterances_by_age.csv")


if __name__ == "__main__":
    main()

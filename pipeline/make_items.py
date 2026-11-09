"""Build the frozen evaluation set (results/items/evaluation_items.csv).

Three tests, each scored as log P(candidate + boundary | BOS + prompt):

simple_past  Paired contexts that differ only in the time cue (gisteren/toen vs
             nu). Candidates: correct past, present, and for irregular verbs
             the overregularised past (loopte).
participle   Present-perfect contexts (spoken Dutch prefers the perfect).
             Irregular: gelopen vs geloopt. Regular: gemaakt vs gemaken.
             Candidates are of near-equal length, so this is the cleanest
             test of overregularisation.
novel        Verbs absent from all training text (rare real verbs and nonce
             verbs). Do learners apply the regular pattern, with the right
             't kofschip voicing?

Every frame is used with and without an introduction sentence ("kijk hij gaat
lopen. "), as the proposal asks for prompts that introduce the verb. The
no-intro version is the primary analysis for known verbs because repeating the
infinitive favours copying it (ge + lopen).

Hyperparameters are chosen on validation loss only, never on these items.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from verbs import (NOVEL_AUX, NOVEL_CANDIDATES, NOVEL_COMPLEMENT, all_known_rows,
                   strong_participle_from_infinitive, weak_past, weak_participle)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "two_model_outputs"

PAST_FRAMES = [
    # frame id, past-context template, present-context template, boundary
    ("know", "ik weet dat hij gisteren {compl} ", "ik weet dat hij nu {compl} ", "."),
    ("say", "mama zegt dat hij gisteren {compl} ", "mama zegt dat hij nu {compl} ", "."),
    ("then", "en toen ", "en nu ", " "),
]
PARTICIPLE_FRAMES = [
    ("perfect_main", "hij {aux} gisteren {compl} ", "."),
    ("perfect_question", "{aux2} jij al {compl} ", "?"),
    ("perfect_sub", "mama zegt dat hij {compl} ", " "),
]
AUX2 = {"heeft": "heb", "is": "ben"}


def training_texts():
    """Return all training texts and the characters known to BOTH models."""
    texts, character_sets = [], []
    for name in ["speech_only_training_sequences.csv", "speech_and_books_training_sequences.csv"]:
        table = pd.read_csv(DATA / name, keep_default_na=False)
        texts.extend(table["text_clean"].tolist())
        character_sets.append(set("".join(table["text_clean"])))
    return texts, set.intersection(*character_sets)


def word_counts(texts):
    counts = {}
    for text in texts:
        for word in re.findall(r"[^\W\d_]+", text.lower()):
            counts[word] = counts.get(word, 0) + 1
    return counts


def novel_rows(counts):
    rows, rejected = [], []
    for lemma, pres3, stem, voice, kind in NOVEL_CANDIDATES:
        other = "d" if voice == "t" else "t"
        row = {
            "lemma": lemma, "verb_class": "novel_" + kind, "present": pres3,
            "past": weak_past(stem, voice), "participle": weak_participle(stem, voice),
            "stem": stem, "voice": voice, "aux": NOVEL_AUX, "complement": NOVEL_COMPLEMENT,
            "past_error": weak_past(stem, other),
            "participle_error": strong_participle_from_infinitive(lemma),
            "participle_error2": weak_participle(stem, other),
        }
        forms = [lemma, pres3, row["past"], row["participle"], row["past"] + "n", stem]
        seen = {form: counts.get(form, 0) for form in forms if counts.get(form, 0) > 0}
        if seen:
            rejected.append((lemma, seen))
        else:
            rows.append(row)
    return rows, rejected


def build_items(verb_rows):
    items = []
    for row in verb_rows:
        intro_text = "kijk hij gaat " + row["lemma"] + ". "
        for intro in [0, 1]:
            prefix = intro_text if intro else ""
            for frame, past_t, pres_t, boundary in PAST_FRAMES:
                pair_id = f"{row['lemma']}|simple_past|{frame}|intro{intro}"
                for context, template in [("past", past_t), ("present", pres_t)]:
                    items.append({
                        "item_id": pair_id + "|" + context, "pair_id": pair_id,
                        "lemma": row["lemma"], "verb_class": row["verb_class"],
                        "test": "simple_past", "frame": frame, "intro": intro,
                        "context": context,
                        "prompt": prefix + template.format(compl=row["complement"]),
                        "boundary": boundary,
                        "cand_correct": row["past"], "cand_present": row["present"],
                        "cand_error": row["past_error"], "cand_error2": "",
                    })
            for frame, template, boundary in PARTICIPLE_FRAMES:
                pair_id = f"{row['lemma']}|participle|{frame}|intro{intro}"
                items.append({
                    "item_id": pair_id + "|perfect", "pair_id": pair_id,
                    "lemma": row["lemma"], "verb_class": row["verb_class"],
                    "test": "participle", "frame": frame, "intro": intro,
                    "context": "perfect",
                    "prompt": prefix + template.format(aux=row["aux"], aux2=AUX2[row["aux"]],
                                                       compl=row["complement"]),
                    "boundary": boundary,
                    "cand_correct": row["participle"], "cand_present": "",
                    "cand_error": row["participle_error"],
                    "cand_error2": row.get("participle_error2", ""),
                })
    table = pd.DataFrame(items)
    novel = table["verb_class"].str.startswith("novel")
    table.loc[novel, "test"] = "novel_" + table.loc[novel, "test"]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "items")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    texts, vocabulary = training_texts()
    counts = word_counts(texts)
    known = all_known_rows()
    novel, rejected = novel_rows(counts)
    for lemma, seen in rejected:
        print("Novel candidate rejected (occurs in training):", lemma, seen)
    items = build_items(known + novel)

    # Sanity checks: distinct candidates, characters known to both models.
    problems = []
    for _, item in items.iterrows():
        cands = [c for c in [item.cand_correct, item.cand_present, item.cand_error, item.cand_error2] if c]
        if len(set(cands)) != len(cands):
            problems.append(("duplicate candidates", item.item_id, cands))
        for text in [item.prompt, item.boundary] + cands:
            for character in text:
                if character not in vocabulary:
                    problems.append(("unknown character", item.item_id, character))
    if problems:
        for problem in problems[:20]:
            print(problem)
        raise SystemExit("Item problems found; fix the inventory.")

    # The prompts must never occur in training: check every full sentence.
    joined = "\n".join(t.lower() for t in texts)
    leaks = []
    for _, item in items.iterrows():
        for cand in [item.cand_correct, item.cand_present, item.cand_error, item.cand_error2]:
            if cand:
                sentence = (item.prompt + cand + item.boundary).strip().lower()
                if len(sentence) > 15 and sentence in joined:
                    leaks.append((item.item_id, sentence))
    pd.DataFrame(leaks, columns=["item_id", "sentence"]).to_csv(args.output / "training_overlap.csv", index=False)
    print("Item sentences found verbatim in training text:", len(leaks))

    items.to_csv(args.output / "evaluation_items.csv", index=False)
    verb_table = pd.DataFrame(known + novel)
    verb_table.to_csv(args.output / "verb_inventory.csv", index=False)
    print(items.groupby(["test", "verb_class"]).size())
    print("Saved", len(items), "items for", verb_table["lemma"].nunique(), "verbs to", args.output)


if __name__ == "__main__":
    main()

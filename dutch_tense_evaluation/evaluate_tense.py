"""Paired Dutch tense development evaluation for the notebook's LSTM checkpoints."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def read_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        pairs = list(csv.DictReader(file))
    required = {"pair_id", "lemma", "verb_type", "past_prompt", "present_prompt",
                "past_form", "present_form", "overregularised_form"}
    if not pairs or not required.issubset(pairs[0]):
        raise ValueError("Missing required CSV columns: " + repr(sorted(required)))
    seen_ids = set()
    for pair in pairs:
        if pair["pair_id"] in seen_ids:
            raise ValueError("Duplicate pair ID: " + pair["pair_id"])
        seen_ids.add(pair["pair_id"])
        for column in ["past_prompt", "present_prompt"]:
            if not pair[column].endswith(" "):
                raise ValueError("Prompts must end in a space: " + pair["pair_id"])
        forms = [pair["past_form"], pair["present_form"]]
        if pair["verb_type"] not in ["regular", "irregular"]:
            raise ValueError("Unexpected verb_type")
        if pair["verb_type"] == "irregular":
            if not pair["overregularised_form"]:
                raise ValueError("Irregular pair needs an overregularised form")
            forms.append(pair["overregularised_form"])
        elif pair["overregularised_form"]:
            raise ValueError("A regular past must not be duplicated as an error candidate")
        if len(set(forms)) != len(forms):
            raise ValueError("Candidate forms must differ")
        for form in forms:
            if not form or form.strip() != form or " " in form:
                raise ValueError("Expected one-word candidates")
        if pair["past_prompt"] == pair["present_prompt"]:
            raise ValueError("Paired contexts must differ")
    return pairs


def relative_probabilities(scores):
    largest_score = max(scores.values())
    weights = {}
    for label, score in scores.items():
        weights[label] = math.exp(score - largest_score)
    total = sum(weights.values())
    probabilities = {}
    for label, weight in weights.items():
        probabilities[label] = weight / total
    return probabilities


def winner(scores):
    largest_score = max(scores.values())
    winners = []
    for label, score in scores.items():
        if abs(score - largest_score) <= 1e-8:
            winners.append(label)
    if len(winners) == 1:
        return winners[0]
    return "tie"


def make_pair_result(base, context_scores):
    past_scores = context_scores["past"]
    present_scores = context_scores["present"]
    past_log_odds = past_scores["past"] - past_scores["present"]
    present_log_odds = present_scores["past"] - present_scores["present"]
    shift = past_log_odds - present_log_odds
    past_winner = winner(past_scores)
    present_winner = winner(present_scores)
    result = dict(base)
    result.update({
        "past_context_log_odds": past_log_odds,
        "present_context_log_odds": present_log_odds,
        "past_cue_shift": shift,
        "positive_cue_shift": int(shift > 1e-8),
        "past_vs_present_correct_in_both": int(past_log_odds > 0 and present_log_odds < 0),
        "all_candidates_correct_in_both": int(past_winner == "past" and present_winner == "present"),
    })
    return result


def count_rows(rows, column, expected_value=1):
    count = 0
    for row in rows:
        if row[column] == expected_value:
            count += 1
    return count


def total_column(rows, column):
    total = 0.0
    for row in rows:
        total += row[column]
    return total


def checkpoint_number(path):
    return int(path.stem.split("_")[-1])


def summarise(choice_rows, pair_rows):
    groups = defaultdict(list)
    for row in choice_rows:
        key = (row["checkpoint"], row["step"], row["epoch"], row["verb_type"], row["context"])
        groups[key].append(row)
    context_summary = []
    for key, rows in groups.items():
        checkpoint, step, epoch, kind, context = key
        count = len(rows)
        context_summary.append({
            "checkpoint": checkpoint, "step": step, "epoch": epoch,
            "verb_type": kind, "context": context, "items": count,
            "raw_accuracy": count_rows(rows, "raw_correct") / count,
            "mean_score_accuracy_diagnostic": count_rows(rows, "mean_correct") / count,
            "past_choice_rate": count_rows(rows, "raw_winner", "past") / count,
            "present_choice_rate": count_rows(rows, "raw_winner", "present") / count,
            "overregularised_choice_rate": count_rows(rows, "raw_winner", "overregularised") / count,
            "tie_rate": count_rows(rows, "raw_winner", "tie") / count,
        })
    groups = defaultdict(list)
    for row in pair_rows:
        key = (row["checkpoint"], row["step"], row["epoch"], row["verb_type"])
        groups[key].append(row)
    paired_summary = []
    for key, rows in groups.items():
        checkpoint, step, epoch, kind = key
        count = len(rows)
        paired_summary.append({
            "checkpoint": checkpoint, "step": step, "epoch": epoch,
            "verb_type": kind, "pairs": count,
            "mean_past_cue_shift": total_column(rows, "past_cue_shift") / count,
            "positive_cue_shift_rate": count_rows(rows, "positive_cue_shift") / count,
            "past_vs_present_correct_in_both_rate": count_rows(rows, "past_vs_present_correct_in_both") / count,
            "all_candidates_correct_in_both_rate": count_rows(rows, "all_candidates_correct_in_both") / count,
        })
    return context_summary, paired_summary


def write_rows(path, rows):
    if not rows:
        raise ValueError("No results to save: " + str(path))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trust-local-checkpoints", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    pairs = read_pairs(args.pairs)
    print("Validated", len(pairs), "pairs /", 2 * len(pairs), "contexts.", flush=True)
    if args.validate_only:
        return
    if not args.checkpoints or not args.output or not args.trust_local_checkpoints:
        parser.error("Supply checkpoint/output folders and --trust-local-checkpoints for your own checkpoints.")

    import torch
    from torch import nn

    class CharacterLSTM(nn.Module):
        def __init__(self, vocab_size, embedding_dim=64, hidden_size=256,
                     num_layers=2, dropout=0.2, pad_id=0):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
            lstm_dropout = 0.0
            if num_layers > 1:
                lstm_dropout = dropout
            self.lstm = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size,
                                num_layers=num_layers, dropout=lstm_dropout, batch_first=True)
            self.output = nn.Linear(hidden_size, vocab_size)

        def forward(self, inputs):
            embeddings = self.embedding(inputs)
            outputs, hidden = self.lstm(embeddings)
            return self.output(outputs)

    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    paths = list(args.checkpoints.glob("step_*.pt"))
    paths.sort(key=checkpoint_number)
    if not paths:
        raise ValueError("No step_*.pt checkpoints found")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output folder is not empty. Use a new folder to preserve earlier results.")
    args.output.mkdir(parents=True, exist_ok=True)

    candidate_rows = []
    choice_rows = []
    pair_rows = []
    checkpoint_metadata = []
    expected_vocabulary = None

    for path in paths:
        # The notebook checkpoints contain Python/NumPy RNG state.
        # Only use this full pickle load for checkpoints you created yourself.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        vocabulary = checkpoint["stoi"]
        if expected_vocabulary is None:
            expected_vocabulary = vocabulary
        elif vocabulary != expected_vocabulary:
            raise ValueError("Different vocabularies in one checkpoint folder")
        unknown = set()
        for pair in pairs:
            for column in ["past_prompt", "present_prompt", "past_form", "present_form", "overregularised_form"]:
                for character in pair[column] + ".":
                    if character not in vocabulary:
                        unknown.add(character)
        if unknown:
            raise ValueError("Unknown evaluation characters: " + repr(sorted(unknown)))
        model = CharacterLSTM(**checkpoint["model_config"], pad_id=vocabulary["<PAD>"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()

        @torch.no_grad()
        def candidate_score(prompt, form):
            # Only the candidate and its final dot are scored.
            # Prefix probabilities are excluded; no EOS is scored.
            prefix = [vocabulary["<BOS>"]]
            for character in prompt:
                prefix.append(vocabulary[character])
            continuation = []
            for character in form + ".":
                continuation.append(vocabulary[character])
            sequence = prefix + continuation
            inputs = torch.tensor([sequence[:-1]], dtype=torch.long, device=device)
            log_probs = model(inputs).log_softmax(dim=-1)[0]
            positions = torch.arange(len(prefix) - 1, len(sequence) - 1, device=device)
            targets = torch.tensor(continuation, dtype=torch.long, device=device)
            total = log_probs[positions, targets].double().sum().item()
            return total, total / len(continuation)

        checkpoint_info = {
            "path": str(path.resolve()), "condition": checkpoint.get("condition", "not_recorded"),
            "step": checkpoint["global_step"], "epoch": checkpoint["epoch"],
            "vocabulary_size": checkpoint["model_config"]["vocab_size"],
            "validation_domain_losses": checkpoint.get("validation_domain_losses"),
        }
        checkpoint_metadata.append(checkpoint_info)
        print("Scoring", path.name, "condition:", checkpoint_info["condition"], flush=True)

        for pair in pairs:
            base = {"checkpoint": path.name, "condition": checkpoint_info["condition"],
                    "step": checkpoint["global_step"], "epoch": checkpoint["epoch"],
                    "pair_id": pair["pair_id"], "lemma": pair["lemma"], "verb_type": pair["verb_type"]}
            forms = {"past": pair["past_form"], "present": pair["present_form"]}
            if pair["overregularised_form"]:
                forms["overregularised"] = pair["overregularised_form"]
            context_scores = {}
            for context in ["past", "present"]:
                prompt = pair[context + "_prompt"]
                raw_scores = {}
                mean_scores = {}
                for label, form in forms.items():
                    raw_scores[label], mean_scores[label] = candidate_score(prompt, form)
                context_scores[context] = raw_scores
                probabilities = relative_probabilities(raw_scores)
                raw_winner = winner(raw_scores)
                mean_winner = winner(mean_scores)
                for label, form in forms.items():
                    row = dict(base)
                    row.update({"context": context, "prompt": prompt, "candidate_type": label,
                                "candidate": form, "scored_characters": len(form) + 1,
                                "log_probability": raw_scores[label],
                                "mean_log_probability_diagnostic": mean_scores[label],
                                "relative_candidate_probability": probabilities[label]})
                    candidate_rows.append(row)
                row = dict(base)
                row.update({"context": context, "raw_winner": raw_winner,
                            "mean_winner_diagnostic": mean_winner,
                            "raw_correct": int(raw_winner == context),
                            "mean_correct": int(mean_winner == context),
                            "past_vs_present_log_odds": raw_scores["past"] - raw_scores["present"]})
                if "overregularised" in raw_scores:
                    row["overregularised_vs_past_log_odds"] = raw_scores["overregularised"] - raw_scores["past"]
                else:
                    row["overregularised_vs_past_log_odds"] = ""
                choice_rows.append(row)
            pair_rows.append(make_pair_result(base, context_scores))
        del model

    context_summary, paired_summary = summarise(choice_rows, pair_rows)
    write_rows(args.output / "candidate_scores.csv", candidate_rows)
    write_rows(args.output / "context_choices.csv", choice_rows)
    write_rows(args.output / "paired_results.csv", pair_rows)
    write_rows(args.output / "context_summary.csv", context_summary)
    write_rows(args.output / "paired_summary.csv", paired_summary)
    metadata = {"evaluation_status": "constructed development probes; needs Dutch review",
                "pairs_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest(),
                "scoring": "log P(candidate + dot | BOS + prompt); no EOS",
                "device": str(device), "torch_version": str(torch.__version__),
                "checkpoints": checkpoint_metadata}
    (args.output / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Saved evaluation to", args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()

"""Train one character-level LSTM and score all probes during training.

Same model, vocabulary rules and special tokens as the group notebook
(babylm_nld_group_walkthrough.ipynb), so results are comparable.

Two modes:
  --mode sweep  : validation loss once per epoch, early stopping. Used only to
                  choose hyperparameters and the number of epochs.
  --mode final  : fixed epochs, probes + validation at log-spaced steps, test
                  loss at the end, final weights saved.
"""
import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "two_model_outputs"
ITEMS = ROOT / "results" / "items" / "evaluation_items.csv"
MAX_BOOK_CHARACTERS = 200
SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
PAD, UNK, BOS, EOS = 0, 1, 2, 3
# Create this file to stop gracefully: the current run saves a checkpoint and the
# probe scores so far (marked partial), and run_experiments.py starts no new runs.
STOP_FILE = ROOT / "results" / "STOP"
STOP_CHECK_EVERY = 250


class StopRequested(Exception):
    pass


# ---------------------------------------------------------------- data
def make_book_sequences(book_text):
    """Identical to the notebook: sentence-ish pieces of at most 200 characters."""
    sequences = []
    for sentence_piece in re.split(r"(?<=[.!?])\s+", book_text):
        current = ""
        for word in sentence_piece.split():
            if current == "":
                current = word
            elif len(current + " " + word) <= MAX_BOOK_CHARACTERS:
                current = current + " " + word
            else:
                sequences.append(current)
                current = word
        if current:
            sequences.append(current)
    return sequences


def load_texts(condition):
    training_file = {"speech_only": "speech_only_training_sequences.csv",
                     "speech_and_books": "speech_and_books_training_sequences.csv"}[condition]
    train = pd.read_csv(DATA / training_file, keep_default_na=False)["text_clean"].tolist()
    held_out = {}
    for split in ["validation", "test"]:
        speech = pd.read_csv(DATA / f"adult_{split}.csv", keep_default_na=False)
        held_out[split] = {"speech": speech["text_clean"].tolist()}
    books = pd.read_csv(DATA / "book_document_splits.csv", keep_default_na=False)
    for split in ["validation", "test"]:
        pieces = []
        for text in books.loc[books["split"] == split, "text_clean"]:
            pieces.extend(make_book_sequences(text))
        held_out[split]["books"] = pieces
    return train, held_out


AGE_STAGE_EDGES = [24, 30, 36, 42, 48, 60, math.inf]  # months; the child benchmark's age bands


def load_train_ages(condition):
    """Target child's age (months) for every training utterance, in load_texts order."""
    if condition != "speech_only":
        raise SystemExit("--curriculum age is defined for speech_only only")
    train = pd.read_csv(DATA / "speech_only_training_sequences.csv", keep_default_na=False)
    raw = pd.read_csv(DATA / "adult_utterances_raw.csv", usecols=["record_id", "age_estimate"],
                      keep_default_na=False).drop_duplicates("record_id")

    def months(age):
        match = re.match(r"(\d+);(\d+)", str(age))
        return int(match[1]) * 12 + int(match[2]) if match else np.nan

    age_of = dict(zip(raw["record_id"], raw["age_estimate"].map(months)))
    return np.array([age_of.get(record, np.nan) for record in train["record_id"]], dtype=float)


def age_schedule(ages, lengths, total_steps):
    """Stage of each utterance, and the cumulative step at which each stage ends.

    Stage k trains on every utterance addressed to children younger than the
    k-th edge (a growing pool, like accumulating experience). Each stage gets
    updates in proportion to the characters it adds. Utterances with unknown
    age join in the last stage.
    """
    last = len(AGE_STAGE_EDGES) - 1
    stage_of = np.array([last if np.isnan(a) else next(i for i, e in enumerate(AGE_STAGE_EDGES) if a < e)
                         for a in ages])
    characters = np.bincount(stage_of, weights=lengths, minlength=len(AGE_STAGE_EDGES))
    stage_ends = np.floor(total_steps * np.cumsum(characters) / characters.sum()).astype(int)
    stage_ends[-1] = total_steps
    return stage_of, stage_ends.tolist()


def curriculum_batches(encoded, stage_of, stage_ends, batch_size, generator):
    step = 0
    for stage, end in enumerate(stage_ends):
        pool = [encoded[i] for i in np.flatnonzero(stage_of <= stage)]
        while step < end:
            for batch in batches(pool, batch_size, generator):
                if step >= end:
                    break
                yield stage, batch
                step += 1


def make_vocabulary(texts):
    counts = Counter()
    for text in texts:
        counts.update(text)
    itos = SPECIALS + sorted(counts)
    return {token: index for index, token in enumerate(itos)}, itos


def encode(text, stoi):
    return [BOS] + [stoi.get(character, UNK) for character in text] + [EOS]


def batches(encoded, batch_size, generator=None):
    order = list(range(len(encoded)))
    if generator is not None:
        generator.shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = [encoded[i] for i in order[start:start + batch_size]]
        inputs = pad_sequence([torch.tensor(s[:-1]) for s in chunk], batch_first=True, padding_value=PAD)
        targets = pad_sequence([torch.tensor(s[1:]) for s in chunk], batch_first=True, padding_value=PAD)
        yield inputs, targets


# ---------------------------------------------------------------- model
class CharacterLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers,
                            dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, inputs):
        outputs, _ = self.lstm(self.embedding(inputs))
        return self.output(outputs)


@torch.no_grad()
def mean_loss(model, encoded, device, batch_size=512):
    model.eval()
    total, count = 0.0, 0
    # Sort by length so padding is small; the mean is unaffected.
    encoded = sorted(encoded, key=len)
    for inputs, targets in batches(encoded, batch_size):
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                           ignore_index=PAD, reduction="sum")
        total += loss.item()
        count += int((targets != PAD).sum().item())
    model.train()
    return total / count


# ---------------------------------------------------------------- probes
CANDIDATE_COLUMNS = {"correct": "cand_correct", "present": "cand_present",
                     "error": "cand_error", "error2": "cand_error2"}


def build_probe_batch(items, stoi):
    """One row per (item, candidate): BOS + prompt + candidate + boundary."""
    rows, sequences, spans = [], [], []
    unknown = {c for text in items[["prompt", "boundary"] + list(CANDIDATE_COLUMNS.values())].values.ravel()
               for c in text if c not in stoi}
    if unknown:
        print("WARNING: probe characters outside the vocabulary (scored as UNK):", sorted(unknown), flush=True)
    for item in items.itertuples(index=False):
        prefix = [BOS] + [stoi.get(c, UNK) for c in item.prompt]
        for label, column in CANDIDATE_COLUMNS.items():
            form = getattr(item, column)
            if not form:
                continue
            continuation = [stoi.get(c, UNK) for c in form + item.boundary]
            rows.append((item.item_id, label, form))
            sequences.append(prefix + continuation)
            spans.append((len(prefix), len(prefix) + len(continuation)))
    return rows, sequences, spans


@torch.no_grad()
def score_probes(model, probe, device, batch_size=1024):
    rows, sequences, spans = probe
    model.eval()
    scores = np.zeros(len(sequences))
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        tensor = pad_sequence([torch.tensor(s) for s in chunk], batch_first=True, padding_value=PAD).to(device)
        log_probs = model(tensor[:, :-1]).log_softmax(-1)
        targets = tensor[:, 1:]
        token_scores = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).double().cpu().numpy()
        for offset, (begin, end) in enumerate(spans[start:start + batch_size]):
            # Target position j predicts token j+1, so the continuation
            # tokens [begin, end) are predicted at positions [begin-1, end-1).
            scores[start + offset] = token_scores[offset, begin - 1:end - 1].sum()
    model.train()
    return scores


def evaluation_steps(total_steps, every):
    steps = {0, total_steps}
    value = 10.0
    while value < total_steps:
        steps.add(int(round(value)))
        value *= 1.35
    steps.update(range(every, total_steps, every))
    return sorted(s for s in steps if s <= total_steps)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["speech_only", "speech_and_books"], default="speech_only")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--mode", choices=["sweep", "final"], default="final")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="debug: use only N training/held-out texts")
    parser.add_argument("--curriculum", choices=["none", "age"], default="none",
                        help="age: present speech in order of the target child's age (growing pool); "
                             "same total number of updates as --epochs of shuffled training")
    args = parser.parse_args()
    if args.curriculum == "age" and args.mode != "final":
        raise SystemExit("--curriculum age is only used with --mode final")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "stopped_note.txt").unlink(missing_ok=True)  # stale note from an earlier stopped attempt
    torch.set_num_threads(4)  # several runs share the machine; avoid thread oversubscription
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_texts, held_out = load_texts(args.condition)
    ages = load_train_ages(args.condition) if args.curriculum == "age" else None
    if args.limit:
        train_texts = train_texts[:args.limit]
        ages = ages[:args.limit] if ages is not None else None
        held_out = {s: {d: t[:args.limit // 4] for d, t in v.items()} for s, v in held_out.items()}
    stoi, itos = make_vocabulary(train_texts)
    train_encoded = [encode(t, stoi) for t in train_texts]
    validation = {k: [encode(t, stoi) for t in v] for k, v in held_out["validation"].items()}
    config = {"vocab_size": len(itos), "embedding_dim": 64, "hidden_size": args.hidden,
              "num_layers": args.layers, "dropout": args.dropout}
    model = CharacterLSTM(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)
    order_rng = random.Random(args.seed)

    steps_per_epoch = math.ceil(len(train_encoded) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    stage_of, stage_ends = None, None
    if args.curriculum == "age":
        stage_of, stage_ends = age_schedule(ages, np.array([len(t) for t in train_texts]), total_steps)
    settings = dict(vars(args), output=str(args.output), device=str(device), config=config,
                    steps_per_epoch=steps_per_epoch, training_characters=sum(map(len, train_texts)),
                    curriculum_stage_ends=stage_ends, curriculum_age_edges_months=AGE_STAGE_EDGES[:-1])
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    probe, probe_rows, eval_steps = None, [], set()
    if args.mode == "final":
        items = pd.read_csv(ITEMS, keep_default_na=False)
        probe = build_probe_batch(items, stoi)
        eval_steps = set(evaluation_steps(total_steps, args.eval_every))
    history = []

    def record(step, epoch):
        row = {"step": step, "epoch": epoch, "characters_seen": characters_seen, "stage": stage}
        for domain, encoded in validation.items():
            row[f"{domain}_validation_loss"] = mean_loss(model, encoded, device)
        history.append(row)
        pd.DataFrame(history).to_csv(args.output / "history.csv", index=False)
        if probe is not None:
            scores = score_probes(model, probe, device)
            for (item_id, label, form), score in zip(probe[0], scores):
                probe_rows.append((step, item_id, label, form, score))
        print(f"step {step} epoch {epoch:.3f} speech_val {row['speech_validation_loss']:.4f} "
              f"books_val {row['books_validation_loss']:.4f} ({time.perf_counter() - start:.0f}s)", flush=True)
        return row

    def train_step(inputs, targets):
        nonlocal characters_seen, step
        # Count on the CPU tensor: a .item() on GPU data would sync every step.
        characters_seen += int((targets != PAD).sum())
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step in eval_steps and step != total_steps:
            record(step, step / steps_per_epoch)
        if step % STOP_CHECK_EVERY == 0 and STOP_FILE.exists():
            raise StopRequested

    def run_training_loops():
        nonlocal stage, best, bad_epochs
        if args.curriculum == "age":
            for stage, (inputs, targets) in curriculum_batches(train_encoded, stage_of, stage_ends,
                                                               args.batch_size, order_rng):
                train_step(inputs, targets)
            record(step, step / steps_per_epoch)
            return
        for epoch in range(args.epochs):
            for inputs, targets in batches(train_encoded, args.batch_size, order_rng):
                train_step(inputs, targets)
            if args.mode == "final":
                if step == total_steps:
                    record(step, step / steps_per_epoch)
                continue
            row = record(step, step / steps_per_epoch)
            if row["speech_validation_loss"] < best - 1e-4:
                best, bad_epochs = row["speech_validation_loss"], 0
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print("Early stopping after epoch", epoch + 1, flush=True)
                    break

    start = time.perf_counter()
    characters_seen = 0
    step = 0
    stage = 0 if args.curriculum == "age" else None
    best, bad_epochs = float("inf"), 0
    record(0, 0.0)
    model.train()
    try:
        run_training_loops()
    except StopRequested:
        record(step, step / steps_per_epoch)
        if probe is not None:
            pd.DataFrame(probe_rows, columns=["step", "item_id", "candidate_type", "candidate", "log_prob"]) \
                .to_csv(args.output / "probe_scores_partial.csv.gz", index=False)
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": config, "stoi": stoi, "itos": itos, "seed": args.seed,
                    "condition": args.condition, "global_step": step, "partial": True},
                   args.output / f"checkpoint_step{step}.pt")
        (args.output / "stopped_note.txt").write_text(
            f"Stopped on request at step {step} (epoch {step / steps_per_epoch:.2f}). Saved "
            f"checkpoint_step{step}.pt and probe_scores_partial.csv.gz. This run is incomplete; "
            "the analysis skips it.\n", encoding="utf-8")
        print(f"Stopped early at step {step}; checkpoint saved after "
              f"{round(time.perf_counter() - start)} seconds", flush=True)
        return

    if args.mode == "final":
        pd.DataFrame(probe_rows, columns=["step", "item_id", "candidate_type", "candidate", "log_prob"]) \
            .to_csv(args.output / "probe_scores.csv.gz", index=False)
        test = {k: [encode(t, stoi) for t in v] for k, v in held_out["test"].items()}
        test_losses = {domain: mean_loss(model, encoded, device) for domain, encoded in test.items()}
        (args.output / "test_loss.json").write_text(json.dumps(test_losses, indent=2), encoding="utf-8")
        torch.save({"model_state_dict": model.state_dict(), "model_config": config, "stoi": stoi,
                    "itos": itos, "seed": args.seed, "condition": args.condition, "global_step": step},
                   args.output / "final_model.pt")
        print("Test loss:", test_losses, flush=True)
    print("Done in", round(time.perf_counter() - start), "seconds", flush=True)


if __name__ == "__main__":
    import os
    import sys
    main()
    sys.stdout.flush()
    # PyTorch + CUDA on Windows can crash during interpreter shutdown
    # (0xC0000409) after all work is saved; exit directly instead.
    os._exit(0)

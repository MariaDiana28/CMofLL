"""Run the whole experiment: sweep -> select on validation loss -> final runs.

  python pipeline/run_experiments.py sweep
  python pipeline/run_experiments.py final
  python pipeline/run_experiments.py all

Selection uses speech validation loss of the speech-only model (the proposal's
model). Evaluation items are never consulted when choosing settings.
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
SWEEP = [
    {"hidden": 256, "lr": 1e-3, "dropout": 0.2},  # the notebook's setting
    {"hidden": 256, "lr": 2e-3, "dropout": 0.2},
    {"hidden": 512, "lr": 1e-3, "dropout": 0.2},
    {"hidden": 512, "lr": 2e-3, "dropout": 0.3},
]
SWEEP_SEED = 1
FINAL_SEEDS = [11, 22, 33]
CONDITIONS = ["speech_only", "speech_and_books"]


def config_name(config):
    return f"h{config['hidden']}_lr{config['lr']:g}_do{config['dropout']:g}"


def run_parallel(commands, parallel):
    """Run (name, command, log) tuples, at most `parallel` at once."""
    pending, running = list(commands), []
    log_of = {name: log for name, _, log in commands}
    stop_file = ROOT / "results" / "STOP"
    while pending or running:
        if pending and stop_file.exists():
            print("STOP file found: not starting", [name for name, _, _ in pending], flush=True)
            pending = []
        while pending and len(running) < parallel:
            name, command, log = pending.pop(0)
            log.parent.mkdir(parents=True, exist_ok=True)
            handle = open(log, "w", encoding="utf-8")
            print("start", name, flush=True)
            running.append((name, subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                                   cwd=ROOT / "pipeline"), handle))
        time.sleep(5)
        for entry in list(running):
            name, process, handle = entry
            if process.poll() is not None:
                handle.close()
                running.remove(entry)
                print("done", name, "exit", process.returncode, flush=True)
                text = log_of[name].read_text(encoding="utf-8", errors="replace")
                finished = "Done in" in text or "Stopped early" in text
                if process.returncode != 0 and not finished:
                    raise SystemExit(f"{name} failed; see its log")


def sweep(args):
    commands = []
    for config in SWEEP:
        out = RUNS / "sweep" / config_name(config)
        log = out / "log.txt"
        if (log.exists() and "Done in" in log.read_text(encoding="utf-8", errors="replace"))                 or (out / "stopped_note.txt").exists():
            print("skip (already finished)", config_name(config))
            continue
        command = [sys.executable, "train.py", "--mode", "sweep", "--condition", "speech_only",
                   "--seed", str(SWEEP_SEED), "--epochs", str(args.max_epochs), "--patience", "2",
                   "--hidden", str(config["hidden"]), "--lr", str(config["lr"]),
                   "--dropout", str(config["dropout"]), "--output", str(out)]
        commands.append((config_name(config), command, out / "log.txt"))
    run_parallel(commands, args.parallel)
    select()


def select():
    rows = []
    for config in SWEEP:
        history = pd.read_csv(RUNS / "sweep" / config_name(config) / "history.csv")
        history = history[history["step"] > 0]
        best = history.loc[history["speech_validation_loss"].idxmin()]
        rows.append({**config, "name": config_name(config), "best_epoch": int(round(best["epoch"])),
                     "best_speech_validation_loss": best["speech_validation_loss"],
                     "books_validation_loss_at_best": best["books_validation_loss"]})
    table = pd.DataFrame(rows).sort_values("best_speech_validation_loss")
    table.to_csv(RUNS / "sweep" / "sweep_summary.csv", index=False)
    chosen = table.iloc[0].to_dict()
    (RUNS / "sweep" / "selected.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print("Selected:", chosen)
    return chosen


def final(args):
    chosen = json.loads((RUNS / "sweep" / "selected.json").read_text(encoding="utf-8"))
    commands = []
    for condition, seed in itertools.product(CONDITIONS, FINAL_SEEDS):
        out = RUNS / "final" / condition / f"seed{seed}"
        command = [sys.executable, "train.py", "--mode", "final", "--condition", condition,
                   "--seed", str(seed), "--epochs", str(chosen["best_epoch"]),
                   "--hidden", str(int(chosen["hidden"])), "--lr", str(chosen["lr"]),
                   "--dropout", str(chosen["dropout"]), "--eval-every", str(args.eval_every),
                   "--output", str(out)]
        commands.append((f"{condition}/seed{seed}", command, out / "log.txt"))
    run_parallel(commands, args.parallel)


def u_shape_followups(args):
    """Follow-up for H3 (added after the main results, decided before running):
    1. age-ordered curriculum: Model A data, settings, seeds and number of updates,
       but speech presented in order of the target child's age (growing pool);
    2. long training: the shuffled Model A for 30 epochs (one seed) to see whether
       overregularisation recovers with more training."""
    chosen = json.loads((RUNS / "sweep" / "selected.json").read_text(encoding="utf-8"))
    common = ["--mode", "final", "--condition", "speech_only", "--hidden", str(int(chosen["hidden"])),
              "--lr", str(chosen["lr"]), "--dropout", str(chosen["dropout"]), "--eval-every", str(args.eval_every)]
    commands = []
    for seed in FINAL_SEEDS:
        out = RUNS / "curriculum" / "speech_only_age_ordered" / f"seed{seed}"
        commands.append((f"age_ordered/seed{seed}", [sys.executable, "train.py", *common, "--curriculum", "age",
                         "--seed", str(seed), "--epochs", str(chosen["best_epoch"]), "--output", str(out)],
                         out / "log.txt"))
    out = RUNS / "long" / "speech_only_30_epochs" / "seed11"
    commands.append(("long/seed11", [sys.executable, "train.py", *common, "--seed", "11", "--epochs", "30",
                                     "--output", str(out)], out / "log.txt"))
    commands = [c for c in commands if not (c[2].exists() and "Done in" in c[2].read_text(errors="replace"))]
    run_parallel(commands, args.parallel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sweep", "select", "final", "all", "followups"])
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--eval-every", type=int, default=1000)
    args = parser.parse_args()
    if args.stage in ("sweep", "all"):
        sweep(args)
    if args.stage == "select":
        select()
    if args.stage in ("final", "all"):
        final(args)
    if args.stage == "followups":
        u_shape_followups(args)


if __name__ == "__main__":
    main()

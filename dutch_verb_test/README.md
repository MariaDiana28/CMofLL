# Dutch past-tense pilot evaluation

Contents:
- pilot_items.csv: 40 constructed prompts, 20 verbs (12 irregular, 8 regular), two templates per verb.
- score_verbs.py: standalone scorer compatible with the CharacterLSTM and checkpoint dictionary in your notebook.

This is a PILOT set, not a validated final test or a human benchmark. Have a proficient Dutch speaker review forms, prompts and plausibility before freezing your final evaluation set. Alternative child error forms are possible; the supplied overregularisations are selected candidates, not an exhaustive inventory.

## Run from your existing notebook

Extract this folder beside your notebook, then add a new cell:

```python
from pathlib import Path
import subprocess
import sys

EVAL_DIR = Path("dutch_verb_test")

result = subprocess.run(
    [
        sys.executable,
        str(EVAL_DIR / "score_verbs.py"),
        "--items", str(EVAL_DIR / "pilot_items.csv"),
        "--checkpoints", str(CHECKPOINT_DIR),
        "--output", str(RUN_DIR / "verb_pilot_results"),
        "--trust-local-checkpoints",
    ],
    text=True,
    capture_output=True,
)
print(result.stdout)
if result.returncode:
    print(result.stderr)
    raise RuntimeError("Evaluation failed; see the error above.")
```

Use your existing CHECKPOINT_DIR and RUN_DIR variables. If the kernel was restarted, set them to your actual saved paths first. Use the same Python environment as training; PyTorch must be installed there. Only load your own trusted checkpoints: the notebook saves Python/NumPy RNG states, so the scorer needs full pickle loading. Running in a subprocess leaves your current model, optimizer and RNG state unchanged.

Read the results:

```python
import pandas as pd
results_dir = RUN_DIR / "verb_pilot_results"
summary = pd.read_csv(results_dir / "summary.csv")
display(summary)
display(pd.read_csv(results_dir / "item_choices.csv").tail(10))
```

Optional learning-curve plot (requires matplotlib):

```python
import matplotlib.pyplot as plt
for kind, group in summary.groupby("verb_type"):
    plt.plot(group["epoch"], group["accuracy"], marker=".", label=kind)
plt.xlabel("Training epochs")
plt.ylabel("Candidate-choice accuracy")
plt.ylim(0, 1)
plt.legend()
plt.show()
```

## What is scored?

Example prompt (the final space matters):
`vandaag loopt hij naar huis, maar gisteren `

Candidates: `liep`, `loopte`, `loopt`.
The intended continuation is, for example, `liep hij naar huis`.
The script computes:

    log P(candidate + " " | BOS + prompt)

It sums the log probabilities of candidate characters and the final space. The prompt's probability is excluded. No EOS is inserted after the candidate because the sentence continues. The word-boundary space prevents scoring just a prefix of a longer word. Raw sums are used, without length normalisation; they represent continuation probability, but candidates of different lengths can have different length-related preferences. Interpret rankings with that limitation.

Relative candidate probabilities are softmax-normalised over the supplied choices. A value of 0.7 means 70% of the probability mass AMONG THESE CANDIDATES, not a 70% chance that unconstrained generation produces that word.

Regular verbs have two choices (correct past versus present); irregular verbs have three. Report their results separately: their accuracies have different choice baselines and are not a controlled direct regular/irregular comparison.

## Output files

- candidate_scores.csv: one row per candidate, prompt and checkpoint, including raw log probability and relative candidate probability.
- item_choices.csv: winning form per prompt and checkpoint; ties are marked and counted as incorrect.
- summary.csv: accuracy and present/overregularisation/tie rates separately by verb type and checkpoint.
- evaluation_metadata.json: test file hash, checkpoint paths, device, PyTorch version and scoring definition.

## Research limitations and next steps

1. Both templates repeat the present form to establish which verb is intended. This can favour that present form through repetition. They are also similar templates, rather than independent contexts. Add varied, reviewed contexts and matched present-time controls before strong claims about tense sensitivity.
2. These prompts contain a conjunction and a second clause; your training examples are individual utterances. Check whether this style fits your training material and add shorter reviewed contexts where feasible.
3. Count the supplied forms in TRAINING text only. A word's absence as a past form is different from the entire verb being unseen. This set does not claim to contain held-out verbs.
4. Do not change prompts after inspecting scores to improve results. Use this as development material; construct and freeze a separate final set before final reporting. If using this file as final evaluation, freeze it after language review and do not tune the model on its results.
5. A U-shaped claim needs repeated correct-to-error-to-correct evidence for individual verbs, preferably across seeds. A change in a normalised candidate probability alone is insufficient. Keep raw log scores and per-verb choices.
6. This does not inspect children’s errors. The child benchmark remains a separate analysis requiring contextual validation.

Validation performed for this package: Python syntax compilation, CSV schema/ID/candidate validation, 40 items and 20 unique verbs. The real scoring path has not been executed here because PyTorch and your trained checkpoints are unavailable in the creation environment. The script strictly loads your model state and rejects unknown prompt characters rather than silently changing them.

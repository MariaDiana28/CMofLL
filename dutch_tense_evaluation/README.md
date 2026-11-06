# Paired Dutch tense evaluation, development version

This package evaluates the trained LSTM checkpoints from our notebook without retraining. It contains evaluate_tense.py and paired_items.csv. Extract the dutch_tense_evaluation folder beside your notebook.

There are 20 verbs, two template frames per verb, and two contexts per frame: 40 pairs / 80 contexts. The templates are subordinate clauses so the candidate verb can appear after its complement, with no earlier repetition of the target verb.

Example:
- Past cue: `ik weet dat hij gisteren naar huis `
- Present cue: `ik weet dat hij nu naar huis `
- Same candidates in both: `liep`, `loopt`, `loopte`.

The candidate completes the sentence, for example `ik weet dat hij gisteren naar huis liep.` The complement helps identify a plausible action, but does not uniquely specify a verb. This is preference among supplied alternatives, not unconstrained word production.

## Run in the existing notebook

```python
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import pandas as pd

if mixed_experiment["run_dir"] is None:
    raise ValueError("Set the run folder for your completed mixed model first.")

run_folder = Path(mixed_experiment["run_dir"])
output_folder = run_folder / ("paired_tense_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))

command = [
    sys.executable,
    "dutch_tense_evaluation/evaluate_tense.py",
    "--pairs", "dutch_tense_evaluation/paired_items.csv",
    "--checkpoints", str(run_folder / "checkpoints"),
    "--output", str(output_folder),
    "--trust-local-checkpoints",
]

# Stream checkpoint progress into the notebook rather than hiding all output
# until the subprocess finishes. The script prints with flush=True.
with subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace",
) as process:
    for line in process.stdout:
        print(line, end="", flush=True)
    return_code = process.wait()

if return_code != 0:
    raise RuntimeError("Evaluation failed. Read the error printed above.")

paired_summary = pd.read_csv(output_folder / "paired_summary.csv")
context_summary = pd.read_csv(output_folder / "context_summary.csv")
last_step = paired_summary["step"].max()
print("Final checkpoint, paired measures:")
display(paired_summary.loc[paired_summary["step"] == last_step])
print("Final checkpoint, context choices:")
display(context_summary.loc[context_summary["step"] == last_step])
print("All results:", output_folder)
```

Use the same environment that trained the model. If you restarted the kernel, assign run_folder directly to your actual run path instead of rebuilding the model just to obtain the path. For speech-only evaluation, use the speech experiment's folder in a separate invocation. Check that both models know every evaluation character. The script rejects unknowns and never adds tokens or rewrites prompts.

Only load your own trusted checkpoints: the notebook stores Python/NumPy state, so the script uses full pickle loading. Running the external script does not change the model in the notebook.

## Scoring and interpretation

For each candidate, we sum log probabilities of its characters plus a final dot, conditional on BOS and the full prompt. Prompt likelihood is excluded. EOS is not scored. The dot marks the end of the candidate word and sentence. This differs from the old pilot's trailing-space boundary, so do not compare its raw scores directly with those from this evaluation.

The main paired measure is:

    past_cue_shift = [log P(past_form + dot | past_context)
                     - log P(present_form + dot | past_context)]
                   - [log P(past_form + dot | present_context)
                     - log P(present_form + dot | present_context)]

Positive means the past cue moves preference toward the past form compared with the present cue. It does not require the model to change its winning candidate. A perfectly uniform character model has zero shift even if a short past form wins in both contexts. Matching candidates reduces fixed length/prior confounds; it does not remove all context, token-length or lexical effects.

Outputs:
- paired_summary.csv: mean_past_cue_shift, positive_cue_shift_rate, and rates of choosing both context-appropriate forms. Report regular/irregular separately.
- paired_results.csv: the same measures for each verb/template/checkpoint.
- context_summary.csv: raw_accuracy separately in past and present contexts, winning error rates, and mean-score diagnostic accuracy.
- context_choices.csv: per-context choices, past-versus-present log odds, and overregularised-versus-correct-past log odds.
- candidate_scores.csv: raw log scores, mean per-character scores including the dot, and probabilities relative to the supplied candidates.
- evaluation_metadata.json: exact checkpoint paths, condition, steps, vocabulary size, saved validation losses, scoring definition and the CSV's hash.

Both-context correctness is strict: the correct past must win in the past context and the present must win in the present context. The version called past_vs_present compares only these two candidates; all_candidates also checks the irregular error alternative. Positive shift alone is weaker than both-context correctness.

Mean per-character scores are a secondary length diagnostic, not probabilities of full words. Do not select whichever metric looks better after seeing results. Relative candidate probabilities are normalised over our choices, not all possible continuations. Overregularisation rate 0 means no error candidate wins; its relative probability or log odds can still change.

## Limitations to keep in the report

This is a NEW constructed development set after inspecting the previous pilot. It is not an untouched confirmatory test. Have a Dutch speaker review naturalness, forms and cue interpretation, then freeze a separate final set before final reporting.

The contexts use gisteren and nu. Time adverbs are cues rather than absolute grammatical guarantees: Dutch discourse and tense use are more flexible than a forced-choice test. Two templates per verb are correlated and should not be treated as 40 independent verbs. Inspect results by verb and repeat across seeds. Unknown words and low-frequency forms still matter. The script does not test children's errors, free generation or novel-verb generalisation.

Uniform choice gives 1/2 or 1/3 accuracy for two or three candidates, but that is not a sufficient baseline for a language model with length/frequency preferences. Do not call a declining irregular curve childlike overregularisation without supporting error-type and per-verb evidence.

## Validation performed

Python syntax, CSV schema and unique IDs, exactly matched cue pairs, no repeated candidate in prompts, score-index alignment, numerical stability, summary calculations, a uniform length-biased null with zero cue shift, and a synthetic context-sensitive example were checked. PyTorch execution against your real checkpoints was not run in the creation environment, which lacks PyTorch and your weights. The script uses strict model-state loading and records checkpoint identity for verification.

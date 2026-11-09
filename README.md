# Past tense overregularisation in Dutch

Group 10: Çağan Kılınç, Maria-Diana Ene, Patrycja Michniewska, Qiuhua Wu.

Can a character-level LSTM learn Dutch past tense forms from child-directed speech without being given verb pairs, and does it overregularise irregular verbs (*loopte* for *liep*, *geloopt* for *gelopen*) the way Dutch children do? See `Project Proposal Overregularisation in Dutch.pdf`.

**Results and write-up: [results/REPORT.md](results/REPORT.md).**

## Repository layout

| Path | What it is |
|---|---|
| `babylm_nld_group_walkthrough.ipynb` | Data preparation walkthrough: loads BabyLM-nld, separates adult / child / other speakers, cleans and splits adult speech 80/10/10 by recording, prepares children's books, and writes `two_model_outputs/*.csv`. Also contains the first one-epoch pilot model. |
| `two_model_outputs/` | Prepared data from the notebook (the pipeline reads these files) and the pilot run. |
| `pipeline/verbs.py` | Verb inventory: 49 irregular and 24 regular verbs plus 21 nonce verbs, with correct, present and overregularised forms. |
| `pipeline/make_items.py` | Builds the frozen evaluation set `results/items/evaluation_items.csv` (1,692 prompts). |
| `pipeline/corpus_counts.py` | Simple past vs. perfect counts, per-verb training frequencies, and the child benchmark (children's overregularisations by verb and age). |
| `pipeline/train.py` | Trains one LSTM and scores every probe at log-spaced checkpoints during training. |
| `pipeline/run_experiments.py` | Hyperparameter sweep on validation loss, then the final runs (2 conditions × 3 seeds). |
| `pipeline/analyze.py` | Tests H1–H4 and novel-verb generalisation; writes `results/tables/` and `results/figures/`. |
| `dutch_verb_test/`, `dutch_tense_evaluation/` | Earlier pilot evaluators for the notebook's checkpoints (development only). |

## Reproducing everything

```bash
# Environment. A CUDA build of PyTorch is strongly recommended (CPU is ~50x slower).
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt

# 1. Prepared data: run the notebook once (or use the committed two_model_outputs/*.csv).
# 2. Evaluation items and corpus counts (seconds).
.venv/Scripts/python pipeline/make_items.py
.venv/Scripts/python pipeline/corpus_counts.py
# 3. Sweep, select on validation loss, then final runs (RTX 5070 laptop GPU: the six final runs take
#    about 2.6 hours one at a time; the 12-epoch sweep takes several hours more).
.venv/Scripts/python pipeline/run_experiments.py all --parallel 2
# 4. Analysis, tables and figures.
.venv/Scripts/python pipeline/analyze.py
.venv/Scripts/python pipeline/plot_learning_curves.py
# 5. Optional H3 follow-up: age-ordered input (3 seeds) and 30-epoch training (1 seed), about 2.5 hours.
.venv/Scripts/python pipeline/run_experiments.py followups --parallel 1 --eval-every 1500
.venv/Scripts/python pipeline/analyze_u_shape.py
```

Run more than two trainings at once on an 8 GB GPU only after checking memory: four parallel runs spilled into shared memory and slowed down about 50×.

## Design decisions in brief

- **Training data**: only adult utterances from the CHILDES child-directed speech in BabyLM-nld (Model A, as in the proposal). Model B replaces half of that speech with children's books at the same character budget, to test whether more simple past input changes the picture.
- **Selection**: hidden size, learning rate, dropout and the number of epochs are chosen on speech validation loss only. The evaluation prompts are never used to tune anything and never occur in the training text.
- **Three probe types**: (1) simple past in paired *gisteren* / *nu* contexts, analysed with a past-cue shift that cancels fixed length and frequency preferences; (2) participles (*gelopen* vs *geloopt*), where candidates have near-equal length, as the proposal's fallback for the rarity of the simple past in speech; (3) nonce verbs absent from all training text.
- **Child benchmark**: target-child utterances are never used in training. Overregularised spellings are generated per verb, and spellings adults use (real words such as *geweest*) are dropped. Results are reported for all children and for typically developing monolingual children.

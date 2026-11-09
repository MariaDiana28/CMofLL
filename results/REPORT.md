# Past tense overregularisation in Dutch: a character-level LSTM trained on child-directed speech

Group 10: Çağan Kılınç, Maria-Diana Ene, Patrycja Michniewska, Qiuhua Wu

All numbers below are produced by the scripts in `pipeline/` and can be traced to the CSV files in `results/tables/` and `results/corpus/`. Means are over 3 seeds unless stated otherwise.

## 1. Question and short answer

Can a character-level LSTM learn Dutch past tense forms from transcripts of child-directed speech, without being given verb pairs, and does it overregularise irregular verbs (*loopte* for *liep*, *geloopt* for *gelopen*) as children do?

| Hypothesis | Verdict | Key evidence (Model A, speech only) |
|---|---|---|
| **H1** The model comes to prefer the correct past form over the present and overregularised forms in past-time contexts | **Partly supported.** The model learns that *gisteren* calls for a past form, and correct beats overregularised forms for most verbs. In raw choice, though, the present form still wins most past contexts. | Past-cue shift +0.62 nats for irregular verbs (84% of verbs positive, p = 2×10⁻⁷) and +0.26 for regular verbs (71%, p = 0.015). Correct past wins only 13% of past contexts. |
| **H2** Accuracy is higher for regular than for irregular verbs, and for frequent verbs | **Frequency: supported. Regularity: weak, not significant.** | Participle margin vs training frequency, irregular verbs: ρ = 0.75 (p = 7×10⁻¹⁰). Participle accuracy is 95% for regular vs 91% for irregular verbs, but margins do not differ (p = 0.63). |
| **H3** Some irregular verbs show a temporary drop (U-shape) | **Weak support.** There are isolated U-shapes, and only *blijven* and *helpen* repeat across seeds. Strict U-shapes are not more frequent than in the regular control. Temporary dips are. | Strict U in 4.8% of irregular vs 1.4% of regular participle runs (p = 0.28). Dips of ≥ 2 nats in 56% vs 36% (p = 0.007, exploratory). Simple past: *blijven* is U-shaped in 3/3 seeds, *helpen* in 2/3. Follow-ups: age-ordered input and 30 epochs of training give no group-level U either (Section 6, H3 follow-up). |
| **H4** The verbs the model overregularises most overlap with the children's | **Supported for Model A.** | Spearman ρ = 0.47 with typical children (p = 0.006, 32 verbs), positive in all 3 seeds (0.35–0.49). It survives controlling for frequency (partial ρ = 0.43, p = 0.013). *roepen* is the most overregularised verb for both. |
| Generalisation to nonce verbs | **Voicing rule learned. Weak over strong only as a trend.** | Correct 't kofschip voicing in 88% of participles (*geblimpt*, not *geblimpd*). The weak form beats the strong form (*geblimpen*) in 61% of comparisons (n.s. over verbs). |

## 2. Data

**Corpus.** We use the child-directed speech subset of Dutch BabyLM (Jumelet et al., 2026), which comes from CHILDES (MacWhinney, 2000). The group notebook (`babylm_nld_group_walkthrough.ipynb`) does four things:

- separates speaker roles and keeps adult roles (mother, father, investigator, …) for training;
- sets target-child turns aside as the human benchmark;
- removes turns with missing-speech markers (xxx/yyy/www) or bracketed annotation (4.7% of adult turns);
- splits recordings 80/10/10, so that no session spans two splits.

We added a second training condition to the proposal's model:

| | Model A: speech only (the proposal's model) | Model B: speech + books (added comparison) |
|---|---|---|
| Training text | 285,792 adult utterances | 142,697 adult utterances + 54,370 book pieces (≤ 200 characters) |
| Training characters | 5.59 M | 5.59 M (matched; about 50/50) |
| Validation | 35,672 adult utterances (speech) and 6,599 held-out books, scored separately | same |

Model B tests whether more written-style input, which contains more simple past forms, changes the picture.

**Simple past versus perfect.** The proposal asked us to count both forms first (`results/corpus/simple_past_vs_perfect_summary.csv`). For the 73 inventory verbs in Model A's training speech, the simple past makes up:

- **39% of past-time forms for irregular verbs**: 1,911 simple-past vs 2,981 participle tokens;
- **27% for regular verbs**: 612 vs 1,653.

In Model B's training text these shares rise to 69% and 52%. The simple past is therefore not too rare to test, but the perfect dominates in speech, so we tested both, as the proposal's fallback suggested. Nine of the 49 irregular verbs never occur in the simple past in the speech training data (`results/corpus/verb_frequencies.csv`). Homographs (*op schoot*, *een sloot*, *wees lief*, *de reden*, …) are excluded from these counts.

## 3. Model and training

The model is a character-level LSTM:

- 64-dimensional embeddings, 2 layers, dropout between the layers;
- Adam, gradient clipping at 1.0, batch size 64;
- BOS/EOS/PAD/UNK tokens and a vocabulary built from each model's own training text;
- hidden state reset for every utterance.

This follows the notebook's architecture and conventions.

**Settings chosen on validation loss only** (`results/runs/sweep/sweep_summary.csv`). We trained four settings with seed 1 for up to 12 epochs, with early stopping on speech validation loss:

| hidden | learning rate | dropout | best epoch | best speech validation loss |
|---:|---:|---:|---:|---:|
| **512** | **0.001** | **0.2** | **11** | **1.058** |
| 512 | 0.002 | 0.3 | 8 | 1.088 |
| 256 | 0.001 | 0.2 | 12 | 1.099 |
| 256 | 0.002 | 0.2 | ≥ 11 (run stopped at epoch 11; see `stopped_note.txt`) | 1.112 |

We then trained the selected setting (512 units, learning rate 0.001, 11 epochs) with **three new seeds (11, 22, 33) for each model**, giving six final runs. The evaluation items were never consulted for any of these choices. For comparison, the notebook's one-epoch pilot (256 units) reached 1.36 on speech validation.

**Learning curves.** Every probe is scored at 63 log-spaced points during training plus the start and the end. The points are dense early and fall every 1,500 updates later. This gives per-verb trajectories without storing hundreds of checkpoints.

| Test loss (nats/char, mean ± sd over seeds) | speech test | books test |
|---|---:|---:|
| Model A: speech only | 1.066 ± 0.001 | 2.672 ± 0.009 |
| Model B: speech + books | 1.106 ± 0.002 | 1.255 ± 0.005 |

![Validation loss](figures/validation_loss.png)

Model A slowly overfits away from book text (its books loss rises after epoch 1), while its speech loss keeps falling. Model B pays about 0.04 nats/char on speech for a much better fit to books. The seeds are very consistent.

## 4. Evaluation items

`pipeline/make_items.py` writes the frozen set `results/items/evaluation_items.csv`: 1,692 prompts for 94 verbs. Each candidate is scored as log P(candidate + boundary | BOS + prompt); the probability of the prompt itself is excluded. We checked the scorer against an unbatched reference (maximum difference 1e-5), and it reproduces the notebook's earlier paired-evaluation scores exactly.

| Test | Verbs | Contexts per verb | Candidates |
|---|---|---|---|
| **Simple past, paired** | 49 irregular, 24 regular | 3 frames × {past cue, present cue}: *ik weet dat hij gisteren / nu naar huis ___.*, *mama zegt dat hij gisteren / nu …*, *en toen / en nu ___ (hij …)* | correct past (*liep*), present (*loopt*), overregularised past (*loopte*, irregular verbs only) |
| **Participle** | 49 irregular, 24 regular | 3 perfect frames: *hij is gisteren naar huis ___.*, *ben jij al naar huis ___?*, *mama zegt dat hij naar huis ___ …* | irregular: *gelopen* vs *geloopt*; regular: *gemaakt* vs *gemaken* (strong-pattern control) |
| **Novel verbs** | 21 nonce verbs, absent from all training text | the same frames with the complement *heel lang* | weak with correct voicing (*geblimpt*, *blimpte*), weak with wrong voicing (*geblimpd*), strong (*geblimpen*), present (*blimpt*) |

Each item exists in two versions, without and with an introduction sentence (*kijk hij gaat lopen.*), because the proposal asks for prompts that introduce the verb. For known verbs the version without introduction is primary: repeating the infinitive could favour copying it (*ge + lopen*). We also tried eight "rare real" verbs (*sjouwen*, *dweilen*, …), but all of them occur in the training text and were rejected automatically. The generalisation test therefore uses nonce verbs only.

**Why two tests for the past.** Raw candidate choice is confounded by length and frequency. A character model pays for every extra character, so *liep* (4 characters) beats *loopte* (6) for reasons that have nothing to do with tense. The paired **past-cue shift** removes these fixed preferences:

    cue shift = [log P(past) − log P(present)]  in the "gisteren" context
              − [log P(past) − log P(present)]  in the "nu" context

A positive shift means the time word moves the model's preference towards the past form. The **participle** test compares forms of near-equal length (*gelopen* and *geloopt* both have 7 characters), so its raw margin is a cleaner measure of overregularisation.

**No leakage.** No full item sentence occurs verbatim in either training set (`results/items/training_overlap.csv` is empty). Every character in the items is in both models' vocabularies. We removed the comma from the introduction sentence because the speech transcripts contain none.

## 5. Child benchmark

`pipeline/corpus_counts.py` searches the 359,131 target-child utterances, which are never used in training. For each irregular verb it counts:

- the correct simple past and the correct participle;
- the weak forms: present stem + *-te/-de(n)* and *ge- + stem + -t/-d*, with either voicing and with separable particles (*weggeloopt*).

Two kinds of form are left out of the rates. Weak endings on the irregular past stem (*liepte*, *gekeekt*) are counted separately as "hybrid" forms. Spellings that adults use three or more times are treated as real words and dropped: *geweest* (from *wees*), *gevalt*, *komde*, *krijgde*, *denkte*, *sliepte*.

Some target children come from clinical (SLI, BiSLI, DS, HL) or bilingual (DutchArabic, DeHouwer) corpora. Every child result is therefore reported both for **typical monolingual** children and for **all** children. Ages come from the transcripts. The metadata do not identify individual children, so the age bands pool sessions.

In typical children we find 311 overregularisations against 3,464 correct irregular forms (8.2%). Of the errors, 236 are in the simple past (*loopte*, *valde*, *roepte*) and 75 in participles (*geslaapt*, *gekoopt*, *gebijt*). By age:

| Age | <2;0 | 2;0–2;5 | 2;6–2;11 | 3;0–3;5 | 3;6–3;11 | 4;0–4;11 | 5;0+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scored tokens | 215 | 311 | 370 | 283 | 52 | 320 | 2,224 |
| Overregularisation rate | 0.5% | 1.9% | 8.4% | 12.0% | 1.9% (n small) | 8.8% | 9.4% |

Errors are almost absent before age 2, appear between 2;0 and 3;0, and stay around 9% in the 5;0+ sessions, which are mostly school-age narratives. This is the familiar onset pattern. The low rate under 2 years largely reflects how few past forms these children produce at all. Across verbs, children overregularise frequent verbs less (ρ = −0.31 with adult lemma frequency, p = 0.08), in line with Marcus et al. (1992).

## 6. Results

### H1: does the model learn to use past forms in past contexts?

![H1](figures/h1_simple_past.png)

**Left panel (cue shift).** In both models and both verb classes, *gisteren* / *toen* move probability from the present form to the past form, and they do so increasingly over training (`results/tables/h1_summary.csv`):

| | verbs | mean cue shift (nats) | verbs with positive shift | Wilcoxon p |
|---|---:|---:|---:|---:|
| Model A, irregular | 49 | 0.62 | 84% | 2×10⁻⁷ |
| Model A, regular | 24 | 0.26 | 71% | 0.015 |
| Model B, irregular | 49 | 0.48 | 92% | 9×10⁻¹¹ |
| Model B, regular | 24 | 0.47 | 92% | 7×10⁻⁶ |

For irregular verbs the shift grows mainly after about one epoch, later than the basic word forms are learned.

**Right panel (raw choice).** The model has learned that a past cue calls for a past form, but the effect is small compared with the present form's head start. At the end of training the correct past form wins only 13% (Model A) and 20% (Model B) of the irregular past-context items, and 3% and 15% of the regular ones; the present form wins the rest. The high early values in this panel are a length artefact: a nearly untrained model prefers the shortest candidate, which for irregular verbs is the past form (*liep* < *loopt* < *loopte*).

**Correct vs overregularised.** The overregularised simple past (*loopte*) wins the three-way choice in only 0.2% of items. In the pairwise comparison, the correct form beats the overregularised form for 85% (Model A) and 95% (Model B) of irregular verb items at the end of training. H1 therefore holds for correct over overregularised forms and for the direction of the tense effect. It does not hold for "correct over present" in absolute terms.

### H2: regularity and frequency

![H2](figures/h2_participles_frequency.png)

**Frequency (supported).** Verbs whose participle is more frequent in the model's own training text get a larger correct-over-overregularised margin (right panel):

- irregular verbs: Spearman ρ = 0.75 (p = 7×10⁻¹⁰) in Model A and 0.42 (p = 0.002) in Model B;
- all verbs: ρ = 0.75 in Model A and 0.49 in Model B.

Simple-past frequency also predicts the cue shift: ρ = 0.25 (p = 0.03) and 0.43 (p = 2×10⁻⁴) over all verbs. The verbs whose overregularised participle wins at the end are all rare: *duiken*, *stelen*, *fluiten*, *roepen*, each with ≤ 3 participle tokens in training.

**Regularity (weak, not significant).** Final participle accuracy is 95% for regular vs 91% for irregular verbs in Model A, and 98% vs 96% in Model B, but the margins do not differ (Mann–Whitney p = 0.63 and 0.62). For the cue shift the difference even goes the other way in Model A (irregular 0.62 > regular 0.26, p = 0.04): the largest shifts belong to frequent irregular verbs (*nemen*, *krijgen*, *komen*, *weten*, all above 1.6 nats).

**Early phase.** The left panel shows a striking early phase. Between about 0.01 and 0.5 epochs, Model A prefers the strong-pattern *gemaken* over the correct *gemaakt* for regular verbs (accuracy falls to about 45%). Over the same period irregular participles look easy. The model first learns that words after *ge-* tend to end in *-en*, the most frequent Dutch word ending, and only later learns which verbs take *-t/-d*. So the irregular verbs' early "correct" phase is partly a general *-en* bias, not knowledge of the individual verbs. This matters for H3.

### H3: U-shaped learning

![H3](figures/h3_u_shapes_per_verb.png)

For every verb and seed we smoothed the correct-minus-overregularised margin from 0.05 epochs on (rolling median over 5 checkpoints). This skips the near-uniform start, where length and the *-en* bias dominate. We used two criteria:

- **strict U**: the correct form leads by ≥ 1 nat, the error then leads by ≥ 1 nat, and the correct form recovers to ≥ 1 nat;
- **dip**: a temporary decline of ≥ 2 nats.

Regular verbs (with *gemaken* as the "error") are the false-positive control (`results/tables/h3_summary.csv`):

| | runs (verb × seed) | strict U | dip ≥ 2 nats | U in ≥ 2 of 3 seeds |
|---|---:|---:|---:|---|
| Participle, Model A, irregular | 147 | 4.8% | 56% | – |
| Participle, Model A, regular (control) | 72 | 1.4% | 36% | – |
| Participle, Model B, irregular | 147 | 2.0% | 33% | – |
| Participle, Model B, regular (control) | 72 | 5.6% | 24% | *schoppen*, *wonen* |
| Simple past, Model A, irregular | 147 | 7.5% | 76% | ***blijven*** (3/3), ***helpen*** (2/3) |
| Simple past, Model B, irregular | 147 | 1.4% | 47% | – |

Fisher's exact tests, irregular vs regular participles:

- **Strict U-shapes**: not more frequent for irregular verbs (p = 0.28 in Model A, 0.22 in Model B).
- **Dips**: more frequent for irregular verbs in Model A (56% vs 36%, p = 0.007; this test was added after seeing the data, so it is exploratory) but not in Model B (p = 0.16).

The individual participle U-shapes (*duiken*, *grijpen*, *stelen*, *knijpen*, *kiezen*, *glijden*, *dragen*) each occur in only one seed. In the simple past, *blijven* (*bleef* → *blijfde* → *bleef*) is U-shaped in all three Model A seeds and *helpen* in two. Because *blijfde* and *helpte* are longer than *bleef* and *hielp*, these simple-past U-shapes cannot be explained by length.

**Group level.** Here the model differs from the classic U-curve. In Model A the share of irregular items where the overregularised simple past beats the correct one *rises* over training: from about 2% to a peak of about 21%, ending at 15% ± 3% (right panel of the H4 figure). For participles it peaks at about 22% and then falls to 9% (Model A) or 4% (Model B). The model shows late-emerging, persistent simple-past overregularisation rather than recovery within 11 epochs.

![Learning curves](figures/h3_learning_curves.png)

The figure above shows the same results in the classic orientation, as accuracy over training. Left: the irregular simple past declines from about 98% to 85% and does not recover, while participles rise steadily. Middle and right: the per-verb U-shapes of *blijven* (all 3 seeds) and *helpen*.

**Verdict.** There is weak support for H3: some irregular verbs show U-shapes, and *blijven* and *helpen* are robust ones. However, strict U-shapes are about as common as in the regular control, so most single-seed U-shapes are best read as noise.

### H3 follow-up: age-ordered input and longer training

We added this follow-up after the main results, to test two explanations for the missing group-level U. The criteria below were fixed before these runs were trained (`pipeline/analyze_u_shape.py`).

1. **Input that never changes.** Children's input and vocabulary change as they grow. In Plunkett and Marchman (1991), U-shapes arise when regular verbs reach a critical mass. Our shuffled model sees the same mix in every batch. In our corpus, speech to children under 2;0 contains about 5× fewer regular past forms per word than speech to older children (0.2 vs 0.7–1.4 per 10k words; irregular past forms are frequent at every age).
   - **Age-ordered model** (`--curriculum age`): Model A's data, settings, seeds and number of updates. Speech is presented in order of the addressed child's age, in the age bands of the child benchmark, with a growing pool. The model trains only on speech to under-2s until epoch 1.3, then speech to 2;0–2;5 is added until 3.6, then 2;6–2;11 until 6.7, and so on until all speech is in use.
2. **Stopping too early.** Recovery may need more training than the validation-optimal 11 epochs.
   - **Long model:** shuffled Model A trained for 30 epochs (seed 11).

**Group-level criterion.** The irregular overregularisation rate (mean over seeds, smoothed) counts as U-shaped if it rises at least 5 percentage points above its first value after 0.05 epochs and then falls at least 5 points from its peak by the end.

| | speech test loss | strict U: irregular simple past | strict U: irregular / regular participles | U in ≥ 2 of 3 seeds | group-level U (simple past) | H4 ρ, typical children |
|---|---:|---:|---:|---|---|---:|
| Shuffled, 11 epochs (3 seeds) | 1.066 | 7.5% | 4.8% / 1.4% | past: *blijven*, *helpen* | no (rises 12 points, does not fall) | 0.47 (p = 0.006) |
| Age-ordered, 11 epochs (3 seeds) | 1.086 | 10.2% (vs shuffled p = 0.54) | 8.8% / 5.6% (p = 0.59) | past: *blijven*, *helpen*, *slapen*; participle: *helpen*, *fluiten* | no (rises 12, does not fall) | 0.33 (p = 0.06) |
| Shuffled, 30 epochs (1 seed) | 1.069 | 16.3% | 10.2% / 4.2% | (one seed) | no (rises 17, falls 2) | 0.28 (p = 0.12) |

![Group-level follow-up](figures/u_followup_group_rates.png)

**Age ordering changes individual verbs, not the overall curve.** The group curves of the age-ordered and shuffled models are almost identical (figure above). Simple-past overregularisation emerges during the first stage, while the model is still hearing only speech to children under 2. For a character model, that speech already contains enough *-te/-de* evidence (regular past forms, regular participles, other *-te* words), so the critical-mass moment never arrives.

Per verb, however, the dips are deeper and more consistent (figure below). *helpen*'s participle is U-shaped in 3/3 age-ordered seeds (0/3 shuffled), and its simple past drops to about −10 nats (−3 when shuffled). Irregular participles dip more often than regular ones (67% vs 39%, p = 8×10⁻⁵). Several recoveries happen around epoch 3.6, when speech to 2½-year-olds is added. We noticed this only after looking at the figure, so it is an observation, not a test. Strict U-shapes are not significantly more frequent than in shuffled training or in the regular control.

The cost is a slightly worse fit to speech (1.086 vs 1.066) and weaker agreement with the children's verb ranking.

![Age-ordered verbs](figures/u_followup_verbs_age_ordered.png)

**More training does not bring recovery.** Over 30 epochs the simple-past overregularisation rate keeps rising, to about 21%. The fit to books degrades (test loss 3.06, against 2.67 at 11 epochs), and the fit to speech gets very slightly worse (1.069): the model overfits rather than recovers. Its higher strict-U rate comes from a single seed with three times as many checkpoints, and therefore more chances for noise. For such long series the dip criterion saturates: 92% of the *regular* control runs also dip.

**Conclusion.** Neither developmentally ordered input nor longer training produces a group-level U-curve in this model. Per-verb U-shapes are real for a few verbs: *blijven*'s simple past (*bleef* → *blijfde* → *bleef*) is U-shaped in all 7 runs across the three training regimes, and *helpen* in most. Changing the parents' input alone does not reproduce the vocabulary-driven shift that produces children's U-shapes. A character model extracts the regular pattern from the earliest input.

### H4: which verbs are overregularised, model vs children

![H4](figures/h4_children_vs_model.png)

**Model measure.** For each verb, the model's overregularisation is its mean P(overregularised | {correct, overregularised}), averaged over:

- the simple past (past contexts) and the participle;
- frames and seeds;
- all checkpoints from 0.05 epochs onwards.

We average over checkpoints because the child rates also pool all ages.

**Child measure.** The overregularisation rate of each verb with ≥ 10 scored child tokens (`results/tables/h4_summary.csv`, `h4_per_seed.csv`).

| | verbs | Spearman ρ | p | partial ρ (controlling for adult frequency) | per-seed ρ |
|---|---:|---:|---:|---:|---|
| Model A vs typical children | 32 | **0.47** | 0.006 | 0.43 (p = 0.013) | 0.35, 0.49, 0.41 (all p < 0.05) |
| Model A vs all children | 33 | **0.52** | 0.002 | 0.48 (p = 0.005) | 0.43, 0.50, 0.44 (all p < 0.05) |
| Model B vs typical children | 32 | 0.30 | 0.10 | 0.28 (p = 0.12) | 0.18, 0.31, 0.21 |
| Model B vs all children | 33 | 0.31 | 0.08 | 0.29 (p = 0.11) | 0.15, 0.38, 0.20 |

For Model A, the agreement is carried by the simple past (ρ = 0.49, p = 0.004) more than by the participle (ρ = 0.20, p = 0.27), which fits the fact that 76% of the children's errors are in the simple past. Five of the ten verbs the model overregularises most are also among the children's top ten: *roepen*, *trekken*, *zwemmen*, *drinken*, *slapen* (hypergeometric p = 0.13). *roepen* (*roepte*, *geroept*) tops both lists.

The correlation is not just a frequency effect: it survives partialling out adult lemma frequency. If we use only the final checkpoint instead of the average over training, the correlation is weaker (typical ρ = 0.35, p = 0.053; all children ρ = 0.48, p = 0.005).

Model B, which sees more book-style simple past forms, agrees less with the children, matching the fact that children hear speech, not books.

### Generalisation to nonce verbs

![Novel verbs](figures/novel_verbs.png)

Results are in `results/tables/novel_summary.csv`.

- **Voicing ('t kofschip).** For participles, both models choose the correctly voiced weak form (*geblimpt* over *geblimpd*, *gebroold* over *gebroolt*) for 88–89% of verb × seed × frame comparisons; in the simple past they do so for 70–81%. This is learned only after about 0.1 epochs (left panel, purple).
- **Weak vs strong.** The weak participle (*geblimpt*) beats the strong *ge-…-en* form (*geblimpen*) in 61–65% of comparisons. It loses during the early *-en* phase and wins after one epoch, but the majority over verbs is not significant (binomial p = 0.08 in Model A, 0.19 in Model B). The models have learned the default regular pattern for new verbs only as a tendency.
- **Tense cue for new verbs.** Model B shifts nonce verbs towards the past form after *gisteren* (+0.29 nats, p = 0.008; +0.26 with introduction, p = 0.001). Model A's shift is unstable: +0.22 (p = 0.12) without and −0.26 (p = 0.02) with introduction.

### Robustness: introduction sentence and seeds

Adding *kijk hij gaat lopen.* before the prompt barely changes participle accuracy (Model A irregular: 91% → 92%; regular: 95% → 94%). It raises past-context accuracy slightly in Model B (irregular: 20% → 27%) (`results/tables/robustness_intro.csv`). Seed bands in all figures are narrow except for the late, noisy cue-shift estimates.

## 7. Discussion

Trained only on adult utterances, a character LSTM:

1. learns irregular past forms and participles well enough to prefer them over overregularised alternatives for most verbs;
2. learns that *gisteren* calls for a past form, although weakly compared with the present form's frequency advantage;
3. generalises the 't kofschip voicing rule to new verbs;
4. overregularises, and its errors fall on the same verbs as children's errors, independently of frequency.

This extends Kirov and Cotterell (2018) and Yang et al. (2023) to a setting without verb pairs. Overregularisation emerges from next-character prediction on child-directed speech alone. Frequency is a strong predictor of errors, as in Marcus et al. (1992) and Plunkett and Marchman (1991).

The timing is less child-like. In children, overregularisation starts after a period of correct use and then declines. In the model, the "correct" early phase is partly a general *-en* bias (Section 6, H2). Simple-past overregularisation keeps rising until the end of training rather than recovering. Robust per-verb U-shapes exist (*blijven*, *helpen*), but strict U-shapes are not more common for irregular verbs than for the regular control.

The speech + books model makes fewer errors, agrees less with the children, and learns the tense cue better. Errors therefore seem to arise where simple past input is sparse, which is the situation of a child listening to spoken Dutch.

## 8. Limitations

- **Forced choice, not production.** We compare probabilities of given candidates. A child's error is a free production, so error rates are not directly comparable, only rankings across verbs.
- **Length confound.** The overregularised simple past is always longer than the correct one. This makes the simple-past error rates conservative and is why we rely on the cue shift and on the participle test.
- **eten.** The overregularised participle *geëet* contains the rare character *ë*, which inflates the *eten* margin (about 28 nats; the outlier in the H2 figure). It does not affect rank-based tests much.
- **Regular control.** *gemaken* is not an error children make. It is a mirror-image control for the U-shape detector, not a matched error type.
- **Novel verbs** are nonce verbs only, because every "rare real" verb we tried occurs in the training text.
- **Adult input contains a few errors.** Parents occasionally echo children's errors (22 overregularised tokens in Model A's training speech).
- **Child data.** Ages pool sessions because individual children cannot be identified, so per-child U-shapes are not testable. The 3;6–3;11 band has only 52 tokens. The 5;0+ band is dominated by narrative sessions of school-age children.
- **H4 measure.** The model rate averages over training checkpoints. With the final checkpoint alone the typical-children correlation drops to ρ = 0.35 (p = 0.053).
- **Items** should be checked by a native Dutch speaker for naturalness. All are grammatical templates, but some complements fit some verbs better than others.
- **Sweep.** One sweep run (256 units, learning rate 0.002) was stopped at epoch 11. It was already worse than the selected setting, so the selection is unaffected.
- **Multiple comparisons.** We report many tests, and the dip comparison in H3 is exploratory. The main H4 result holds in each seed separately.
- **H3 follow-up.** The follow-up was added after the main results. Its criteria were fixed before training, but the long-training condition has only one seed. The age-ordered model orders the *parents'* speech by child age; it does not model the child's own growing vocabulary.

## 9. Reproducing

See the repository `README.md`. In short, run `make_items.py`, then `corpus_counts.py`, then `run_experiments.py all`, then `analyze.py` and `plot_learning_curves.py`. For the H3 follow-up, run `run_experiments.py followups --parallel 1 --eval-every 1500`, then `analyze_u_shape.py`; the four follow-up runs take about 2.5 hours. The six final runs take about 2.5 hours on an RTX 5070 laptop GPU when run one at a time. Every final run directory (`results/runs/final/<condition>/seed<k>/`) contains `settings.json`, `history.csv`, `test_loss.json`, `probe_scores.csv.gz` (every probe at every checkpoint) and `final_model.pt`.

## References

Jumelet, J., Fourtassi, A., Haga, A., Bunzeck, B., Shandilya, B., Galvan-Sosa, D., … Choshen, L. (2026). BabyBabelLM: A multilingual benchmark of developmentally plausible training data. *Conference of the European Chapter of the Association for Computational Linguistics*, 3297–3329. https://doi.org/10.18653/v1/2026.eacl-long.152

Kirov, C., & Cotterell, R. (2018). Recurrent neural networks in linguistic theory: Revisiting Pinker and Prince (1988) and the past tense debate. *Transactions of the Association for Computational Linguistics, 6*, 651–665. https://doi.org/10.1162/tacl_a_00247

Kuczaj, S. A. (1977). The acquisition of regular and irregular past tense forms. *Journal of Verbal Learning and Verbal Behavior, 16*(5), 589–600. https://doi.org/10.1016/S0022-5371(77)80021-2

MacWhinney, B. (2000). *The CHILDES project: Tools for analyzing talk* (3rd ed., Vols. 1–2). Lawrence Erlbaum Associates.

Marcus, G. F., Pinker, S., Ullman, M., Hollander, M., Rosen, T. J., Xu, F., & Clahsen, H. (1992). Overregularization in language acquisition. *Monographs of the Society for Research in Child Development, 57*(4), i–178.

Plunkett, K., & Marchman, V. (1991). U-shaped learning and frequency effects in a multi-layered perceptron: Implications for child language acquisition. *Cognition, 38*(1), 43–102. https://doi.org/10.1016/0010-0277(91)90022-V

Yang, X., Chen, J., Van Eerden, A., Samin, A., & Bisazza, A. (2023). Slaapte or sliep? Extending neural-network simulations of English past tense learning to Dutch and German. *Proceedings of NoDaLiDa 2023*. https://aclanthology.org/2023.nodalida-1.11/

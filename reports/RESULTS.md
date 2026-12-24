# Results

### 1 · Reading the timetable

Fine-tuned in two rounds (2,500 drawn timetables for 6 epochs, then 3,000 harder ones for 4 more), with the table detector fine-tuned too; OCR: vision. A session is *read* when its day, start, end and subject are all right.

**Held-out styles (fonts, layouts and photo distortions never trained on)**

| Reader | Sessions F1 | Slots F1 | Rooms | Timetables perfect | s/image | Flags that were right to flag |
|---|---|---|---|---|---|---|
| pathos reader | 0.479 | 0.600 | 93.6% | 3/150 | 0.6 | — |
| tatr pretrained | 0.726 | 0.803 | 95.9% | 30/150 | 0.9 | 82% of 160 flagged were misread (vs 26% of all sessions) |
| tatr finetuned | 0.854 | 0.927 | 97.0% | 47/150 | 0.9 | 65% of 75 flagged were misread (vs 13% of all sessions) |

**The student's real weekly schedule, drawn in college styles**

| Reader | Sessions F1 | Slots F1 | Rooms | Timetables perfect | s/image | Flags that were right to flag |
|---|---|---|---|---|---|---|
| pathos reader | 0.726 | 0.745 | 100.0% | 2/6 | 0.6 | — |
| tatr pretrained | 0.873 | 0.918 | 95.6% | 4/6 | 0.8 | — |
| tatr finetuned | 0.902 | 0.924 | 93.3% | 4/6 | 0.7 | 50% of 2 flagged were misread (vs 10% of all sessions) |

**Real timetables: the student's own (answer key: the schedule PathOS saved from it, which favours PathOS's reader) and another college's, a phone-quality image (answer key typed by hand)**

| Reader | Sessions F1 | Slots F1 | Rooms | Timetables perfect | s/image | Flags that were right to flag |
|---|---|---|---|---|---|---|
| pathos reader | 0.960 | 1.000 | 100.0% | 1/2 | 1.3 | — |
| tatr pretrained | 1.000 | 1.000 | 92.0% | 2/2 | 0.9 | — |
| tatr finetuned | 1.000 | 1.000 | 92.0% | 2/2 | 0.8 | — |

Structure detection on held-out crops (recall at IoU 0.5):

| Model | Rows | Columns | Merged cells |
|---|---|---|---|
| pretrained | 0.710 | 0.922 | 0.225 |
| finetuned | 0.996 | 0.998 | 0.884 |

Reading a fully ruled table's grid off its printed lines (`timetable/lines.py`), with the structure model as a cross-check and as the reader for every other table:

| Test set | Structure model only | With ruled lines | Perfect (model → lines) |
|---|---|---|---|
| Held-out styles | 0.848 | 0.854 | 39/150 → 47/150 |
| The student's real weekly schedule, drawn in college styles | 0.902 | 0.902 | 4/6 → 4/6 |
| Real timetables | 0.610 | 1.000 | 0/2 → 2/2 |

Held-out, by how the table is ruled: all 0.881 → 0.896 (n=65); horizontal 0.840 → 0.840 (n=29); none 0.867 → 0.867 (n=33); outer and header 0.743 → 0.743 (n=23). Tables not fully ruled are left to the model, unchanged.

What each fix bought, on the same held-out images, with every table read by the structure model (the failure analysis found monospace fonts, tables with few or no printed lines and pages with a second, faculty table to be the weak cases):

| Step | Sessions F1 | Perfect | Courier New | Fully ruled | Few or no lines | With a faculty table |
|---|---|---|---|---|---|---|
| Round 1 structure, Microsoft's table detector | 0.754 | 22/150 | 0.50 | 0.84 | 0.59 | 0.51 |
| Round 1 structure, fine-tuned table detector | 0.830 | 31/150 | 0.69 | 0.88 | 0.78 | 0.81 |
| Round 2 structure, fine-tuned table detector | 0.848 | 39/150 | 0.71 | 0.88 | 0.82 | 0.86 |
| + grid read off the printed lines (final) | 0.854 | 47/150 | — | 0.90 | 0.82 | — |

### 2 · Reading mail

Trained on 3260 synthetic mails; tested on 2377 written from held-out templates, and on 148 real mails (never trained on; labels: labelled by an AI assistant from the written definitions, without seeing any model's answer).

| Model | Real mail accuracy | Real macro-F1 | Validation macro-F1 | Held-out synthetic macro-F1 |
|---|---|---|---|---|
| pathos rules | 46.6% | 0.307 | 0.474 | 0.482 |
| pathos on device model | 31.8% | 0.299 | — | 0.397 |
| local llm zero shot | 20.3% | 0.204 | 0.411 | 0.464 |
| local llm few shot | 29.1% | 0.297 | 0.500 | 0.569 |
| tfidf logreg | 76.4% | 0.673 | 0.953 | 0.987 |
| distilbert | 77.0% | 0.701 | 1.000 | 0.972 |

TF-IDF + DistilBERT ensemble: the weight chosen on validation mail was 0.0 on TF-IDF (DistilBERT alone did best). Validation mail (64, hand-written) guided error analysis, so its scores are optimistic; the real mail was never used to choose anything.

Will the student act on it (synthetic decisions): tfidf logreg AUC 0.893, distilbert AUC 0.902

On the student's own add/dismiss decisions in PathOS (307 mails, only 5 added): tfidf logreg AUC 0.849, distilbert AUC 0.889. Too few added mails to rely on yet.

Details, fields right on held-out mail: rules: date 91.1%, time 100.0%, place 33.5%, course 0.0%; distilbert tagger: date 99.9%, time 100.0%, place 95.4%, course 97.1%; local llm zero shot sample: date 87.8%, time 100.0%, place 84.6%, course 94.1%; distilbert tagger same sample: date 100.0%, time 100.0%, place 92.3%, course 88.2%

Active learning, macro-F1 after 100 labels: uncertainty 0.860 vs random 0.767; after 200: 0.977 vs 0.915.

### 3 · Getting there

Journey time — your real trips (168 from PathOS): 168 trips, walk-forward over 4 weeks.

| Model | MAE (min) | Within ±5 min | Bias (min) |
|---|---|---|---|
| planner | 2.61 | 88% | +0.93 |
| pathos rule | 2.91 | 85% | +1.00 |
| ridge | 2.70 | 87% | +1.13 |
| random forest | 2.10 | 98% | +0.69 |
| lightgbm, all features | 2.38 | 93% | +0.81 |
| lightgbm, features chosen on earlier weeks | 2.19 | 95% | +0.41 |

Is LightGBM really better? Paired over the same tested trips (difference in absolute error, below zero means LightGBM is better; 95% bootstrap interval; Wilcoxon signed-rank p):

| Compared with | Mean difference (min) | 95% interval | p | LightGBM closer on |
|---|---|---|---|---|
| planner | -0.42 | [-1.03, +0.14] | 0.556 | 48% of trips |
| pathos rule | -0.72 | [-1.33, -0.15] | 0.099 | 50% of trips |
| random forest | +0.08 | [-0.26, +0.44] | 0.735 | 47% of trips |

P90: quantile LightGBM covers 83% of trips; the conformal P90 97% (target 90%; metro 50%, road 98%, walk 100%) with a mean margin of 9.8 min. Ablations (LightGBM MAE, for reference; the reported model chooses its features on earlier weeks only): all features 2.38, without weather 2.13, without calendar 2.32, without route history 2.19, planned time only 1.99.

On the simulated semester (144 trips, 100 tested over 10 weeks), where rain and peak-hour delays are larger: planner 10.43, PathOS's rule 7.90, random forest 6.70, LightGBM 6.58 min MAE; LightGBM vs planner -3.85 min [-5.49, -2.25], p < 0.001; vs PathOS's rule -1.32 min, p 0.022; conformal P90 coverage 94%.

Fares — 59 receipts: tariff only ₹40.6, pathos rule ₹16.3, ridge ₹13.5, lightgbm ₹15.3, rule corrected ₹15.6 mean absolute error.

Late arrival — simulated semester, 50 mornings forecast, 26% late: Brier score base rate 0.216, two step 0.159, direct 0.167 (lower is better).

Mid-trip time left — simulated semester, 49 leg boundaries: planner 10.1 min MAE, model 1.7 min, P90 coverage 92%.

At scale — NYC taxi 2025-01, 105,483 test trips: MAE planner 7.18, neighbour baseline 3.97, LightGBM 2.70 min; conformal P90 coverage 85%.

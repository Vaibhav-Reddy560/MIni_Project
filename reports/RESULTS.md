# Results

### 1 · Reading the timetable

Fine-tuned in two rounds (2,500 drawn timetables for 6 epochs, then 3,000 harder ones for 4 more), with the table detector fine-tuned too; OCR: vision. A session is *read* when its day, start, end and subject are all right.

**Held-out styles (fonts, layouts and photo distortions never trained on)**

| Reader | Sessions F1 | Slots F1 | Rooms | Timetables perfect | s/image | Flags that were right to flag |
|---|---|---|---|---|---|---|
| pathos reader | 0.590 | 0.694 | 93.0% | 3/150 | 0.4 | — |
| tatr pretrained | 0.785 | 0.857 | 93.8% | 44/150 | 0.9 | 71% of 114 flagged were misread (vs 20% of all sessions) |
| tatr finetuned | 0.870 | 0.931 | 96.2% | 50/150 | 0.9 | 56% of 66 flagged were misread (vs 12% of all sessions) |

**The student's real weekly schedule, drawn in college styles**

| Reader | Sessions F1 | Slots F1 | Rooms | Timetables perfect | s/image | Flags that were right to flag |
|---|---|---|---|---|---|---|
| pathos reader | 0.744 | 0.868 | 91.7% | 0/6 | 0.3 | — |
| tatr pretrained | 0.903 | 0.925 | 100.0% | 4/6 | 0.9 | — |
| tatr finetuned | 0.947 | 0.954 | 100.0% | 4/6 | 0.8 | — |

**Real timetables: the student's own (answer key: the schedule PathOS saved from it, which favours PathOS's reader) and another college's, a phone-quality image (answer key typed by hand)**

| Reader | Sessions F1 | Slots F1 | Rooms | Timetables perfect | s/image | Flags that were right to flag |
|---|---|---|---|---|---|---|
| pathos reader | 0.939 | 0.959 | 100.0% | 1/2 | 0.6 | — |
| tatr pretrained | 1.000 | 1.000 | 88.0% | 2/2 | 1.0 | — |
| tatr finetuned | 1.000 | 1.000 | 88.0% | 2/2 | 0.9 | — |

Structure detection on held-out crops (recall at IoU 0.5):

| Model | Rows | Columns | Merged cells |
|---|---|---|---|
| pretrained | 0.721 | 0.931 | 0.284 |
| finetuned | 1.000 | 1.000 | 0.891 |

Reading a fully ruled table's grid off its printed lines (`timetable/lines.py`), with the structure model as a cross-check and as the reader for every other table:

| Test set | Structure model only | With ruled lines | Perfect (model → lines) |
|---|---|---|---|
| Held-out styles | 0.855 | 0.870 | 37/150 → 50/150 |
| The student's real weekly schedule, drawn in college styles | 0.947 | 0.947 | 4/6 → 4/6 |
| Real timetables | 0.795 | 1.000 | 0/2 → 2/2 |

Held-out, by how the table is ruled: all 0.877 → 0.904 (n=96); outer and header 0.871 → 0.871 (n=19); none 0.804 → 0.804 (n=17); horizontal 0.743 → 0.743 (n=18). Tables not fully ruled are left to the model, unchanged.

What each fix bought, on the same held-out images (the failure analysis found monospace fonts, tables ruled only horizontally and pages with a second, faculty table to be the weak cases):

| Step | Sessions F1 | Perfect | Courier New | Horizontal lines only | With a faculty table |
|---|---|---|---|---|---|
| Round 1 structure, Microsoft's table detector | 0.757 | 23/150 | 0.43 | 0.43 | 0.62 |
| Round 1 structure, fine-tuned table detector | 0.802 | 24/150 | 0.53 | 0.69 | 0.77 |
| Round 2 structure, fine-tuned table detector | 0.860 | 35/150 | 0.72 | 0.74 | 0.87 |

### 2 · Reading mail

Trained on 3260 synthetic mails; tested on 2377 written from held-out templates, and on 148 real mails (never trained on; labels: labelled by an AI assistant from the written definitions, without seeing any model's answer).

| Model | Real mail accuracy | Real macro-F1 | Validation macro-F1 | Held-out synthetic macro-F1 |
|---|---|---|---|---|
| pathos rules | 46.6% | 0.307 | 0.498 | 0.473 |
| pathos on device model | 31.8% | 0.299 | — | 0.397 |
| local llm zero shot | 20.3% | 0.204 | 0.411 | 0.464 |
| local llm few shot | 37.2% | 0.360 | 0.500 | 0.569 |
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

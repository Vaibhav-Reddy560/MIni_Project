# Intelligent Schedule and Commute Planner for Students

*Timetable Recognition, Email Understanding and Travel-Time Prediction*

Machine learning on a Bengaluru student's own phone data: reading their **timetable** from a photo,
reading their **mail** for what needs them, and **getting them there** on time. Mini Project Work
(24AM5PWMPW), Department of Machine Learning, BMS College of Engineering. The synopsis, review slides
and weekly report, and the final report, are in [docs/](docs).

The data comes from PathOS, a personal iOS app built before this course. The app is
**not** part of the project and is never changed: its backup and journey log are copied off the phone
read-only, and each module's baseline is what PathOS does today — so the app's work is the benchmark,
not wasted.

| Module | Input | Model | PathOS today (baseline) |
|---|---|---|---|
| 1 · Reading the timetable | a photo | Table Transformer fine-tuned on drawn timetables + OCR + parser | Apple Vision's document reader + TimetableGrid's repair rules |
| 2 · Reading mail | the inbox | TF-IDF + logistic regression → DistilBERT (two heads), DistilBERT tagger for details | keyword rules; Apple's on-device model |
| 3 · Getting there | trips | LightGBM on log(actual/planned) + conformal P90, fare model, late-arrival risk | the planner's time; CommuteLearning's median ratio |

### My week: the three working on each other

The modules aren't three separate demos; each one's output is another's input.

* **Timetable → week.** A photo read by module 1 and saved ("use as my weekly schedule") becomes the
  schedule every other part plans with (until then, PathOS's own schedule from the backup).
* **Mail → timetable.** Mail is fetched from the student's own mailbox (read-only) and read by module
  2. The course it names is matched to the schedule — by name, by initials, or as an abbreviation
  ("Deep Learning" → DEL) — so "Tomorrow's Deep Learning class is cancelled" takes that session off
  the day, a task with no date is due by the course's next session, and an event that overlaps a
  session says so. Electives in one slot show as one row.
* **Timetable + mail → travel.** Module 3 plans each place to be, door to door and in order: college
  for the first session, every event with a time and a place; a trip starts where the last stop left
  the student (an event in Indiranagar, then college), and a campus event during college needs none.

Every part says where its data came from: the saved schedule or PathOS's; the mailbox, a mailbox
file, PathOS's export, or — only when chosen — a sample inbox labelled as made up; real journeys or
the simulated semester.

## Running it

```bash
brew install libomp tesseract            # LightGBM's runtime; the open-source OCR
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python pyobjc-framework-Vision pyobjc-framework-Quartz   # macOS: Apple's OCR
```

Models download from Hugging Face on first use (DistilBERT, Table Transformer, Qwen2.5-1.5B).

```bash
.venv/bin/ontime extract                 # copy PathOS's data off the phone (cable or same Wi-Fi), read-only
.venv/bin/ontime import BACKUP.json --prefs com.vaibhavreddy.pathos.plist   # or a backup you already have
.venv/bin/ontime all                     # simulate, then train and evaluate all three modules
.venv/bin/ontime demo                    # the demo at http://127.0.0.1:7860 (My week · Timetable · Mail · Getting there · How well it works)
.venv/bin/ontime label-mail              # label real mail yourself (about 10 minutes for 100)
.venv/bin/ontime mail --evaluate         # score the saved mail models on those labels again
.venv/bin/python -m pytest               # tests
.venv/bin/dvc repro                      # the same pipeline through DVC
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db   # every run, side by side
```

Your own data:

```bash
.venv/bin/ontime read-timetable photo.jpg --save      # read a timetable photo; --save: use it as my weekly schedule
.venv/bin/ontime connect-mail you@bmsce.ac.in         # asks for an app password; checks it; keeps it in the Keychain
.venv/bin/ontime connect-mail you@gmail.com           # a second mailbox: both are read, each mail labelled College or Personal
.venv/bin/ontime inbox --days 21                      # fetch (read-only) and read the last three weeks of every mailbox
.venv/bin/ontime forget-mail you@gmail.com            # disconnect one (password out of the Keychain, its mail out of the inbox)
.venv/bin/ontime inbox --mbox ~/Downloads/Takeout/Mail/All\ mail.mbox    # or a Google Takeout export
.venv/bin/ontime plan --start 2026-11-30              # my week, from all of the above
```

Single tasks:

```bash
.venv/bin/ontime read-timetable photo.jpg
.venv/bin/ontime classify-mail --sender "ACM" --subject "Workshop on MLOps" --body "3 Dec, 2 PM, Seminar Hall 1"
.venv/bin/ontime ways --arrive "2026-11-27 09:00" --now "2026-11-27 08:00"
.venv/bin/ontime plan --start 2026-11-30 --sample-mail      # the sample inbox, labelled as made up
```

## Data and privacy

* **Real data** — `ontime extract` copies the newest `PathOS-backup-*.json` and the preferences plist
  (whose `pathos.commute.samples` holds the journey log, planned against actual minutes) from the app's
  container with `xcrun devicectl`. Every coordinate is rounded to a ~500 m grid before anything is saved.
  Nothing personal enters Git (see `.gitignore`); no cloud model sees mail or location. Weather is asked
  of Open-Meteo for a 0.1° (~11 km) square, never a precise place.
* **Mail** — fetched over IMAP from the student's own mailboxes (college and personal; each is kept as
  its own part of the inbox, so fetching one never drops the other's mail): the folder is opened read-only and
  messages are fetched with `BODY.PEEK`, so nothing is marked read, moved or changed. Gmail needs an
  app password (Google Account → Security → 2-Step Verification → App passwords); it is checked once,
  then kept in the macOS Keychain (service `ontime-mail`) or read from `ONTIME_MAIL_PASSWORD` — never
  written to a file or printed. A college Google Workspace account may not allow app passwords; then
  a Google Takeout `.mbox` (or `.eml` files) works the same way. Bodies are cleaned (quotes, links,
  footers) and kept to 1,500 characters; the read inbox and the saved schedule live in
  `data/interim/app_state/`, which Git ignores.
* **Your trips** — a current PathOS backup (Settings → Backup → Share) carries the day travel log:
  every stretch the phone saw — mode, start and end time, distance, where from and to — plus ride
  receipts (fares) and departures from home. Each stretch becomes a training trip (the planner's time
  for that mode and distance at that hour against the time it really took), with the real weather of
  that hour joined in. Import it with `ontime import BACKUP.json` (or in the demo, under Getting there),
  then `ontime travel`; `ontime extract` copies a fresh one straight off the phone.
* **Weather** — hourly rain and temperature for Bengaluru from Open-Meteo: history for training, the
  forecast for planning. Rain in the hour and the hour before are model features, so on real trips
  the model learns what rain costs this student. Until then, the simulated semester's rain effect is
  set by intensity — light rain barely matters (inclement-weather traffic studies find no significant
  effect under ~4–5 mm/h), heavier rain more — calibrated to the +30% average (up to +62%) measured on
  rainy days across Bengaluru commutes in August 2022 (MoveInSync). Getting there shows the forecast
  for each trip and the minutes it adds.
* **Simulated data** — until there are at least 60 real journeys, the travel models run on a simulated
  semester (`src/ontime/travel/simulate.py`): a synthetic home, the real college location, the real
  2026 Karnataka holidays and real hourly Bengaluru weather, with every assumption about how trips go
  written down as a named constant. **Results on simulated data show the pipeline works; they are not
  findings about Bengaluru.** Every result says which data it came from.
* **Synthetic training data** — timetables are drawn (`timetable/synth.py`) and an inbox generated
  (`mail/synth.py`) with exact labels. No real mail is trained on, and both generators hold out whole
  templates, fonts and layouts for testing. The mail generator does imitate some common real senders
  (LinkedIn, Uber, Google Classroom, GitHub), so the real-mail score is also reported separately for
  those senders and for all others (`real_by_sender` in `reports/metrics/mail.json`).
* **Labels** — `labels/mail_kinds.csv` holds the kinds of real mail. The 148 used now were labelled
  blind by an AI assistant from the written definitions, seeing only each mail's sender, subject and
  summary, never a draft or a model's answer; the rules it applied are in `docs/labelling_rules.md`.
  `ontime label-mail` lets the student give their own answers (it shows each mail without any proposed
  answer and saves every answer at once). The student's labels win once there are 30 of them, then the
  assistant's, then the old drafts, and every result says whose labels it is scored against. `ontime mail --evaluate` scores the
  saved models on them again without retraining. `ontime mail` writes `labels/mail_to_label_next.csv`: the real mail the model is least sure of, to
  label next. Real timetable photos go in `data/raw/timetable_photos/` as `name.jpg` with `name.json`
  holding `{"sessions": [{"weekday": 2, "start": 540, "end": 595, "subject": "DL", "room": "CR-3"}]}`
  (weekday: 1 = Sunday … 7 = Saturday; minutes since midnight).

## What the numbers can and can't say

* **Travel runs on the student's real trips** (168 from PathOS, 60 tested over 4 weeks). On these
  short commutes the planner is already close: LightGBM is nearest on average, but its gain over the
  planner is not significant (the paired tests in the results). On the simulated semester, where rain
  and peak-hour delays are larger, the gain is significant. Late arrival and time left mid-trip need
  more college days (PathOS has logged arrivals at college only since 30 October: 18 usable mornings),
  so their results come from the simulated semester until there are 40 mornings and 30 leg
  boundaries. The NYC taxi check is real data.
* **Real mail is labelled by an AI assistant, not the student**: 148 mails, labelled blind from the
  written definitions. The model gets 77% right: it finds every event, but reads many newsletters as
  updates and placement-cell job posts as events. The assistant also helped write the synthetic mail,
  so the score may be a little higher than against the student's own labels (`ontime label-mail`,
  then `ontime mail --evaluate`). Of 307 real add/dismiss decisions only 5 are
  "added": too few to learn from (real decisions join the act head's training once both answers
  have 20), so for now they are only a test.
* **Two real timetables so far** (`data/raw/timetable_photos/`): the student's own BMSCE timetable,
  scored against the schedule PathOS saved from it (an answer key made by PathOS's reader, so it
  favours PathOS), and another college's (Dayananda Sagar), a phone-quality image whose answer key
  was typed by hand. Two pages is a small test; more real photos are the most useful next data.
* **The first version failed on real pages, and why.** On the student's timetable the structure model
  split one wide column into three and missed two merged lab cells (19 of 28 sessions); on the second
  it merged neighbouring rows (6 of 22). A structure model trained on drawn pages estimates rows and
  columns; a ruled table prints them. So a fully ruled table's grid is now read off its lines
  (`timetable/lines.py`: long-line masks, line positions, a missing stretch of line = a merged cell,
  merged cells kept rectangular), with the structure model as a cross-check and as the reader for
  tables that aren't fully ruled. Guards keep the page's edge or a second table from being taken for
  the grid; on the drawn test set it changes only fully ruled tables.
* Double periods (the same subject in two consecutive slots) are scored as one session on both sides,
  so a reading isn't marked wrong for writing a double period once (as PathOS does) or twice.
* PathOS's journey log records "road", not which vehicle, so an auto, a bike taxi and a cab get the
  same predicted time; the ways to go differ in fare and CO2.
* The conformal P90 still covers a little more than 90% when later weeks are calmer than earlier ones
  (monsoon to dry season): conformal guarantees assume the future resembles the past. Scaling each
  trip's margin by how variable its kind of trip is (metro or road, rain or dry) narrowed it without
  losing coverage.
* **Validation mail guided fixes.** The 64 hand-written validation mails were used to find errors
  (marketing read as events, tool notifications read as noise) and to choose the ensemble weight, so
  their scores are optimistic. The real mail was never used to choose anything.
* **Fixes came from failure analysis, not more epochs.** Timetables: per-image F1 broken down by font,
  ruling and layout showed the weak cases; the fixes were a fine-tuned table detector and harder
  training pages. Mail details: span labels in shortened synthetic mail were misaligned by the
  greeting's length, teaching the tagger to start mid-word; realigning them took span F1 from 0.77 to
  0.97. Travel: the route-history features overfit 144 trips; the model now chooses its features by
  walk-forward on earlier weeks only, so the test week never influences the choice.
* The metro's CO2 figure is an assumption (the cited source has none); see `configs/emissions.yaml`.
* The weekly plan places a mail's venue by PathOS's saved places, campus words and a list of Bengaluru
  areas; anywhere else is listed without a journey rather than guessed.

## Results

<!-- RESULTS -->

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

## Layout

```
src/ontime/
  data/        PathOS import (pathos.py), phone copy (device.py), transit data, weather
  timetable/   synth, preprocess, tatr (fine-tuning), ocr, grid, parse, reader, evaluate, pipeline
  mail/        synth, data, rules (PathOS's), dates, classify, extract, llm, active, pipeline
  travel/      planner, simulate, features, journey, fares, late, options, midtrip, nyc
  mail/inbox.py  the student's mailbox: IMAP read-only, .mbox/.eml, PathOS's export
  plan/        weekly.py — my week: the three acting on each other
  ui/          the demo's look, from PathOS: its palette file (read at run time), tiles, rows, glyphs
  cli.py, demo.py, sources.py, state.py (saved schedule and inbox), tracking.py
tools/swift/   PathOS's timetable reader as a command-line tool; Apple's date detector
configs/       emission factors (with sources)
tests/         pytest
reports/       RESULTS.md, metrics, figures and the log of the last full run (pipeline_run.log)
docs/          synopsis; review-1/ slides and weekly report (with PDFs); review-2/ slides, final report and
               the full weekly report; build/ the scripts that fill them from reports/metrics; templates/
```

Not in the repository: the student's data (the PathOS backup, mail, the real timetable photo and the
labels made from them; only the demo's screenshot of reading that timetable is in docs/), the trained
models and the experiment-tracking files. They stay on the
student's computer; synthetic data and models are rebuilt by the pipeline (`dvc repro`).

## References

1. H. Wang, Y.-H. Kuo, D. Kifer, Z. Li, "A simple baseline for travel time estimation using large-scale trip data," ACM SIGSPATIAL, 2016.
2. B. Smock, R. Pesala, R. Abraham, "PubTables-1M: Towards comprehensive table extraction from unstructured documents," CVPR, 2022.
3. N. Carion et al., "End-to-end object detection with transformers," ECCV, 2020.
4. A. Gupta, A. Vedaldi, A. Zisserman, "Synthetic data for text localisation in natural images," CVPR, 2016.
5. M. Sahami, S. Dumais, D. Heckerman, E. Horvitz, "A Bayesian approach to filtering junk e-mail," AAAI Workshop on Learning for Text Categorization, 1998.
6. J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, "BERT," NAACL-HLT, 2019; V. Sanh et al., "DistilBERT," arXiv:1910.01108, 2019.
7. B. Settles, "Active learning literature survey," University of Wisconsin–Madison, 2009.
8. G. Ke et al., "LightGBM," NIPS, 2017; T. Chen, C. Guestrin, "XGBoost," KDD, 2016.
9. Y. Romano, E. Patterson, E. Candès, "Conformalized quantile regression," NeurIPS, 2019.
10. R. F. Barber, E. J. Candès, A. Ramdas, R. J. Tibshirani, "Conformal prediction beyond exchangeability," Annals of Statistics, 2023.
11. G. W. Brier, "Verification of forecasts expressed in terms of probability," Monthly Weather Review, 1950.
12. S. M. Lundberg, S.-I. Lee, "A unified approach to interpreting model predictions," NIPS, 2017.
13. India GHG Program, "India Specific Road Transport Emission Factors," v1.0, 2015.
14. TomTom Traffic Index 2025: Bengaluru.
15. H. Papadopoulos, V. Vovk, A. Gammerman, "Normalized nonconformity measures for regression conformal prediction," AIA, 2008.
16. J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, L. Wasserman, "Distribution-free predictive inference for regression," JASA, 2018.
17. Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024.

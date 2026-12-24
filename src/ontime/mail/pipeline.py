"""Reading mail, end to end: baselines, models, extraction, the local-LLM comparison and active learning.

Two test sets, always reported separately:

* **synthetic held-out** — synthetic mail written from templates the models never trained on;
* **real** — mail from the PathOS export with labelled kinds (labels/mail_kinds.csv), never used
  for training. Labels the student gave with `ontime label-mail` are used when there are at least
  MIN_CONFIRMED of them; failing that, labels an AI assistant gave blind from the written definitions
  (never seeing any model's answer), if there are MIN_CONFIRMED; failing that, the draft labels. The
  results always say whose labels they are scored against. The student's
  add/dismiss decisions in PathOS join the "act" head's training only once there are MIN_ACT_EACH of
  each; until then they are only a test.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .. import config, tracking
from ..data.pathos import PathOSExport
from . import active, classify, data, extract, llm, rules
from .data import KINDS


def kind_scores(gold: pd.Series, pred: pd.Series) -> dict:
    keep = gold.notna()
    gold, pred = gold[keep], pred[keep]
    return {"n": int(len(gold)), "accuracy": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, average="macro", labels=KINDS, zero_division=0)),
            "ignore_recall": float(((gold == "ignore") & (pred == "ignore")).sum() / max(1, (gold == "ignore").sum())),
            "confusion": confusion_matrix(gold, pred, labels=KINDS).tolist()}


def act_scores(gold: pd.Series, proba: pd.Series) -> dict | None:
    keep = gold.notna() & proba.notna()
    if keep.sum() < 10 or gold[keep].nunique() < 2:
        return None
    y, p = gold[keep].astype(int), proba[keep]
    top = p.sort_values(ascending=False).index[: max(1, int(y.sum()))]
    return {"n": int(keep.sum()), "positives": int(y.sum()), "roc_auc": float(roc_auc_score(y, p)),
            "precision_at_k": float(y.loc[top].mean())}


MIN_CONFIRMED = 30      # real mails labelled by the student (or the assistant) before their labels replace the drafts as the test
LABELS_STUDENT = "the student's own"
LABELS_ASSISTANT = "labelled by an AI assistant from the written definitions, without seeing any model's answer"
LABELS_DRAFT = "drafts not yet checked by the student"
MIN_ACT_EACH = 20       # added and dismissed decisions each, before real decisions are worth training on


def by_sender(frame: pd.DataFrame, pred: pd.Series, seen_domains: set) -> dict:
    """Real-mail scores split by whether the synthetic training mail also uses the sender's domain
    (the college, Google Classroom, LinkedIn, Uber…): no real mail is trained on, but a familiar sender
    could still make a mail easier, so both halves are reported."""
    seen = frame["sender_domain"].isin(seen_domains).to_numpy()
    gold, guess = frame["kind"].to_numpy(), pd.Series(pred).to_numpy()
    return {label: kind_scores(pd.Series(gold[mask]), pd.Series(guess[mask])) if mask.any() else {"n": 0}
            for label, mask in (("sender_in_training", seen), ("sender_not_in_training", ~seen))}


def real_sets(real: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The real mail's two tests: kinds (the student's labels once there are enough, else the drafts,
    said so) and add/dismiss decisions. Neither is trained on unless the decisions are plentiful."""
    if not len(real):
        return real, real, {"mails": 0, "labelled": 0, "labels": "none", "decided": 0}
    labelled = real[real["kind"].notna()]
    student = labelled[labelled["kind_by"] == data.STUDENT]
    assistant = labelled[labelled["kind_by"] == data.ASSISTANT]
    if len(student) >= MIN_CONFIRMED:
        chosen, who = student, LABELS_STUDENT
    elif len(assistant) >= MIN_CONFIRMED:
        chosen, who = assistant, LABELS_ASSISTANT
    else:
        chosen, who = labelled, LABELS_DRAFT
    decided = real[real["act"].notna()]
    added = int(decided["act"].sum())
    summary = {"mails": int(len(real)), "labelled": int(len(chosen)), "labels": who,
               "confirmed_by_student": int(len(student)), "by_assistant": int(len(assistant)),
               "drafts": int(len(labelled) - len(student) - len(assistant)),
               "decided": int(len(decided)), "added": added, "dismissed": int(len(decided) - added)}
    return chosen, decided, summary


def run(export: PathOSExport | None, n_synthetic: int = 6000, bert_epochs: int = 4, use_llm: bool = True,
        llm_sample: int = 150, seed: int = config.SEED) -> dict:
    config.seed_everything(seed)
    syn = data.from_synthetic(n_synthetic, seed=seed)
    train, val, test = data.synthetic_split(syn)
    real = data.from_export(export) if export is not None else pd.DataFrame()
    real_labelled, real_decided, real_summary = real_sets(real)
    # Real add/dismiss decisions join the act head's training (time-ordered, earliest 70%) only when both
    # answers are plentiful; a real mail's kind label never enters training, so the kind test stays clean.
    if real_summary["added"] >= MIN_ACT_EACH and real_summary["dismissed"] >= MIN_ACT_EACH:
        cut = int(len(real_decided) * 0.7)
        train = pd.concat([train, real_decided.iloc[:cut].assign(kind=np.nan)], ignore_index=True)
        real_act_test = real_decided.iloc[cut:]
    else:
        real_act_test = real_decided          # too few to learn from: every decision is a test

    results = {"synthetic": {"train": int(len(train)), "test": int(len(test))}, "real": real_summary,
               "kind": {}, "act": {}, "extraction": {}}
    val = data.validation()
    sets = {"synthetic_heldout": test, "validation": val, "real": real_labelled}

    # Baselines: PathOS's keyword rules and its on-device model's proposals.
    for name, frame in sets.items():
        if not len(frame):
            continue
        results["kind"].setdefault(name, {})["pathos_rules"] = kind_scores(frame["kind"], rules.classify(frame))
        if frame["app_kind"].notna().any():          # mail the app never saw has no proposal to score
            results["kind"][name]["pathos_on_device_model"] = kind_scores(frame["kind"], frame["app_kind"])

    tfidf = classify.TfidfModel(seed).fit(train)
    tfidf.save()
    for name, frame in sets.items():
        if len(frame):
            pred = tfidf.predict(frame)
            results["kind"][name]["tfidf_logreg"] = kind_scores(frame["kind"], pred["kind_pred"])
    results["act"]["synthetic_heldout"] = {"tfidf_logreg": act_scores(test["act"], tfidf.predict(test)["p_act"])}

    print("  fine-tuning DistilBERT (two heads)…")
    with tracking.run("reading-mail", "distilbert-two-head", {"epochs": bert_epochs, "train": len(train)}) as tracker:
        bert = classify.TwoHeadBert().fit(train, epochs=bert_epochs, seed=seed, log=tracker.metrics)
        bert.save()
        for name, frame in sets.items():
            if len(frame):
                pred = bert.predict(frame)
                results["kind"][name]["distilbert"] = kind_scores(frame["kind"], pred["kind_pred"])
                if name == "real":
                    results["real_by_sender"] = by_sender(frame, pred["kind_pred"], set(train["sender_domain"].dropna()))
                tracker.metrics({f"{name}.accuracy": results["kind"][name]["distilbert"]["accuracy"],
                                 f"{name}.macro_f1": results["kind"][name]["distilbert"]["macro_f1"]})
        results["act"]["synthetic_heldout"]["distilbert"] = act_scores(test["act"], bert.predict(test)["p_act"])
        # The ensemble's weight is chosen on validation mail only; the real mail stays a pure test.
        if len(val):
            choices = {}
            for w in (0.0, 0.25, 0.5, 0.75):
                pred = classify.Ensemble(tfidf, bert, w).predict(val)["kind_pred"]
                choices[w] = f1_score(val["kind"], pred, average="macro", labels=KINDS, zero_division=0)
            best = max(choices, key=lambda w: (round(choices[w], 4), -w))
            results["ensemble_weight_tfidf"] = best
            results["ensemble_validation_macro_f1"] = {str(k): round(v, 4) for k, v in choices.items()}
            (config.MODELS / "mail" / "ensemble.json").write_text(__import__("json").dumps({"tfidf_weight": best}))
            ensemble = classify.Ensemble(tfidf, bert, best)
            for name, frame in sets.items():
                if len(frame):
                    results["kind"][name]["ensemble"] = kind_scores(frame["kind"], ensemble.predict(frame)["kind_pred"])
        if len(real_act_test):
            results["act"]["real"] = {"tfidf_logreg": act_scores(real_act_test["act"], tfidf.predict(real_act_test)["p_act"]),
                                      "distilbert": act_scores(real_act_test["act"], bert.predict(real_act_test)["p_act"])}

    print("  training the detail extractor…")
    ex_train, ex_test = train[train["kind"] != "ignore"], test[test["kind"] != "ignore"]
    ex_train = ex_train[ex_train["spans"].map(lambda s: isinstance(s, list))]
    extractor = extract.Extractor().fit(ex_train, epochs=3, seed=seed)
    extractor.save()
    predicted = extractor.spans(ex_test["text"].tolist())
    model_fields = [extract.fields_from_spans(t, s, pd.Timestamp(r).date())
                    for t, s, r in zip(ex_test["text"], predicted, ex_test["received_at"])]
    results["extraction"] = {
        "span_f1": extract.span_f1(ex_test["spans"].tolist(), predicted),
        "fields": {"rules": extract.field_accuracy(ex_test, extract.rule_fields(ex_test)),
                   "distilbert_tagger": extract.field_accuracy(ex_test, model_fields)},
    }

    if use_llm:
        print(f"  asking a local LLM ({llm.LLM_NAME})…")
        try:
            model = llm.LocalLLM()
            sample = test.sample(min(llm_sample, len(test)), random_state=seed)
            examples = llm.shots(train, seed=seed)
            for name, frame in {"synthetic_heldout_sample": sample, "validation": val, "real": real_labelled}.items():
                if len(frame):
                    for label, shown in (("local_llm_zero_shot", None), ("local_llm_few_shot", examples)):
                        pred = model.kinds(frame, shown)
                        entry = kind_scores(frame["kind"], pred["kind_pred"])
                        entry.update(well_formed_pct=float(pred["well_formed"].mean() * 100), seconds_per_mail=llm.seconds_per_mail(pred))
                        results["kind"].setdefault(name, {})[label] = entry
            # The fine-tuned models on the same sample, for a like-for-like comparison.
            results["kind"]["synthetic_heldout_sample"]["distilbert"] = kind_scores(sample["kind"], bert.predict(sample)["kind_pred"])
            ex_sample = ex_test.sample(min(60, len(ex_test)), random_state=seed)
            llm_fields = model.details(ex_sample)
            results["extraction"]["fields"]["local_llm_zero_shot_sample"] = extract.field_accuracy(ex_sample, llm_fields)
            sample_spans = extractor.spans(ex_sample["text"].tolist())
            results["extraction"]["fields"]["distilbert_tagger_same_sample"] = extract.field_accuracy(
                ex_sample, [extract.fields_from_spans(t, s, pd.Timestamp(r).date())
                            for t, s, r in zip(ex_sample["text"], sample_spans, ex_sample["received_at"])])
        except Exception as error:  # a download can fail; the rest of the results still stand
            results["local_llm_error"] = str(error)

    print("  active-learning curve…")
    pool = train.sample(min(1500, len(train)), random_state=seed)
    curve = active.curve(pool, test.sample(min(800, len(test)), random_state=seed), seed=seed)
    results["active_learning"] = curve.groupby("strategy").apply(
        lambda part: dict(zip(part["labels"].astype(int).astype(str), part["macro_f1"].round(3)))).to_dict()
    results["active_learning_figure"] = str(active.plot(curve))
    if len(real):
        unlabelled = real[real["kind"].isna()]
        if len(unlabelled):
            path = config.LABELS / "mail_to_label_next.csv"
            active.suggest(tfidf, unlabelled).to_csv(path, index=False)
            results["label_next"] = str(path)

    with tracking.run("reading-mail", "summary", {"n_synthetic": n_synthetic, "bert_epochs": bert_epochs}) as tracker:
        for test_name, models in results["kind"].items():
            for model_name, values in models.items():
                tracker.metrics({f"{test_name}.{model_name}.accuracy": values["accuracy"],
                                 f"{test_name}.{model_name}.macro_f1": values["macro_f1"]})
        tracker.artifact(results["active_learning_figure"])
    tracking.save_metrics("mail", results)
    return results


def evaluate(export: PathOSExport, use_llm: bool = False) -> dict:
    """Scores the saved models on the real mail again — after the student labels more of it, or PathOS
    records more add/dismiss decisions — without retraining; the synthetic results stand as they were."""
    path = config.METRICS / "mail.json"
    results = json.loads(path.read_text())
    real = data.from_export(export)
    real_labelled, real_decided, results["real"] = real_sets(real)
    ensemble = classify.Ensemble.load()
    tfidf, bert = ensemble.tfidf, ensemble.bert
    scores = {}
    if len(real_labelled):
        scores["pathos_rules"] = kind_scores(real_labelled["kind"], rules.classify(real_labelled))
        if real_labelled["app_kind"].notna().any():
            scores["pathos_on_device_model"] = kind_scores(real_labelled["kind"], real_labelled["app_kind"])
        scores["tfidf_logreg"] = kind_scores(real_labelled["kind"], tfidf.predict(real_labelled)["kind_pred"])
        bert_pred = bert.predict(real_labelled)["kind_pred"]
        scores["distilbert"] = kind_scores(real_labelled["kind"], bert_pred)
        train, _, _ = data.synthetic_split(data.from_synthetic(6000, seed=config.SEED))
        results["real_by_sender"] = by_sender(real_labelled, bert_pred, set(train["sender_domain"].dropna()))
        scores["ensemble"] = kind_scores(real_labelled["kind"], ensemble.predict(real_labelled)["kind_pred"])
        if use_llm:
            try:
                model = llm.LocalLLM()
                examples = llm.shots(data.from_synthetic(3000, seed=config.SEED), seed=config.SEED)
                for label, shown in (("local_llm_zero_shot", None), ("local_llm_few_shot", examples)):
                    pred = model.kinds(real_labelled, shown)
                    scores[label] = kind_scores(real_labelled["kind"], pred["kind_pred"])
                    scores[label].update(well_formed_pct=float(pred["well_formed"].mean() * 100),
                                         seconds_per_mail=llm.seconds_per_mail(pred))
            except Exception as error:
                results["local_llm_error"] = str(error)
    results["kind"]["real"] = scores
    if len(real_decided):
        results["act"]["real"] = {"tfidf_logreg": act_scores(real_decided["act"], tfidf.predict(real_decided)["p_act"]),
                                  "distilbert": act_scores(real_decided["act"], bert.predict(real_decided)["p_act"])}
    tracking.save_metrics("mail", results)
    return results


def print_summary(results: dict) -> None:
    r = results["real"]
    print(f"Reading mail — synthetic train {results['synthetic']['train']}, held-out test {results['synthetic']['test']}; "
          f"real mail {r['mails']} ({r['labelled']} labelled — {r.get('labels', 'hand-labelled')}; "
          f"{r['decided']} add/dismiss decisions, {r.get('added', '?')} added)")
    for half, v in results.get("real_by_sender", {}).items():
        if v.get("n"):
            print(f"  real mail, {half.replace('_', ' ')}: {v['n']} mails, accuracy {v['accuracy']:.3f}")
    for test_name, models in results["kind"].items():
        print(f"  kind, {test_name}:")
        for name, v in models.items():
            extra = f"  {v['seconds_per_mail']:.2f} s/mail" if "seconds_per_mail" in v else ""
            print(f"    {name:24s} accuracy {v['accuracy']:.3f}  macro-F1 {v['macro_f1']:.3f}  ignore recall {v['ignore_recall']:.2f}{extra}")
    for test_name, models in results["act"].items():
        for name, v in (models or {}).items():
            if v:
                print(f"  act, {test_name}: {name:14s} AUC {v['roc_auc']:.3f}  precision@k {v['precision_at_k']:.3f}")
    ext = results["extraction"]
    print("  extraction span F1:", {k: round(v["f1"], 3) for k, v in ext["span_f1"].items()})
    for name, fields in ext["fields"].items():
        print(f"  fields, {name:30s}", {k: (round(v, 3) if v is not None else None) for k, v in fields.items()})
    for strategy, points in results.get("active_learning", {}).items():
        print(f"  active learning ({strategy}):", points)

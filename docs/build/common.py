"""Shared by the document builders: the project's numbers, read from reports/metrics, so every document
says the same thing as RESULTS.md. Run the builders with any Python that has python-docx and python-pptx."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"

TITLE = "Intelligent Schedule and Commute Planner for Students"
SUBTITLE = "Timetable Recognition, Email Understanding and Travel-Time Prediction"
TEAM = [("G. Shivam", "1BM24AI046"), ("Karthik Reddy B P", "1BM24AI065"), ("M. Vaibhav", "1BM24AI079")]
GUIDE = "Dr. Vishruth B G"


def load(name: str) -> dict:
    path = METRICS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def numbers() -> dict:
    """Every figure the documents quote, in one place."""
    t, m = load("timetable"), load("mail")
    n = {}
    j, js, f = load("travel_journey"), load("travel_journey_simulated"), load("travel_fares")
    late, mid, nyc = load("travel_late"), load("travel_midtrip"), load("travel_nyc")
    ab = load("timetable_ablation")
    readers = t["readers"]
    held, sched, photos = readers["synthetic_heldout"], readers["real_schedule"], readers["real_photos"]
    n["tt_train"], n["tt_epochs"] = t["n_train"], t["epochs"]
    n["tt_heldout_f1"] = held["tatr_finetuned"]["full"]["f1"]
    n["tt_heldout_pretrained_f1"] = held["tatr_pretrained"]["full"]["f1"]
    n["tt_heldout_pathos_f1"] = held["pathos_reader"]["full"]["f1"]
    n["tt_heldout_n"] = held["tatr_finetuned"]["timetables"]
    n["tt_heldout_perfect"] = held["tatr_finetuned"]["timetables_perfect"]
    n["tt_heldout_pathos_perfect"] = held["pathos_reader"]["timetables_perfect"]
    n["tt_heldout_rooms"] = held["tatr_finetuned"]["room_accuracy"]
    n["tt_sched_f1"], n["tt_sched_pathos_f1"] = sched["tatr_finetuned"]["full"]["f1"], sched["pathos_reader"]["full"]["f1"]
    n["tt_photos_f1"], n["tt_photos_pathos_f1"] = photos["tatr_finetuned"]["full"]["f1"], photos["pathos_reader"]["full"]["f1"]
    n["tt_photos_sessions"] = photos["tatr_finetuned"]["gold_sessions"]
    n["tt_photos_perfect"] = photos["tatr_finetuned"]["timetables_perfect"]
    n["tt_structure"] = t["structure"]
    steps = {k: v["synthetic_heldout"]["full_f1"] for k, v in ab.items()}
    n["tt_round1_ms"] = steps.get("v1_structure_pretrained_detector")
    n["tt_round1"] = steps.get("v1_structure_finetuned_detector")
    n["tt_round2"] = steps.get("v2_structure_finetuned_detector")
    real = m["kind"]["real"]
    n["mail_real_n"] = real["distilbert"]["n"]
    n["mail_real_acc"] = real["distilbert"]["accuracy"]
    n["mail_real_f1"] = real["distilbert"]["macro_f1"]
    cm = real["distilbert"].get("confusion")         # rows: true event, task, update, ignore
    if cm:
        kinds = ["event", "task", "update", "ignore"]
        n["mail_real_count"] = {k: sum(cm[i]) for i, k in enumerate(kinds)}
        n["mail_real_right"] = {k: cm[i][i] for i, k in enumerate(kinds)}
        n["mail_real_as"] = {(kinds[i], kinds[j]): cm[i][j] for i in range(4) for j in range(4) if i != j}
    n["mail_real_rules_acc"] = real["pathos_rules"]["accuracy"]
    n["mail_real_rules_f1"] = real["pathos_rules"]["macro_f1"]
    n["mail_real_tfidf_f1"] = real["tfidf_logreg"]["macro_f1"]
    llm = [real[k] for k in ("local_llm_zero_shot", "local_llm_few_shot") if k in real]
    n["mail_real_llm_f1"] = max(v["macro_f1"] for v in llm) if llm else None
    who = m["real"].get("labels", "")
    n["mail_labels_by"] = ("student" if who == "the student's own"
                           else "assistant" if who.startswith("labelled by an AI assistant") else "draft")
    n["mail_labels_checked"] = n["mail_labels_by"] != "draft"
    n["mail_syn_f1"] = m["kind"]["synthetic_heldout"]["distilbert"]["macro_f1"]
    n["mail_train"], n["mail_test"] = m["synthetic"]["train"], m["synthetic"]["test"]
    n["mail_span_f1"] = m["extraction"]["span_f1"]["ALL"]["f1"]
    n["mail_fields"] = m["extraction"]["fields"]["distilbert_tagger"]
    n["mail_act_auc"] = m["act"]["synthetic_heldout"]["distilbert"]["roc_auc"]
    n["mail_al_unc_100"] = m["active_learning"]["uncertainty"]["100"]
    n["mail_al_rand_100"] = m["active_learning"]["random"]["100"]
    n["mail_decided"], n["mail_added"] = m["real"].get("decided", 0), m["real"].get("added", 0)
    s = j["scores"]
    n["tr_trips"], n["tr_tested"], n["tr_weeks"] = j["trips"], j["tested_trips"], j["weeks_tested"]
    for k in ("planner", "pathos_rule", "ridge", "random_forest", "lightgbm"):
        n[f"tr_{k}"] = s[k]["mae_min"]
    n["tr_within5"] = s["lightgbm"]["within_5min_pct"]
    n["tr_p90"], n["tr_p90_raw"] = s["p90"]["coverage_pct"], s["p90_raw"]["coverage_pct"]
    n["tr_p90_margin"] = s["p90"]["mean_margin_min"]
    n["tr_cmp"] = j.get("compared_with_lightgbm", {})
    n["tr_ablation"] = j["ablation_mae_min"]
    n["tr_shap_top"] = list(j["explanation"]["mean_abs_shap"])[:5]
    if js:
        n["sim_trips"], n["sim_tested"] = js["trips"], js["tested_trips"]
        n["sim_planner"], n["sim_rule"] = js["scores"]["planner"]["mae_min"], js["scores"]["pathos_rule"]["mae_min"]
        n["sim_lgb"], n["sim_rf"] = js["scores"]["lightgbm"]["mae_min"], js["scores"]["random_forest"]["mae_min"]
        n["sim_cmp"] = js["compared_with_lightgbm"]
        n["sim_p90"] = js["scores"]["p90"]["coverage_pct"]
    n["fare_receipts"] = f["receipts"]
    n["fare"] = {k: v["mae_rs"] for k, v in f["scores"].items()}
    n["late_source"], n["late_days"] = late.get("source"), late.get("tested_days")
    n["late"] = {k: late["scores"][k]["brier"] for k in ("base_rate", "two_step", "direct")} if late else {}
    n["late_auc"] = {k: late["scores"][k].get("roc_auc") for k in ("base_rate", "two_step", "direct")} if late else {}
    n["late_rate"] = late["scores"]["late_rate_pct"] if late else None
    n["mid_source"], n["mid_n"] = mid.get("source"), mid.get("boundaries")
    n["mid"] = mid.get("mae_min", {})
    n["mid_p90"] = mid.get("p90_coverage_pct")
    n["nyc_trips"] = nyc["test_trips"]
    n["nyc"] = {k: v["mae_min"] for k, v in nyc["scores"].items()}
    n["nyc_p90"] = nyc["p90_coverage_pct"]
    return n


def mail_label_note(n: dict, inside: bool = False) -> str:
    """Who labelled the real test mail, as a parenthesis, or (inside=True) to go inside one."""
    text = {"student": "",
            "assistant": "labelled blind by an AI assistant from the written definitions",
            }.get(n["mail_labels_by"], "labels still to be confirmed by the student")
    return "" if not text else (f"; {text}" if inside else f" ({text})")


def mail_errors(n: dict) -> str:
    """The real-mail mistakes worth naming, from the confusion matrix."""
    if "mail_real_as" not in n:
        return ""
    c, r, a = n["mail_real_count"], n["mail_real_right"], n["mail_real_as"]
    return (f"It found {r['event']} of {c['event']} events. Most mistakes were mail to ignore read as updates "
            f"({a[('ignore', 'update')]} of {c['ignore']}, mostly newsletters and product news) and tasks read as "
            f"events ({a[('task', 'event')]} of {c['task']}, mostly placement-cell job posts).")


def test_count() -> int:
    """How many automated tests there are, so no document quotes an old count."""
    tests = Path(__file__).resolve().parents[2] / "tests"
    return sum(len(re.findall(r"^def test_", f.read_text(), re.M)) for f in tests.glob("test_*.py"))

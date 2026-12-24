"""Results, written from the saved metrics — so the numbers in the README are always the latest run's."""
from __future__ import annotations

import json

from . import config

MARKER = "<!-- RESULTS -->"


def _load(name: str) -> dict | None:
    path = config.METRICS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def timetable_section(m: dict) -> list[str]:
    trained = (f"Fine-tuned on {m['n_train']} drawn timetables for {m['epochs']} epochs"
               if "round_2" not in m else
               "Fine-tuned in two rounds (2,500 drawn timetables for 6 epochs, then 3,000 harder ones for 4 more), "
               "with the table detector fine-tuned too")
    out = [f"### 1 · Reading the timetable\n",
           f"{trained}; OCR: {m['readers']['ocr_engine']}. "
           "A session is *read* when its day, start, end and subject are all right.\n"]
    names = {"synthetic_heldout": "Held-out styles (fonts, layouts and photo distortions never trained on)",
             "real_schedule": "The student's real weekly schedule, drawn in college styles", "real_photos": ("Real timetables: the student's own (answer key: the schedule PathOS saved from it, which favours "
                             "PathOS's reader) and another college's, a phone-quality image (answer key typed by hand)")}
    for set_name, entry in m["readers"].items():
        if not isinstance(entry, dict):
            continue
        out.append(f"**{names.get(set_name, set_name)}**\n")
        out.append("| Reader | Sessions F1 | Slots F1 | Rooms | Timetables perfect | s/image | Flags that were right to flag |")
        out.append("|---|---|---|---|---|---|---|")
        for reader, v in entry.items():
            if "error" in v:
                out.append(f"| {reader} | {v['error']} | | | | |")
                continue
            flags = "—"
            if v.get("flagged"):
                flags = (f"{v['flagged_actually_wrong'] / v['flagged']:.0%} of {v['flagged']} flagged were misread "
                         f"(vs {1 - v['full']['precision']:.0%} of all sessions)")
            out.append(f"| {reader.replace('_', ' ')} | {v['full']['f1']:.3f} | {v['slot']['f1']:.3f} | {_pct(v['room_accuracy'])} | "
                       f"{v['timetables_perfect']}/{v['timetables']} | {v['seconds_per_image']:.1f} | {flags} |")
        out.append("")
    if m.get("structure"):
        out.append("Structure detection on held-out crops (recall at IoU 0.5):\n")
        out.append("| Model | Rows | Columns | Merged cells |")
        out.append("|---|---|---|---|")
        for name, v in m["structure"].items():
            out.append(f"| {name} | {v.get('row_recall', 0):.3f} | {v.get('column_recall', 0):.3f} | {v.get('spanning_recall', 0):.3f} |")
        out.append("")
    if (ln := _load("timetable_lines")):
        out.append("Reading a fully ruled table's grid off its printed lines (`timetable/lines.py`), with the structure "
                   "model as a cross-check and as the reader for every other table:\n")
        out.append("| Test set | Structure model only | With ruled lines | Perfect (model → lines) |")
        out.append("|---|---|---|---|")
        for set_name, e in ln.items():
            a, b = e["structure_model_only"], e["with_ruled_lines"]
            out.append(f"| {names.get(set_name, set_name).split(' (')[0].split(':')[0]} | {a['full_f1']:.3f} | {b['full_f1']:.3f} | "
                       f"{a['perfect']}/{a['timetables']} → {b['perfect']}/{b['timetables']} |")
        by = ln.get("synthetic_heldout", {}).get("by_ruling", {})
        if by:
            out.append("\nHeld-out, by how the table is ruled: " + "; ".join(
                f"{k.replace('_', ' ')} {v['structure_model_only']:.3f} → {v['with_ruled_lines']:.3f} (n={v['n']})" for k, v in by.items())
                + ". Tables not fully ruled are left to the model, unchanged.\n")
    if (ab := _load("timetable_ablation")):
        steps = [("Round 1 structure, Microsoft's table detector", "v1_structure_pretrained_detector"),
                 ("Round 1 structure, fine-tuned table detector", "v1_structure_finetuned_detector"),
                 ("Round 2 structure, fine-tuned table detector", "v2_structure_finetuned_detector")]
        out.append("What each fix bought, on the same held-out images, with every table read by the structure model "
                   "(the failure analysis found monospace fonts, tables with few or no printed lines and pages with a "
                   "second, faculty table to be the weak cases):\n")
        out.append("| Step | Sessions F1 | Perfect | Courier New | Fully ruled | Few or no lines | With a faculty table |")
        out.append("|---|---|---|---|---|---|---|")
        for label, key in steps:
            if key not in ab:
                continue
            h = ab[key]["synthetic_heldout"]
            b = h["breakdown"]
            out.append(f"| {label} | {h['full_f1']:.3f} | {h['perfect']}/{h['timetables']} | {b['font']['Courier New']['mean_f1']:.2f} | "
                       f"{b['lines']['all']['mean_f1']:.2f} | {few_lines(b['lines']):.2f} | {b['faculty_table']['True']['mean_f1']:.2f} |")
        if ln and "synthetic_heldout" in ln:
            lr, by = ln["synthetic_heldout"]["with_ruled_lines"], ln["synthetic_heldout"]["by_ruling"]
            rest = {k: {"n": v["n"], "mean_f1": v["with_ruled_lines"]} for k, v in by.items()}
            out.append(f"| + grid read off the printed lines (final) | {lr['full_f1']:.3f} | {lr['perfect']}/{lr['timetables']} | — | "
                       f"{by['all']['with_ruled_lines']:.2f} | {few_lines(rest):.2f} | — |")
        out.append("")
    return out


def few_lines(lines: dict) -> float:
    """Mean F1 over the tables with few or no printed lines (horizontal rules only, an outer border and
    header rule only, or none), weighted by how many of each there are."""
    groups = [lines[k] for k in ("horizontal", "outer_and_header", "none") if k in lines]
    return sum(g["n"] * g["mean_f1"] for g in groups) / sum(g["n"] for g in groups)


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def mail_section(m: dict) -> list[str]:
    out = ["### 2 · Reading mail\n",
           f"Trained on {m['synthetic']['train']} synthetic mails; tested on {m['synthetic']['test']} written from held-out "
           f"templates, and on {m['real']['labelled']} real mails (never trained on; labels: "
           f"{m['real'].get('labels', 'hand-labelled')}).\n",
           "| Model | Real mail accuracy | Real macro-F1 | Validation macro-F1 | Held-out synthetic macro-F1 |", "|---|---|---|---|---|"]
    real, syn, val = m["kind"].get("real", {}), m["kind"].get("synthetic_heldout", {}), m["kind"].get("validation", {})
    for name in ("pathos_rules", "pathos_on_device_model", "local_llm_zero_shot", "local_llm_few_shot", "tfidf_logreg",
                 "distilbert"):
        r, v = real.get(name), val.get(name)
        s = syn.get(name) or m["kind"].get("synthetic_heldout_sample", {}).get(name)
        if not (r or s):
            continue
        def f1(entry):
            return f"{entry['macro_f1']:.3f}" if entry else "—"

        out.append(f"| {name.replace('_', ' ')} | {_pct(r['accuracy']) if r else '—'} | {f1(r)} | {f1(v)} | {f1(s)} |")
    if "ensemble_weight_tfidf" in m:
        out.append(f"\nTF-IDF + DistilBERT ensemble: the weight chosen on validation mail was {m['ensemble_weight_tfidf']} on TF-IDF "
                   "(DistilBERT alone did best). Validation mail (64, hand-written) guided error analysis, so its "
                   "scores are optimistic; the real mail was never used to choose anything.")
    act = m["act"].get("synthetic_heldout", {})
    if act:
        out.append("\nWill the student act on it (synthetic decisions): " + ", ".join(
            f"{k.replace('_', ' ')} AUC {v['roc_auc']:.3f}" for k, v in act.items() if v))
    act_real = {k: v for k, v in m["act"].get("real", {}).items() if v}
    if act_real:
        any_v = next(iter(act_real.values()))
        out.append(f"\nOn the student's own add/dismiss decisions in PathOS ({any_v['n']} mails, only "
                   f"{any_v.get('positives', m['real'].get('added', '?'))} added): " + ", ".join(
                       f"{k.replace('_', ' ')} AUC {v['roc_auc']:.3f}" for k, v in act_real.items())
                   + ". Too few added mails to rely on yet.")
    f = m["extraction"]["fields"]
    out.append("\nDetails, fields right on held-out mail: " + "; ".join(
        f"{name.replace('_', ' ')}: " + ", ".join(f"{k} {_pct(v)}" for k, v in values.items())
        for name, values in f.items()))
    al = m.get("active_learning", {})
    if al:
        u, r = al.get("uncertainty", {}), al.get("random", {})
        out.append(f"\nActive learning, macro-F1 after 100 labels: uncertainty {u.get('100', 0):.3f} vs random {r.get('100', 0):.3f}; "
                   f"after 200: {u.get('200', 0):.3f} vs {r.get('200', 0):.3f}.")
    return out + [""]


def travel_section(j, f, late, mid, nyc) -> list[str]:
    out = ["### 3 · Getting there\n"]
    if j:
        out += [f"Journey time — {j['source']}: {j['trips']} trips, walk-forward over {j['weeks_tested']} weeks.\n",
                "| Model | MAE (min) | Within ±5 min | Bias (min) |", "|---|---|---|---|"]
        for name in ("planner", "pathos_rule", "ridge", "random_forest", "lightgbm_all_features", "lightgbm"):
            if name not in j["scores"]:
                continue
            v = j["scores"][name]
            name = {"lightgbm": "lightgbm, features chosen on earlier weeks", "lightgbm_all_features": "lightgbm, all features"}.get(name, name)
            out.append(f"| {name.replace('_', ' ')} | {v['mae_min']:.2f} | {v['within_5min_pct']:.0f}% | {v['bias_min']:+.2f} |")
        cmp = j.get("compared_with_lightgbm", {})
        if cmp:
            out.append("\nIs LightGBM really better? Paired over the same tested trips (difference in absolute error, "
                       "below zero means LightGBM is better; 95% bootstrap interval; Wilcoxon signed-rank p):\n")
            out += ["| Compared with | Mean difference (min) | 95% interval | p | LightGBM closer on |", "|---|---|---|---|---|"]
            for other, c in cmp.items():
                out.append(f"| {other.replace('_', ' ')} | {c['mean_diff_min']:+.2f} | [{c['ci95_low']:+.2f}, {c['ci95_high']:+.2f}] | "
                           f"{_p(c['wilcoxon_p'])} | {c['better_on_pct']:.0f}% of trips |")
        p90 = j["scores"]["p90"]
        by_mode = ", ".join(f"{k.split('_')[1]} {v:.0f}%" for k, v in p90.items()
                            if k.startswith("coverage_") and k not in ("coverage_pct", "coverage_rain_pct", "coverage_dry_pct"))
        out.append(f"\nP90: quantile LightGBM covers {j['scores']['p90_raw']['coverage_pct']:.0f}% of trips; the conformal P90 "
                   f"{p90['coverage_pct']:.0f}% (target 90%; {by_mode}) with a mean margin of {p90['mean_margin_min']:.1f} min. "
                   "Ablations (LightGBM MAE, for reference; the reported model chooses its features on earlier weeks only): "
                   + ", ".join(f"{k} {v:.2f}" for k, v in j["ablation_mae_min"].items()) + ".")
    sim = _load("travel_journey_simulated")
    if j and sim and sim.get("source") != j.get("source") and sim.get("compared_with_lightgbm"):
        c, s = sim["compared_with_lightgbm"], sim["scores"]
        out.append(f"\nOn the simulated semester ({sim['trips']} trips, {sim['tested_trips']} tested over {sim['weeks_tested']} weeks), "
                   f"where rain and peak-hour delays are larger: planner {s['planner']['mae_min']:.2f}, PathOS's rule "
                   f"{s['pathos_rule']['mae_min']:.2f}, random forest {s['random_forest']['mae_min']:.2f}, LightGBM "
                   f"{s['lightgbm']['mae_min']:.2f} min MAE; LightGBM vs planner {c['planner']['mean_diff_min']:+.2f} min "
                   f"[{c['planner']['ci95_low']:+.2f}, {c['planner']['ci95_high']:+.2f}], p {_p(c['planner']['wilcoxon_p'])}; "
                   f"vs PathOS's rule {c['pathos_rule']['mean_diff_min']:+.2f} min, p {_p(c['pathos_rule']['wilcoxon_p'])}; "
                   f"conformal P90 coverage {s['p90']['coverage_pct']:.0f}%.")
    if f:
        out.append(f"\nFares — {f['receipts']} receipts: " + ", ".join(
            f"{k.replace('_', ' ')} ₹{v['mae_rs']:.1f}" for k, v in f["scores"].items()) + " mean absolute error.")
    if late:
        s = late["scores"]
        out.append(f"\nLate arrival — {late['source']}, {late['tested_days']} mornings forecast, {s['late_rate_pct']:.0f}% late: Brier score "
                   + ", ".join(f"{k.replace('_', ' ')} {s[k]['brier']:.3f}" for k in ("base_rate", "two_step", "direct"))
                   + " (lower is better).")
    if mid and "mae_min" in mid:
        out.append(f"\nMid-trip time left — {mid['source']}, {mid['boundaries']} leg boundaries: planner {mid['mae_min']['planner']:.1f} min MAE, "
                   f"model {mid['mae_min']['midtrip_p50']:.1f} min, P90 coverage {mid['p90_coverage_pct']:.0f}%.")
    if nyc:
        out.append(f"\nAt scale — NYC taxi {nyc['month']}, {nyc['test_trips']:,} test trips: MAE planner "
                   f"{nyc['scores']['planned']['mae_min']:.2f}, neighbour baseline {nyc['scores']['neighbour']['mae_min']:.2f}, "
                   f"LightGBM {nyc['scores']['lightgbm']['mae_min']:.2f} min; conformal P90 coverage {nyc['p90_coverage_pct']:.0f}%.")
    return out + [""]


def build() -> str:
    lines = []
    if (t := _load("timetable")):
        lines += timetable_section(t)
    if (m := _load("mail")):
        lines += mail_section(m)
    lines += travel_section(_load("travel_journey"), _load("travel_fares"), _load("travel_late"), _load("travel_midtrip"),
                            _load("travel_nyc"))
    return "\n".join(lines)


def figures(dark: bool = False) -> list[str]:
    """Charts from the saved walk-forward predictions: light for the report; dark, in PathOS's
    palette, for the demo (reports/figures/dark/). The project's model is Aurora there, baselines Mist."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    folder = config.FIGURES / "dark" if dark else config.FIGURES
    folder.mkdir(parents=True, exist_ok=True)
    if dark:
        from .ui.palette import DEEP, ICE, MIST, ROLES

        ours, base, ref, other = ROLES["you"], MIST, ICE, ROLES["world"]
        style = {"figure.facecolor": DEEP, "axes.facecolor": DEEP, "savefig.facecolor": DEEP, "axes.edgecolor": "#2A3236",
                 "axes.labelcolor": MIST, "xtick.color": MIST, "ytick.color": MIST, "text.color": ICE,
                 "axes.titlecolor": ICE, "legend.facecolor": DEEP, "legend.edgecolor": "#2A3236", "grid.color": "#2A3236",
                 "font.family": ["Helvetica Neue", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False}
    else:
        ours, base, ref, other = "#2E7D32", "#7F8C8D", "grey", "#1F77B4"
        style = {}
    made = []
    with plt.rc_context(style):
        path = config.METRICS / "travel_walk_forward.parquet"
        if path.exists():
            p = pd.read_parquet(path)
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
            lim = [0, max(p["actual_minutes"].max(), p["lightgbm"].max()) * 1.05]
            for ax, column, title, colour in zip(axes, ("planner", "pathos_rule", "lightgbm"),
                                                 ("Planner", "PathOS's rule", "LightGBM"), (base, base, ours)):
                ax.scatter(p["actual_minutes"], p[column], s=12, alpha=0.7, color=colour)
                ax.plot(lim, lim, color=ref, lw=1, alpha=0.4)
                mae = np.mean(np.abs(p[column] - p["actual_minutes"]))
                ax.set_title(f"{title}: {mae:.1f} min off")
                ax.set_xlabel("Actual minutes")
            axes[0].set_ylabel("Predicted minutes")
            fig.tight_layout()
            out = folder / "travel_predicted_vs_actual.png"
            fig.savefig(out, dpi=160)
            plt.close(fig)
            made.append(str(out))
            weekly = p.assign(raw=p["actual_minutes"] <= p["p90_raw"], conformal=p["actual_minutes"] <= p["p90"]).groupby("week")[["raw", "conformal"]].mean() * 100
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.plot(weekly.index, weekly["raw"], marker="o", label="Quantile LightGBM", color=base)
            ax.plot(weekly.index, weekly["conformal"], marker="o", label="Conformal, scaled by mode and rain", color=ours)
            ax.axhline(90, color=ref, ls="--", lw=1, alpha=0.5)
            ax.set_ylim(0, 105)
            ax.set_xlabel("Week of term")
            ax.set_ylabel("Trips under the P90 (%)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            out = folder / "travel_p90_coverage.png"
            fig.savefig(out, dpi=160)
            plt.close(fig)
            made.append(str(out))
        path = config.METRICS / "travel_late_walk_forward.parquet"
        if path.exists():
            p = pd.read_parquet(path)
            fig, ax = plt.subplots(figsize=(4.6, 4.2))
            for column, label, colour in (("two_step", "Two-step", ours), ("direct", "Direct classifier", other)):
                bins = pd.cut(p[column], np.linspace(0, 1, 6), include_lowest=True)
                table = p.groupby(bins, observed=True).agg(predicted=(column, "mean"), observed=("late", "mean"))
                ax.plot(table["predicted"], table["observed"], marker="o", label=label, color=colour)
            ax.plot([0, 1], [0, 1], color=ref, ls="--", lw=1, alpha=0.5)
            ax.set_xlabel("Predicted chance of being late")
            ax.set_ylabel("Share of mornings actually late")
            ax.legend()
            fig.tight_layout()
            out = folder / "travel_late_calibration.png"
            fig.savefig(out, dpi=160)
            plt.close(fig)
            made.append(str(out))
        mail = _load("mail") or {}
        curves = mail.get("active_learning", {})
        if curves:
            fig, ax = plt.subplots(figsize=(6, 3.6))
            for strategy, points in curves.items():
                xs = sorted(points, key=int)
                ax.plot([int(x) for x in xs], [points[x] for x in xs], marker="o", label=strategy.capitalize(),
                        color=ours if strategy == "uncertainty" else base)
            ax.set_xlabel("Mails labelled")
            ax.set_ylabel("Macro-F1 on unseen mail")
            ax.set_title("Labelling the least certain mail first")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            out = folder / "mail_active_learning.png"
            fig.savefig(out, dpi=160)
            plt.close(fig)
            made.append(str(out))
    return made


def write_readme() -> str:
    figures()
    figures(dark=True)
    text = build()
    readme = config.ROOT / "README.md"
    content = readme.read_text()
    start = content.index(MARKER)
    end = content.index("## Layout")
    readme.write_text(content[:start] + MARKER + "\n\n" + text + "\n" + content[end:])
    (config.REPORTS / "RESULTS.md").write_text("# Results\n\n" + text)
    return text

"""Reading the timetable, end to end: make data, fine-tune, and compare readers on three test sets.

Readers compared, on the same images:

* **PathOS** — the app's own reader (Apple Vision's document reader + TimetableGrid's repairs),
  compiled from its unchanged sources;
* **Table Transformer, pretrained** — Microsoft's model as it comes, with this project's OCR and
  parsing;
* **Table Transformer, fine-tuned** — the same after training on synthetic timetables.

Test sets: synthetic timetables in fonts and photo distortions never trained on; the student's real
weekly schedule drawn in several college styles; and real photos placed in data/raw/timetable_photos
(each `name.jpg` with a `name.json` holding {"sessions": [...]}), when there are any.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from .. import config, tracking
from . import evaluate, reader, synth, tatr

DATA = config.PROCESSED / "timetable"
REAL_PHOTOS = config.RAW / "timetable_photos"


def _chunk(args):
    folder, n, held_out, seed, offset = args
    synth.build(Path(folder), n, held_out, seed, offset=offset)
    return n


def make_data(n_train: int = 2500, n_test: int = 150, seed: int = config.SEED, workers: int = 10, real_sessions=None) -> Path:
    """Synthetic train and held-out test sets, made in parallel; plus the real schedule drawn."""
    if DATA.exists():
        shutil.rmtree(DATA)
    jobs = []
    per = max(1, n_train // workers)
    for k in range(workers):
        n = per if k < workers - 1 else n_train - per * (workers - 1)
        jobs.append((str(DATA / "train"), n, False, seed * 1000 + k, k * per))
    per_test = max(1, n_test // workers)
    for k in range(workers):
        n = per_test if k < workers - 1 else n_test - per_test * (workers - 1)
        jobs.append((str(DATA / "test"), n, True, seed * 2000 + k, k * per_test))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_chunk, jobs))
    if real_sessions:
        synth.build_real_schedule(DATA / "real_schedule", real_sessions, seed=seed)
    return DATA


def test_sets() -> dict[str, list[tuple[Path, list[dict]]]]:
    sets = {}
    for name in ("test", "real_schedule"):
        folder = DATA / name
        if folder.exists():
            sets["synthetic_heldout" if name == "test" else name] = [
                (p, json.loads((folder / "labels" / f"{p.stem}.json").read_text())["sessions"])
                for p in sorted((folder / "images").glob("*.jpg"))]
    if REAL_PHOTOS.exists():
        photos = []
        for p in sorted(REAL_PHOTOS.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.with_suffix(".json").exists():
                photos.append((p, json.loads(p.with_suffix(".json").read_text())["sessions"]))
        if photos:
            sets["real_photos"] = photos
    return sets


def evaluate_readers(engine: str = "auto", limit: int | None = None, include_pathos: bool = True) -> dict:
    results: dict = {"ocr_engine": __import__("ontime.timetable.ocr", fromlist=["engine"]).engine(engine)}
    models = {"tatr_pretrained": reader.TableModel.load("pretrained")}
    if (reader.FINETUNED / "config.json").exists():
        models["tatr_finetuned"] = reader.TableModel.load("finetuned")
    for set_name, items in test_sets().items():
        items = items[:limit] if limit else items
        entry = {}
        if include_pathos:
            try:
                started = time.time()
                readings = reader.pathos_read([p for p, _ in items], cache=True)
                counts = [evaluate.match(readings.get(p.name, {"sessions": []})["sessions"], gold) for p, gold in items]
                seconds = [readings[p.name].get("seconds") for p, _ in items if p.name in readings]
                seconds = [s for s in seconds if s is not None]
                entry["pathos_reader"] = {**evaluate.summarise(counts),
                                          "seconds_per_image": sum(seconds) / len(seconds) if seconds else (time.time() - started) / len(items)}
            except RuntimeError as error:
                entry["pathos_reader"] = {"error": str(error)}
        for name, model in models.items():
            started = time.time()
            counts, flagged, flagged_wrong = [], 0, 0
            for p, gold in items:
                result = reader.read(Image.open(p).convert("RGB"), model, engine=engine)
                counts.append(evaluate.match(result["sessions"], gold))
                for s in result["sessions"]:
                    if s.get("flagged"):
                        flagged += 1
                        flagged_wrong += int(not any(g["weekday"] == s["weekday"] and g["start"] == s["start"]
                                                     and evaluate.similar(s["subject"], g["subject"]) for g in gold))
            entry[name] = {**evaluate.summarise(counts), "seconds_per_image": (time.time() - started) / len(items),
                           "flagged": flagged, "flagged_actually_wrong": flagged_wrong}
        results[set_name] = entry
    return results


def structure_check(limit: int = 60) -> dict:
    """Row, column and merged-cell detection on held-out test crops, pretrained vs fine-tuned."""
    import random

    folder = DATA / "test"
    images = sorted((folder / "images").glob("*.jpg"))[:limit]
    out = {}
    names = ["pretrained"] + (["finetuned"] if (reader.FINETUNED / "config.json").exists() else [])
    for name in names:
        model = reader.TableModel.load(name)
        totals: dict = {}
        rng = random.Random(0)
        for p in images:
            label = json.loads((folder / "labels" / f"{p.stem}.json").read_text())
            crop, _, _ = tatr.crop_example(Image.open(p).convert("RGB"), label, rng, (30, 30))
            shifted = dict(label)
            x0 = max(0, int(label["table"][0] - 30))
            y0 = max(0, int(label["table"][1] - 30))
            for key in ("rows", "columns", "spanning"):
                shifted[key] = [[b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0] for b in label[key]]
            scores = tatr.structure_scores(tatr.predict(model.model, model.torch, crop), shifted)
            for kind, values in scores.items():
                for metric, v in values.items():
                    totals.setdefault(f"{kind}_{metric}", []).append(v)
        out[name] = {k: round(sum(v) / len(v), 3) for k, v in totals.items()}
    return out


def run(n_train: int = 2500, n_test: int = 150, epochs: int = 6, real_sessions=None, engine: str = "auto",
        regenerate: bool = True, retrain: bool = True, seed: int = config.SEED, evaluate: bool = True) -> dict:
    if regenerate or not (DATA / "train").exists():
        print(f"  drawing {n_train} training and {n_test} held-out timetables…")
        make_data(n_train, n_test, seed, real_sessions=real_sessions)
    if retrain or not (reader.FINETUNED / "config.json").exists():
        print("  fine-tuning the Table Transformer…")
        with tracking.run("reading-the-timetable", "tatr-finetune", {"n_train": n_train, "epochs": epochs}) as tracker:
            tatr.train(DATA / "train", reader.FINETUNED, epochs=epochs, seed=seed, log=tracker.metrics)
    if not evaluate:
        return {}
    print("  structure detection, pretrained vs fine-tuned…")
    results = {"n_train": n_train, "n_test": n_test, "epochs": epochs, "structure": structure_check()}
    print("  reading the test timetables with every reader…")
    results["readers"] = evaluate_readers(engine)
    with tracking.run("reading-the-timetable", "compare-readers", {"engine": results["readers"]["ocr_engine"]}) as tracker:
        for set_name, entry in results["readers"].items():
            if isinstance(entry, dict):
                for reader_name, values in entry.items():
                    if isinstance(values, dict) and "full" in values:
                        tracker.metrics({f"{set_name}.{reader_name}.full_f1": values["full"]["f1"],
                                         f"{set_name}.{reader_name}.slot_f1": values["slot"]["f1"]})
    tracking.save_metrics("timetable", results)
    return results


def print_summary(results: dict) -> None:
    print(f"Reading the timetable — trained on {results['n_train']} drawn timetables for {results['epochs']} epochs; "
          f"OCR: {results['readers']['ocr_engine']}")
    for name, values in results["structure"].items():
        print(f"  structure ({name}):", values)
    for set_name, entry in results["readers"].items():
        if not isinstance(entry, dict):
            continue
        print(f"  {set_name}:")
        for reader_name, v in entry.items():
            if "error" in v:
                print(f"    {reader_name:16s} {v['error']}")
                continue
            print(f"    {reader_name:16s} sessions F1 {v['full']['f1']:.3f} (slots {v['slot']['f1']:.3f})  rooms "
                  f"{(v['room_accuracy'] or 0):.2f}  perfect {v['timetables_perfect']}/{v['timetables']}  {v['seconds_per_image']:.1f} s/img"
                  + (f"  flagged {v['flagged']} ({v['flagged_actually_wrong']} wrong)" if "flagged" in v else ""))


def example_figure(n: int = 2) -> Path:
    """What the fine-tuned reader sees on a drawing of the real schedule and a held-out photo."""
    from PIL import Image as PILImage

    model = reader.TableModel.load()
    picks = sorted((DATA / "real_schedule" / "images").glob("*.jpg"))[1:2] + sorted((DATA / "test" / "images").glob("*.jpg"))[:n - 1]
    panels = []
    for path in picks:
        result = reader.read(PILImage.open(path).convert("RGB"), model, overlay=True)
        if result.get("overlay") is not None:
            panels.append(result["overlay"])
    width = 1100
    panels = [p.resize((width, int(p.height * width / p.width))) for p in panels]
    sheet = PILImage.new("RGB", (width, sum(p.height for p in panels) + 20 * len(panels)), "white")
    y = 0
    for p in panels:
        sheet.paste(p, (0, y))
        y += p.height + 20
    out = config.FIGURES / "timetable_readings.png"
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def make_train(n_train: int = 3000, seed: int = config.SEED + 100, workers: int = 10) -> Path:
    """A fresh training set only; the held-out test set is left exactly as it was."""
    folder = DATA / "train"
    if folder.exists():
        shutil.rmtree(folder)
    per = max(1, n_train // workers)
    jobs = [(str(folder), per if k < workers - 1 else n_train - per * (workers - 1), False, seed * 1000 + k, k * per)
            for k in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_chunk, jobs))
    return folder


def improve(n_train: int = 3000, detector_epochs: int = 4, structure_epochs: int = 4, seed: int = config.SEED) -> None:
    """The second round, aimed at what the failure analysis found: fine-tune the table detector
    (Microsoft's missed whole timetables and boxed the faculty table instead), and continue the
    structure model on more varied pages (monospace fonts, tables without full ruling)."""
    v1 = config.MODELS / "timetable" / "tatr-timetable-v1"
    if not v1.exists() and (reader.FINETUNED / "config.json").exists():
        shutil.copytree(reader.FINETUNED, v1)
    print("  drawing a fresh, more varied training set…")
    make_train(n_train, seed + 100)
    with tracking.run("reading-the-timetable", "detector-finetune", {"n_train": n_train, "epochs": detector_epochs}) as t:
        tatr.train_detector(DATA / "train", epochs=detector_epochs, seed=seed, log=t.metrics)
    with tracking.run("reading-the-timetable", "tatr-finetune-round-2", {"n_train": n_train, "epochs": structure_epochs}) as t:
        tatr.train(DATA / "train", reader.FINETUNED, epochs=structure_epochs, lr=3e-5, seed=seed, log=t.metrics,
                   init=v1 if v1.exists() else None)


def ablation(engine: str = "auto", limit: int | None = None) -> dict:
    """What each round-2 change bought, on the same held-out images: the first fine-tuned structure
    model with Microsoft's detector, then with the fine-tuned detector, then the round-2 structure
    model. Per-image F1 is broken down by the things the failure analysis pointed at. Every table is
    read by the structure model alone, so each row shows what its model change bought; what reading
    ruled grids off their printed lines adds on top is measured separately, by lines_ablation."""
    import statistics

    v1 = config.MODELS / "timetable" / "tatr-timetable-v1"
    configs = [("v1_structure_pretrained_detector", v1, False),
               ("v1_structure_finetuned_detector", v1, True),
               ("v2_structure_finetuned_detector", reader.FINETUNED, True)]
    sets = test_sets()
    out: dict = {}
    reader.USE_RULED_LINES = False
    for name, folder, finetuned_detector in configs:
        if not (folder / "config.json").exists():
            continue
        from . import preprocess
        preprocess.USE_FINETUNED_DETECTOR = finetuned_detector
        model = reader.TableModel.from_folder(folder, name)
        entry: dict = {}
        for set_name, items in sets.items():
            items = items[:limit] if limit else items
            counts, per_image = [], []
            for p, gold in items:
                result = reader.read(Image.open(p).convert("RGB"), model, engine=engine)
                c = evaluate.match(result["sessions"], gold)
                counts.append(c)
                f1 = evaluate.summarise([c])["full"]["f1"]
                style = {}
                label_path = p.parent.parent / "labels" / f"{p.stem}.json"
                if label_path.exists():
                    style = json.loads(label_path.read_text()).get("style", {})
                per_image.append({"f1": f1, "font": style.get("font"), "lines": style.get("lines"),
                                  "faculty_table": style.get("faculty_table")})
            summary = evaluate.summarise(counts)
            breakdown = {}
            for key in ("font", "lines", "faculty_table"):
                groups: dict = {}
                for row in per_image:
                    if row[key] is not None:
                        groups.setdefault(str(row[key]), []).append(row["f1"])
                breakdown[key] = {k: {"n": len(v), "mean_f1": round(statistics.mean(v), 3)} for k, v in groups.items()}
            entry[set_name] = {"full_f1": summary["full"]["f1"], "slot_f1": summary["slot"]["f1"],
                               "room_accuracy": summary["room_accuracy"], "perfect": summary["timetables_perfect"],
                               "timetables": summary["timetables"],
                               "mean_image_f1": round(statistics.mean(r["f1"] for r in per_image), 3),
                               "breakdown": breakdown}
            print(f"  {name:36s} {set_name:18s} full F1 {summary['full']['f1']:.3f}  perfect {summary['timetables_perfect']}/{summary['timetables']}")
        out[name] = entry
    from . import preprocess
    preprocess.USE_FINETUNED_DETECTOR = True
    preprocess._detector.cache_clear()
    reader.USE_RULED_LINES = True
    tracking.save_metrics("timetable_ablation", out)
    return out


def lines_ablation(engine: str = "auto") -> dict:
    """What reading a ruled table's grid off its printed lines adds to the structure model, on every
    test set, broken down by how the drawn tables are ruled (it should help fully ruled tables and
    leave every other kind exactly as the model reads it)."""
    import statistics

    model = reader.TableModel.load()
    out: dict = {}
    for set_name, items in test_sets().items():
        entry: dict = {}
        styles: dict = {}
        for flag, label in ((False, "structure_model_only"), (True, "with_ruled_lines")):
            reader.USE_RULED_LINES = flag
            counts, via = [], {}
            for p, gold in items:
                result = reader.read(Image.open(p).convert("RGB"), model, engine=engine)
                c = evaluate.match(result["sessions"], gold)
                counts.append(c)
                via[result.get("structure_from", "none")] = via.get(result.get("structure_from", "none"), 0) + 1
                label_path = p.parent.parent / "labels" / f"{p.stem}.json"
                if label_path.exists():
                    style = json.loads(label_path.read_text())["style"]["lines"]
                    styles.setdefault(style, {}).setdefault(label, []).append(evaluate.summarise([c])["full"]["f1"])
            summary = evaluate.summarise(counts)
            entry[label] = {"full_f1": summary["full"]["f1"], "perfect": summary["timetables_perfect"],
                            "timetables": summary["timetables"], "room_accuracy": summary["room_accuracy"], "grid_from": via}
            print(f"  {set_name:18s} {label:22s} F1 {summary['full']['f1']:.3f}  perfect {summary['timetables_perfect']}/{summary['timetables']}")
        entry["by_ruling"] = {k: {lab: round(statistics.mean(v), 3) for lab, v in d.items()} | {"n": len(next(iter(d.values())))}
                              for k, d in styles.items()}
        out[set_name] = entry
    reader.USE_RULED_LINES = True
    tracking.save_metrics("timetable_lines", out)
    return out

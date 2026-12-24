"""`ontime` — every part of the project from one command.

    ontime extract                     copy PathOS's data off the phone (read-only)
    ontime import BACKUP [--prefs P]   use a backup file you already have (e.g. from iCloud Drive)
    ontime simulate                    a simulated semester, for when real data is short
    ontime travel [--nyc]              module 3: journey time, fares, late arrival, mid-trip (+ NYC check)
    ontime mail [--no-llm]             module 2: kind, act, details, local-LLM comparison, active learning
    ontime mail --evaluate             score the saved mail models on the real-mail labels again
    ontime label-mail [--n 100]        label real mail yourself, for the real-mail test
    ontime timetable [--epochs N]      module 1: draw data, fine-tune, compare readers
    ontime read-timetable IMAGE [--save]   sessions from a timetable photo (--save: my weekly schedule)
    ontime connect-mail ADDRESS        add a mailbox (college or personal), read-only; app password in the Keychain
    ontime inbox [--mbox FILE]         fetch and read every connected mailbox (or a Google Takeout .mbox)
    ontime forget-mail ADDRESS         disconnect a mailbox
    ontime classify-mail --subject S   kind, chance you'll act, details
    ontime ways --to LAT,LON --arrive "2026-11-27 09:00"
    ontime plan [--timetable IMAGE]    my week: schedule + mail + getting there
    ontime demo                        the interactive demo in a browser
    ontime report                      write the latest results into README.md
    ontime all                         everything, in order
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from . import config, sources


def _home_and_college(export) -> tuple[tuple, tuple]:
    places = export.places
    home = places[places["kindRaw"] == "home"].iloc[0]
    college = places[places["kindRaw"] == "work"].iloc[0]
    return (float(home["latitude"]), float(home["longitude"]), "Home"), (float(college["latitude"]), float(college["longitude"]), "College")


def cmd_extract(args):
    from .data import device

    folder = device.extract()
    export = sources.import_device_copy(folder)
    print(f"Copied to {folder}; imported {export.summary()}")


def cmd_import(args):
    export = sources.import_backup(Path(args.backup), Path(args.prefs) if args.prefs else None)
    print("Imported (coordinates rounded to ~500 m):", {k: v for k, v in export.summary().items() if v})


def cmd_simulate(args):
    from .travel.simulate import simulate

    export, truth = simulate(args.seed)
    export.save(sources.SIMULATED)
    truth.to_parquet(sources.SIMULATED.parent / "truth.parquet", index=False)
    college = truth[truth["purpose"] == "college"]
    print(f"Simulated {len(truth)} trips, {len(export.commute)} in the journey log, {len(export.rides)} receipts; "
          f"{college['late'].mean():.0%} of {len(college)} mornings late → {sources.SIMULATED}")


def cmd_travel(args):
    from .travel import fares, features, journey, late, midtrip

    export, source = sources.for_travel(args.source)
    journeys = features.build(export)
    journey.print_summary(journey.run(journeys, source))
    if len(export.rides) >= 30:
        fares.print_summary(fares.run(fares.build(export), source))
    try:
        late.print_summary(late.run(export, journeys, source))
    except ValueError as error:
        print("Late arrival skipped:", error)
    try:
        result = midtrip.run(export, source)
        if "mae_min" in result:
            print(f"Mid-trip — {result['boundaries']} leg boundaries: planner MAE {result['mae_min']['planner']:.1f} min, "
                  f"model {result['mae_min']['midtrip_p50']:.1f} min, P90 coverage {result['p90_coverage_pct']:.0f}%")
    except ValueError as error:
        print("Mid-trip skipped:", error)
    if args.nyc:
        from .travel import nyc

        nyc.print_summary(nyc.run(args.nyc_month))


def cmd_mail(args):
    from .mail import pipeline

    if args.evaluate:
        pipeline.print_summary(pipeline.evaluate(sources.for_mail(), use_llm=not args.no_llm))
        return
    pipeline.print_summary(pipeline.run(sources.for_mail(), n_synthetic=args.n, bert_epochs=args.epochs, use_llm=not args.no_llm))


def cmd_label_mail(args):
    from .mail import label

    label.run(sources.for_mail(), n=args.n)


def cmd_timetable(args):
    from .timetable import pipeline

    from . import tracking

    sessions, _ = sources.weekly_sessions()
    two_rounds = args.rounds >= 2
    if args.no_retrain:
        # the saved models scored again on the saved test sets: no new data, no training
        results = pipeline.run(args.n, args.test, args.epochs, engine=args.engine, regenerate=False, retrain=False)
    else:
        results = pipeline.run(args.n, args.test, args.epochs, real_sessions=sessions, engine=args.engine,
                               regenerate=not args.keep_data, retrain=True, evaluate=not two_rounds)
        if two_rounds:
            # Round 2, from the failure analysis: fine-tune the table detector, then continue the
            # structure model on harder pages (monospace fonts, sparse ruling, a second table).
            print("  round 2: table detector and harder pages…")
            pipeline.improve()
            results = pipeline.run(args.n, args.test, args.epochs, engine=args.engine, regenerate=False, retrain=False)
    if two_rounds:
        results["round_2"] = {"detector": "fine-tuned on 3000 drawn pages, 4 epochs",
                              "structure": "continued from round 1 for 4 epochs at lr 3e-5 on 3000 harder pages"}
        tracking.save_metrics("timetable", results)
        print("  what each step bought…")
        pipeline.ablation(engine=args.engine)
        print("  what reading ruled grids off their printed lines adds…")
        pipeline.lines_ablation(engine=args.engine)
    pipeline.print_summary(results)
    pipeline.example_figure()


def cmd_read_timetable(args):
    from PIL import Image

    from .timetable import reader

    result = reader.read(Image.open(args.image).convert("RGB"), reader.TableModel.load(), engine=args.engine)
    names = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}
    for s in sorted(result["sessions"], key=lambda s: (s["weekday"], s["start"])):
        flag = "  ⚑ check: " + next((f["why"] for f in result["flags"] if f["subject"] == s["subject"] and f["start"] == s["start"]), "") if s.get("flagged") else ""
        print(f"{names[s['weekday']]} {s['start'] // 60:02d}:{s['start'] % 60:02d}-{s['end'] // 60:02d}:{s['end'] % 60:02d}  "
              f"{s['subject']}{'  [' + s['room'] + ']' if s.get('room') else ''}{flag}")
    if result["problems"]:
        print("Problems:", "; ".join(result["problems"]))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2, default=str))
    if args.save and result["sessions"]:
        from . import state

        state.save_schedule(result["sessions"], f"read from {Path(args.image).name}")
        print(f"Saved {len(result['sessions'])} sessions as your weekly schedule.")


def cmd_classify_mail(args):
    from .mail import classify, data, extract

    frame = pd.DataFrame([{"id": "cli", "received_at": pd.Timestamp(args.received or datetime.now(), tz=config.TIMEZONE),
                           "sender_name": args.sender or "", "sender_address": args.address or "", "subject": args.subject,
                           "body": args.body or "", "kind": None, "act": None, "app_kind": None}])
    frame = data._finish(frame)
    pred = classify.Ensemble.load().predict(frame).iloc[0]
    print(f"Kind: {pred['kind_pred']}  ({', '.join(f'{k} {pred[f'p_{k}']:.0%}' for k in data.KINDS)})")
    print(f"Chance you'll act on it: {pred['p_act']:.0%}")
    print("Details:", extract.Extractor.load().details(frame["text"].iloc[0], frame["received_at"].iloc[0]))


def cmd_ways(args):
    from .travel import features, options
    from .travel.fares import FareModel
    from .travel.journey import JourneyModel

    export, source = sources.for_travel(args.source)
    journeys = features.build(export)
    home, college = _home_and_college(export)
    origin = home if not args.origin else (*map(float, args.origin.split(",")), "From")
    destination = college if not args.to else (*map(float, args.to.split(",")), "To")
    arrive = pd.Timestamp(args.arrive, tz=config.TIMEZONE)
    now = pd.Timestamp(args.now, tz=config.TIMEZONE) if args.now else None
    ctx = options.context_from(export, journeys, JourneyModel.load(), FareModel.load(),
                               options.weather_for(arrive.date(), arrive.date()))
    table = options.rank(ctx, origin, destination, arrive, now)
    pd.set_option("display.width", 200)
    columns = ["way", "p50_min", "p90_min", "leave_by", "fare_rs", "co2_kg"] + (["late_risk_now"] if now is not None else []) + ["recommended"]
    print(f"({source})")
    print(table[columns].to_string(index=False))
    print("Why:", table.loc[table["recommended"], "why"].iloc[0])


def cmd_plan(args):
    from .plan import weekly

    if args.timetable:
        from PIL import Image

        from . import state
        from .timetable import reader

        sessions = reader.read(Image.open(args.timetable).convert("RGB"), reader.TableModel.load())["sessions"]
        state.save_schedule(sessions, f"read from {Path(args.timetable).name}")
    start = date.fromisoformat(args.start) if args.start else date.today()
    week = weekly.my_week(start, args.days, mail="sample" if args.sample_mail else "auto")
    print(weekly.describe(week))


def cmd_connect_mail(args):
    import getpass

    from . import state
    from .mail import inbox

    password = getpass.getpass(f"App password for {args.address} (not shown, kept in the Keychain): ")
    try:
        host = inbox.connect(args.address, password.replace(" ", ""), args.host)
    except inbox.MailError as error:
        sys.exit(str(error))
    connected = ", ".join(a["address"] for a in state.accounts())
    print(f"Connected to {host}, read-only. Mailboxes now: {connected}. Fetch with: ontime inbox")


def cmd_forget_mail(args):
    from .mail import inbox

    inbox.forget(args.address)
    print(f"Disconnected {args.address}: its password is out of the Keychain and its mail out of the inbox.")


def cmd_inbox(args):
    from .mail import inbox

    try:
        frame, source, errors = inbox.refresh(Path(args.mbox) if args.mbox else None, days=args.days, limit=args.limit,
                                              address=args.account)
    except inbox.MailError as error:
        sys.exit(str(error))
    for error in errors:
        print("Not fetched —", error)
    counts = frame["kind_pred"].value_counts().to_dict()
    print(f"{len(frame)} mails from {source}: " + ", ".join(f"{counts.get(k, 0)} {k}" for k in ("event", "task", "update", "ignore")))
    for _, row in frame[frame["kind_pred"].isin(["event", "task"])].sort_values("received_at", ascending=False).head(25).iterrows():
        when = f"{pd.Timestamp(row['when']):%a %d %b %H:%M}" if row["when"] is not None and not pd.isna(row["when"]) else "no date"
        box = inbox.label(row.get("account"))
        print(f"  {box:8s} {row['kind_pred']:6s} {when:16s} {row['subject'][:64]}" + (f"  @ {row['place']}" if isinstance(row.get("place"), str) and row["place"] else ""))


def cmd_demo(args):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")       # see demo.py: one OpenMP runtime's threads at a time
    from . import demo

    demo.launch(share=False, port=args.port)


def cmd_report(args):
    from . import report

    print(report.write_readme())


def cmd_all(args):
    for step, fn, ns in (("simulate", cmd_simulate, argparse.Namespace(seed=config.SEED)),
                         # simulated first: its results are kept; the real trips then replace the journey model
                         ("travel, simulated semester", cmd_travel, argparse.Namespace(source="simulated", nyc=False, nyc_month="2025-01")),
                         ("travel, real trips", cmd_travel, argparse.Namespace(source="auto", nyc=True, nyc_month="2025-01")),
                         ("mail", cmd_mail, argparse.Namespace(n=6000, epochs=4, no_llm=False)),
                         ("timetable", cmd_timetable, argparse.Namespace(n=2500, test=150, epochs=6, engine="auto",
                                                                         keep_data=False, no_retrain=False, rounds=2))):
        print(f"\n=== {step} ===")
        fn(ns)
    cmd_report(argparse.Namespace())


def main(argv=None):
    config.ensure_dirs()
    parser = argparse.ArgumentParser(prog="ontime", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("extract").set_defaults(fn=cmd_extract)
    p = sub.add_parser("import"); p.add_argument("backup"); p.add_argument("--prefs"); p.set_defaults(fn=cmd_import)
    p = sub.add_parser("simulate"); p.add_argument("--seed", type=int, default=config.SEED); p.set_defaults(fn=cmd_simulate)
    p = sub.add_parser("travel"); p.add_argument("--source", choices=["auto", "real", "simulated"], default="auto")
    p.add_argument("--nyc", action="store_true"); p.add_argument("--nyc-month", default="2025-01"); p.set_defaults(fn=cmd_travel)
    p = sub.add_parser("mail"); p.add_argument("--n", type=int, default=6000); p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--no-llm", action="store_true")
    p.add_argument("--evaluate", action="store_true", help="score the saved models on the real mail again, no retraining")
    p.set_defaults(fn=cmd_mail)
    p = sub.add_parser("label-mail", help="label real mail yourself, for the real-mail test")
    p.add_argument("--n", type=int, default=100); p.set_defaults(fn=cmd_label_mail)
    p = sub.add_parser("timetable"); p.add_argument("--n", type=int, default=2500); p.add_argument("--test", type=int, default=150)
    p.add_argument("--epochs", type=int, default=6); p.add_argument("--engine", default="auto")
    p.add_argument("--keep-data", action="store_true"); p.add_argument("--no-retrain", action="store_true")
    p.add_argument("--rounds", type=int, default=2, help="2: also fine-tune the detector and train on harder pages")
    p.set_defaults(fn=cmd_timetable)
    p = sub.add_parser("read-timetable"); p.add_argument("image"); p.add_argument("--engine", default="auto")
    p.add_argument("--json"); p.add_argument("--save", action="store_true", help="use it as my weekly schedule")
    p.set_defaults(fn=cmd_read_timetable)
    p = sub.add_parser("classify-mail"); p.add_argument("--subject", required=True); p.add_argument("--body")
    p.add_argument("--sender"); p.add_argument("--address"); p.add_argument("--received"); p.set_defaults(fn=cmd_classify_mail)
    p = sub.add_parser("ways"); p.add_argument("--origin"); p.add_argument("--to"); p.add_argument("--arrive", required=True)
    p.add_argument("--now"); p.add_argument("--source", default="auto"); p.set_defaults(fn=cmd_ways)
    p = sub.add_parser("plan"); p.add_argument("--timetable"); p.add_argument("--start"); p.add_argument("--days", type=int, default=7)
    p.add_argument("--sample-mail", action="store_true"); p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("connect-mail"); p.add_argument("address"); p.add_argument("--host"); p.set_defaults(fn=cmd_connect_mail)
    p = sub.add_parser("forget-mail"); p.add_argument("address"); p.set_defaults(fn=cmd_forget_mail)
    p = sub.add_parser("inbox"); p.add_argument("--mbox", help="an .mbox file or a folder of .eml files instead of the mailbox")
    p.add_argument("--account", help="fetch only this connected mailbox (default: all of them)")
    p.add_argument("--days", type=int, default=14); p.add_argument("--limit", type=int, default=500); p.set_defaults(fn=cmd_inbox)
    p = sub.add_parser("demo"); p.add_argument("--port", type=int, default=7860); p.set_defaults(fn=cmd_demo)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    sub.add_parser("all").set_defaults(fn=cmd_all)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

"""Run the evals: the exam in evals/cases.yaml, graded with your metrics. See plugaroo/evals.py.

Usage:
  plugaroo evals                    every case (and live scoring, if on in settings.yaml)
  plugaroo evals --only NAME ...    only these cases (part of the name is enough)
  plugaroo evals --repeats 3        run each case 3 times
  plugaroo evals --live-only        only grade recent real conversations

Each run gets its own folder in evals/results/<time>/: report.json (every reply, check, rule,
grade and reason) and data/ (the eval chats and traces, kept apart from data/).
Show an eval chat's trace with: set AGENT_DATA_DIR=evals\\results\\<time>\\data, then plugaroo trace.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path



def main() -> None:
    parser = argparse.ArgumentParser(prog="plugaroo evals", description="Run the evals in evals/cases.yaml.")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="only cases whose name contains one of these")
    parser.add_argument("--repeats", type=int, help="runs per case (default: repeats in settings.yaml)")
    parser.add_argument("--live-only", action="store_true", help="only grade recent real conversations")
    args = parser.parse_args()
    real_data = Path(os.getenv("AGENT_DATA_DIR") or Path.cwd() / "data")  # live scoring reads real chats here

    # The eval chats run the real agents, which save chats and traces: keep them in this
    # run's own folder, not data/.
    folder = Path.cwd() / "evals" / "results" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.environ["AGENT_DATA_DIR"] = str(folder / "data")
    os.environ["AGENT_TRACING"] = "on"  # checks read the tools used from the traces

    from plugaroo import HistoryStore, evals, privacy, tracing

    try:
        settings = evals.load_yaml(evals.folder() / "settings.yaml")
        metrics = evals.load_metrics(evals.folder() / "metrics.yaml")
        cases = evals.load_cases(evals.folder() / "cases.yaml", metrics)
    except (OSError, ValueError, TypeError) as e:
        sys.exit(f"[evals setup error] {e}")
    if args.only:
        cases = [c for c in cases if any(part.lower() in c.name.lower() for part in args.only)]
        if not cases:
            sys.exit("No case matches --only")
    repeats = args.repeats or int(settings.get("repeats", 1))
    live = settings.get("live") or {}
    report = {"started": folder.name, "agent": settings["agent"], "judge": settings.get("judge"),
              "repeats": repeats, "results": [], "live": None}

    if not args.live_only:
        print(f"Eval run {folder.name}: {len(cases)} cases x {repeats}, agent {settings['agent']}, "
              f"judge {(settings.get('judge') or {}).get('model', 'default')}\n")
        lock = threading.Lock()

        def progress(result):
            with lock:
                print(f"  {'✓' if result['passed'] else '✗'} {result['case']} (run {result['run']}, {result['seconds']}s)")

        store = HistoryStore(folder / "data" / "history.db")
        report["results"] = evals.run(cases, metrics, settings, store, repeats, on_result=progress)
        print()
        print_results(report["results"], cases, metrics)

    if args.live_only or live.get("enabled"):
        chosen = [metrics[m] for m in live.get("metrics", []) if m in metrics] or list(metrics.values())
        print(f"\nLive scoring: the latest {live.get('conversations', 20)} real conversations, "
              f"metrics {[m.name for m in chosen]}")
        try:
            report["live"] = evals.score_live(HistoryStore(real_data / "history.db"), chosen, settings,
                                              int(live.get("conversations", 20)))
        except (LookupError, privacy.DataKeyError) as e:
            sys.exit(f"[live scoring error] {e}")
        print_live(report["live"], {m.name: m for m in chosen})

    spans = [s for r in report["results"] for t in r["trace_ids"] + r["other_trace_ids"] for s in tracing.load_trace(t)]
    totals = tracing.Totals.of(spans)
    report["totals"] = {"model_calls": totals.model_calls, "input_tokens": totals.all_input_tokens,
                        "output_tokens": totals.output_tokens, "cost": totals.cost()}
    previous = latest_report()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if report["results"]:
        print(f"\nAgents and judge (eval chats only): {totals.describe()}")
        if previous:
            compare(previous, report, metrics)
    print(f"\nFull report: {folder / 'report.json'}")


def print_results(results: list[dict], cases, metrics) -> None:
    from plugaroo import evals

    passed_cases = 0
    for case in cases:
        runs = [r for r in results if r["case"] == case.name]
        ok = sum(r["passed"] for r in runs)
        passed_cases += ok == len(runs)
        grades = "   ".join(f"{m}: {' '.join(r['metrics'][m]['grade'] for r in runs if m in r['metrics']) or '-'}"
                           for m in case.metrics)
        print(f"{'✓' if ok == len(runs) else '✗'} {case.name:<45} {ok}/{len(runs)}   {grades}")
        for r in runs:
            if r["passed"]:
                for name, g in r["metrics"].items():  # explain grades below the best
                    if g["grade"] != metrics[name].grades[0]:
                        print(f"     run {r['run']} {name}: {g['grade']}: {g['reason']}")
                continue
            if r["error"]:
                print(f"     run {r['run']} stopped with an error: {r['error']}")
            for c in r["checks"]:
                if not c["passed"]:
                    print(f"     run {r['run']} check {c['check']} = {c['expected']}: FAILED ({c['detail']})")
            for rule in r["rules"]:
                if not rule["passed"]:
                    print(f"     run {r['run']} rule \"{rule['rule']}\": FAILED ({rule['reason']})")
            for name, g in r["metrics"].items():
                if g["grade"] != metrics[name].grades[0]:
                    print(f"     run {r['run']} {name}: {g['grade']}: {g['reason']}")
    runs_ok = sum(r["passed"] for r in results)
    shares = evals.best_share(results, metrics)
    print(f"\nPassed {passed_cases}/{len(cases)} cases ({runs_ok}/{len(results)} runs)")
    if shares:
        print("Best grade: " + " · ".join(f"{name} {share:.0%} {metrics[name].grades[0]}" for name, share in shares.items()))


def print_live(results: list[dict], metrics) -> None:
    from plugaroo import evals

    if not results:
        print("  No real conversations yet.")
        return
    for r in results:
        if "judge_error" in r:
            print(f"  {r['conversation_id']}  not graded: {r['judge_error']}")
            continue
        print(f"  {r['conversation_id']}  " + "   ".join(f"{m}: {g['grade']}" for m, g in r["metrics"].items()))
        for name, g in r["metrics"].items():
            if g["grade"] != metrics[name].grades[0]:
                print(f"       {name}: {g['reason']}")
    shares = evals.best_share(results, metrics)
    print("  Best grade: " + " · ".join(f"{n} {s:.0%} {metrics[n].grades[0]}" for n, s in shares.items()))


def latest_report() -> dict | None:
    reports = sorted(RESULTS.glob("*/report.json"))
    for path in reversed(reports):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if report.get("results"):
            return report
    return None


def compare(previous: dict, current: dict, metrics) -> None:
    from plugaroo import evals

    def pass_rate(report, case):
        runs = [r for r in report["results"] if r["case"] == case]
        return sum(r["passed"] for r in runs) / len(runs) if runs else None

    changes = []
    for case in dict.fromkeys(r["case"] for r in current["results"]):
        before, now = pass_rate(previous, case), pass_rate(current, case)
        if before is not None and now != before:
            changes.append(f"  {case}: {'better' if now > before else 'WORSE'} ({before:.0%} -> {now:.0%} of runs passed)")
    before_shares = evals.best_share(previous["results"], metrics)
    for name, now in evals.best_share(current["results"], metrics).items():
        if name in before_shares and abs(now - before_shares[name]) >= 0.01:
            changes.append(f"  {name}: {before_shares[name]:.0%} -> {now:.0%} {metrics[name].grades[0]}")
    print(f"Compared with {previous['started']}:" + ("\n" + "\n".join(changes) if changes else " no change"))


if __name__ == "__main__":
    main()

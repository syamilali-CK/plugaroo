"""Check the eval judge against your own grades. See framework/judge_check.py.

Usage:
  python check_judge.py grade      grade eval chats by hand (from every run in evals/results/);
                                   stop any time with q, and continue later
  python check_judge.py report     how often the judge agrees with you, and where it doesn't

Need more chats to grade? Run the evals again, e.g. python run_evals.py --repeats 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from framework import evals, judge_check

RESULTS = Path(__file__).parent / "evals" / "results"


def reports() -> list[dict]:
    out = []
    for path in sorted(RESULTS.glob("*/report.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def grade(metrics) -> None:
    labels = judge_check.load_labels()
    todo = judge_check.chats_to_grade(reports(), labels)
    graded = len({(l["report"], l["case"], l["run"]) for l in labels})
    if not todo:
        sys.exit("No eval chats left to grade. Run the evals for more: python run_evals.py --repeats 2")
    print(f"{graded} chats graded so far (aim for {judge_check.TARGET}); {len(todo)} more available.\n"
          "Grade each one yourself, as strictly as you'd want the bot judged. The judge's answer is "
          "shown after yours.")
    try:
        for report, result in todo:
            new = judge_check.grade(report, result, metrics, input, print)
            if new:
                labels += new
                judge_check.save_labels(labels)
                graded += 1
                print(f"  ({graded} of {judge_check.TARGET} graded)")
                if graded == judge_check.TARGET:
                    print(f"\nThat's {judge_check.TARGET}: see the result with python check_judge.py report "
                          "(you can keep grading; more is better).")
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Your grades so far are saved.")


def report(metrics) -> None:
    labels = judge_check.load_labels()
    if not labels:
        sys.exit("Nothing graded yet. Start with: python check_judge.py grade")
    chats = len({(l["report"], l["case"], l["run"]) for l in labels})
    print(f"Judge vs your grades: {chats} chats, {len(labels)} grades"
          + (f" (aim for {judge_check.TARGET} chats)" if chats < judge_check.TARGET else "") + "\n")
    for row in judge_check.compare(labels, metrics):
        print(f"  {row.name:<14} agrees {row.share:>4.0%} ({row.agreed}/{row.count})   "
              f"too kind {row.kinder}, too strict {row.stricter}   -> {row.verdict()}")
    disagreements = [l for l in labels if l["human"] != l["judge"]]
    if disagreements:
        print("\nWhere it disagreed with you:")
        for l in disagreements:
            you = ("follows it" if l["human"] else "breaks it") if l["kind"] == "rule" else l["human"]
            judge = ("follows it" if l["judge"] else "breaks it") if l["kind"] == "rule" else l["judge"]
            print(f"  {l['case']} (run {l['run']}): {l['name']}\n     you: {you}   judge: {judge}: {l['judge_reason']}")
    print(f"\nRule of thumb: {judge_check.TRUST:.0%}+ agreement, trust it; below {judge_check.REWORD:.0%}, reword the "
          "metric or rule (evals/metrics.yaml, cases.yaml) or evals/judge.md, run the evals, and check again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the eval judge against your own grades.")
    parser.add_argument("command", choices=["grade", "report"])
    args = parser.parse_args()
    try:
        metrics = evals.load_metrics(evals.FOLDER / "metrics.yaml")
    except (OSError, ValueError) as e:
        sys.exit(f"[evals setup error] {e}")
    grade(metrics) if args.command == "grade" else report(metrics)


if __name__ == "__main__":
    main()

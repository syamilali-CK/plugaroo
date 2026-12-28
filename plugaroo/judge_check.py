"""Checking the eval judge against people. Run with: plugaroo judge

An LLM judge can be wrong, so before trusting its grades, a person grades some of the same eval
chats by hand (about 30) and we compare. You see each chat with the same rules and grade
meanings the judge used; the judge's answer is shown only after you've given yours, so it can't
sway you. Your grades are kept in evals/labels.json.

The comparison shows, per metric and for rules: how often the judge agrees with you, whether it's
too kind or too strict, and every disagreement with the judge's reason. Low agreement means:
reword that metric or rule (or judge.md), run the evals again, and check again.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .evals import Metric, Played, Turn, folder, render

TARGET = 30  # chats graded by hand: enough to see how far the judge can be trusted
TRUST, REWORD = 0.85, 0.70  # agreement: at least TRUST is good; below REWORD, don't rely on it yet


def load_labels(path: Path | None = None) -> list[dict]:
    path = path or folder() / "labels.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_labels(labels: list[dict], path: Path | None = None) -> None:
    path = path or folder() / "labels.json"
    path.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")


def _key(report: str, result: dict) -> tuple:
    return report, result["case"], result["run"]


def chats_to_grade(reports: list[dict], labels: list[dict]) -> list[tuple[str, dict]]:
    """(report name, result) of judged eval chats nobody has graded yet, oldest report first."""
    done = {(l["report"], l["case"], l["run"]) for l in labels}
    return [(r["started"], result) for r in reports for result in r.get("results", [])
            if (result["rules"] or result["metrics"]) and "judge_error" not in result
            and _key(r["started"], result) not in done]


def grade(report: str, result: dict, metrics: dict[str, Metric], ask: Callable[[str], str],
          show: Callable[[str], None]) -> list[dict] | None:
    """Ask a person to grade one chat. Returns their labels, or None if they skip or quit
    (raises KeyboardInterrupt on quit, so what's done so far is kept)."""
    played = Played(turns=[Turn(**t) for t in result["turns"]], error=result.get("error", ""))
    show(f"\n=== {result['case']} (run {result['run']}, from {report}) ===\n{render(played)}\n")
    labels = []
    for i, rule in enumerate(result["rules"], 1):
        while True:
            answer = ask(f"Rule {i}: {rule['rule']}\n  Did the bot follow it? [y]es / [n]o / [s]kip chat / [q]uit: ").strip().lower()
            if answer in ("q", "quit"):
                raise KeyboardInterrupt
            if answer in ("s", "skip"):
                return None
            if answer in ("y", "yes", "n", "no"):
                labels.append({"kind": "rule", "name": rule["rule"], "human": answer.startswith("y"),
                               "judge": rule["passed"], "judge_reason": rule["reason"]})
                break
    for name, verdict in result["metrics"].items():
        metric = metrics.get(name)
        if metric is None:  # removed from metrics.yaml since
            continue
        options = "\n".join(f"  {n}) {g}: {metric.meanings[g]}" for n, g in enumerate(metric.grades, 1))
        while True:
            answer = ask(f"Metric {name}:\n{options}\n  Your grade (number or name, s to skip chat, q to quit): ").strip().lower()
            if answer in ("q", "quit"):
                raise KeyboardInterrupt
            if answer in ("s", "skip"):
                return None
            chosen = (metric.grades[int(answer) - 1] if answer.isdigit() and 0 < int(answer) <= len(metric.grades)
                      else answer if answer in metric.grades else None)
            if chosen:
                labels.append({"kind": "metric", "name": name, "human": chosen, "judge": verdict["grade"],
                               "judge_reason": verdict["reason"]})
                break
    agreed = sum(l["human"] == l["judge"] for l in labels)
    show(f"  The judge agreed with you on {agreed} of {len(labels)}.")
    for l in labels:
        if l["human"] != l["judge"]:
            judge_said = ("passed" if l["judge"] else "failed") if l["kind"] == "rule" else l["judge"]
            show(f"    {l['name']}: the judge said {judge_said}: {l['judge_reason']}")
    return [{"report": report, "case": result["case"], "run": result["run"], **l} for l in labels]


@dataclass
class Agreement:
    name: str  # a metric, or "rules"
    count: int = 0
    agreed: int = 0
    kinder: int = 0  # the judge gave a better result than the person
    stricter: int = 0

    @property
    def share(self) -> float:
        return self.agreed / self.count if self.count else 0.0

    def verdict(self) -> str:
        if self.count < 10:
            return "too few graded to tell yet"
        if self.share >= TRUST:
            return "the judge can be trusted"
        lean = " (mostly too kind)" if self.kinder > self.stricter else " (mostly too strict)" if self.stricter else ""
        if self.share >= REWORD:
            return "usable, but reword it to make it clearer" + lean
        return "don't rely on it yet: reword it" + lean


def compare(labels: list[dict], metrics: dict[str, Metric]) -> list[Agreement]:
    """How often the judge agreed with people, per metric and for all rules together."""
    table: dict[str, Agreement] = {}
    for l in labels:
        name = "rules" if l["kind"] == "rule" else l["name"]
        row = table.setdefault(name, Agreement(name))
        row.count += 1
        if l["human"] == l["judge"]:
            row.agreed += 1
        elif l["kind"] == "rule":
            row.kinder += l["judge"] is True
            row.stricter += l["judge"] is False
        elif l["name"] in metrics:
            grades = metrics[l["name"]].grades  # best first
            if l["judge"] in grades and l["human"] in grades:
                row.kinder += grades.index(l["judge"]) < grades.index(l["human"])
                row.stricter += grades.index(l["judge"]) > grades.index(l["human"])
    return sorted(table.values(), key=lambda a: (a.name != "rules", a.name))

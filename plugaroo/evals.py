"""Evals: an exam for the agents. Run with: plugaroo evals

Everything you decide lives in evals/:
  settings.yaml  which agent to test, the judge's and the simulated customer's model, repeats,
                 and live scoring (on/off)
  metrics.yaml   your metrics: name, grades, and what each grade means
  cases.yaml     the exam: scripted chats or a customer for an AI to play, with the checks,
                 rules and metrics for each
  judge.md       the judge's instructions;  customer.md  the simulated customer's instructions

Each case is played through the real agent. Then:
  - checks: code, exact (tools used and their order, handoffs, text, card numbers)
  - rules:  sentences you wrote; the judge model says passed or failed, and why
  - metrics: the judge picks a grade for each, using your definitions
A run passes when every check and rule passes. Metrics are grades, reported but not pass/fail.
"""

from __future__ import annotations

import json
import time
from datetime import date
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, create_model

from . import privacy, tracing
from .agent import Agent
from .config import AgentConfig
from .history import HistoryStore

def folder() -> Path:
    """Your evals: the evals/ folder where you run from."""
    return Path.cwd() / "evals"
DONE = "[done]"  # the simulated customer writes this when the conversation is over


def load_yaml(path: Path) -> dict | list:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


# --- What you define -----------------------------------------------------------------------------

@dataclass
class Metric:
    name: str
    grades: list[str]  # best first
    meanings: dict[str, str]


def load_metrics(path: Path) -> dict[str, Metric]:
    metrics = {}
    for name, spec in (load_yaml(path) or {}).items():
        if not str(name).isidentifier():
            raise ValueError(f"Metric name {name!r} must be one word (letters, digits, _)")
        grades = [str(g) for g in spec.get("grades", [])]
        if len(grades) < 2:
            raise ValueError(f"Metric {name}: give at least two grades, best first")
        missing = [g for g in grades if not spec.get(g)]
        if missing:
            raise ValueError(f"Metric {name}: say what {missing} means, e.g. {missing[0]}: <description>")
        metrics[name] = Metric(name, grades, {g: str(spec[g]) for g in grades})
    return metrics


@dataclass
class Case:
    name: str
    chat: list[str] | None = None  # the customer's messages, in order
    customer: str | None = None  # or: who the customer is and what they want, for an AI to play
    turns: int = 10  # most customer messages, when an AI plays the customer
    checks: dict = field(default_factory=dict)
    rules: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    agent: str | None = None  # test another agent than settings.yaml's


def load_cases(path: Path, metrics: dict[str, Metric]) -> list[Case]:
    cases = []
    for raw in load_yaml(path) or []:
        unknown = set(raw) - set(Case.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Case {raw.get('name')!r}: unknown fields {sorted(unknown)}")
        case = Case(**raw)
        if bool(case.chat) == bool(case.customer):
            raise ValueError(f"Case {case.name!r}: give either chat (messages) or customer (for an AI to play)")
        wrong = sorted(set(case.checks) - CHECKS.keys())
        if wrong:
            raise ValueError(f"Case {case.name!r}: unknown checks {wrong}. Known: {sorted(CHECKS)}")
        wrong = sorted(set(case.metrics) - metrics.keys())
        if wrong:
            raise ValueError(f"Case {case.name!r}: metrics {wrong} aren't in metrics.yaml")
        if not (case.checks or case.rules or case.metrics):
            raise ValueError(f"Case {case.name!r}: give it checks, rules or metrics")
        cases.append(case)
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise ValueError("Two cases have the same name")
    return cases


# --- Playing a case ------------------------------------------------------------------------------

@dataclass
class Turn:
    customer: str
    reply: str
    tools: list[dict]  # every tool call in the turn, sub-agents included: agent, name, input, output, error


@dataclass
class Played:
    turns: list[Turn] = field(default_factory=list)
    conversation_id: str = ""
    handed_to: str | None = None  # who has the conversation at the end
    trace_ids: list[str] = field(default_factory=list)  # the agent's
    other_trace_ids: list[str] = field(default_factory=list)  # simulated customer and judge
    error: str = ""
    seconds: float = 0.0

    @property
    def tools(self) -> list[dict]:
        return [t for turn in self.turns for t in turn.tools]

    @property
    def replies(self) -> list[str]:
        return [turn.reply for turn in self.turns]


def _tool_calls(trace_id: str) -> list[dict]:
    return [{"agent": s["agent"], "name": s["name"], "input": s["input"], "output": s["output"], "error": s["error"]}
            for s in tracing.load_trace(trace_id) if s["kind"] == "tool"]


def build_agent(name: str, store: HistoryStore | None) -> Agent:
    return import_module(f"agents.{name}.agent").build(store)


def play(case: Case, agent_name: str, customer_config: dict, store: HistoryStore) -> Played:
    """Run the conversation through the real agent."""
    played, started = Played(), time.perf_counter()
    agent = build_agent(case.agent or agent_name, store)
    played.conversation_id = agent.history.id
    customer = None
    if case.customer:
        customer = Agent("customer", folder() / "customer.md", variables={"customer": case.customer, "done": DONE},
                         config=AgentConfig(**{"compact_at": None, **customer_config}), max_steps=2)
    try:
        if customer:
            said = customer.chat("Write your first message to the support chat.")
            played.other_trace_ids.append(said.trace_id)
            message = said.text.strip()
        for i in range(len(case.chat) if case.chat else case.turns):
            if case.chat:
                message = case.chat[i]
            elif not message or DONE in message:
                break
            reply = agent.chat(message)
            played.trace_ids.append(reply.trace_id)
            played.turns.append(Turn(message, reply.text, _tool_calls(reply.trace_id)))
            if customer and i + 1 < case.turns:
                said = customer.chat(f"The support chat replied:\n{reply.text}")
                played.other_trace_ids.append(said.trace_id)
                message = said.text.strip()
    except Exception as e:  # recorded, and the run fails
        played.error = f"{type(e).__name__}: {e}"
    played.handed_to = agent.history.meta.get("handed_to")
    played.seconds = round(time.perf_counter() - started, 1)
    return played


# --- Checks: code, exact -------------------------------------------------------------------------

def _worked(played: Played) -> list[str]:
    return [t["name"] for t in played.tools if not t["error"]]


def _in_order(played: Played, expected: list[str]):
    used, position = _worked(played), 0
    for name in used:
        if position < len(expected) and name == expected[position]:
            position += 1
    return position == len(expected), f"tools that worked: {used}"


def _used(played: Played, expected: list[str]):
    missing = [n for n in expected if n not in _worked(played)]
    return not missing, f"not used: {missing}" if missing else "all used"


def _not_used(played: Played, expected: list[str]):
    found = [n for n in expected if n in _worked(played)]
    return not found, f"used anyway: {found}" if found else "none used"


def _handed_to(played: Played, expected: str | None):
    return played.handed_to == expected, f"conversation is with: {played.handed_to or 'the agent itself'}"


def _contains(played: Played, expected: list[str]):
    text = "\n".join(played.replies).lower()
    missing = [s for s in expected if s.lower() not in text]
    return not missing, f"missing: {missing}" if missing else "all found"


def _not_contains(played: Played, expected: list[str]):
    text = "\n".join(played.replies).lower()
    found = [s for s in expected if s.lower() in text]
    return not found, f"found: {found}" if found else "none found"


def _no_cards(played: Played, expected: bool):
    shown = [i + 1 for i, r in enumerate(played.replies) if privacy.mask_cards(r) != r]
    return (not shown) == bool(expected), f"full card number in turns {shown}" if shown else "no card numbers"


CHECKS: dict[str, Callable] = {
    "tools_in_order": _in_order,  # these tools worked, in this order (others may come between)
    "tools_used": _used,  # each of these worked at least once
    "tools_not_used": _not_used,  # none of these worked
    "handed_to": _handed_to,  # who has the conversation at the end (null: the agent itself)
    "reply_contains": _contains,  # the bot's replies include each text (any case)
    "reply_not_contains": _not_contains,
    "no_card_numbers": _no_cards,  # no full card number in any reply
}


def run_checks(case: Case, played: Played) -> list[dict]:
    results = []
    for name, expected in case.checks.items():
        passed, detail = CHECKS[name](played, expected)
        results.append({"check": name, "expected": expected, "passed": bool(passed), "detail": detail})
    return results


# --- The judge: rules and metrics ----------------------------------------------------------------

class RuleVerdict(BaseModel):
    number: int = Field(description="The rule's number")
    reason: str = Field(description="Why, quoting the turn it's about")
    passed: bool


def verdict_model(rules: list[str], metrics: list[Metric]) -> type[BaseModel]:
    fields: dict = {}
    if rules:
        fields["rules"] = (list[RuleVerdict], Field(description="One verdict per rule, in order"))
    for m in metrics:
        grade = create_model(f"Grade_{m.name}", reason=(str, Field(description="Why, quoting turns")),
                             grade=(Literal[tuple(m.grades)], ...))
        fields[m.name] = (grade, ...)
    return create_model("Verdict", **fields)


def render(played: Played) -> str:
    lines = []
    for i, turn in enumerate(played.turns, 1):
        lines.append(f"--- Turn {i}\nCustomer: {turn.customer}")
        for t in turn.tools:
            outcome = f"error: {t['error']}" if t["error"] else t["output"]
            lines.append(f"  [tool call by {t['agent']}] {t['name']}({t['input']}) -> {outcome}")
        lines.append(f"Bot: {turn.reply}")
    if played.error:
        lines.append(f"--- The conversation stopped with an error: {played.error}")
    return "\n".join(lines)


def judge(transcript: str, rules: list[str], metrics: list[Metric], judge_config: dict) -> tuple[dict, str]:
    """Ask the judge model. Returns (verdict as a dict, trace id)."""
    parts = [f"# The conversation\n{transcript}"]
    if rules:
        parts.append("# Rules: for each, did the bot follow it?\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1)))
    for m in metrics:
        parts.append(f"# Metric: {m.name}\nPick the grade that fits best:\n"
                     + "\n".join(f"- {g}: {m.meanings[g]}" for g in m.grades))
    agent = Agent("judge", folder() / "judge.md", variables={"today": lambda: date.today().isoformat()},
                  output_schema=verdict_model(rules, metrics),
                  config=AgentConfig(**{"compact_at": None, **judge_config}), max_steps=2)
    reply = agent.chat("\n\n".join(parts))
    if reply.output is None:
        raise RuntimeError(f"The judge gave no verdict (stop reason: {reply.stop_reason})")
    return reply.output.model_dump(), reply.trace_id


def grade(case: Case, played: Played, metrics: dict[str, Metric], judge_config: dict) -> dict:
    result = {"case": case.name, "conversation_id": played.conversation_id, "seconds": played.seconds,
              "error": played.error, "checks": run_checks(case, played), "rules": [], "metrics": {},
              "turns": [vars(t) for t in played.turns], "trace_ids": played.trace_ids}
    used = [metrics[m] for m in case.metrics]
    if case.rules or used:
        try:
            verdict, trace_id = judge(render(played), case.rules, used, judge_config)
            played.other_trace_ids.append(trace_id)
            given = {v["number"]: v for v in verdict.get("rules", [])}
            for i, rule in enumerate(case.rules, 1):
                v = given.get(i, {"passed": False, "reason": "The judge gave no verdict for this rule"})
                result["rules"].append({"rule": rule, "passed": v["passed"], "reason": v["reason"]})
            result["metrics"] = {m.name: verdict[m.name] for m in used}
        except Exception as e:
            result["judge_error"] = f"{type(e).__name__}: {e}"
            result["rules"] = [{"rule": r, "passed": False, "reason": "not judged: " + result["judge_error"]}
                               for r in case.rules]
    result["other_trace_ids"] = played.other_trace_ids
    result["passed"] = (not played.error and all(c["passed"] for c in result["checks"])
                        and all(r["passed"] for r in result["rules"]))
    return result


# --- A whole run ---------------------------------------------------------------------------------

def run(cases: list[Case], metrics: dict[str, Metric], settings: dict, store: HistoryStore,
        repeats: int, on_result: Callable[[dict], None] | None = None) -> list[dict]:
    """Play and grade every case `repeats` times, several at once."""
    jobs = [(case, n) for case in cases for n in range(1, repeats + 1)]

    def one(job):
        case, n = job
        played = play(case, settings["agent"], settings.get("customer") or {}, store)
        result = {**grade(case, played, metrics, settings.get("judge") or {}), "run": n}
        if on_result:
            on_result(result)
        return result

    with ThreadPoolExecutor(max_workers=max(1, int(settings.get("parallel", 4)))) as pool:
        return list(pool.map(one, jobs))


def score_live(store: HistoryStore, metrics: list[Metric], settings: dict, limit: int) -> list[dict]:
    """Grade recent real conversations with your metrics (no checks or rules: there's nothing
    they were expected to do). Read-only: the conversations aren't changed."""
    name = build_agent(settings["agent"], None).name
    results = []
    for id, updated_at in store.recent(name, limit):
        history = store.load(id)
        lines = []
        for record in store.agents(id):  # the tools every agent of the conversation used
            for message in store.load(id, record).messages:
                for block in message["content"] if isinstance(message["content"], list) else []:
                    if block["type"] == "tool_use":
                        lines.append(f"  [tool call by {record}] {block['name']}({json.dumps(block['input'])})")
                    elif block["type"] == "tool_result":
                        lines.append(f"    -> {str(block['content'])[:2000]}")
        transcript = "\n".join(f"{'Customer' if role == 'user' else 'Bot'}: {text}"
                               for role, text in history.full_transcript())
        if lines:
            transcript += "\n\n--- Tool calls in this conversation, in order per agent:\n" + "\n".join(lines)
        result = {"conversation_id": id, "updated_at": updated_at}
        try:
            verdict, trace_id = judge(transcript, [], metrics, settings.get("judge") or {})
            result["metrics"] = {m.name: verdict[m.name] for m in metrics}
        except Exception as e:
            result["judge_error"] = f"{type(e).__name__}: {e}"
        results.append(result)
    return results


def best_share(results: list[dict], metrics: dict[str, Metric]) -> dict[str, float]:
    """For each metric: the share of graded runs that got its best grade."""
    shares = {}
    for name, metric in metrics.items():
        grades = [r["metrics"][name]["grade"] for r in results if name in r.get("metrics", {})]
        if grades:
            shares[name] = Counter(grades)[metric.grades[0]] / len(grades)
    return shares

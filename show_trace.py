"""Show what happened for each message: every agent, model call and tool call, with tokens and time.

Usage:
  python show_trace.py                     recent messages, with totals
  python show_trace.py ID                  one message as a tree
  python show_trace.py --chat ID           every message of one conversation
  python show_trace.py ID --full           don't shorten inputs and outputs
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import datetime

from framework.tracing import Totals, load_trace, recent_traces


def short(text: str, full: bool, limit: int = 110) -> str:
    text = " ".join((text or "").split())
    return text if full or len(text) <= limit else text[: limit - 1] + "…"


def when(started_at: float) -> str:
    return datetime.fromtimestamp(started_at).strftime("%Y-%m-%d %H:%M:%S")


def list_traces(rows) -> None:
    if not rows:
        print("No traces yet.")
        return
    for r in rows:
        totals = Totals(r["model_calls"], r["in_tokens"], r["read_tokens"], r["write_tokens"], r["out_tokens"])
        flag = "  ERROR" if r["error"] else ""
        print(f"{r['trace_id']}  {when(r['started_at'])}  {r['agent']:<8} {r['duration_ms'] / 1000:6.1f}s  "
              f"{totals.describe()}{flag}")
        print(f"              {short(r['input'], False, 90)}")


def show_tree(spans, full: bool) -> None:
    children = defaultdict(list)
    for s in spans:
        children[s["parent_id"]].append(s)

    def line(s) -> str:
        took = f"{s['duration_ms'] / 1000:.1f}s"
        if s["kind"] == "agent":
            text = f"AGENT {s['name']}  {took}  ← {short(s['input'], full)}"
        elif s["kind"] == "model":
            tokens = s["input_tokens"] + s["cache_read_tokens"] + s["cache_write_tokens"]
            text = (f"model {s['name']}  {took}  in={tokens:,} (cached {s['cache_read_tokens']:,}) "
                    f"out={s['output_tokens']:,}  → {short(s['output'], full)}")
        elif s["kind"] == "compact":
            text = f"COMPACT {s['name']}  {took}  ← {s['input']}  → summary: {short(s['output'], full)}"
        else:
            text = f"tool {s['name']}  {took}  ← {short(s['input'], full)}"
            if not children[s["id"]]:
                text += f"\n{{pad}}   → {short(s['output'], full)}"
        if s["error"] and s["kind"] != "tool":
            text += f"  [!] {short(s['error'], full)}"
        elif s["error"]:
            text += "  [tool error]"
        return text

    def walk(s, prefix: str, last: bool, root: bool = False) -> None:
        branch = "" if root else ("└─ " if last else "├─ ")
        pad = prefix + ("" if root else ("   " if last else "│  "))
        print(prefix + branch + line(s).replace("{pad}", pad))
        kids = children[s["id"]]
        for i, kid in enumerate(kids):
            walk(kid, pad, i == len(kids) - 1)

    for root in children[None]:
        print(f"Trace {root['trace_id']}  {when(root['started_at'])}  chat {root['conversation_id']}\n")
        walk(root, "", True, root=True)
        print(f"\nTotal: {Totals.of(spans).describe()}, {root['duration_ms'] / 1000:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show traces.")
    parser.add_argument("trace", nargs="?", help="a trace id")
    parser.add_argument("--chat", metavar="ID", help="every message of one conversation")
    parser.add_argument("--full", action="store_true", help="don't shorten inputs and outputs")
    args = parser.parse_args()

    if args.trace:
        spans = load_trace(args.trace)
        if not spans:
            sys.exit(f"No trace {args.trace}")
        show_tree(spans, args.full)
    else:
        list_traces(recent_traces(limit=200 if args.chat else 20, conversation_id=args.chat))

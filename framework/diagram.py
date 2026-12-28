"""A picture of how the agents are connected, read from their registries.

    python show_agents.py            prints the tree, writes agents.svg (a picture: open it in a
                                     browser) and agents.drawio (open it in draw.io to edit)

Each agent is built exactly as the chat builds it (agent.py, then its registry.py, then theirs),
so the picture always matches the real setup: who asks whom, who hands conversations over, each
agent's model, tools, rules, approvals, task list and which files it reads.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from html import escape
from xml.sax.saxutils import quoteattr
from importlib import import_module

FRAMEWORK_TOOLS = {"create_task", "update_task", "list_tasks", "search_earlier_chat", "hand_back"}
KIND_NAMES = {"image": "images", "pdf": "PDFs"}


@dataclass
class Node:
    name: str
    model: str = ""
    tools: list[str] = field(default_factory=list)  # from its tools.py
    notes: list[str] = field(default_factory=list)  # rules, approvals, task list, files, ...
    team: list[tuple[Node, bool]] = field(default_factory=list)  # (agent, handed over instead of asked)
    error: str = ""  # couldn't be built, e.g. a missing API key
    repeat: bool = False  # already drawn higher up (registries pointing in a circle)


def describe(name: str = "main") -> Node:
    """The agent folder `name` and everything plugged in below it."""
    try:
        agent = import_module(f"agents.{name}.agent").build(None)
    except Exception as e:
        return Node(name, error=f"{type(e).__name__}: {e}")
    return _node(agent, set())


def _short(model: str) -> str:
    return model.split(".")[-1] if model.startswith(("global.", "us.", "eu.", "apac.")) else model


def _node(agent, seen: set[str]) -> Node:
    config = agent.config
    team_names = {s.name for s in agent.team}
    node = Node(agent.name, f"{agent.provider.name} · {_short(config.model)} · effort {config.effort}")
    node.tools = [t for t in agent.tools if t not in team_names | FRAMEWORK_TOOLS]
    for tool, needed in agent.requires.items():
        node.notes.append(f"{tool} needs {', '.join(needed)} first")
    if agent.approval:
        node.notes.append(f"needs a person's approval: {', '.join(sorted(agent.approval))}")
    if agent.task_list:
        node.notes.append("task list")
    if agent.handoffs_from:
        node.notes.append(f"can hand back to {agent.handoffs_from}")
    reads = [KIND_NAMES.get(k, k) for k in sorted(agent.provider.reads)]
    node.notes.append(f"reads {', '.join(reads)}" if reads else "reads text only")
    if config.file_reader:
        node.notes.append(f"file reader: {_short(config.file_reader.model)}")
    if not agent.keep_memory:
        node.notes.append("starts fresh each call")
    if agent.parallel_tools is False:
        node.notes.append("tools one at a time")
    if agent.name in seen:
        node.repeat = True
        return node
    for s in agent.team:
        try:
            child = import_module(s.path).build(None)
            if s.handoff:
                child.take_handoffs(agent.name)
            node.team.append((_node(child, seen | {agent.name}), s.handoff))
        except Exception as e:
            node.team.append((Node(s.name, error=f"{type(e).__name__}: {e}"), s.handoff))
    return node


# --- As text -------------------------------------------------------------------------------------

def to_text(node: Node) -> str:
    lines: list[str] = []

    def walk(n: Node, prefix: str, link: str, last: bool) -> None:
        head = f"{n.name}  ({n.model})" if not n.error else f"{n.name}  [can't build: {n.error}]"
        lines.append(prefix + link + head + ("  (shown above)" if n.repeat else ""))
        inner = prefix + ("   " if last else "│  ") if link else ""
        details = ([f"tools: {', '.join(n.tools)}"] if n.tools else []) + n.notes
        for d in details:
            lines.append(inner + ("│  " if n.team else "   ") + d)
        for i, (child, handoff) in enumerate(n.team):
            end = i == len(n.team) - 1
            walk(child, inner, ("└─ " if end else "├─ ") + ("hands over ⇄ " if handoff else "asks → "), end)

    walk(node, "", "", True)
    return "\n".join(lines)


# --- As a picture (SVG) --------------------------------------------------------------------------

WIDTH, LINE, PAD, GAP_X, GAP_Y = 290, 17, 12, 36, 70
COLORS = {"box": "#ffffff", "border": "#c9cdd4", "title": "#1f2937", "text": "#4b5563", "ask": "#9aa1ab",
          "handoff": "#0f766e", "error": "#b91c1c", "background": "#f7f8fa"}


def _lines(n: Node) -> list[tuple[str, str]]:
    """(text, style) lines inside a box, after the title."""
    if n.error:
        return [(t, "error") for t in textwrap.wrap(f"can't build: {n.error}", 42)]
    out = [(n.model, "model")]
    if n.tools:
        out += [(t, "text") for t in textwrap.wrap("tools: " + ", ".join(n.tools), 42)]
    for note in n.notes:
        out += [(t, "text") for t in textwrap.wrap(note, 42)]
    if n.repeat:
        out.append(("(shown above)", "model"))
    return out


def _height(n: Node) -> int:
    return PAD * 2 + 22 + LINE * len(_lines(n))


@dataclass
class _Box:
    node: Node
    id: str
    x: float
    y: float
    height: int


@dataclass
class _Line:
    parent: _Box
    child: _Box
    handoff: bool
    start: float  # where it leaves the parent's box
    middle: float  # height of its horizontal part


def _layout(root: Node) -> tuple[list[_Box], list[_Line], float, float]:
    """Where every box and line goes: a tree, each agent above its team. Used by every picture format."""
    levels: dict[int, int] = {}  # tallest box per depth
    widths: dict[int, float] = {}  # width of each node's subtree

    def measure(n: Node, depth: int) -> float:
        levels[depth] = max(levels.get(depth, 0), _height(n))
        widths[id(n)] = max(WIDTH, sum(measure(c, depth + 1) for c, _ in n.team) + GAP_X * (len(n.team) - 1))
        return widths[id(n)]

    measure(root, 0)
    tops = {0: 40}
    for d in range(1, len(levels)):
        tops[d] = tops[d - 1] + levels[d - 1] + GAP_Y
    boxes: list[_Box] = []
    lines: list[_Line] = []

    def place(n: Node, left: float, depth: int) -> _Box:
        box = _Box(n, f"agent{len(boxes) + 1}", left + widths[id(n)] / 2 - WIDTH / 2, tops[depth], _height(n))
        boxes.append(box)
        team_width = sum(widths[id(c)] for c, _ in n.team) + GAP_X * (len(n.team) - 1)
        child_left = left + (widths[id(n)] - team_width) / 2
        for i, (child, handoff) in enumerate(n.team):
            child_box = place(child, child_left, depth + 1)
            child_left += widths[id(child)] + GAP_X
            start = box.x + WIDTH * (i + 1) / (len(n.team) + 1)  # each line leaves the box at its own point
            middle = box.y + box.height + GAP_Y / 2 - (6 * i if len(n.team) > 1 else 0)
            lines.append(_Line(box, child_box, handoff, start, middle))
        return box

    place(root, 30, 0)
    return boxes, lines, max(widths[id(root)] + 60, 640), tops[len(levels) - 1] + levels[len(levels) - 1] + 70


def to_svg(root: Node) -> str:
    boxes, lines, width, height = _layout(root)
    parts: list[str] = []
    for box in boxes:
        n, x, y = box.node, box.x, box.y
        border = COLORS["error"] if n.error else COLORS["border"]
        parts.append(f'<rect x="{x:.0f}" y="{y}" width="{WIDTH}" height="{box.height}" rx="10" fill="{COLORS["box"]}" '
                     f'stroke="{border}" stroke-width="1.2"/>')
        parts.append(f'<text x="{x + PAD:.0f}" y="{y + PAD + 15}" font-size="15" font-weight="600" '
                     f'fill="{COLORS["title"]}">{escape(n.name)}</text>')
        for i, (text, style) in enumerate(_lines(n)):
            color = COLORS["error"] if style == "error" else COLORS["text"]
            italic = ' font-style="italic"' if style == "model" else ""
            parts.append(f'<text x="{x + PAD:.0f}" y="{y + PAD + 22 + LINE * (i + 1) - 4}" font-size="12" '
                         f'fill="{color}"{italic}>{escape(text)}</text>')
    for line in lines:
        color = COLORS["handoff"] if line.handoff else COLORS["ask"]
        cx, cy = line.child.x + WIDTH / 2, line.child.y
        dash = "" if line.handoff else ' stroke-dasharray="5 4"'
        both = ' marker-start="url(#hs)"' if line.handoff else ""
        parts.append(f'<path d="M{line.start:.0f},{line.parent.y + line.parent.height} V{line.middle:.0f} H{cx:.0f} '
                     f'V{cy}" fill="none" stroke="{color}" stroke-width="1.6"{dash} '
                     f'marker-end="url(#{"h" if line.handoff else "a"})"{both}/>')
        label = "hands over ⇄" if line.handoff else "asks"
        parts.append(f'<text x="{cx + 6:.0f}" y="{cy - 8:.0f}" font-size="11" fill="{color}">{label}</text>')
    legend_y = height - 22
    defs = ("<defs>"
            f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{COLORS["ask"]}"/></marker>'
            f'<marker id="h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{COLORS["handoff"]}"/></marker>'
            f'<marker id="hs" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M10,0 L0,5 L10,10 z" fill="{COLORS["handoff"]}"/></marker></defs>')
    legend = (f'<text x="30" y="{legend_y}" font-size="11" fill="{COLORS["text"]}">'
              f'<tspan fill="{COLORS["ask"]}">- - asks</tspan>: asks the agent and passes its answer on    '
              f'<tspan fill="{COLORS["handoff"]}">⇄ hands over</tspan>: the agent talks to the customer until it hands back'
              "</text>")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
            f'font-family="Segoe UI, Helvetica, Arial, sans-serif">'
            f'<rect width="100%" height="100%" fill="{COLORS["background"]}"/>{defs}{"".join(parts)}{legend}</svg>')


# --- As a draw.io file (open in app.diagrams.net or the draw.io app, to edit or export) ---------

def to_drawio(root: Node) -> str:
    boxes, lines, width, height = _layout(root)
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for box in boxes:
        n = box.node
        body = "<br>".join(f"<i>{escape(t)}</i>" if style == "model" else escape(t) for t, style in _lines(n))
        label = f'<b style="font-size:15px">{escape(n.name)}</b><br>{body}'
        border = COLORS["error"] if n.error else COLORS["border"]
        style = (f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;align=left;verticalAlign=top;spacingLeft=10;"
                 f"spacingTop=4;fillColor={COLORS['box']};strokeColor={border};fontColor={COLORS['text']};fontSize=12;")
        cells.append(f'<mxCell id="{box.id}" value={quoteattr(label)} style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{box.x:.0f}" y="{box.y:.0f}" width="{WIDTH}" height="{box.height}" as="geometry"/>'
                     "</mxCell>")
    for i, line in enumerate(lines, 1):
        color = COLORS["handoff"] if line.handoff else COLORS["ask"]
        style = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor={color};fontColor={color};"
                 f"strokeWidth=1.6;endArrow=block;endFill=1;fontSize=11;"
                 + ("startArrow=block;startFill=1;" if line.handoff else "dashed=1;"))
        label = "hands over ⇄" if line.handoff else "asks"
        cells.append(f'<mxCell id="line{i}" value={quoteattr(label)} style="{style}" edge="1" parent="1" '
                     f'source="{line.parent.id}" target="{line.child.id}"><mxGeometry relative="1" as="geometry"/>'
                     "</mxCell>")
    legend = ("<b>asks</b> (dashed): asks the agent and passes its answer on<br>"
              "<b>hands over</b> (solid, two-way): the agent talks to the customer until it hands back")
    cells.append(f'<mxCell id="legend" value={quoteattr(legend)} style="text;html=1;align=left;fontSize=11;'
                 f'fontColor={COLORS["text"]};" vertex="1" parent="1"><mxGeometry x="30" y="{height - 40:.0f}" '
                 f'width="560" height="34" as="geometry"/></mxCell>')
    return ('<mxfile host="agents"><diagram name="Agents" id="agents">'
            f'<mxGraphModel grid="1" gridSize="10" page="1" pageWidth="{width:.0f}" pageHeight="{height:.0f}">'
            f'<root>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>')


# --- As Mermaid (for Markdown, e.g. the README or GitHub) ----------------------------------------

def to_mermaid(root: Node) -> str:
    lines, done = ["flowchart TD"], set()

    def walk(n: Node) -> None:
        if n.name not in done:
            body = [n.model] if not n.error else ["can't build"]
            if n.tools:
                body.append("tools: " + ", ".join(n.tools))
            lines.append(f'  {n.name}["<b>{n.name}</b><br/>{"<br/>".join(escape(b) for b in body)}"]')
            done.add(n.name)
        for child, handoff in n.team:
            walk(child)
            lines.append(f"  {n.name} <-- hands over --> {child.name}" if handoff else f"  {n.name} -. asks .-> {child.name}")

    walk(root)
    return "\n".join(lines)

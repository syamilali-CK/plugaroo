"""Show how the agents are connected, read from their registries.

Usage:
  plugaroo agents [agent]            the tree as text, a picture in agents.svg and a
                                           draw.io file in agents.drawio (to edit or export)
  plugaroo agents [agent] --mermaid  the tree as Mermaid, to paste into Markdown
  agent is a folder name under agents/ (default: main)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from plugaroo import diagram


def main() -> None:
    parser = argparse.ArgumentParser(prog="plugaroo agents", description="Show how the agents are connected.")
    parser.add_argument("agent", nargs="?", default="main", help="folder name under agents/ (default: main)")
    parser.add_argument("--out", default="agents", help="file name for the picture and the draw.io file, "
                        "without extension (default: agents)")
    parser.add_argument("--mermaid", action="store_true", help="print Mermaid instead of saving a picture")
    args = parser.parse_args()

    tree = diagram.describe(args.agent)
    if args.mermaid:
        print(diagram.to_mermaid(tree))
        return
    print(diagram.to_text(tree))
    out = Path(args.out).resolve().with_suffix("")
    picture, drawio = out.with_name(out.name + ".svg"), out.with_name(out.name + ".drawio")
    picture.write_text(diagram.to_svg(tree), encoding="utf-8")
    drawio.write_text(diagram.to_drawio(tree), encoding="utf-8")
    print(f"\nPicture: {picture}  (double-click to open it in a browser)")
    print(f"draw.io: {drawio}  (open it in draw.io or app.diagrams.net to edit, or to export a PNG)")


if __name__ == "__main__":
    main()

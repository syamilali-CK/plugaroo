"""The picture of how the agents are connected."""

import sys
import types
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace

from framework import Agent, AgentConfig, Specialist, diagram
from test_protection import fake_claude, sort_it


def module(name, test, **kwargs):
    m = types.ModuleType(f"fake_{name}_{id(test)}")
    m.build = lambda store=None: Agent(name, "x", client=fake_claude(), config=AgentConfig(compact_at=None), **kwargs)
    sys.modules[m.__name__] = m
    test.addCleanup(sys.modules.pop, m.__name__, None)
    return Specialist(name, m.__name__, f"Does {name}.")


class DiagramTest(unittest.TestCase):
    def test_the_example_agents(self):
        tree = diagram.describe("main")
        (helper, handoff), = tree.team
        self.assertEqual(("main", "helper", False), (tree.name, helper.name, handoff))
        self.assertEqual(["lookup_note"], helper.tools)  # not its framework tools
        self.assertEqual("classifier", helper.team[0][0].name)
        self.assertIn("starts fresh each call", helper.team[0][0].notes)
        text = diagram.to_text(tree)
        self.assertIn("└─ asks → helper", text)
        self.assertIn("└─ asks → classifier", text)
        ET.fromstring(diagram.to_svg(tree))  # a valid picture
        cells = ET.fromstring(diagram.to_drawio(tree)).findall(".//mxCell")
        self.assertEqual(3, len([c for c in cells if c.get("vertex") and c.get("id") != "legend"]))
        self.assertEqual(2, len([c for c in cells if c.get("edge")]))

    def test_branches_settings_and_agents_that_cant_be_built(self):
        broken = Specialist("broken", "agents.does_not_exist.agent", "Missing.")
        billing = replace(module("billing", self, tools=[sort_it], approval=["sort_it"]), handoff=True)
        boss = Agent("main", "x", client=fake_claude(), config=AgentConfig(compact_at=None),
                     team=[billing, module("tech", self, keep_memory=False)])
        boss.team.append(broken)  # e.g. its folder was deleted after startup
        tree = diagram._node(boss, set())
        notes = {c.name: c.notes for c, _ in tree.team}
        self.assertIn("needs a person's approval: sort_it", notes["billing"])
        self.assertIn("can hand back to main", notes["billing"])
        self.assertIn("starts fresh each call", notes["tech"])
        self.assertIn("ModuleNotFoundError", tree.team[2][0].error)
        svg = diagram.to_svg(tree)
        ET.fromstring(svg)
        self.assertEqual(3, svg.count("marker-end"))  # one line per specialist
        self.assertIn("main <-- hands over --> billing", diagram.to_mermaid(tree))

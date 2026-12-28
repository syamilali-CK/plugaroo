"""The agents plugged into the main agent: its team.

To plug one in, add an entry. To unplug it, remove the entry. The description tells the main
agent when to use it, so make it specific.
"""

from framework.specialists import Specialist

AGENTS = [
    Specialist(
        name="helper",
        path="agents.helper.agent",
        description="Answers questions about this example project, using its notes.",
        # handoff=True would let it talk to the user directly until it hands back.
    ),
]

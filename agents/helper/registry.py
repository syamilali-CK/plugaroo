"""The agents plugged into the helper agent: its team.

To plug one in, add an entry. To unplug it, remove the entry. The description tells the helper
agent when to use it, so make it specific.
"""

from framework.specialists import Specialist

AGENTS = [
    Specialist(
        name="classifier",
        path="agents.classifier.agent",
        description="Sorts a request into a topic and says how confident it is. Returns data, not a reply.",
    ),
]

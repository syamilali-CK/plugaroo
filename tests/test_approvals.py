"""Tools that wait for a person's approval before they run."""

import json
from datetime import datetime, timedelta, timezone

from plugaroo.commands import approvals as manage_approvals
from plugaroo.commands import data as manage_data
from plugaroo import History, ToolError, approvals, tool
from helpers import call, KEY, Base, Note

refunds = []


@tool
def refund(note: Note, history: History) -> str:
    """Refund the customer."""
    refunds.append((note.text, history.id))
    return f"Refunded {note.text}."


@tool
def broken_refund(note: Note) -> str:
    """Refund, but the payment system is down."""
    raise ToolError("Payment system unavailable")


@tool
def check_order(note: Note) -> str:
    """Check the order."""
    return "Order A-1 is paid."


class ApprovalTest(Base):
    def setUp(self):
        super().setUp()
        refunds.clear()

    def last_result(self, request=-1):
        return self.requests[request]["messages"][-1]["content"][0]

    def test_the_tool_waits_for_a_person(self):
        agent = self.agent([call("refund", {"text": "$50"})], "Sent for approval.",
                           tools=[refund], approval=["refund"], store=self.store)
        self.assertEqual("Sent for approval.", agent.chat("Refund me").text)
        self.assertEqual([], refunds)  # not run
        result = self.last_result()
        self.assertFalse(result["is_error"])
        self.assertIn("needs approval from a person on the team (request #1)", result["content"])
        (entry,) = approvals.list_approvals("pending")
        self.assertEqual(("test", "refund", agent.history.id, {"text": "$50"}),
                         (entry["agent"], entry["tool"], entry["conversation_id"], json.loads(entry["input"])))

    def test_asking_again_while_it_waits_makes_no_second_request(self):
        agent = self.agent([call("refund", {"text": "$50"})], "Sent.", [call("refund", {"text": "$50"})], "Still waiting.",
                           tools=[refund], approval=["refund"])
        agent.chat("Refund me")
        agent.chat("Refund me again")
        self.assertEqual(1, len(approvals.list_approvals()))
        self.assertIn("request #1", self.last_result()["content"])

    def test_approving_runs_the_tool_and_the_agent_hears_once(self):
        agent = self.agent([call("refund", {"text": "$50"})], "Sent for approval.",
                           "Good news: your refund went through.", "You're welcome.",
                           tools=[refund], approval=["refund"], store=self.store)
        agent.chat("Refund me")
        entry = approvals.decide(1, True, note="OK, loyal customer", by="sam", store=self.store)
        self.assertEqual(("done", "Refunded $50.", "sam"), (entry["status"], entry["result"], entry["decided_by"]))
        self.assertEqual([("$50", agent.history.id)], refunds)  # with the saved conversation

        agent.chat("Any news?")
        customer, note = self.requests[2]["messages"][-2:]
        self.assertEqual("Any news?", customer["content"])
        self.assertIn("Request #1 (refund): approved and done. Result: Refunded $50. "
                      "Note from the team: OK, loyal customer", note["content"][0]["text"])
        agent.chat("Thanks")
        self.assertEqual("Thanks", self.requests[3]["messages"][-1]["content"])  # told only once
        self.assertEqual(["Refund me", "Sent for approval.", "Any news?", "Good news: your refund went through.",
                          "Thanks", "You're welcome."], [t for _, t in agent.history.transcript()])

    def test_rejecting_tells_the_agent_why(self):
        agent = self.agent([call("refund", {"text": "$50"})], "Sent.", "Sorry, it was declined.",
                           tools=[refund], approval=["refund"])
        agent.chat("Refund me")
        approvals.decide(1, False, note="Already refunded last week", by="sam")
        agent.chat("Any news?")
        self.assertEqual([], refunds)
        self.assertIn("Request #1 (refund): rejected, so it was not done. Note from the team: Already refunded "
                      "last week", self.requests[2]["messages"][-1]["content"][0]["text"])

    def test_a_failure_when_run_is_reported(self):
        agent = self.agent([call("broken_refund", {"text": "$50"})], "Sent.",
                           tools=[broken_refund], approval=["broken_refund"])
        agent.chat("Refund me")
        entry = approvals.decide(1, True)
        self.assertEqual(("failed", "Payment system unavailable"), (entry["status"], entry["result"]))
        self.assertIn("approved, but it failed when run", approvals.news(agent.history.id, [])[0])

    def test_a_request_is_decided_once(self):
        self.agent([call("refund", {"text": "$50"})], "Sent.", tools=[refund], approval=["refund"]).chat("Refund me")
        approvals.decide(1, True)
        with self.assertRaisesRegex(LookupError, "already decided: done"):
            approvals.decide(1, False)
        with self.assertRaisesRegex(LookupError, "No request #9"):
            approvals.decide(9, True)
        self.assertEqual(1, len(refunds))

    def test_every_agent_in_the_conversation_hears(self):
        # e.g. support asked for it, and main is the one talking to the customer next
        asker = self.agent([call("refund", {"text": "$50"})], "Sent.", tools=[refund], approval=["refund"])
        asker.chat("Refund me")
        approvals.decide(1, True)
        other = self.agent("Your refund is done.", name="main")
        other.reset(conversation_id=asker.history.id)
        other.chat("Any news?")
        self.assertIn("Request #1 (refund): approved and done", self.requests[-1]["messages"][-1]["content"][0]["text"])

    def test_waiting_doesnt_count_for_requires(self):
        agent = self.agent([call("refund", {"text": "$50"})], [call("check_order", {"text": "A-1"})], "Waiting.",
                           tools=[refund, check_order], approval=["refund"], requires={"check_order": ["refund"]})
        agent.chat("Refund me")
        self.assertIn("Not allowed yet: use refund first", self.last_result()["content"])

    def test_wrong_names_fail_at_startup(self):
        with self.assertRaisesRegex(ValueError, r"\['nope'\].*tools\.py"):
            self.agent(tools=[refund], approval=["nope"])
        with self.assertRaisesRegex(ValueError, r"\['create_task'\]"):  # added by the framework, not its own
            self.agent(tools=[refund], approval=["create_task"], task_list=True)

        @tool
        def inner(note: Note) -> str:
            """Defined inside a function: can't be found later to run."""
            return "x"

        with self.assertRaisesRegex(ValueError, "top level of a module"):
            self.agent(tools=[inner], approval=["inner"])

    def test_saved_encrypted_and_managed_with_the_rest(self):
        self.key(KEY)
        agent = self.agent([call("refund", {"text": "card 4242 4242 4242 4242"})], "Sent.",
                           tools=[refund], approval=["refund"], store=self.store)
        agent.chat("Refund me")
        (data,), = self.raw("approvals.db", "SELECT input FROM approvals")
        self.assertTrue(data.startswith("enc1:"))
        # The input is kept exactly, so the tool gets what the model gave it.
        self.assertIn("4242 4242 4242 4242", approvals.list_approvals()[0]["input"])
        self.assertEqual(1, manage_data.encrypt()["approvals"])
        old = datetime.now(timezone.utc) + timedelta(days=1)
        self.assertEqual(0, manage_data.purge(-1)["approvals"])  # waiting requests are kept
        approvals.decide(1, False, note="no")
        self.assertEqual(1, approvals.purge(old))

    def test_delete_removes_the_conversation_requests(self):
        agent = self.agent([call("refund", {"text": "$50"})], "Sent.", tools=[refund], approval=["refund"])
        agent.chat("Refund me")
        self.assertEqual(1, manage_data.delete(agent.history.id)["approvals"])
        self.assertEqual([], approvals.list_approvals())

    def test_staff_script_shows_requests(self):
        self.agent([call("refund", {"text": "$50"})], "Sent.", tools=[refund], approval=["refund"]).chat("Refund me")
        shown = manage_approvals.show(approvals.list_approvals()[0])
        self.assertIn("#1  pending   refund  (agent test", shown)
        self.assertIn('input: {"text": "$50"}', shown)

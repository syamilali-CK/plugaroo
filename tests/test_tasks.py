"""Task lists for manager agents, with the lists in a temporary database."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from plugaroo import History, tasks
from plugaroo.tasks import task_tools
from helpers import text


class TaskToolsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        target = patch.object(tasks, "DB_PATH", Path(folder.name, "tasks.db"))
        target.start()
        self.addCleanup(target.stop)
        self.chat = History("main", "")
        self.other_chat = History("main", "")
        self.create, self.update, self.list = task_tools("main", ["support"])

    def test_plan_work_and_check(self):
        self.assertEqual(("Created task #1.", False), self.create.run({"title": "Check refund", "assignee": "support"}, self.chat))
        self.create.run({"title": "Summarise", "assignee": "main"}, self.chat)
        self.assertEqual(("Task #1 is done.", False),
                         self.update.run({"task_id": 1, "status": "done", "note": "Ticket T-0001 opened"}, self.chat))
        text, _ = self.list.run({}, self.chat)
        self.assertEqual("#1 [done] Check refund (assigned to support): Ticket T-0001 opened\n"
                         "#2 [open] Summarise (assigned to main)", text)

    def test_unknown_assignee_is_refused(self):
        text, is_error = self.create.run({"title": "Post on social media", "assignee": "intern"}, self.chat)
        self.assertTrue(is_error)
        self.assertIn("main, support", text)

    def test_cannot_touch_another_conversations_tasks(self):
        self.create.run({"title": "Private", "assignee": "main"}, self.chat)
        _, is_error = self.update.run({"task_id": 1, "status": "done", "note": "x"}, self.other_chat)
        self.assertTrue(is_error)
        self.assertEqual(("No tasks yet.", False), self.list.run({}, self.other_chat))
        self.assertEqual("open", tasks.find_tasks(self.chat.id)[0]["status"])

    def test_two_managers_in_one_conversation_keep_separate_lists(self):
        # e.g. main calls support, which shares main's conversation id
        create_b, update_b, list_b = task_tools("support", ["billing"])
        self.create.run({"title": "Main's job", "assignee": "support"}, self.chat)
        create_b.run({"title": "Support's job", "assignee": "billing"}, self.chat)
        self.assertEqual("#1 [open] Main's job (assigned to support)", self.list.run({}, self.chat)[0])
        self.assertEqual("#2 [open] Support's job (assigned to billing)", list_b.run({}, self.chat)[0])
        self.assertTrue(update_b.run({"task_id": 1, "status": "done", "note": "x"}, self.chat)[1])  # not its task

    def test_without_a_team_tasks_can_only_be_assigned_to_yourself(self):
        create, _, _ = task_tools("support", [])
        self.assertFalse(create.run({"title": "Check order", "assignee": "support"}, self.chat)[1])
        self.assertTrue(create.run({"title": "Check order", "assignee": "main"}, self.chat)[1])


class SwitchTest(unittest.TestCase):
    def build(self, **kwargs):
        from plugaroo import Agent, Specialist
        team = [Specialist("helper", "agents.helper.agent", "Questions")]
        return Agent("boss", "You manage.", client=object(), **kwargs) if "team" in kwargs \
            else Agent("boss", "You manage.", client=object(), team=team, **kwargs)

    def test_switch(self):
        task_tools_ = {"create_task", "update_task", "list_tasks"}
        self.assertLessEqual(task_tools_, set(self.build().tools))                      # team: on
        self.assertFalse(task_tools_ & set(self.build(task_list=False).tools))          # team, switched off
        self.assertFalse(task_tools_ & set(self.build(team=[]).tools))                  # no team: off
        self.assertLessEqual(task_tools_, set(self.build(team=[], task_list=True).tools))  # no team, switched on
        self.assertNotIn("Managing work", self.build(task_list=False).history.system)


class ManagersTest(unittest.TestCase):
    def test_main_is_a_manager(self):
        from agents.main.agent import build
        agent = build()
        self.assertEqual({"create_task", "update_task", "list_tasks", "search_earlier_chat", "helper"}, set(agent.tools))
        self.assertIn("# Managing work with tasks", agent.history.system)

    def test_helper_is_a_manager(self):
        from agents.helper.agent import build
        self.assertIn("# Managing work with tasks", build().history.system)

    def test_agents_without_a_team_get_no_task_list(self):
        from agents.classifier.agent import build
        agent = build()
        self.assertFalse({"create_task", "update_task", "list_tasks"} & set(agent.tools))
        self.assertNotIn("Managing work with tasks", agent.history.system)


if __name__ == "__main__":
    unittest.main()

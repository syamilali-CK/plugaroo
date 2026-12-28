"""achat(): chat() for async code, without blocking the event loop."""

import asyncio
import time

from plugaroo import Agent, AgentConfig
from helpers import Base, fake_claude


class AchatTest(Base):
    def agent(self, *turns, delay=0.0, **kwargs):
        return Agent("test", "Be nice.", config=AgentConfig(compact_at=None), store=self.store,
                     client=fake_claude(*turns, delay=delay), **kwargs)

    def test_same_reply_and_saved_like_chat(self):
        agent, seen = self.agent("Hi there!"), []
        reply = asyncio.run(agent.achat("hello", seen.append))
        self.assertEqual(("Hi there!", "end_turn", ["Hi there!"]), (reply.text, reply.stop_reason, seen))
        self.assertEqual(2, len(self.store.load(agent.history.id, "test").messages))

    def test_the_event_loop_keeps_running_while_the_model_thinks(self):
        async def main():
            ticks = 0

            async def ticker():
                nonlocal ticks
                while True:
                    await asyncio.sleep(0.05)
                    ticks += 1

            task = asyncio.create_task(ticker())
            started = time.monotonic()
            # Three conversations at once, each with a model that takes 0.5 s.
            replies = await asyncio.gather(*(self.agent(f"Reply {i}", delay=0.5).achat("hi") for i in range(3)))
            task.cancel()
            return replies, ticks, time.monotonic() - started

        replies, ticks, took = asyncio.run(main())
        self.assertEqual(["Reply 0", "Reply 1", "Reply 2"], [r.text for r in replies])
        self.assertGreater(ticks, 5)  # the loop was never blocked
        self.assertLess(took, 1.4)  # the three ran side by side, not one after another

    def test_errors_reach_the_caller(self):
        agent = self.agent(500)
        with self.assertRaises(Exception):
            asyncio.run(agent.achat("hello"))
        self.assertEqual([], agent.history.messages)  # the failed turn is forgotten, as with chat()

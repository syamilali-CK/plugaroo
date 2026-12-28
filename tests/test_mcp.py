"""Tools from MCP servers (framework/mcp.py), against a real local test server over stdio and HTTP."""

import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from framework import Agent, History  # noqa: E402
from framework.mcp import MCPConnectionError, MCPServer, MCPTool, close_all, mcp_tools  # noqa: E402

SERVER = str(Path(__file__).parent / "mcp_test_server.py")


def stdio(name="kb-stdio"):
    return MCPServer(name, command=sys.executable, args=[SERVER])


class StdioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = {t.name: t for t in mcp_tools(stdio(), prefix="kb_")}

    @classmethod
    def tearDownClass(cls):
        close_all()

    def run_tool(self, name, args):
        return self.tools[name].run(args, History("test", ""))

    def test_tools_keep_the_servers_description_and_schema(self):
        self.assertEqual(sorted(self.tools), ["kb_big", "kb_get_article", "kb_search_articles", "kb_whoami"])  # "." made safe
        search = self.tools["kb_search_articles"].definition()
        self.assertIn("Search the help articles", search["description"])
        self.assertEqual(search["input_schema"]["required"], ["query"])
        self.assertIsInstance(self.tools["kb_get_article"], MCPTool)
        self.assertEqual(self.tools["kb_get_article"].remote_name, "get.article")

    def test_calls_return_text(self):
        self.assertEqual(self.run_tool("kb_search_articles", {"query": "refund"}),
                         ("refunds: Refunds take 5 business days.", False))
        self.assertEqual(self.run_tool("kb_get_article", {"article_id": "shipping"}),
                         ("Shipping is free over RM100.", False))

    def test_errors_go_back_to_the_model(self):
        text, error = self.run_tool("kb_get_article", {"article_id": "nope"})
        self.assertTrue(error)
        text, error = self.run_tool("kb_search_articles", {})  # missing required input
        self.assertTrue(error)
        self.assertEqual(self.run_tool("kb_search_articles", "not an object"), ("Invalid input: expected an object", True))

    def test_long_results_are_cut(self):
        tool = mcp_tools(stdio(), include=["big"], max_chars=100)[0]
        text, error = tool.run({}, History("test", ""))
        self.assertFalse(error)
        self.assertTrue(text.startswith("x" * 100) and "cut: 4900 more characters" in text)

    def test_reconnects_after_the_connection_drops(self):
        from framework import mcp
        mcp._connection(stdio()).close()
        time.sleep(0.5)
        self.assertFalse(self.run_tool("kb_search_articles", {"query": "shipping"})[1])

    def test_an_agent_can_use_them(self):
        agent = Agent(name="test", prompt="You help.", tools=list(self.tools.values()))
        self.assertIn("kb_search_articles", agent.tools)


class SetupMistakesTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        close_all()

    def test_include_must_name_real_tools(self):
        with self.assertRaisesRegex(ValueError, "has no tool \\['nope'\\]"):
            mcp_tools(stdio(), include=["nope"])

    def test_include_and_exclude(self):
        self.assertEqual([t.name for t in mcp_tools(stdio(), include=["big"])], ["big"])
        self.assertEqual(sorted(t.name for t in mcp_tools(stdio(), exclude=["big"])), ["get_article", "search_articles", "whoami"])

    def test_unreachable_server_fails_loudly(self):
        with self.assertRaises(MCPConnectionError):
            mcp_tools(MCPServer("missing", command=sys.executable, args=["-c", "pass"], timeout=5))
        with self.assertRaises(MCPConnectionError):
            mcp_tools(MCPServer("nobody", url="http://127.0.0.1:9/mcp", timeout=5))

    def test_config_mistakes(self):
        with self.assertRaises(ValueError):
            MCPServer("both", command="x", url="http://x")
        with self.assertRaises(ValueError):
            MCPServer("bad-url", url="ftp://x")
        mcp_tools(stdio("same"))
        with self.assertRaisesRegex(ValueError, "Two different MCP servers"):
            mcp_tools(MCPServer("same", command=sys.executable, args=[SERVER, "extra"]))

    def test_approval_is_refused_for_mcp_tools(self):
        tool = mcp_tools(stdio(), include=["big"])[0]
        with self.assertRaises(ValueError):
            Agent(name="test", prompt="You help.", tools=[tool], approval={"big"})


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        cls.process = subprocess.Popen([sys.executable, SERVER, "http", str(cls.port)],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", cls.port), 0.2).close()
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        close_all()
        cls.process.kill()
        cls.process.wait()

    def test_http_server_with_headers(self):
        server = MCPServer("kb-http", url=f"http://127.0.0.1:{self.port}/mcp", headers={"Authorization": "Bearer t"})
        [tool] = mcp_tools(server, include=["search_articles"])
        self.assertEqual(tool.run({"query": "free"}, History("test", "")), ("shipping: Shipping is free over RM100.", False))

    def test_header_function_is_called_for_every_request(self):
        tokens = iter(f"Bearer token-{n}" for n in range(1000))
        server = MCPServer("kb-fresh", url=f"http://127.0.0.1:{self.port}/mcp", headers=lambda: {"Authorization": next(tokens)})
        [tool] = mcp_tools(server, include=["whoami"])
        first, _ = tool.run({}, History("test", ""))
        second, _ = tool.run({}, History("test", ""))
        self.assertRegex(first, r"^Bearer token-\d+$")
        self.assertNotEqual(first, second)  # a fresh header each time, not one fixed at connect

    def test_a_failing_header_function_is_reported_not_raised(self):
        state = {"fail": False}

        def headers():
            if state["fail"]:
                raise RuntimeError("token expired and refresh failed")
            return {"Authorization": "Bearer ok"}

        [tool] = mcp_tools(MCPServer("kb-failing", url=f"http://127.0.0.1:{self.port}/mcp", headers=headers, timeout=5),
                           include=["whoami"])
        state["fail"] = True
        text, error = tool.run({}, History("test", ""))
        self.assertTrue(error)
        self.assertNotIn("token expired", text)  # details stay in the log


if __name__ == "__main__":
    unittest.main()

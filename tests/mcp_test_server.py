"""A tiny MCP server for tests/test_mcp.py. Run: python mcp_test_server.py [http PORT]"""

import logging
import sys

from mcp.server.mcpserver import Context, MCPServer

logging.disable(logging.CRITICAL)  # the tests make it fail on purpose: keep the output clean
server = MCPServer("test-kb")
ARTICLES = {"refunds": "Refunds take 5 business days.", "shipping": "Shipping is free over RM100."}


@server.tool()
def search_articles(query: str, limit: int = 3) -> str:
    """Search the help articles. Returns matching article ids and text."""
    hits = [f"{k}: {v}" for k, v in ARTICLES.items() if query.lower() in (k + " " + v).lower()][:limit]
    return "\n".join(hits) or "No articles match."


@server.tool(name="get.article")
def get_article(article_id: str) -> str:
    """Get one article by id."""
    if article_id not in ARTICLES:
        raise ValueError("no such article")
    return ARTICLES[article_id]


@server.tool()
def whoami(ctx: Context) -> str:
    """The Authorization header this call came with (HTTP only)."""
    request = ctx.request_context.request
    return request.headers.get("authorization", "none") if request is not None else "stdio"


@server.tool()
def big() -> str:
    """Returns a long text."""
    return "x" * 5000


if __name__ == "__main__":
    if sys.argv[1:2] == ["http"]:
        server.run(transport="streamable-http", host="127.0.0.1", port=int(sys.argv[2]))
    else:
        server.run()

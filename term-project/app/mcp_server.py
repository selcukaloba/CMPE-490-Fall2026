"""Exposes the same five tools to any MCP client over stdio: python -m app.mcp_server"""
try:
    from mcp.server import MCPServer                       # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer    # mcp 1.x

from app.tools import TOOLS

server = MCPServer("log-analysis")
for tool in TOOLS:
    server.tool()(tool)

if __name__ == "__main__":
    server.run()

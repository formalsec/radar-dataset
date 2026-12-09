"""Tool rules used by both languages: methods that invoke a tool or call an MCP tool."""

from ..terms import TOOLS


TOOL_INVOKE_METHODS = set(TOOLS["invoke_methods"])  # patterns/terms/tools.toml
MCP_CALL_TOOL_METHODS = set(TOOLS["mcp_call_tool_methods"])  # patterns/terms/tools.toml

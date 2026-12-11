"""
Identity headers that `BasePersona.get_mcp_settings()` adds to every HTTP MCP
server, so that a tool call can be traced back to the calling persona.

Kept in a dependency-free module so that `base_persona` can import them without
requiring `fastmcp` (only needed by `client_routing`).
"""

CHAT_ID_HEADER = "X-Jupyter-Chat-Id"
PERSONA_ID_HEADER = "X-JupyterAI-Persona-Id"

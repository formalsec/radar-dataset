"""Which JS packages/exports create agents; shared by agents.py and syntax.py."""

from ..terms import AGENTS


UNDICI_AGENT_OPTION_KEYS = set(AGENTS["javascript"]["undici_agent_option_keys"])  # patterns/terms/agents.toml
AGENT_EXPORTS = {fw: set(names) for fw, names in AGENTS["javascript"]["agent_exports"].items()}  # patterns/terms/agents.toml

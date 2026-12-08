from agents import Agent, Runner, function_tool
from qdrant_client import QdrantClient

qdrant = QdrantClient(url="http://localhost:6333")


@function_tool
def lookup(query: str) -> str:
    """Vector lookup."""
    hits = qdrant.query_points(collection_name="kb", query=[0.1, 0.2], limit=3)
    return str(hits)


@function_tool
def remember(text: str) -> str:
    """Write to memory."""
    qdrant.upsert(collection_name="kb", points=[])
    return "ok"


triage = Agent(name="Triage", instructions="Route the question.")
support = Agent(name="Support", instructions="Answer using the kb.", tools=[lookup, remember])
triage_with_handoff = Agent(name="Router", instructions="Hand off.", handoffs=[support])

if __name__ == "__main__":
    print(Runner.run_sync(triage_with_handoff, "hi").final_output)

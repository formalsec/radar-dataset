"""Nothing here should be detected: look-alike names from unrelated code."""
from dataclasses import dataclass


@dataclass
class Agent:
    name: str


def tool(fn):
    return fn


@tool
def jump():
    return "jump"


cache = {}
cache.get("key")
players = [Agent("a"), Agent("b")]
# Chroma(collection_name="docs")  <- in a comment, must not count
doc = "vectordb.similarity_search(query)"  # in a string, must not count

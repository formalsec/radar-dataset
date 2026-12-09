"""`.compile()` is an agent graph only on a LangGraph graph. Each graph below
is one agent; every other `.compile(` is not."""
import re

import jq
import torch
from langgraph.graph import StateGraph, MessagesState
from sqlalchemy.schema import CreateTable

# a graph variable, compiled later: one agent
workflow = StateGraph(MessagesState)
workflow.add_node("agent", lambda s: s)
app = workflow.compile()


def build(builder):
    # a builder handed in: `.add_node(` makes it a graph
    builder.add_node("tools", lambda s: s)
    return builder.compile()


class Planner:
    def __init__(self):
        self.workflow = StateGraph(MessagesState)
        self.app = self.workflow.compile()


# a builder chain: one agent (its StateGraph(...) call)
chain = StateGraph(MessagesState).add_node("x", lambda s: s).compile()

# none of these are agents
model = torch.compile(torch.nn.Linear(2, 2))
pattern = re.compile(r"\d+")
first = re.compile(r"\w+").match("abc")
program = jq.compile(".a")
ddl = str(CreateTable(None).compile())


# a graph built elsewhere (another method or module) and compiled here: the
# file imports LangGraph and the receiver is a variable, so one agent each
class Orchestrator:
    def __init__(self, setup):
        self.pipeline = setup.setup_graph()
        self.graph = self.pipeline.compile()


# a class's own compile() method: not an agent (its builder is one, below)
class Wrapper:
    def __init__(self):
        self.compile()

    def compile(self):
        inner = StateGraph(MessagesState)
        self.graph = inner.compile()


# compiled and then configured: one agent (the inner `.compile()`)
configured = workflow.compile().with_config({"run_name": "x"})

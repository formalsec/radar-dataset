"""A prebuilt graph from another LangGraph package: one agent."""
from langgraph_supervisor import create_supervisor

workflow = create_supervisor([], model=None)
supervisor = workflow.compile()

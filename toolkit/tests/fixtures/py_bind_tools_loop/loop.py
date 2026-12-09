"""Hand-rolled LangChain loop: bind_tools with no framework agent anywhere
in the repo, so it is still a custom agent."""
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools([add])


def run(question):
    messages = [HumanMessage(question)]
    while True:
        reply = llm_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            messages.append(ToolMessage(str(add.invoke(call["args"])), tool_call_id=call["id"]))

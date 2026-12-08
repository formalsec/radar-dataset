from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from app.store import vectordb

retriever = vectordb.as_retriever(search_kwargs={"k": 4})


@tool
def search_docs(query: str) -> str:
    """Search the knowledge base."""
    docs = retriever.invoke(query)
    return "\n".join(d.page_content for d in docs)


@tool
def similar(query: str) -> str:
    """Raw similarity search."""
    return str(vectordb.similarity_search(query, k=2))


llm = ChatOpenAI(model="gpt-4o")
model_with_tools = llm.bind_tools([search_docs, similar])
agent = create_tool_calling_agent(llm, [search_docs, similar], prompt=None)
executor = AgentExecutor(agent=agent, tools=[search_docs, similar])

if __name__ == "__main__":
    print(search_docs.invoke({"query": "hello"}))
    executor.invoke({"input": "What is in the docs?"})

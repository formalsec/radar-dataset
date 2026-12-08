from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool, QueryEngineTool

documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()
retriever = index.as_retriever(similarity_top_k=3)


def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


multiply_tool = FunctionTool.from_defaults(fn=multiply)
docs_tool = QueryEngineTool.from_defaults(query_engine=query_engine, name="docs")

agent = ReActAgent.from_tools([multiply_tool, docs_tool], verbose=True)

if __name__ == "__main__":
    print(query_engine.query("summary?"))
    print(retriever.retrieve("details"))
    index.insert(documents[0])
    agent.chat("What is 3 * 4?")

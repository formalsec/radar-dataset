from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()
vectordb = Chroma(collection_name="docs", embedding_function=embeddings, persist_directory="./db")


def ingest(docs):
    vectordb.add_documents(docs)

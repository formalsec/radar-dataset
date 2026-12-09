"""A store handed to an agent's constructor is linked to that agent."""
from crewai import Agent
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

kb = FAISS.from_texts(["policy one", "policy two"], OpenAIEmbeddings())
unused = FAISS.from_texts(["never read"], OpenAIEmbeddings())

support = Agent(role="support", goal="answer", backstory="helpful", memory=kb)
writer = Agent(role="writer", goal="write", backstory="concise")

docs = kb.similarity_search("refund", k=2)

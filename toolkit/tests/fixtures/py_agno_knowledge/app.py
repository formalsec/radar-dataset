"""Agno RAG: a vector db from agno.vectordb is a store; a knowledge base
wrapping it is a handle on that store, so the agent given the knowledge base
is linked to the store, and loading / searching it is a write / a read."""
from agno.agent import Agent
from agno.knowledge.pdf_url import PDFUrlKnowledgeBase
from agno.knowledge import Knowledge
from agno.vectordb.lancedb import LanceDb
from agno.vectordb.pgvector import PgVector

db = LanceDb(table_name="recipes", uri="tmp/lancedb")
recipes = PDFUrlKnowledgeBase(urls=["https://example.com/recipes.pdf"], vector_db=db)
recipes.load(recreate=False)

chef = Agent(name="chef", knowledge=recipes, search_knowledge=True)
hits = recipes.search("thai curry")

# the store created inline, inside the knowledge base given to the agent
support = Agent(name="support", knowledge=Knowledge(vector_db=PgVector(table_name="faq", db_url="postgresql://x")))


class Assistant:
    def __init__(self):
        self.kb = Knowledge(vector_db=LanceDb(table_name="notes", uri="tmp/notes"))
        self.agent = Agent(name="assistant", knowledge=self.kb)

    def remember(self, text):
        self.kb.add_content(text_content=text)


# not a store: a knowledge base with no vector db, and an agent without one
plain = Knowledge()
writer = Agent(name="writer", knowledge=plain)

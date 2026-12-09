import chromadb
from crewai import Agent, Crew, Process, Task
from crewai.tools import tool

client = chromadb.PersistentClient(path="./chroma")
collection = client.get_or_create_collection("notes")


@tool("Save note")
def save_note(text: str) -> str:
    """Store a note."""
    collection.add(documents=[text], ids=[str(hash(text))])
    return "saved"


@tool("Find notes")
def find_notes(query: str) -> str:
    """Look notes up."""
    return str(collection.query(query_texts=[query], n_results=3))


researcher = Agent(role="Researcher", goal="Find facts", backstory="...", tools=[find_notes])
writer = Agent(role="Writer", goal="Write notes", backstory="...", tools=[save_note])

crew = Crew(
    agents=[researcher, writer],
    tasks=[Task(description="research", agent=researcher, expected_output="facts")],
    process=Process.sequential,
)

if __name__ == "__main__":
    crew.kickoff()

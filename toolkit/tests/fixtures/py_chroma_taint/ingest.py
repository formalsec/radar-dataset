"""Store handles and the one-hop write check on a raw Chroma client."""
import chromadb
import requests

client = chromadb.PersistentClient(path="./db")
# a handle on the same store: writes/reads on it belong to `client`
collection = client.get_or_create_collection("docs")


def ingest_url(url):
    page = requests.get(url)
    # fetched content written as-is -> flagged
    collection.add(documents=[page.text], ids=[url])


def ingest_checked(url):
    response = requests.get(url)
    text = sanitize(response.text)
    # passed through a checking function just above -> not flagged
    collection.add(documents=[text], ids=[url])


def ingest_commented(url):
    page = requests.get(url)
    # TODO: sanitize this before storing -- a comment is not a sanitizer
    collection.add(documents=[page.text], ids=[url])


def ingest_static():
    collection.add(documents=["hello world"], ids=["a"])


def search(question):
    results = collection.query(query_texts=[question], n_results=3)
    # `results` came from a read, not a handle: this is NOT a store write
    results.update({"source": "chroma"})
    return results


def sanitize(text):
    return text.strip()

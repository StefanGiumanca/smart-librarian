import json
import os

import chromadb
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="book_summaries")


def load_books() -> list[dict]:
    with open("data/book_summaries.json", "r", encoding="utf-8") as file:
        return json.load(file)


def get_embedding(text: str) -> list[float]:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def index_books() -> None:
    books = load_books()

    if collection.count() > 0:
        print("Books are already indexed.")
        return

    for index, book in enumerate(books):
        embedding = get_embedding(book["summary"])

        collection.add(
            ids=[str(index)],
            documents=[book["summary"]],
            metadatas=[{"title": book["title"]}],
            embeddings=[embedding]
        )

    print("Books indexed successfully.")


def retrieve_books(query: str, n_results: int = 3) -> dict:
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    return results

def build_context(results: dict) -> str:
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_parts = []

    for document, metadata in zip(documents, metadatas):
        title = metadata["title"]
        context_parts.append(f"Title: {title}\nSummary: {document}")

    return "\n\n".join(context_parts)
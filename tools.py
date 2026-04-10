import json


with open("data/book_summaries.json", "r", encoding="utf-8") as file:
    books = json.load(file)


book_summaries_dict = {
    book["title"]: book["summary"]
    for book in books
}


def get_summary_by_title(title: str) -> str:
    return book_summaries_dict.get(title, "Summary not found for this title.")
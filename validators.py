import re


def is_meaningful_book_request(text: str) -> bool:
    cleaned_text = text.strip()

    if not cleaned_text:
        return False

    letters_only = re.findall(r"[A-Za-zĂÂÎȘȚăâîșț]", cleaned_text)
    if len(letters_only) < 3:
        return False

    words = re.findall(r"[A-Za-zĂÂÎȘȚăâîșț0-9]+", cleaned_text)
    if len(words) < 2:
        return False

    if not re.search(r"[A-Za-zĂÂÎȘȚăâîșț]", cleaned_text):
        return False

    symbol_count = len(re.findall(r"[^A-Za-zĂÂÎȘȚăâîșț0-9\s]", cleaned_text))
    if symbol_count > len(cleaned_text) * 0.4:
        return False

    long_words = [word for word in words if len(word) >= 3]
    if len(long_words) == 0:
        return False

    return True
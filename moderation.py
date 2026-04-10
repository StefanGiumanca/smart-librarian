OFFENSIVE_WORDS = {
    "idiot",
    "prost",
    "proasta",
    "prosti",
    "nesimtit",
    "nesimtita",
    "dracu",
    "naiba",
    "stupid",
    "moron",
    "idiotic"
    "retardat"
    "cretin"
}


def contains_offensive_language(text: str) -> bool:
    normalized_words = text.lower().replace(",", " ").replace(".", " ").split()
    return any(word in OFFENSIVE_WORDS for word in normalized_words)
"""
Fetch and clean books from Project Gutenberg.

Project Gutenberg hosts 70,000+ public domain books as plain text files.
Each text file has a standard header/footer we need to strip, and we split
the body into chapters for downstream processing.
"""

import re
import requests


GUTENBERG_MIRROR = "https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
GUTENBERG_FALLBACK = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"

CURATED_BOOKS = {
    1342: ("Pride and Prejudice", "Jane Austen"),
    2701: ("Moby Dick", "Herman Melville"),
    84: ("Frankenstein", "Mary Shelley"),
    1661: ("The Adventures of Sherlock Holmes", "Arthur Conan Doyle"),
    11: ("Alice's Adventures in Wonderland", "Lewis Carroll"),
    1080: ("A Modest Proposal", "Jonathan Swift"),
    98: ("A Tale of Two Cities", "Charles Dickens"),
    1260: ("Jane Eyre", "Charlotte Brontë"),
    174: ("The Picture of Dorian Gray", "Oscar Wilde"),
    345: ("Dracula", "Bram Stoker"),
}


def fetch_book(book_id: int) -> str:
    """Download raw text of a book from Project Gutenberg by ID."""
    url = GUTENBERG_MIRROR.format(book_id=book_id)
    resp = requests.get(url, timeout=30)

    if resp.status_code != 200:
        url = GUTENBERG_FALLBACK.format(book_id=book_id)
        resp = requests.get(url, timeout=30)

    resp.raise_for_status()
    return resp.text


def strip_gutenberg_boilerplate(raw_text: str) -> str:
    """
    Remove the Project Gutenberg header and footer.

    Gutenberg texts use marker lines like:
      *** START OF THE PROJECT GUTENBERG EBOOK <TITLE> ***
      *** END OF THE PROJECT GUTENBERG EBOOK <TITLE> ***
    """
    start_markers = [
        r"\*\*\* START OF (THE|THIS) PROJECT GUTENBERG EBOOK",
        r"\*\*\*START OF (THE|THIS) PROJECT GUTENBERG EBOOK",
    ]
    end_markers = [
        r"\*\*\* END OF (THE|THIS) PROJECT GUTENBERG EBOOK",
        r"\*\*\*END OF (THE|THIS) PROJECT GUTENBERG EBOOK",
        r"End of (the )?Project Gutenberg",
    ]

    text = raw_text

    for pattern in start_markers:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            text = text[match.end():]
            break

    for pattern in end_markers:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            text = text[:match.start()]
            break

    return text.strip()


def split_into_chapters(text: str) -> list[dict]:
    """
    Split book text into chapters using common heading patterns.

    Returns a list of dicts: [{"title": "Chapter I", "text": "..."}, ...]
    If no chapter headings are found, returns the whole text as a single chapter.
    """
    heading_pattern = re.compile(
        r"^(?:"
        r"CHAPTER\s+[IVXLCDM]+\.?"
        r"|CHAPTER\s+\d+\.?"
        r"|Chapter\s+[IVXLCDM]+\.?"
        r"|Chapter\s+\d+\.?"
        r"|BOOK\s+[IVXLCDM]+\.?"
        r"|PART\s+[IVXLCDM]+\.?"
        r"|[IVXLCDM]+\."
        r")\s*$",
        re.MULTILINE,
    )

    matches = list(heading_pattern.finditer(text))

    if not matches:
        return [{"title": "Full Text", "text": text}]

    chapters = []

    # Text before the first chapter heading
    preface_text = text[: matches[0].start()].strip()
    if preface_text and len(preface_text.split()) > 50:
        chapters.append({"title": "Preface", "text": preface_text})

    for i, match in enumerate(matches):
        title = match.group().strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if len(body.split()) > 50:
            chapters.append({"title": title, "text": body})

    if not chapters:
        chapters = [{"title": "Full Text", "text": text}]

    return chapters


def get_book(book_id: int) -> dict:
    """
    High-level function: fetch, clean, and split a Gutenberg book.

    Returns:
        {
            "id": int,
            "title": str,
            "author": str,
            "full_text": str,
            "chapters": [{"title": str, "text": str}, ...]
        }
    """
    raw = fetch_book(book_id)
    clean = strip_gutenberg_boilerplate(raw)
    chapters = split_into_chapters(clean)

    title, author = CURATED_BOOKS.get(book_id, (f"Book #{book_id}", "Unknown"))

    return {
        "id": book_id,
        "title": title,
        "author": author,
        "full_text": clean,
        "chapters": chapters,
    }

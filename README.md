# Book NLP Analyzer

An NLP-powered tool that analyzes books from Project Gutenberg. It generates abstractive summaries, extracts character relationship networks as interactive graphs, and compares writing styles across authors.

## Features

- **Book Fetching** — Pull any public domain book from Project Gutenberg by ID
- **Abstractive Summarization** — Chapter-by-chapter and overall summaries using BART
- **Character Networks** — NER-based character extraction with interactive relationship graphs
- **Style Analysis** — Readability scores, vocabulary richness, POS distributions, and cross-author comparison

## Setup

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download the spaCy English model
python -m spacy download en_core_web_sm
```

## Running

```bash
streamlit run app.py
```

The first run will download the BART summarization model (~1.6GB). Subsequent runs use the cached model.

## Usage

1. Enter a Project Gutenberg book ID in the sidebar (e.g., 1342 for *Pride and Prejudice*)
2. Click "Fetch Book" to download and process the text
3. Navigate between tabs:
   - **Summary** — View chapter and overall summaries
   - **Characters** — Explore the interactive character relationship graph
   - **Style** — Examine writing metrics and compare across books

## Example Book IDs

| ID | Title | Author |
|----|-------|--------|
| 1342 | Pride and Prejudice | Jane Austen |
| 2701 | Moby Dick | Herman Melville |
| 84 | Frankenstein | Mary Shelley |
| 1661 | Sherlock Holmes | Arthur Conan Doyle |
| 11 | Alice in Wonderland | Lewis Carroll |
| 1080 | A Modest Proposal | Jonathan Swift |
| 98 | A Tale of Two Cities | Charles Dickens |

## Architecture

```
book-nlp/
├── app.py              # Streamlit entry point
├── requirements.txt    # Dependencies
├── README.md
└── src/
    ├── gutenberg.py    # Book fetching and cleaning
    ├── summarizer.py   # BART-based abstractive summarization
    ├── characters.py   # Character extraction and network building
    ├── style.py        # Writing style metrics
    └── visualize.py    # PyVis graph rendering
```

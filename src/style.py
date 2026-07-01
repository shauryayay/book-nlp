"""
Writing style analysis metrics.

Computes quantitative style features for a text:
- Average sentence length (words per sentence)
- Vocabulary richness (type-token ratio on a sample)
- Flesch-Kincaid readability grade level
- Part-of-speech distribution (nouns, verbs, adjectives, adverbs)
- Dialogue ratio (percentage of text inside quotation marks)
- Top distinctive words (high TF-IDF relative to a baseline)
"""

import re
from collections import Counter

import spacy
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer


_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def average_sentence_length(text: str) -> float:
    """Mean number of words per sentence."""
    nlp = _get_nlp()
    doc = nlp(text[:100000])  # Cap for performance
    sentences = list(doc.sents)
    if not sentences:
        return 0.0
    lengths = [len([t for t in sent if not t.is_punct]) for sent in sentences]
    return sum(lengths) / len(lengths)


def vocabulary_richness(text: str, sample_size: int = 10000) -> float:
    """
    Type-token ratio (TTR) on a fixed-size word sample.

    TTR = unique words / total words. A higher ratio means more diverse vocabulary.
    We sample a fixed window to make comparisons fair across different-length texts.
    """
    words = re.findall(r"\b[a-z]+\b", text.lower())
    sample = words[:sample_size]
    if not sample:
        return 0.0
    return len(set(sample)) / len(sample)


def readability_score(text: str) -> dict:
    """
    Compute multiple readability metrics.

    Returns dict with:
    - flesch_kincaid_grade: US school grade level needed to understand the text
    - flesch_reading_ease: 0-100 score (higher = easier to read)
    - gunning_fog: Gunning Fog index (years of education needed)
    """
    sample = text[:50000]
    return {
        "flesch_kincaid_grade": textstat.flesch_kincaid_grade(sample),
        "flesch_reading_ease": textstat.flesch_reading_ease(sample),
        "gunning_fog": textstat.gunning_fog(sample),
    }


def pos_distribution(text: str) -> dict[str, float]:
    """
    Percentage distribution of major POS categories.

    Returns percentages for nouns, verbs, adjectives, adverbs, and other.
    """
    nlp = _get_nlp()
    doc = nlp(text[:100000])

    pos_map = {
        "NOUN": "nouns",
        "PROPN": "nouns",
        "VERB": "verbs",
        "AUX": "verbs",
        "ADJ": "adjectives",
        "ADV": "adverbs",
    }

    counts = Counter()
    total = 0
    for token in doc:
        if token.is_punct or token.is_space:
            continue
        category = pos_map.get(token.pos_, "other")
        counts[category] += 1
        total += 1

    if total == 0:
        return {}

    return {cat: round(count / total * 100, 1) for cat, count in counts.items()}


def dialogue_ratio(text: str) -> float:
    """
    Percentage of text that appears inside quotation marks (dialogue).

    Handles both straight quotes ("...") and curly quotes (\u201c...\u201d).
    """
    dialogue_patterns = [
        r'"[^"]*"',
        r'\u201c[^\u201d]*\u201d',
    ]

    dialogue_chars = 0
    for pattern in dialogue_patterns:
        matches = re.findall(pattern, text)
        dialogue_chars += sum(len(m) for m in matches)

    total_chars = len(text)
    if total_chars == 0:
        return 0.0
    return round(dialogue_chars / total_chars * 100, 1)


def top_distinctive_words(texts: list[str], labels: list[str], top_n: int = 20) -> dict[str, list[tuple[str, float]]]:
    """
    Find the most distinctive words for each text using TF-IDF.

    Compares each text against all others to find words that are
    uniquely important to that text.

    Args:
        texts: List of full text strings
        labels: Labels for each text (e.g., book titles)
        top_n: Number of top words to return per text

    Returns:
        {label: [(word, tfidf_score), ...]}
    """
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        token_pattern=r"\b[a-z]{3,}\b",
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    results = {}
    for i, label in enumerate(labels):
        scores = tfidf_matrix[i].toarray().flatten()
        top_indices = scores.argsort()[-top_n:][::-1]
        results[label] = [
            (feature_names[idx], round(scores[idx], 4))
            for idx in top_indices
            if scores[idx] > 0
        ]

    return results


def analyze_style(text: str) -> dict:
    """
    Compute all style metrics for a single text.

    Returns a dict with all computed metrics.
    """
    return {
        "avg_sentence_length": round(average_sentence_length(text), 1),
        "vocabulary_richness": round(vocabulary_richness(text), 4),
        "readability": readability_score(text),
        "pos_distribution": pos_distribution(text),
        "dialogue_ratio": dialogue_ratio(text),
    }

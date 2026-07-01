"""
Character extraction and relationship network building.

Uses spaCy's Named Entity Recognition to find PERSON entities in the text,
then builds a co-occurrence graph: two characters are connected if they appear
in the same paragraph (window). Edge weight = co-occurrence count.

Includes simple co-reference resolution: "Elizabeth" and "Elizabeth Bennet"
are merged into one node using longest-match grouping.
"""

import re
from collections import Counter, defaultdict
from itertools import combinations

import networkx as nx
import spacy


_nlp = None


def _get_nlp():
    """Lazy-load the spaCy model."""
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def extract_character_mentions(text: str) -> list[list[str]]:
    """
    Extract PERSON entities from each paragraph of the text.

    Returns a list of paragraphs, each containing a list of character names
    mentioned in that paragraph.
    """
    nlp = _get_nlp()
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 20]

    paragraph_characters = []
    for para in paragraphs:
        doc = nlp(para)
        names = [
            ent.text.strip()
            for ent in doc.ents
            if ent.label_ == "PERSON" and len(ent.text.strip()) > 1
        ]
        if names:
            paragraph_characters.append(names)

    return paragraph_characters


def _normalize_name(name: str) -> str:
    """Remove titles and normalize whitespace."""
    titles = r"^(Mr\.?|Mrs\.?|Miss|Ms\.?|Dr\.?|Sir|Lady|Lord|Captain|Cap'n)\s+"
    cleaned = re.sub(titles, "", name).strip()
    return " ".join(cleaned.split())


def resolve_coreferences(all_names: list[str]) -> dict[str, str]:
    """
    Build a mapping from name variants to a canonical name.

    Heuristic: if "Elizabeth" appears and "Elizabeth Bennet" also appears,
    map "Elizabeth" -> "Elizabeth Bennet" (prefer the longer, more specific form).
    """
    name_counts = Counter(all_names)
    normalized = {}
    for name in name_counts:
        normalized[name] = _normalize_name(name)

    unique_names = sorted(set(normalized.values()), key=lambda n: -len(n))

    canonical_map = {}
    for name in unique_names:
        matched = False
        for existing in canonical_map.values():
            if name in existing or existing in name:
                canonical_map[name] = existing if len(existing) >= len(name) else name
                matched = True
                break
            name_parts = name.split()
            existing_parts = existing.split()
            if any(p in existing_parts for p in name_parts if len(p) > 2):
                longer = existing if len(existing) >= len(name) else name
                canonical_map[name] = longer
                matched = True
                break
        if not matched:
            canonical_map[name] = name

    final_map = {}
    for original, norm in normalized.items():
        final_map[original] = canonical_map.get(norm, norm)

    return final_map


def build_character_network(
    text: str, min_mentions: int = 3, top_n: int = 30
) -> tuple[nx.Graph, dict[str, int]]:
    """
    Build a character co-occurrence network from book text.

    Args:
        text: Full book text
        min_mentions: Minimum mentions for a character to be included
        top_n: Maximum number of characters to include

    Returns:
        (graph, mention_counts) where graph is a networkx Graph with weighted
        edges, and mention_counts maps character -> total mentions.
    """
    paragraph_chars = extract_character_mentions(text)

    all_names = [name for para in paragraph_chars for name in para]
    coref_map = resolve_coreferences(all_names)

    resolved_paragraphs = []
    for para_names in paragraph_chars:
        resolved = [coref_map.get(name, name) for name in para_names]
        resolved_paragraphs.append(resolved)

    mention_counts = Counter(
        name for para in resolved_paragraphs for name in para
    )

    top_characters = {
        name
        for name, count in mention_counts.most_common(top_n)
        if count >= min_mentions
    }

    co_occurrence = defaultdict(int)
    for para_names in resolved_paragraphs:
        chars_in_para = set(para_names) & top_characters
        for char_a, char_b in combinations(sorted(chars_in_para), 2):
            co_occurrence[(char_a, char_b)] += 1

    G = nx.Graph()
    for char in top_characters:
        G.add_node(char, mentions=mention_counts[char])

    for (char_a, char_b), weight in co_occurrence.items():
        if weight >= 2:
            G.add_edge(char_a, char_b, weight=weight)

    isolated = list(nx.isolates(G))
    G.remove_nodes_from(isolated)

    filtered_counts = {
        char: mention_counts[char] for char in G.nodes()
    }

    return G, filtered_counts

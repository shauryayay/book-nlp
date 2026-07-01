"""
Book NLP Analyzer — Streamlit Application

Interactive tool for analyzing books from Project Gutenberg:
- Abstractive summarization (BART)
- Character relationship networks (spaCy NER + PyVis)
- Writing style analysis and cross-author comparison
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

from src.gutenberg import get_book, CURATED_BOOKS
from src.summarizer import summarize_book
from src.characters import build_character_network
from src.style import analyze_style, top_distinctive_words
from src.visualize import create_character_graph_html


st.set_page_config(
    page_title="Book NLP Analyzer",
    page_icon="\U0001f4da",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    "<style>"
    ".block-container { padding-top: 2rem; }"
    ".stTabs [data-baseweb=\"tab-list\"] { gap: 2rem; }"
    ".stTabs [data-baseweb=\"tab\"] { font-size: 1.1rem; }"
    "</style>",
    unsafe_allow_html=True,
)


def main():
    st.title("\U0001f4da Book NLP Analyzer")
    st.caption("Fetch public domain books from Project Gutenberg and analyze them with NLP")

    with st.sidebar:
        st.header("Select a Book")

        input_method = st.radio(
            "How to choose a book:",
            ["Pick from list", "Enter book ID"],
        )

        if input_method == "Pick from list":
            options = {
                f"{title} \u2014 {author}": book_id
                for book_id, (title, author) in CURATED_BOOKS.items()
            }
            selection = st.selectbox("Choose a book:", list(options.keys()))
            book_id = options[selection]
        else:
            book_id = st.number_input(
                "Gutenberg Book ID:",
                min_value=1,
                value=1342,
                help="Find IDs at gutenberg.org",
            )

        fetch_clicked = st.button("\U0001f50d Fetch & Analyze", type="primary", use_container_width=True)

        st.divider()
        st.header("Compare Styles")
        compare_ids = st.multiselect(
            "Add books for style comparison:",
            options=list(CURATED_BOOKS.keys()),
            format_func=lambda x: f"{CURATED_BOOKS[x][0]}",
            max_selections=4,
        )

    if fetch_clicked:
        _process_book(book_id)

    if "book_data" in st.session_state:
        _render_tabs(compare_ids)
    else:
        st.info("Select a book and click **Fetch & Analyze** to get started.")


@st.cache_data(show_spinner=False)
def _fetch_book_cached(book_id: int) -> dict:
    return get_book(book_id)


@st.cache_data(show_spinner=False)
def _summarize_cached(chapters: list[dict]) -> dict:
    chapter_tuples = [(ch["title"], ch["text"]) for ch in chapters]
    chapters_for_summary = [{"title": t, "text": txt} for t, txt in chapter_tuples]
    return summarize_book(chapters_for_summary)


@st.cache_data(show_spinner=False)
def _characters_cached(full_text: str):
    import networkx as nx
    G, counts = build_character_network(full_text)
    edges = [(u, v, d["weight"]) for u, v, d in G.edges(data=True)]
    nodes = list(G.nodes())
    return nodes, edges, counts


@st.cache_data(show_spinner=False)
def _style_cached(full_text: str) -> dict:
    return analyze_style(full_text)


def _process_book(book_id: int):
    with st.spinner("Fetching book from Project Gutenberg..."):
        try:
            book_data = _fetch_book_cached(book_id)
        except Exception as e:
            st.error(f"Failed to fetch book: {e}")
            return

    st.session_state["book_data"] = book_data
    st.success(
        f"Loaded **{book_data['title']}** by {book_data['author']} "
        f"({len(book_data['chapters'])} chapters, "
        f"{len(book_data['full_text'].split()):,} words)"
    )


def _render_tabs(compare_ids: list[int]):
    book = st.session_state["book_data"]
    tab_summary, tab_characters, tab_style = st.tabs(
        ["\U0001f4dd Summary", "\U0001f578\ufe0f Characters", "\U0001f4ca Style Analysis"]
    )

    with tab_summary:
        _render_summary_tab(book)

    with tab_characters:
        _render_characters_tab(book)

    with tab_style:
        _render_style_tab(book, compare_ids)


def _render_summary_tab(book: dict):
    st.header(f"Summary: {book['title']}")

    if "summaries" not in st.session_state or st.session_state.get("summary_book_id") != book["id"]:
        if st.button("Generate Summary", key="gen_summary", type="primary"):
            progress_bar = st.progress(0, text="Summarizing chapters...")
            total = len(book["chapters"])

            def update_progress(current, total_chapters):
                progress_bar.progress(
                    current / total_chapters,
                    text=f"Summarizing chapter {current}/{total_chapters}...",
                )

            summaries = summarize_book(book["chapters"], progress_callback=update_progress)
            st.session_state["summaries"] = summaries
            st.session_state["summary_book_id"] = book["id"]
            progress_bar.empty()
            st.rerun()
        else:
            st.info(
                "Click **Generate Summary** to create an abstractive summary. "
                "This may take several minutes on CPU."
            )
            return

    summaries = st.session_state["summaries"]

    st.subheader("Overall Summary")
    st.write(summaries["overall_summary"])

    st.subheader("Chapter Summaries")
    for ch_summary in summaries["chapter_summaries"]:
        with st.expander(ch_summary["title"]):
            st.write(ch_summary["summary"])


def _render_characters_tab(book: dict):
    st.header(f"Character Network: {book['title']}")

    with st.spinner("Extracting characters and building network..."):
        nodes, edges, mention_counts = _characters_cached(book["full_text"])

    if not nodes:
        st.warning("No significant character relationships found in this text.")
        return

    import networkx as nx
    G = nx.Graph()
    for node in nodes:
        G.add_node(node, mentions=mention_counts.get(node, 0))
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    col1, col2 = st.columns([3, 1])

    with col1:
        html = create_character_graph_html(G, mention_counts)
        components.html(html, height=620, scrolling=False)

    with col2:
        st.subheader("Top Characters")
        sorted_chars = sorted(mention_counts.items(), key=lambda x: -x[1])
        df = pd.DataFrame(sorted_chars, columns=["Character", "Mentions"])
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Network Statistics")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Characters", len(G.nodes()))
    col_b.metric("Relationships", len(G.edges()))
    col_c.metric("Density", f"{nx.density(G):.3f}")
    if len(G.nodes()) > 0:
        most_connected = max(G.nodes(), key=lambda n: G.degree(n))
        col_d.metric("Most Connected", most_connected)


def _render_style_tab(book: dict, compare_ids: list[int]):
    st.header(f"Style Analysis: {book['title']}")

    with st.spinner("Analyzing writing style..."):
        style = _style_cached(book["full_text"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Sentence Length", f"{style['avg_sentence_length']} words")
    col2.metric("Vocabulary Richness (TTR)", f"{style['vocabulary_richness']:.3f}")
    col3.metric("Dialogue Ratio", f"{style['dialogue_ratio']}%")

    st.subheader("Readability Scores")
    read = style["readability"]
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Flesch-Kincaid Grade", f"{read['flesch_kincaid_grade']:.1f}")
    col_b.metric("Flesch Reading Ease", f"{read['flesch_reading_ease']:.1f}")
    col_c.metric("Gunning Fog Index", f"{read['gunning_fog']:.1f}")

    st.subheader("Part-of-Speech Distribution")
    pos = style["pos_distribution"]
    if pos:
        pos_df = pd.DataFrame(
            {"Category": list(pos.keys()), "Percentage": list(pos.values())}
        )
        st.bar_chart(pos_df.set_index("Category"))

    if compare_ids:
        st.divider()
        st.subheader("Cross-Author Comparison")
        _render_comparison(book, compare_ids)


def _render_comparison(current_book: dict, compare_ids: list[int]):
    all_books = [current_book]
    all_styles = [_style_cached(current_book["full_text"])]
    labels = [current_book["title"]]

    for bid in compare_ids:
        if bid == current_book["id"]:
            continue
        with st.spinner(f"Fetching book {bid}..."):
            try:
                b = _fetch_book_cached(bid)
                s = _style_cached(b["full_text"])
                all_books.append(b)
                all_styles.append(s)
                labels.append(b["title"])
            except Exception as e:
                st.warning(f"Could not fetch book {bid}: {e}")

    if len(all_styles) < 2:
        st.info("Add at least one other book to compare.")
        return

    comparison_data = {
        "Book": labels,
        "Avg Sentence Length": [s["avg_sentence_length"] for s in all_styles],
        "Vocabulary Richness": [s["vocabulary_richness"] for s in all_styles],
        "Dialogue %": [s["dialogue_ratio"] for s in all_styles],
        "FK Grade": [s["readability"]["flesch_kincaid_grade"] for s in all_styles],
        "Reading Ease": [s["readability"]["flesch_reading_ease"] for s in all_styles],
    }

    df = pd.DataFrame(comparison_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Sentence Length Comparison")
    chart_df = df[["Book", "Avg Sentence Length"]].set_index("Book")
    st.bar_chart(chart_df)

    st.subheader("Vocabulary Richness Comparison")
    chart_df2 = df[["Book", "Vocabulary Richness"]].set_index("Book")
    st.bar_chart(chart_df2)

    st.subheader("Distinctive Words")
    texts = [b["full_text"] for b in all_books]
    distinctive = top_distinctive_words(texts, labels)
    for label, words in distinctive.items():
        with st.expander(f"Top words for: {label}"):
            word_df = pd.DataFrame(words, columns=["Word", "TF-IDF Score"])
            st.dataframe(word_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

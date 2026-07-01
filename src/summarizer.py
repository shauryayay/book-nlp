"""
Abstractive summarization using facebook/bart-large-cnn.

BART (Bidirectional and Auto-Regressive Transformers) is a seq2seq model
pre-trained as a denoising autoencoder. The bart-large-cnn variant is
fine-tuned on CNN/DailyMail for summarization.

Strategy: Books are too long for a single pass (BART's limit is 1024 tokens).
We use hierarchical summarization:
  1. Split each chapter into ~800-token chunks
  2. Summarize each chunk
  3. Combine chunk summaries into a chapter summary
  4. Combine chapter summaries into an overall book summary
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch


_model = None
_tokenizer = None


def _load_model():
    """Lazy-load the BART model and tokenizer (downloads on first call)."""
    global _model, _tokenizer
    if _model is None:
        model_name = "sshleifer/distilbart-cnn-12-6"
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        _model.eval()
    return _model, _tokenizer


def _chunk_text(text: str, max_words: int = 800) -> list[str]:
    """
    Split text into chunks of roughly max_words words.
    Splits on sentence boundaries (periods followed by space) to avoid
    cutting mid-sentence.
    """
    sentences = text.replace("\n", " ").split(". ")
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        word_count = len(sentence.split())
        if current_length + word_count > max_words and current_chunk:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = [sentence]
            current_length = word_count
        else:
            current_chunk.append(sentence)
            current_length += word_count

    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")

    return chunks


def summarize_text(text: str, max_length: int = 150, min_length: int = 40) -> str:
    """
    Summarize a single chunk of text.
    Input should be under ~1000 words for best results.
    """
    if len(text.split()) < min_length:
        return text

    model, tokenizer = _load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True,
    )

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
        )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary


def summarize_chapter(chapter_text: str, progress_callback=None) -> str:
    """
    Summarize a full chapter using hierarchical chunking.

    1. Split chapter into ~800-word chunks
    2. Summarize each chunk (short summary)
    3. Concatenate chunk summaries and produce a final chapter summary
    """
    chunks = _chunk_text(chapter_text, max_words=800)

    if len(chunks) == 1:
        return summarize_text(chunks[0], max_length=200, min_length=50)

    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        summary = summarize_text(chunk, max_length=130, min_length=30)
        chunk_summaries.append(summary)
        if progress_callback:
            progress_callback(i + 1, len(chunks))

    combined = " ".join(chunk_summaries)
    return summarize_text(combined, max_length=250, min_length=60)


def summarize_book(chapters: list[dict], progress_callback=None) -> dict:
    """
    Summarize an entire book.

    Args:
        chapters: List of {"title": str, "text": str} dicts
        progress_callback: Optional callable(chapter_idx, total_chapters)

    Returns:
        {
            "chapter_summaries": [{"title": str, "summary": str}, ...],
            "overall_summary": str
        }
    """
    chapter_summaries = []

    for i, chapter in enumerate(chapters):
        summary = summarize_chapter(chapter["text"])
        chapter_summaries.append({
            "title": chapter["title"],
            "summary": summary,
        })
        if progress_callback:
            progress_callback(i + 1, len(chapters))

    all_summaries = " ".join(cs["summary"] for cs in chapter_summaries)
    overall = summarize_text(all_summaries, max_length=400, min_length=100)

    return {
        "chapter_summaries": chapter_summaries,
        "overall_summary": overall,
    }

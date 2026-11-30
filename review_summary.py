#!/usr/bin/env python3
"""Per-product review summarization for scraped review data.

Groups review rows by product and produces, per product, a short
summary plus a pros list and a cons list::

    {
      "product": "A Light in the Attic",
      "review_count": 8,
      "avg_rating": 3.6,
      "sentiment": {"positive": 4, "negative": 2, "neutral": 2},
      "summary": "8 reviews, average rating 3.6/5. Overall mixed: ...",
      "pros": ["I loved this book, brilliant and funny ..."],
      "cons": ["Not good at all, boring and disappointing."],
      "source": "fallback"
    }

Two paths, in the spirit of ``llm_extract.py``:

* **With an LLM** (``llm_client`` given, or ``--llm`` with an
  ``OPENAI_API_KEY`` in the environment): the grouped reviews are sent
  to the model with a fixed JSON prompt; the reply is validated and
  coerced, and anything the model missed or got wrong keeps the
  offline value. A model failure never loses the summary -- it just
  degrades to the offline path.
* **Without a key** (the default): an extractive fallback scores each
  review sentence with the offline lexicon classifier from
  ``sentiment.py`` plus a repetition bonus (words that recur across
  the product's reviews mark a theme), then picks the highest-scoring
  positive sentences as pros and the highest-scoring negative ones as
  cons. The summary paragraph is generated from the counts.

This complements ``sentiment.py`` rather than duplicating it: that
module classifies one text at a time and counts labels; this module
aggregates reviews per product and turns them into a readable
summary. The books dataset itself ships no reviews
(books.toscrape.com has none), so ``sample_data/sample_reviews.csv``
is the demo input.

No third-party dependency: the optional OpenAI-compatible client is
reused from ``llm_extract.py`` (stdlib ``urllib`` only). No API key
is ever read from, or written to, this repository -- it comes from
the environment.

Run::

    python review_summary.py --input sample_data/sample_reviews.csv
    python review_summary.py --input reviews.csv --group-column title \\
        --output summaries.json
    python review_summary.py --input reviews.csv --llm --max-pros 5
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sentiment import classify, summarize as summarize_sentiment  # noqa: E402
from llm_extract import OpenAICompatibleClient  # noqa: E402

DEFAULT_TEXT_COLUMN = "review"
DEFAULT_GROUP_COLUMN = "title"
DEFAULT_RATING_COLUMN = "rating"
DEFAULT_MAX_ITEMS = 3

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
_WORD_RE = re.compile(r"[a-z][a-z\-']+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "it", "is", "was", "were", "this", "that", "i", "we", "you",
    "he", "she", "they", "my", "his", "her", "their", "as", "at", "by",
    "from", "not", "so", "very", "really", "just", "all", "be", "are",
    "have", "has", "had", "do", "does", "did", "an", "if", "then",
}

SYSTEM_PROMPT = (
    "Summarize the customer reviews for ONE product below into ONE JSON "
    "object with exactly these fields: summary (string, 2-3 sentences, "
    "mentioning the overall reception), pros (array of short strings, "
    "the most praised points, at most {max_pros}), cons (array of short "
    "strings, the most criticized points, at most {max_cons}). Reply "
    "with JSON only, no explanation."
)


def build_prompt(product, reviews, max_pros=DEFAULT_MAX_ITEMS,
                 max_cons=DEFAULT_MAX_ITEMS):
    """Build the LLM prompt for one product's reviews."""
    lines = "\n".join(f"- {review}" for review in reviews)
    return (
        f"{SYSTEM_PROMPT.format(max_pros=max_pros, max_cons=max_cons)}\n\n"
        f"--- product: {product} ---\n{lines}"
    )


def _extract_json_object(text):
    """Return the first valid JSON object in *text*.

    Tolerates ```json fenced blocks and surrounding prose, and skips
    ``{`` characters that do not start a parseable object.
    """
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    cleaned = re.sub(r"\s+", " ", text).strip()
    start = 0
    while True:
        open_idx = cleaned.find("{", start)
        if open_idx == -1:
            raise ValueError("no JSON object found in model output")
        depth, in_string, escaped = 0, False, False
        for idx in range(open_idx, len(cleaned)):
            char = cleaned[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            else:
                if char == '"':
                    in_string = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(cleaned[open_idx:idx + 1])
                        except json.JSONDecodeError:
                            break
        start = open_idx + 1


def _clean_str_list(value, limit):
    """Coerce *value* to a list of non-empty strings, capped at *limit*."""
    if not isinstance(value, list):
        return None
    items = []
    for item in value:
        if isinstance(item, str):
            item = re.sub(r"\s+", " ", item).strip()
            if item:
                items.append(item)
        if len(items) >= limit:
            break
    return items


# ---------------------------------------------------------------------------
# Offline extractive fallback
# ---------------------------------------------------------------------------


def split_sentences(text):
    """Split review text into sentences, keeping the punctuation."""
    if text is None:
        return []
    return [s.strip() for s in _SENTENCE_RE.findall(str(text)) if s.strip()]


def _theme_words(reviews):
    """Words (beyond stopwords) appearing in at least two reviews.

    Repeated words mark the themes reviewers keep coming back to, so
    sentences containing them score higher as key sentences.
    """
    doc_counts = Counter()
    for review in reviews:
        words = {w for w in _WORD_RE.findall(review.lower())
                 if w not in _STOPWORDS and len(w) > 2}
        doc_counts.update(words)
    return {w for w, n in doc_counts.items() if n >= 2}


def _score_sentence(sentence, theme_words):
    """Score a sentence as a key sentence.

    |sentiment score| measures how strongly opinionated it is; each
    theme word adds 0.5. A sentence with no lexicon words scores 0
    unless it carries a theme.
    """
    result = classify(sentence)
    words = _WORD_RE.findall(sentence.lower())
    theme_hits = sum(1 for w in words if w in theme_words)
    return abs(result["score"]) + 0.5 * theme_hits


def extractive_summary(product, reviews, sentiment_counts, avg_rating,
                       max_pros=DEFAULT_MAX_ITEMS,
                       max_cons=DEFAULT_MAX_ITEMS):
    """Build summary + pros/cons from *reviews* without a model.

    Pros are the highest-scoring positive sentences, cons the
    highest-scoring negative ones; ties keep first-seen order so the
    output is deterministic.
    """
    theme_words = _theme_words(reviews)
    scored = []
    for review in reviews:
        for sentence in split_sentences(review):
            result = classify(sentence)
            if result["label"] == "neutral":
                continue
            scored.append((
                _score_sentence(sentence, theme_words),
                result["label"],
                sentence,
            ))
    # Stable sort: highest score first, first-seen order kept on ties.
    scored.sort(key=lambda item: -item[0])
    pros = [s for _, label, s in scored if label == "positive"][:max_pros]
    cons = [s for _, label, s in scored if label == "negative"][:max_cons]

    total = (sentiment_counts.get("positive", 0)
             + sentiment_counts.get("negative", 0)
             + sentiment_counts.get("neutral", 0))
    positive = sentiment_counts.get("positive", 0)
    negative = sentiment_counts.get("negative", 0)
    if total == 0:
        overall = "no reviews"
    elif positive == total:
        overall = "overwhelmingly positive"
    elif negative == total:
        overall = "overwhelmingly negative"
    elif positive > negative * 2:
        overall = "mostly positive"
    elif negative > positive * 2:
        overall = "mostly negative"
    else:
        overall = "mixed"
    rating_part = (
        f", average rating {avg_rating:.1f}/5" if avg_rating is not None
        else ""
    )
    summary = (
        f"{total} review{'s' if total != 1 else ''}{rating_part}. "
        f"Overall {overall}: {positive} positive, {negative} negative, "
        f"{sentiment_counts.get('neutral', 0)} neutral."
    )
    if pros:
        summary += f" Praised most: {pros[0]}"
    if cons:
        summary += f" Criticized most: {cons[0]}"
    return {"summary": summary, "pros": pros, "cons": cons}


# ---------------------------------------------------------------------------
# Per-product aggregation
# ---------------------------------------------------------------------------


def _avg_rating(ratings):
    values = [r for r in ratings if r is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def _parse_rating(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize_product(product, reviews, ratings=None, llm_client=None,
                      max_pros=DEFAULT_MAX_ITEMS,
                      max_cons=DEFAULT_MAX_ITEMS):
    """Summarize one product's *reviews*.

    Returns ``(summary_dict, meta)`` where ``meta`` is
    ``{"source": ...}``: ``"llm+fallback"`` when the model supplied a
    usable summary, else ``"fallback"`` (with ``"llm_error"`` when a
    model was attempted and failed).
    """
    ratings = ratings or []
    paired = [(r, ratings[i] if i < len(ratings) else None)
              for i, r in enumerate(reviews or [])
              if r and str(r).strip()]
    reviews = [r for r, _ in paired]
    sentiment_counts = summarize_sentiment(
        classify(review) for review in reviews)
    avg_rating = _avg_rating([_parse_rating(r) for _, r in paired])
    offline = extractive_summary(
        product, reviews, sentiment_counts, avg_rating,
        max_pros=max_pros, max_cons=max_cons)
    result = {
        "product": product,
        "review_count": len(reviews),
        "avg_rating": avg_rating,
        "sentiment": sentiment_counts,
        "summary": offline["summary"],
        "pros": offline["pros"],
        "cons": offline["cons"],
    }
    if llm_client is None:
        return result, {"source": "fallback"}
    try:
        if callable(llm_client):
            raw = llm_client(build_prompt(
                product, reviews, max_pros=max_pros, max_cons=max_cons))
        else:
            raise TypeError(
                "llm_client must be callable (or pass --llm for the "
                "built-in OpenAI-compatible client)")
        llm_obj = _extract_json_object(raw)
        if not isinstance(llm_obj, dict):
            raise ValueError("model output is not a JSON object")
        summary = llm_obj.get("summary")
        if isinstance(summary, str) and summary.strip():
            result["summary"] = re.sub(r"\s+", " ", summary).strip()
        pros = _clean_str_list(llm_obj.get("pros"), max_pros)
        if pros is not None:
            result["pros"] = pros
        cons = _clean_str_list(llm_obj.get("cons"), max_cons)
        if cons is not None:
            result["cons"] = cons
    except Exception as exc:  # model failure degrades, never loses data
        return result, {"source": "fallback", "llm_error": str(exc)}
    return result, {"source": "llm+fallback"}


def group_reviews(rows, group_column, text_column, rating_column=None):
    """Group review rows by product.

    Returns ``{product: {"reviews": [...], "ratings": [...]}}`` in
    first-seen product order. Empty review text is skipped; rows with
    an empty product are grouped under ``""``.
    """
    grouped = {}
    for row in rows:
        product = (row.get(group_column) or "").strip()
        text = (row.get(text_column) or "").strip()
        if not text:
            continue
        entry = grouped.setdefault(product, {"reviews": [], "ratings": []})
        entry["reviews"].append(text)
        if rating_column:
            entry["ratings"].append(row.get(rating_column))
    return grouped


def summarize_csv(input_path, text_column=DEFAULT_TEXT_COLUMN,
                  group_column=DEFAULT_GROUP_COLUMN,
                  rating_column=DEFAULT_RATING_COLUMN,
                  llm_client=None, max_pros=DEFAULT_MAX_ITEMS,
                  max_cons=DEFAULT_MAX_ITEMS):
    """Summarize every product in a reviews CSV.

    Returns ``(summaries, meta)`` where *summaries* is a list of
    per-product dicts in first-seen product order and *meta* maps
    product to its source dict. A missing text/group column raises
    :class:`ValueError` instead of silently producing empty output.
    """
    with open(input_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{input_path} has no header row")
        for column in (text_column, group_column):
            if column not in reader.fieldnames:
                raise ValueError(
                    f"column {column!r} not in {input_path} "
                    f"(columns: {', '.join(reader.fieldnames)})"
                )
        if rating_column and rating_column not in reader.fieldnames:
            rating_column = None
        grouped = group_reviews(
            list(reader), group_column, text_column, rating_column)

    summaries, meta = [], {}
    for product, entry in grouped.items():
        summary, source = summarize_product(
            product, entry["reviews"], entry["ratings"],
            llm_client=llm_client, max_pros=max_pros, max_cons=max_cons)
        summaries.append(summary)
        meta[product] = source
    return summaries, meta


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Summarize product reviews, grouped by product.")
    parser.add_argument("--input", required=True,
                        help="input reviews CSV file")
    parser.add_argument("--output",
                        help="output JSON file (default: stdout)")
    parser.add_argument("--text-column", default=DEFAULT_TEXT_COLUMN,
                        help="review text column (default: review)")
    parser.add_argument("--group-column", default=DEFAULT_GROUP_COLUMN,
                        help="product column to group by (default: title)")
    parser.add_argument("--rating-column", default=DEFAULT_RATING_COLUMN,
                        help="numeric rating column (default: rating; "
                        "ignored if absent)")
    parser.add_argument("--max-pros", type=int, default=DEFAULT_MAX_ITEMS,
                        help="max pros per product (default: 3)")
    parser.add_argument("--max-cons", type=int, default=DEFAULT_MAX_ITEMS,
                        help="max cons per product (default: 3)")
    parser.add_argument("--llm", action="store_true",
                        help="use the LLM (needs OPENAI_API_KEY)")
    parser.add_argument("--model", help="override OPENAI_MODEL for this run")
    args = parser.parse_args(argv)

    llm_client = None
    if args.llm:
        llm_client = OpenAICompatibleClient(model=args.model)
    summaries, meta = summarize_csv(
        args.input, args.text_column, args.group_column, args.rating_column,
        llm_client=llm_client, max_pros=args.max_pros,
        max_cons=args.max_cons)
    output = json.dumps(summaries, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(output + "\n")
    else:
        print(output)
    sources = Counter(m["source"] for m in meta.values())
    print(f"# summary sources: {dict(sources)}"
          + "".join(
              f" (llm_error for {product!r}: {m['llm_error']})"
              for product, m in meta.items() if "llm_error" in m),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

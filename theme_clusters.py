#!/usr/bin/env python3
"""Review theme clustering for scraped review data.

Groups a product's reviews into *themes* -- the topics reviewers
keep coming back to (plot, characters, pacing, ...) -- and reports,
per theme, how many reviews mention it, the sentiment split of those
mentions, and example quotes::

    {
      "product": "A Light in the Attic",
      "review_count": 8,
      "themes": [
        {"theme": "plot", "review_count": 3, "mention_count": 4,
         "sentiment": {"positive": 2, "negative": 1, "neutral": 1,
                       "total": 4},
         "examples": ["The plot was confusing and the ending felt flat."]}
      ]
    }

Two paths, in the spirit of ``review_summary.py``:

* **Offline** (the default): a curated keyword map assigns each
  review sentence to one or more themes. A sentence can belong to
  several themes ("the plot was slow" is both ``plot`` and
  ``pacing``), so per-theme counts overlap -- they are mention
  counts, not a partition of the reviews. Sentiment per theme comes
  from the lexicon classifier in ``sentiment.py``.
* **With an LLM** (``llm_client`` given, or ``--llm`` with an
  ``OPENAI_API_KEY`` in the environment): the model is asked to
  refine the theme *labels* -- rename a clumsy one, or merge two
  that mean the same thing. The model never invents themes and
  never changes the counts: unknown labels are ignored, and a
  merge just adds the two clusters' counts together. A model
  failure keeps the offline labels.

This complements ``review_summary.py`` rather than duplicating it:
that module turns a product's reviews into one summary plus pros /
cons; this one shows *what* reviewers talk about and how they feel
about each topic. The books dataset itself ships no reviews
(books.toscrape.com has none), so ``sample_data/sample_reviews.csv``
is the demo input.

No third-party dependency: the optional OpenAI-compatible client is
reused from ``llm_extract.py`` (stdlib ``urllib`` only). No API key
is ever read from, or written to, this repository -- it comes from
the environment.

Run::

    python theme_clusters.py --input sample_data/sample_reviews.csv
    python theme_clusters.py --input reviews.csv --group-column title \\
        --output themes.json
    python theme_clusters.py --input reviews.csv --llm --max-examples 3
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sentiment import classify  # noqa: E402
from llm_extract import OpenAICompatibleClient  # noqa: E402
from review_summary import (  # noqa: E402
    _extract_json_object,
    group_reviews,
    split_sentences,
)

DEFAULT_TEXT_COLUMN = "review"
DEFAULT_GROUP_COLUMN = "title"
DEFAULT_MAX_EXAMPLES = 2
DEFAULT_MIN_COUNT = 1

# Curated keyword map: theme label -> words that mark a mention.
# Kept small and book-review shaped on purpose -- this is a
# transparent baseline, not a trained topic model. Extend it for
# other product domains by passing a custom map to the functions.
THEME_KEYWORDS = {
    "plot": {
        "plot", "story", "storyline", "ending", "twist", "climax",
        "beginning", "middle", "chapter", "narrative", "tale",
    },
    "writing style": {
        "writing", "prose", "style", "language", "dialogue",
        "description", "descriptive", "written", "wording",
    },
    "characters": {
        "character", "hero", "heroine", "protagonist", "villain",
        "cast",
    },
    "pacing": {
        "slow", "fast", "pacing", "pace", "dragging", "dragged",
        "rushed", "boring", "length", "long",
    },
    "emotional impact": {
        "moving", "touching", "heartwarming", "emotional", "sad",
        "cry", "tears", "feel", "felt", "powerful",
    },
    "humor": {
        "funny", "humour", "humor", "hilarious", "witty", "amusing",
        "laugh",
    },
    "value for money": {
        "price", "worth", "money", "waste", "expensive", "cheap",
        "value", "cost",
    },
    "physical quality": {
        "binding", "print", "pages", "cover", "edition", "paper",
        "illustration", "illustrated", "pictures",
    },
}

_WORD_RE = re.compile(r"[a-z][a-z\-']+")

SYSTEM_PROMPT = (
    "You are refining theme labels for customer reviews of ONE "
    "product. Below are the themes found by keyword matching, each "
    "with how many reviews mention it and example quotes. Reply "
    "with ONE JSON object: {{\"labels\": {{\"old label\": \"new "
    "label\", ...}}}}. Map every theme to a label: keep a good label "
    "unchanged (map it to itself), rename a clumsy one to a shorter "
    "clearer label, or merge two themes that mean the same thing by "
    "mapping both to the same label. Do not invent new themes and "
    "do not drop any. Reply with JSON only, no explanation."
)


def _word_variants(token):
    """Yield *token* plus simple plural forms for keyword lookup.

    "characters" matches the "character" keyword, "stories" matches
    "story". Only the two regular patterns are handled -- irregular
    plurals belong in the keyword map itself.
    """
    yield token
    if token.endswith("ies") and len(token) > 3:
        yield token[:-3] + "y"
    elif token.endswith("s") and len(token) > 3:
        yield token[:-1]


def assign_themes(text, theme_keywords=None):
    """Return the themes mentioned in *text*, in map order.

    A theme matches when any of its keywords appears as a word in
    the text (case-insensitive, simple plurals counted). Returns a
    list, possibly empty; a sentence can match several themes.
    """
    theme_keywords = theme_keywords or THEME_KEYWORDS
    words = set()
    for token in _WORD_RE.findall(str(text or "").lower()):
        words.update(_word_variants(token))
    return [theme for theme, keywords in theme_keywords.items()
            if keywords & words]


def _top_examples(scored, max_examples):
    """Pick the strongest sentences: highest |sentiment| first.

    *scored* is a list of ``(score, sentence)``; ties keep
    first-seen order, duplicate sentences are dropped.
    """
    seen = set()
    ranked = sorted(scored, key=lambda item: -abs(item[0]))
    examples = []
    for _, sentence in ranked:
        if sentence in seen:
            continue
        seen.add(sentence)
        examples.append(sentence)
        if len(examples) >= max_examples:
            break
    return examples


def cluster_reviews(reviews, theme_keywords=None,
                    max_examples=DEFAULT_MAX_EXAMPLES,
                    min_count=DEFAULT_MIN_COUNT):
    """Cluster *reviews* into themes.

    Returns a list of cluster dicts, most-mentioned theme first
    (ties keep first-seen order)::

        {"theme": ..., "review_count": ..., "mention_count": ...,
         "sentiment": {"positive": n, "negative": n, "neutral": n,
                       "total": n},
         "examples": [...]}

    ``review_count`` counts reviews mentioning the theme,
    ``mention_count`` counts matching sentences. Themes mentioned
    in fewer than *min_count* reviews are dropped.
    """
    theme_keywords = theme_keywords or THEME_KEYWORDS
    clusters = {}
    for review in reviews or []:
        if not review or not str(review).strip():
            continue
        review_themes = set()
        for sentence in split_sentences(review):
            themes = assign_themes(sentence, theme_keywords)
            if not themes:
                continue
            result = classify(sentence)
            for theme in themes:
                cluster = clusters.setdefault(theme, {
                    "theme": theme,
                    "review_count": 0,
                    "mention_count": 0,
                    "sentiment": Counter(),
                    "scored": [],
                    "seen_reviews": set(),
                })
                cluster["mention_count"] += 1
                cluster["sentiment"][result["label"]] += 1
                cluster["scored"].append((result["score"], sentence))
                if review not in cluster["seen_reviews"]:
                    cluster["seen_reviews"].add(review)
                    cluster["review_count"] += 1
    ordered = sorted(
        clusters.values(),
        key=lambda c: (-c["review_count"], -c["mention_count"]),
    )
    output = []
    for cluster in ordered:
        if cluster["review_count"] < min_count:
            continue
        sentiment = cluster["sentiment"]
        output.append({
            "theme": cluster["theme"],
            "review_count": cluster["review_count"],
            "mention_count": cluster["mention_count"],
            "sentiment": {
                "positive": sentiment.get("positive", 0),
                "negative": sentiment.get("negative", 0),
                "neutral": sentiment.get("neutral", 0),
                "total": sum(sentiment.values()),
            },
            "examples": _top_examples(cluster["scored"], max_examples),
        })
    return output


def build_prompt(product, clusters):
    """Build the LLM label-refinement prompt for one product."""
    lines = []
    for cluster in clusters:
        lines.append(
            f"- {cluster['theme']}: {cluster['review_count']} reviews, "
            f"{cluster['mention_count']} mentions; "
            f"examples: {'; '.join(cluster['examples'])}"
        )
    return (
        f"{SYSTEM_PROMPT}\n\n--- product: {product} ---\n"
        + "\n".join(lines)
    )


def _apply_label_map(clusters, label_map):
    """Rename / merge clusters per the model's label map.

    *label_map* maps old label -> new label. Unknown old labels are
    ignored; a new label that two old labels share merges their
    clusters (counts and sentiment add up, examples deduped and
    capped at the longest input list). Unmapped themes keep their
    label. Returns the new cluster list in first-seen order.
    """
    if not label_map:
        return clusters
    merged = {}
    order = []
    for cluster in clusters:
        new_label = label_map.get(cluster["theme"])
        if not isinstance(new_label, str) or not new_label.strip():
            new_label = cluster["theme"]
        new_label = re.sub(r"\s+", " ", new_label).strip()
        target = merged.get(new_label)
        if target is None:
            target = {
                "theme": new_label,
                "review_count": 0,
                "mention_count": 0,
                "sentiment": {
                    "positive": 0, "negative": 0, "neutral": 0,
                    "total": 0,
                },
                "examples": [],
            }
            merged[new_label] = target
            order.append(new_label)
        target["review_count"] += cluster["review_count"]
        target["mention_count"] += cluster["mention_count"]
        for key in ("positive", "negative", "neutral", "total"):
            target["sentiment"][key] += cluster["sentiment"][key]
        for example in cluster["examples"]:
            if example not in target["examples"]:
                target["examples"].append(example)
    max_examples = max((len(c["examples"]) for c in clusters),
                       default=0)
    for target in merged.values():
        target["examples"] = target["examples"][:max_examples]
    return [merged[label] for label in order]


def cluster_product(product, reviews, llm_client=None,
                    theme_keywords=None,
                    max_examples=DEFAULT_MAX_EXAMPLES,
                    min_count=DEFAULT_MIN_COUNT):
    """Cluster one product's *reviews* into themes.

    Returns ``(result, meta)`` where ``meta`` is ``{"source": ...}``:
    ``"llm+fallback"`` when the model refined the labels, else
    ``"fallback"`` (with ``"llm_error"`` when a model was attempted
    and failed).
    """
    reviews = [r for r in (reviews or []) if r and str(r).strip()]
    clusters = cluster_reviews(
        reviews, theme_keywords=theme_keywords,
        max_examples=max_examples, min_count=min_count)
    result = {
        "product": product,
        "review_count": len(reviews),
        "themes": clusters,
    }
    if llm_client is None or not clusters:
        return result, {"source": "fallback"}
    try:
        if callable(llm_client):
            raw = llm_client(build_prompt(product, clusters))
        else:
            raise TypeError(
                "llm_client must be callable (or pass --llm for the "
                "built-in OpenAI-compatible client)")
        llm_obj = _extract_json_object(raw)
        if not isinstance(llm_obj, dict):
            raise ValueError("model output is not a JSON object")
        labels = llm_obj.get("labels")
        if not isinstance(labels, dict):
            raise ValueError("model output has no 'labels' object")
        result["themes"] = _apply_label_map(clusters, labels)
    except Exception as exc:  # model failure degrades, never loses data
        return result, {"source": "fallback", "llm_error": str(exc)}
    return result, {"source": "llm+fallback"}


def cluster_csv(input_path, text_column=DEFAULT_TEXT_COLUMN,
                group_column=None, llm_client=None,
                theme_keywords=None, max_examples=DEFAULT_MAX_EXAMPLES,
                min_count=DEFAULT_MIN_COUNT):
    """Cluster themes for every product in a reviews CSV.

    Returns ``(results, meta)`` where *results* is a list of
    per-product dicts in first-seen product order and *meta* maps
    product to its source dict. With no *group_column* all reviews
    are treated as one product (``""``). A missing text/group column
    raises :class:`ValueError` instead of silently producing empty
    output.
    """
    with open(input_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{input_path} has no header row")
        if text_column not in reader.fieldnames:
            raise ValueError(
                f"column {text_column!r} not in {input_path} "
                f"(columns: {', '.join(reader.fieldnames)})"
            )
        if group_column and group_column not in reader.fieldnames:
            raise ValueError(
                f"column {group_column!r} not in {input_path} "
                f"(columns: {', '.join(reader.fieldnames)})"
            )
        if group_column:
            grouped = group_reviews(
                list(reader), group_column, text_column, None)
            entries = [(product, entry["reviews"])
                       for product, entry in grouped.items()]
        else:
            entries = [("", [row.get(text_column, "")
                             for row in reader])]

    results, meta = [], {}
    for product, reviews in entries:
        result, source = cluster_product(
            product, reviews, llm_client=llm_client,
            theme_keywords=theme_keywords, max_examples=max_examples,
            min_count=min_count)
        results.append(result)
        meta[product] = source
    return results, meta


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Cluster product reviews into themes.")
    parser.add_argument("--input", required=True,
                        help="input reviews CSV file")
    parser.add_argument("--output",
                        help="output JSON file (default: stdout)")
    parser.add_argument("--text-column", default=DEFAULT_TEXT_COLUMN,
                        help="review text column (default: review)")
    parser.add_argument("--group-column",
                        help="product column to group by (default: "
                        "no grouping, all reviews as one product)")
    parser.add_argument("--max-examples", type=int,
                        default=DEFAULT_MAX_EXAMPLES,
                        help="max example quotes per theme (default: 2)")
    parser.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT,
                        help="drop themes mentioned in fewer than N "
                        "reviews (default: 1)")
    parser.add_argument("--llm", action="store_true",
                        help="use the LLM to refine theme labels "
                        "(needs OPENAI_API_KEY)")
    parser.add_argument("--model", help="override OPENAI_MODEL for this run")
    args = parser.parse_args(argv)

    llm_client = None
    if args.llm:
        llm_client = OpenAICompatibleClient(model=args.model)
    results, meta = cluster_csv(
        args.input, args.text_column, args.group_column,
        llm_client=llm_client, max_examples=args.max_examples,
        min_count=args.min_count)
    output = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(output + "\n")
    else:
        print(output)
    sources = Counter(m["source"] for m in meta.values())
    print(f"# cluster sources: {dict(sources)}"
          + "".join(
              f" (llm_error for {product!r}: {m['llm_error']})"
              for product, m in meta.items() if "llm_error" in m),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

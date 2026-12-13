#!/usr/bin/env python3
"""Automatic review-theme discovery for scraped review data.

``theme_clusters.py`` answers "how do reviewers feel about the
topics we already know about?" with a curated keyword map (plot,
pacing, humor, ...). This module answers the prior question --
"what topics are reviewers talking about at all?" -- with no map::

    {
      "product": "Some Headphones",
      "review_count": 6,
      "themes": [
        {"theme": "battery / charge / drain",
         "keywords": [{"term": "battery", "review_count": 4}, ...],
         "review_count": 4, "mention_count": 4,
         "sentiment": {"positive": 1, "negative": 3, "neutral": 0,
                       "total": 4},
         "examples": ["The battery drains far too fast."]}
      ]
    }

Offline discovery, deliberately transparent rather than a trained
topic model:

1. **Candidate terms** are content words (stopwords and pure
   sentiment words removed, simple plurals folded) that recur in at
   least ``min_count`` reviews. A topic only one reviewer mentioned
   is an anecdote, not a theme, so the default ``min_count`` is 2.
2. **Co-occurrence clustering**: terms that keep appearing in the
   same sentence are grouped. Seeding from the most frequent
   unassigned term, neighbours join while their co-occurrence with
   the group is a meaningful share of their own appearances, up to
   ``max_terms`` terms per theme. Terms are partitioned -- each
   belongs to at most one theme -- but a sentence (and a review)
   can still mention several themes, so per-theme counts overlap.
3. **Aggregation** mirrors ``theme_clusters.py``: per theme, how
   many reviews mention it, how many sentences, the sentiment split
   of those sentences (from ``sentiment.py``), and the strongest
   example quotes. Offline the label is the theme's top terms
   themselves ("battery / charge / drain").

With an LLM (``llm_client`` given, or ``--llm`` with an
``OPENAI_API_KEY`` in the environment) the model only *names* each
discovered group -- "battery life" instead of the term list -- or
merges two groups it judges to be one topic. It never invents a
theme and never changes a count: unknown labels are ignored, a
merge unions the underlying reviews, and a model failure keeps the
offline term labels.

No third-party dependency: the optional OpenAI-compatible client is
reused from ``llm_extract.py`` (stdlib ``urllib`` only). No API key
is ever read from, or written to, this repository -- it comes from
the environment.

Run::

    python theme_discovery.py --input reviews.csv
    python theme_discovery.py --input reviews.csv --group-column title \\
        --max-themes 5 --min-count 3 --output themes.json
    python theme_discovery.py --input reviews.csv --llm
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from itertools import combinations

from sentiment import NEGATIVE_WORDS, POSITIVE_WORDS, classify  # noqa: E402
from llm_extract import OpenAICompatibleClient  # noqa: E402
from review_summary import (  # noqa: E402
    _extract_json_object,
    group_reviews,
    split_sentences,
)

DEFAULT_TEXT_COLUMN = "review"
DEFAULT_MAX_THEMES = 8
DEFAULT_MIN_COUNT = 2
DEFAULT_MAX_EXAMPLES = 2
DEFAULT_MAX_TERMS = 5
# A neighbour joins a theme when its sentence co-occurrences with the
# theme reach this share of the neighbour's own sentence appearances
# (or of the seed's, whichever is smaller) -- i.e. the two really do
# travel together, rather than merely both being frequent.
_MIN_AFFINITY = 0.2

_WORD_RE = re.compile(r"[a-z][a-z\-']*")

# Function words, intensifiers and generic review filler. Pure
# sentiment words are excluded separately (from sentiment.py's
# lexicon) so themes name topics, not praise or complaints.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on",
    "for", "with", "without", "it", "its", "is", "was", "were", "are",
    "be", "been", "being", "this", "that", "these", "those", "i", "we",
    "you", "he", "she", "they", "me", "us", "him", "her", "them", "my",
    "our", "your", "his", "their", "as", "at", "by", "from", "not",
    "no", "never", "so", "very", "really", "just", "all", "any", "some",
    "have", "has", "had", "do", "does", "did", "done", "if", "then",
    "than", "too", "also", "only", "even", "still", "yet", "about",
    "into", "over", "under", "after", "before", "when", "while",
    "where", "which", "who", "what", "how", "why", "there", "here",
    "one", "two", "first", "second", "get", "got", "getting", "go",
    "goes", "went", "going", "come", "came", "make", "made", "makes",
    "much", "many", "more", "most", "less", "well", "way", "thing",
    "things", "lot", "bit", "kind", "sort", "really", "quite", "rather",
    "pretty", "overall", "actually", "basically", "probably", "maybe",
    "book", "books", "product", "item", "purchase", "bought", "buy",
    "read", "reading", "review", "reviews", "star", "stars",
}

SYSTEM_PROMPT = (
    "You are naming review themes for ONE product. Each theme below "
    "was discovered automatically from the reviews: it lists the "
    "keywords that cluster together, how many reviews mention them, "
    "and example quotes. Reply with ONE JSON object: "
    "{{\"labels\": {{\"old label\": \"new label\", ...}}}}. Map every "
    "theme to a short, clear topic label (2-4 words, e.g. \"battery "
    "life\"). If two themes are really the same topic, map both to "
    "the same label to merge them. Do not invent new themes and do "
    "not drop any. Reply with JSON only, no explanation."
)


def _normalize(token):
    """Fold a token to its candidate term form.

    Possessives and simple plurals fold ("batteries" -> "battery",
    "pages" -> "page"); hyphenated words keep only their parts'
    joined form so "well-written" stays one term.
    """
    token = token.strip("-'")
    if token.endswith("'s"):
        token = token[:-2]
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("s") and not token.endswith(("ss", "is", "us")) \
            and len(token) > 3:
        token = token[:-1]
    return token


def content_terms(text):
    """Return the candidate topic terms in *text*, in order.

    Stopwords, pure sentiment words (``sentiment.py`` lexicon) and
    words under three letters are dropped; plurals are folded.
    Duplicates are kept -- callers that want per-review presence
    take a set.
    """
    terms = []
    for token in _WORD_RE.findall(str(text or "").lower()):
        if token in _STOPWORDS:
            continue
        term = _normalize(token)
        if len(term) < 3 or term in _STOPWORDS:
            continue
        if term in POSITIVE_WORDS or term in NEGATIVE_WORDS:
            continue
        terms.append(term)
    return terms


def candidate_terms(reviews, min_count=DEFAULT_MIN_COUNT):
    """Terms recurring in at least *min_count* reviews.

    Returns a list of ``(term, review_count)`` sorted by review
    count descending, then alphabetically for determinism.
    """
    doc_counts = Counter()
    for review in reviews or []:
        doc_counts.update(set(content_terms(review)))
    candidates = [(term, count) for term, count in doc_counts.items()
                  if count >= min_count]
    return sorted(candidates, key=lambda item: (-item[1], item[0]))


def _cooccurrence(sentences_terms, candidates):
    """Sentence-level co-occurrence counts among candidate terms.

    *sentences_terms* is a list of term sets (one per sentence).
    Returns ``(pair_counts, sentence_counts)``: how many sentences
    contain both terms of a pair, and how many contain each term.
    """
    candidate_set = set(candidates)
    pair_counts = Counter()
    sentence_counts = Counter()
    for terms in sentences_terms:
        present = sorted(terms & candidate_set)
        sentence_counts.update(present)
        for pair in combinations(present, 2):
            pair_counts[pair] += 1
    return pair_counts, sentence_counts


def _group_terms(candidates, pair_counts, sentence_counts,
                 max_terms=DEFAULT_MAX_TERMS):
    """Partition candidate terms into co-occurrence groups.

    Seeds from the most frequent unassigned term and greedily adds
    the unassigned neighbour with the strongest affinity to the
    group (co-occurrences with group members, relative to the
    smaller of the neighbour's and the seed's sentence counts),
    while affinity clears ``_MIN_AFFINITY`` and the group is under
    *max_terms*. A frequent term with no travelling companions
    forms a singleton group -- still a theme, just a one-word one.
    """
    doc_counts = dict(candidates)
    ordered = [term for term, _ in candidates]
    assigned = set()
    groups = []
    for seed in ordered:
        if seed in assigned:
            continue
        group = [seed]
        assigned.add(seed)
        while len(group) < max_terms:
            best, best_key = None, None
            for term in ordered:
                if term in assigned:
                    continue
                together = sum(
                    pair_counts.get(tuple(sorted((term, member))), 0)
                    for member in group)
                if not together:
                    continue
                affinity = together / min(
                    sentence_counts[term], sentence_counts[seed])
                if affinity < _MIN_AFFINITY:
                    continue
                key = (affinity, together, doc_counts[term])
                if best_key is None or key > best_key:
                    best, best_key = term, key
            if best is None:
                break
            group.append(best)
            assigned.add(best)
        groups.append(group)
    return groups


def _top_examples(scored, max_examples):
    """Strongest sentences first (|sentiment|), duplicates dropped."""
    seen = set()
    examples = []
    for _, sentence in sorted(scored, key=lambda item: -abs(item[0])):
        if sentence in seen:
            continue
        seen.add(sentence)
        examples.append(sentence)
        if len(examples) >= max_examples:
            break
    return examples


def _discover_clusters(reviews, min_count=DEFAULT_MIN_COUNT,
                       max_themes=DEFAULT_MAX_THEMES,
                       max_terms=DEFAULT_MAX_TERMS):
    """Discover theme clusters; internal form keeps review id sets.

    Each cluster carries ``keywords`` (term + review count),
    ``review_ids`` (for exact union on an LLM merge),
    ``mention_count``, a sentiment ``Counter`` and scored example
    sentences. :func:`_finalize` turns one into the public dict.
    """
    reviews = [r for r in (reviews or []) if r and str(r).strip()]
    candidates = candidate_terms(reviews, min_count=min_count)
    if not candidates:
        return []
    doc_counts = dict(candidates)

    sentences = []  # (review_index, sentence, term set)
    for index, review in enumerate(reviews):
        for sentence in split_sentences(review):
            sentences.append((index, sentence,
                              set(content_terms(sentence))))

    pair_counts, sentence_counts = _cooccurrence(
        [terms for _, _, terms in sentences], doc_counts)
    groups = _group_terms(candidates, pair_counts, sentence_counts,
                          max_terms=max_terms)

    clusters = []
    for group in groups:
        group_set = set(group)
        cluster = {
            "keywords": [{"term": term, "review_count": doc_counts[term]}
                         for term in group],
            "review_ids": set(),
            "mention_count": 0,
            "sentiment": Counter(),
            "scored": [],
        }
        for index, sentence, terms in sentences:
            if not terms & group_set:
                continue
            result = classify(sentence)
            cluster["review_ids"].add(index)
            cluster["mention_count"] += 1
            cluster["sentiment"][result["label"]] += 1
            cluster["scored"].append((result["score"], sentence))
        clusters.append(cluster)

    clusters.sort(key=lambda c: (-len(c["review_ids"]),
                                 -c["mention_count"],
                                 c["keywords"][0]["term"]))
    return clusters[:max_themes]


def _offline_label(cluster):
    """The term-list label: top three keywords, most frequent first."""
    return " / ".join(k["term"] for k in cluster["keywords"][:3])


def _finalize(cluster, label=None, max_examples=DEFAULT_MAX_EXAMPLES):
    sentiment = cluster["sentiment"]
    return {
        "theme": label or _offline_label(cluster),
        "keywords": cluster["keywords"],
        "review_count": len(cluster["review_ids"]),
        "mention_count": cluster["mention_count"],
        "sentiment": {
            "positive": sentiment.get("positive", 0),
            "negative": sentiment.get("negative", 0),
            "neutral": sentiment.get("neutral", 0),
            "total": sum(sentiment.values()),
        },
        "examples": _top_examples(cluster["scored"], max_examples),
    }


def discover_reviews(reviews, min_count=DEFAULT_MIN_COUNT,
                     max_themes=DEFAULT_MAX_THEMES,
                     max_examples=DEFAULT_MAX_EXAMPLES,
                     max_terms=DEFAULT_MAX_TERMS):
    """Discover themes in *reviews* (offline labels).

    Returns theme dicts, most-mentioned first::

        {"theme": "battery / charge / drain",
         "keywords": [{"term": ..., "review_count": ...}, ...],
         "review_count": ..., "mention_count": ...,
         "sentiment": {"positive": n, "negative": n, "neutral": n,
                       "total": n},
         "examples": [...]}

    ``review_count`` counts reviews mentioning the theme,
    ``mention_count`` counts matching sentences. Fewer than
    *min_count* reviews sharing any term means no themes -- an
    empty list, not an error.
    """
    return [_finalize(cluster, max_examples=max_examples)
            for cluster in _discover_clusters(
                reviews, min_count=min_count, max_themes=max_themes,
                max_terms=max_terms)]


def build_prompt(product, themes):
    """Build the LLM theme-naming prompt for one product."""
    lines = []
    for theme in themes:
        keywords = ", ".join(k["term"] for k in theme["keywords"])
        lines.append(
            f"- {theme['theme']}: keywords [{keywords}]; "
            f"{theme['review_count']} reviews, "
            f"{theme['mention_count']} mentions; "
            f"examples: {'; '.join(theme['examples'])}"
        )
    return (f"{SYSTEM_PROMPT}\n\n--- product: {product} ---\n"
            + "\n".join(lines))


def _apply_label_map(clusters, label_map):
    """Rename / merge internal clusters per the model's label map.

    Keys are offline labels; unknown keys are ignored, blank or
    non-string values keep the offline label, and two clusters
    mapped to the same label merge with an exact union of their
    review ids (a review mentioning both counts once). Returns
    ``[(label, cluster), ...]`` in first-seen order.
    """
    if not label_map:
        return [(_offline_label(c), c) for c in clusters]
    merged = {}
    order = []
    for cluster in clusters:
        offline = _offline_label(cluster)
        new_label = label_map.get(offline)
        if not isinstance(new_label, str) or not new_label.strip():
            new_label = offline
        new_label = re.sub(r"\s+", " ", new_label).strip()
        target = merged.get(new_label)
        if target is None:
            merged[new_label] = cluster
            order.append(new_label)
            continue
        known = {k["term"]: k for k in target["keywords"]}
        for keyword in cluster["keywords"]:
            if keyword["term"] in known:
                known[keyword["term"]]["review_count"] = max(
                    known[keyword["term"]]["review_count"],
                    keyword["review_count"])
            else:
                target["keywords"].append(keyword)
        target["keywords"].sort(
            key=lambda k: (-k["review_count"], k["term"]))
        target["review_ids"] |= cluster["review_ids"]
        target["mention_count"] += cluster["mention_count"]
        target["sentiment"].update(cluster["sentiment"])
        target["scored"].extend(cluster["scored"])
    return [(label, merged[label]) for label in order]


def discover_product(product, reviews, llm_client=None,
                     min_count=DEFAULT_MIN_COUNT,
                     max_themes=DEFAULT_MAX_THEMES,
                     max_examples=DEFAULT_MAX_EXAMPLES,
                     max_terms=DEFAULT_MAX_TERMS):
    """Discover themes for one product's *reviews*.

    Returns ``(result, meta)`` where ``meta`` is ``{"source": ...}``:
    ``"llm+fallback"`` when the model named the themes, else
    ``"fallback"`` (with ``"llm_error"`` when a model was attempted
    and failed).
    """
    reviews = [r for r in (reviews or []) if r and str(r).strip()]
    clusters = _discover_clusters(
        reviews, min_count=min_count, max_themes=max_themes,
        max_terms=max_terms)
    result = {
        "product": product,
        "review_count": len(reviews),
        "themes": [_finalize(c, max_examples=max_examples)
                   for c in clusters],
    }
    if llm_client is None or not clusters:
        return result, {"source": "fallback"}
    try:
        if callable(llm_client):
            raw = llm_client(build_prompt(product, result["themes"]))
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
        result["themes"] = [
            _finalize(cluster, label=label, max_examples=max_examples)
            for label, cluster in _apply_label_map(clusters, labels)]
    except Exception as exc:  # model failure degrades, never loses data
        return result, {"source": "fallback", "llm_error": str(exc)}
    return result, {"source": "llm+fallback"}


def discover_csv(input_path, text_column=DEFAULT_TEXT_COLUMN,
                 group_column=None, llm_client=None,
                 min_count=DEFAULT_MIN_COUNT,
                 max_themes=DEFAULT_MAX_THEMES,
                 max_examples=DEFAULT_MAX_EXAMPLES,
                 max_terms=DEFAULT_MAX_TERMS):
    """Discover themes for every product in a reviews CSV.

    Returns ``(results, meta)``: per-product dicts in first-seen
    product order, and a product -> source dict. With no
    *group_column* all reviews are one product (``""``). A missing
    text/group column raises :class:`ValueError` instead of
    silently producing empty output.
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
        result, source = discover_product(
            product, reviews, llm_client=llm_client,
            min_count=min_count, max_themes=max_themes,
            max_examples=max_examples, max_terms=max_terms)
        results.append(result)
        meta[product] = source
    return results, meta


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Discover review themes automatically "
                    "(no fixed keyword map).")
    parser.add_argument("--input", required=True,
                        help="input reviews CSV file")
    parser.add_argument("--output",
                        help="output JSON file (default: stdout)")
    parser.add_argument("--text-column", default=DEFAULT_TEXT_COLUMN,
                        help="review text column (default: review)")
    parser.add_argument("--group-column",
                        help="product column to group by (default: "
                        "no grouping, all reviews as one product)")
    parser.add_argument("--max-themes", type=int,
                        default=DEFAULT_MAX_THEMES,
                        help="max themes per product (default: 8)")
    parser.add_argument("--min-count", type=int,
                        default=DEFAULT_MIN_COUNT,
                        help="a term must appear in at least N reviews "
                        "to seed a theme (default: 2)")
    parser.add_argument("--max-examples", type=int,
                        default=DEFAULT_MAX_EXAMPLES,
                        help="max example quotes per theme (default: 2)")
    parser.add_argument("--llm", action="store_true",
                        help="use the LLM to name the discovered "
                        "themes (needs OPENAI_API_KEY)")
    parser.add_argument("--model", help="override OPENAI_MODEL for this run")
    args = parser.parse_args(argv)

    llm_client = None
    if args.llm:
        llm_client = OpenAICompatibleClient(model=args.model)
    results, meta = discover_csv(
        args.input, args.text_column, args.group_column,
        llm_client=llm_client, min_count=args.min_count,
        max_themes=args.max_themes, max_examples=args.max_examples)
    output = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(output + "\n")
    else:
        print(output)
    sources = Counter(m["source"] for m in meta.values())
    print(f"# discovery sources: {dict(sources)}"
          + "".join(
              f" (llm_error for {product!r}: {m['llm_error']})"
              for product, m in meta.items() if "llm_error" in m),
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

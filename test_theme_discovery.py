"""Tests for theme_discovery.py (automatic review-theme discovery).

Run:  PYTHONPATH=~/.local/lib/python3.12/site-packages \\
      python -m pytest test_theme_discovery.py -q
"""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from theme_discovery import (  # noqa: E402
    build_prompt,
    candidate_terms,
    content_terms,
    discover_csv,
    discover_product,
    discover_reviews,
    main,
)

REVIEWS = [
    "The battery drains fast and the charge never lasts.",
    "Battery life is terrible, it needs a charge every day.",
    "The battery charge is slow and draining.",
    "Shipping was quick and the package arrived early.",
    "Delivery shipping took weeks, the package was late.",
    "The package shipping label was wrong.",
    "I loved it, brilliant and wonderful.",
]


def _write_csv(tmp_path, rows, fieldnames=("title", "review", "rating")):
    path = tmp_path / "reviews.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(
            [{k: row.get(k, "") for k in fieldnames} for row in rows])
    return path


# --- term extraction -------------------------------------------------------


def test_content_terms_drops_stopwords_and_sentiment():
    assert content_terms("The battery was wonderful and brilliant.") == [
        "battery"]
    assert content_terms("I loved this book, it was great.") == []


def test_content_terms_folds_plurals():
    assert content_terms("Batteries and pages, stories!") == [
        "battery", "page", "story"]


def test_content_terms_empty():
    assert content_terms("") == []
    assert content_terms(None) == []


def test_candidate_terms_recurring_only():
    candidates = dict(candidate_terms(REVIEWS))
    assert candidates == {"battery": 3, "charge": 3,
                          "package": 3, "shipping": 3}
    # One-off words (drain, label, delivery) are anecdotes, not themes.
    assert "label" not in candidates


def test_candidate_terms_min_count():
    assert candidate_terms(REVIEWS, min_count=4) == []
    assert ("label", 1) in candidate_terms(REVIEWS, min_count=1)


# --- offline discovery -----------------------------------------------------


def test_discover_groups_cooccurring_terms():
    themes = discover_reviews(REVIEWS)
    assert [t["theme"] for t in themes] == [
        "battery / charge", "package / shipping"]
    battery, package = themes
    assert battery["review_count"] == 3
    assert battery["mention_count"] == 3
    assert battery["keywords"] == [
        {"term": "battery", "review_count": 3},
        {"term": "charge", "review_count": 3},
    ]
    assert package["review_count"] == 3


def test_discover_sentiment_split():
    battery = discover_reviews(REVIEWS)[0]
    # "terrible" and "slow" sentences are negative; the first is neutral.
    assert battery["sentiment"] == {
        "positive": 0, "negative": 2, "neutral": 1, "total": 3}
    assert battery["examples"][0].startswith("Battery life is terrible")


def test_discover_no_recurring_terms_no_themes():
    assert discover_reviews(["A wonderful story.", "Terrible ending."]) == []
    assert discover_reviews([]) == []
    assert discover_reviews(["", "  ", None]) == []


def test_discover_singleton_theme():
    # "screen" recurs but never travels with another recurring term.
    reviews = REVIEWS + [
        "The screen cracked yesterday.",
        "A scratch appeared on the screen.",
    ]
    themes = {t["theme"]: t for t in discover_reviews(reviews)}
    assert themes["screen"]["review_count"] == 2
    assert themes["screen"]["keywords"] == [
        {"term": "screen", "review_count": 2}]


def test_discover_review_counted_once_mentions_per_sentence():
    reviews = [
        "The battery charge failed. The battery charge failed again.",
        "Battery charge is the whole problem here.",
    ]
    themes = discover_reviews(reviews)
    assert len(themes) == 1
    assert themes[0]["review_count"] == 2
    assert themes[0]["mention_count"] == 3


def test_discover_max_themes_and_max_terms():
    assert len(discover_reviews(REVIEWS, max_themes=1)) == 1
    themes = discover_reviews(REVIEWS, max_terms=1)
    assert all(len(t["keywords"]) == 1 for t in themes)


def test_discover_deterministic():
    assert discover_reviews(REVIEWS) == discover_reviews(list(REVIEWS))


# --- LLM naming ------------------------------------------------------------


def test_llm_names_themes_counts_unchanged():
    def fake_llm(prompt):
        assert "battery / charge" in prompt
        return json.dumps({"labels": {
            "battery / charge": "battery life",
            "package / shipping": "delivery",
        }})

    result, meta = discover_product("Headphones", REVIEWS,
                                    llm_client=fake_llm)
    assert meta == {"source": "llm+fallback"}
    assert [t["theme"] for t in result["themes"]] == [
        "battery life", "delivery"]
    assert result["themes"][0]["review_count"] == 3
    assert result["themes"][0]["keywords"][0]["term"] == "battery"


def test_llm_merge_unions_reviews():
    reviews = REVIEWS + [
        "The battery charge failed. The package shipping was awful."]
    # The extra review mentions both themes (in separate sentences,
    # so offline they stay apart); merged review_count must count it
    # once (4 + 4 - 1 shared = 7 distinct, not 8).
    def fake_llm(prompt):
        return json.dumps({"labels": {
            "battery / charge": "complaints",
            "package / shipping": "complaints",
        }})

    result, meta = discover_product("Headphones", reviews,
                                    llm_client=fake_llm)
    assert meta["source"] == "llm+fallback"
    assert len(result["themes"]) == 1
    merged = result["themes"][0]
    assert merged["theme"] == "complaints"
    assert merged["review_count"] == 7
    assert {k["term"] for k in merged["keywords"]} == {
        "battery", "charge", "package", "shipping"}


def test_llm_unknown_and_blank_labels_ignored():
    def fake_llm(prompt):
        return json.dumps({"labels": {
            "battery / charge": "  ",
            "invented theme": "nope",
        }})

    result, meta = discover_product("Headphones", REVIEWS,
                                    llm_client=fake_llm)
    assert meta["source"] == "llm+fallback"
    assert [t["theme"] for t in result["themes"]] == [
        "battery / charge", "package / shipping"]


def test_llm_failure_keeps_offline_labels():
    def broken_llm(prompt):
        raise RuntimeError("model down")

    result, meta = discover_product("Headphones", REVIEWS,
                                    llm_client=broken_llm)
    assert meta["source"] == "fallback"
    assert "model down" in meta["llm_error"]
    assert result["themes"][0]["theme"] == "battery / charge"


def test_llm_garbage_output_keeps_offline_labels():
    result, meta = discover_product(
        "Headphones", REVIEWS, llm_client=lambda prompt: "no json here")
    assert meta["source"] == "fallback"
    assert "llm_error" in meta
    assert len(result["themes"]) == 2


def test_build_prompt_lists_keywords_and_examples():
    result, _ = discover_product("Headphones", REVIEWS)
    prompt = build_prompt("Headphones", result["themes"])
    assert "Headphones" in prompt
    assert "keywords [battery, charge]" in prompt


# --- CSV / CLI -------------------------------------------------------------


def test_discover_csv_grouped(tmp_path):
    rows = ([{"title": "A", "review": r} for r in REVIEWS]
            + [{"title": "B", "review": "A wonderful story."}])
    results, meta = discover_csv(_write_csv(tmp_path, rows),
                                 group_column="title")
    assert [r["product"] for r in results] == ["A", "B"]
    assert results[0]["review_count"] == len(REVIEWS)
    assert len(results[0]["themes"]) == 2
    assert results[1]["themes"] == []
    assert meta == {"A": {"source": "fallback"},
                    "B": {"source": "fallback"}}


def test_discover_csv_missing_column(tmp_path):
    path = _write_csv(tmp_path, [{"title": "A", "review": "x"}])
    with pytest.raises(ValueError, match="nope"):
        discover_csv(path, text_column="nope")
    with pytest.raises(ValueError, match="nope"):
        discover_csv(path, group_column="nope")


def test_main_writes_json(tmp_path, capsys):
    path = _write_csv(tmp_path, [{"title": "A", "review": r}
                                  for r in REVIEWS])
    out = tmp_path / "themes.json"
    assert main(["--input", str(path), "--group-column", "title",
                 "--output", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8"))
    assert results[0]["themes"][0]["theme"] == "battery / charge"
    assert "discovery sources" in capsys.readouterr().err

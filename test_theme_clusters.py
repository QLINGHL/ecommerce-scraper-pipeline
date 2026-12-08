"""Tests for theme_clusters.py (review theme clustering).

Run:  PYTHONPATH=~/.local/lib/python3.12/site-packages \\
      python -m pytest test_theme_clusters.py -q
"""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from theme_clusters import (  # noqa: E402
    THEME_KEYWORDS,
    _apply_label_map,
    assign_themes,
    build_prompt,
    cluster_csv,
    cluster_product,
    cluster_reviews,
    main,
)


def _write_csv(tmp_path, rows, fieldnames=("title", "review", "rating")):
    path = tmp_path / "reviews.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(
            [{k: row.get(k, "") for k in fieldnames} for row in rows])
    return path


SAMPLE_ROWS = [
    {"title": "Book A",
     "review": "I loved this book, brilliant and funny from start to finish.",
     "rating": "5"},
    {"title": "Book A",
     "review": "The plot was confusing and the ending felt flat.",
     "rating": "2"},
    {"title": "Book A",
     "review": "Very enjoyable, but somewhat slow in the middle.",
     "rating": "4"},
    {"title": "Book B",
     "review": "A waste of time, tedious and pointless.",
     "rating": "1"},
    {"title": "Book B",
     "review": "It was okay, an average read.",
     "rating": "3"},
]


# --- theme assignment ------------------------------------------------------


def test_assign_themes_basic():
    assert assign_themes("The plot was confusing.") == ["plot"]
    assert assign_themes("Beautiful prose, lovely writing style.") == [
        "writing style"]
    assert assign_themes("No theme words here at all.") == []


def test_assign_themes_case_insensitive_and_plural():
    assert assign_themes("The CHARACTERS were wonderful.") == ["characters"]
    assert assign_themes("Great stories and twists.") == ["plot"]


def test_assign_themes_multiple_themes():
    # "plot was slow" is both plot and pacing.
    assert assign_themes("The plot was slow in the middle.") == [
        "plot", "pacing"]


def test_assign_themes_empty():
    assert assign_themes("") == []
    assert assign_themes(None) == []


def test_assign_themes_custom_map():
    custom = {"speed": {"fast", "quick"}, "price": {"cheap"}}
    assert assign_themes("Fast and cheap.", custom) == ["speed", "price"]


# --- offline clustering ----------------------------------------------------


def test_cluster_reviews_counts_and_order():
    reviews = [
        "The plot was confusing and the ending felt flat.",
        "I loved the story, brilliant plot twists.",
        "Very enjoyable, but somewhat slow in the middle.",
    ]
    clusters = cluster_reviews(reviews)
    by_theme = {c["theme"]: c for c in clusters}
    assert by_theme["plot"]["review_count"] == 3
    assert by_theme["plot"]["mention_count"] == 3
    assert by_theme["pacing"]["review_count"] == 1
    # Most-mentioned theme first.
    assert clusters[0]["theme"] == "plot"


def test_cluster_reviews_review_counted_once_per_theme():
    # Two plot sentences in one review: 1 review, 2 mentions.
    clusters = cluster_reviews(
        ["The plot was confusing. The ending felt flat too."])
    by_theme = {c["theme"]: c for c in clusters}
    assert by_theme["plot"]["review_count"] == 1
    assert by_theme["plot"]["mention_count"] == 2


def test_cluster_reviews_sentiment_split():
    clusters = cluster_reviews([
        "I loved this book, brilliant and funny.",
        "The plot was confusing and the ending felt flat.",
    ])
    by_theme = {c["theme"]: c for c in clusters}
    assert by_theme["plot"]["sentiment"] == {
        "positive": 0, "negative": 1, "neutral": 0, "total": 1}
    assert by_theme["humor"]["sentiment"]["positive"] == 1


def test_cluster_reviews_examples_are_strongest_first():
    clusters = cluster_reviews([
        "The plot was confusing and the ending felt flat.",
        "I loved the story, brilliant and wonderful plot twists.",
    ])
    plot = next(c for c in clusters if c["theme"] == "plot")
    assert plot["examples"][0] == (
        "I loved the story, brilliant and wonderful plot twists.")
    assert len(plot["examples"]) <= 2


def test_cluster_reviews_min_count_drops_rare_themes():
    clusters = cluster_reviews(
        ["The plot was confusing.", "Great cover art."],
        min_count=2)
    assert clusters == []


def test_cluster_reviews_empty():
    assert cluster_reviews([]) == []
    assert cluster_reviews(["", "   "]) == []


# --- per-product clustering -------------------------------------------------


def test_cluster_product_fallback_shape():
    result, meta = cluster_product(
        "Book A", [r["review"] for r in SAMPLE_ROWS[:3]])
    assert meta == {"source": "fallback"}
    assert result["product"] == "Book A"
    assert result["review_count"] == 3
    themes = {c["theme"] for c in result["themes"]}
    assert {"plot", "pacing", "humor"} <= themes


def test_cluster_product_empty_reviews():
    result, meta = cluster_product("Book A", [])
    assert result == {"product": "Book A", "review_count": 0, "themes": []}
    assert meta == {"source": "fallback"}


# --- LLM label refinement ---------------------------------------------------


def _fake_llm(payload):
    return json.dumps({"labels": json.loads(payload)})


def test_llm_renames_label():
    def fake(prompt):
        return json.dumps({"labels": {"plot": "Story & plot",
                                      "pacing": "pacing"}})
    result, meta = cluster_product(
        "Book A",
        ["The plot was confusing and the ending felt flat.",
         "Very enjoyable, but somewhat slow in the middle."],
        llm_client=fake)
    assert meta == {"source": "llm+fallback"}
    labels = [c["theme"] for c in result["themes"]]
    assert "Story & plot" in labels
    assert "plot" not in labels
    assert "pacing" in labels


def test_llm_merges_two_themes():
    def fake(prompt):
        return json.dumps({"labels": {"plot": "Story",
                                      "pacing": "Story"}})
    result, meta = cluster_product(
        "Book A",
        ["The plot was confusing and the ending felt flat.",
         "Very enjoyable, but somewhat slow in the middle."],
        llm_client=fake)
    assert meta == {"source": "llm+fallback"}
    story = next(c for c in result["themes"] if c["theme"] == "Story")
    # The second review mentions both plot ("middle") and pacing
    # ("slow"), so the merge adds 2 plot mentions + 1 pacing mention.
    assert story["review_count"] == 3
    assert story["mention_count"] == 3
    assert story["sentiment"]["total"] == 3


def test_llm_unknown_label_ignored():
    def fake(prompt):
        return json.dumps({"labels": {"not a theme": "Something new",
                                      "plot": "plot"}})
    result, meta = cluster_product(
        "Book A", ["The plot was confusing."],
        llm_client=fake)
    assert meta == {"source": "llm+fallback"}
    assert [c["theme"] for c in result["themes"]] == ["plot"]


def test_llm_failure_keeps_offline_labels():
    def fake(prompt):
        raise RuntimeError("boom")
    result, meta = cluster_product(
        "Book A", ["The plot was confusing."],
        llm_client=fake)
    assert meta["source"] == "fallback"
    assert "llm_error" in meta
    assert [c["theme"] for c in result["themes"]] == ["plot"]


def test_llm_bad_json_keeps_offline_labels():
    result, meta = cluster_product(
        "Book A", ["The plot was confusing."],
        llm_client=lambda prompt: "not json at all")
    assert meta["source"] == "fallback"
    assert "llm_error" in meta


def test_llm_missing_labels_object_keeps_offline_labels():
    result, meta = cluster_product(
        "Book A", ["The plot was confusing."],
        llm_client=lambda prompt: json.dumps({"themes": ["plot"]}))
    assert meta["source"] == "fallback"
    assert "llm_error" in meta


def test_llm_non_callable_rejected():
    result, meta = cluster_product(
        "Book A", ["The plot was confusing."],
        llm_client="not callable")
    assert meta["source"] == "fallback"
    assert "llm_error" in meta


def test_build_prompt_lists_themes_and_examples():
    clusters = cluster_reviews(
        ["The plot was confusing and the ending felt flat."])
    prompt = build_prompt("Book A", clusters)
    assert "plot" in prompt
    assert "The plot was confusing" in prompt
    assert "labels" in prompt


def test_apply_label_map_unmapped_kept():
    clusters = cluster_reviews(["The plot was confusing."])
    mapped = _apply_label_map(clusters, {})
    assert mapped == clusters


# --- CSV entry point --------------------------------------------------------


def test_cluster_csv_grouped(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS)
    results, meta = cluster_csv(path, group_column="title")
    assert [r["product"] for r in results] == ["Book A", "Book B"]
    assert results[0]["review_count"] == 3
    assert results[1]["review_count"] == 2
    assert meta == {"Book A": {"source": "fallback"},
                    "Book B": {"source": "fallback"}}


def test_cluster_csv_no_grouping(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS)
    results, meta = cluster_csv(path)
    assert len(results) == 1
    assert results[0]["product"] == ""
    assert results[0]["review_count"] == 5


def test_cluster_csv_missing_text_column(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS,
                      fieldnames=("title", "rating"))
    with pytest.raises(ValueError, match="column 'review' not in"):
        cluster_csv(path)


def test_cluster_csv_missing_group_column(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS)
    with pytest.raises(ValueError, match="column 'author' not in"):
        cluster_csv(path, group_column="author")


def test_cluster_csv_sample_file():
    sample = Path(__file__).parent / "sample_data" / "sample_reviews.csv"
    results, meta = cluster_csv(sample)
    assert len(results) == 1
    assert results[0]["review_count"] == 8
    themes = {c["theme"]: c for c in results[0]["themes"]}
    assert themes["plot"]["review_count"] == 3
    assert themes["humor"]["review_count"] == 1
    assert themes["pacing"]["review_count"] == 3


# --- CLI --------------------------------------------------------------------


def test_cli_writes_output_file(tmp_path, capsys):
    path = _write_csv(tmp_path, SAMPLE_ROWS)
    out = tmp_path / "themes.json"
    assert main(["--input", str(path), "--group-column", "title",
                 "--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [r["product"] for r in data] == ["Book A", "Book B"]
    assert "cluster sources" in capsys.readouterr().err


def test_cli_min_count(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS)
    out = tmp_path / "themes.json"
    assert main(["--input", str(path), "--group-column", "title",
                 "--min-count", "2", "--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    for result in data:
        for cluster in result["themes"]:
            assert cluster["review_count"] >= 2

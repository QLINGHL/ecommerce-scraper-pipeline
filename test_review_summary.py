"""Tests for review_summary.py (per-product review summarization).

Run:  PYTHONPATH=~/.local/lib/python3.12/site-packages \
      python -m pytest test_review_summary.py -q
"""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from review_summary import (  # noqa: E402
    build_prompt,
    extractive_summary,
    group_reviews,
    split_sentences,
    summarize_csv,
    summarize_product,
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
    {"title": "Book A", "review": "I loved this book, brilliant and funny.", "rating": "5"},
    {"title": "Book A", "review": "A wonderful, moving story. Highly recommended.", "rating": "5"},
    {"title": "Book A", "review": "Not good at all, boring and disappointing.", "rating": "1"},
    {"title": "Book B", "review": "It was okay, an average read.", "rating": "3"},
    {"title": "Book B", "review": "Very enjoyable, but somewhat slow in the middle.", "rating": "4"},
]


# --- sentence splitting ----------------------------------------------------


def test_split_sentences_keeps_punctuation():
    assert split_sentences("Great book. Really loved it! Slow start?") == [
        "Great book.", "Really loved it!", "Slow start?",
    ]


def test_split_sentences_empty():
    assert split_sentences("") == []
    assert split_sentences(None) == []


# --- grouping ---------------------------------------------------------------


def test_group_reviews_first_seen_order():
    grouped = group_reviews(SAMPLE_ROWS, "title", "review", "rating")
    assert list(grouped) == ["Book A", "Book B"]
    assert len(grouped["Book A"]["reviews"]) == 3
    assert grouped["Book A"]["ratings"] == ["5", "5", "1"]


def test_group_reviews_skips_empty_text():
    rows = [
        {"title": "Book A", "review": "", "rating": "5"},
        {"title": "Book A", "review": "Loved it.", "rating": "5"},
    ]
    grouped = group_reviews(rows, "title", "review", "rating")
    assert grouped["Book A"]["reviews"] == ["Loved it."]
    assert grouped["Book A"]["ratings"] == ["5"]


# --- offline extractive fallback --------------------------------------------


def test_extractive_summary_counts_and_rating():
    reviews = [r["review"] for r in SAMPLE_ROWS if r["title"] == "Book A"]
    summary, _ = summarize_product("Book A", reviews, ["5", "5", "1"])
    assert summary["review_count"] == 3
    assert summary["avg_rating"] == 3.67
    assert summary["sentiment"] == {
        "positive": 2, "negative": 1, "neutral": 0, "total": 3,
    }
    assert "3 reviews" in summary["summary"]
    assert "average rating 3.7/5" in summary["summary"]


def test_extractive_pros_and_cons_are_real_sentences():
    reviews = [r["review"] for r in SAMPLE_ROWS if r["title"] == "Book A"]
    summary, meta = summarize_product("Book A", reviews, ["5", "5", "1"])
    assert meta == {"source": "fallback"}
    assert any("loved" in p for p in summary["pros"])
    assert any("boring" in c for c in summary["cons"])
    assert len(summary["pros"]) <= 3 and len(summary["cons"]) <= 3


def test_extractive_no_rating_column():
    summary, _ = summarize_product("Book B", ["It was okay."])
    assert summary["avg_rating"] is None
    assert "average rating" not in summary["summary"]
    assert summary["sentiment"]["neutral"] == 1


def test_extractive_all_positive_overall_label():
    summary, _ = summarize_product(
        "Book C", ["Loved it, brilliant.", "Wonderful and amazing."])
    assert "overwhelmingly positive" in summary["summary"]
    assert summary["cons"] == []


def test_extractive_empty_reviews():
    summary, _ = summarize_product("Book D", [])
    assert summary["review_count"] == 0
    assert summary["avg_rating"] is None
    assert summary["pros"] == [] and summary["cons"] == []
    assert "no reviews" in summary["summary"]


def test_extractive_max_limits_respected():
    reviews = [
        "Loved it, brilliant and wonderful.",
        "Excellent, amazing, superb read.",
        "Great, fantastic, beautiful story.",
        "Wonderful, delightful, charming book.",
    ]
    summary, _ = summarize_product("Book E", reviews, max_pros=2)
    assert len(summary["pros"]) == 2


def test_extractive_theme_words_rank_repeated_themes_first():
    reviews = [
        "The plot was brilliant.",
        "The plot was wonderful and gripping.",
        "Lovely cover.",
    ]
    result = extractive_summary(
        "Book F", reviews,
        {"positive": 3, "negative": 0, "neutral": 0, "total": 3}, None)
    assert result["pros"][0] in (
        "The plot was brilliant.", "The plot was wonderful and gripping.")


def test_bad_rating_values_ignored():
    summary, _ = summarize_product(
        "Book G", ["Loved it.", "Terrible."], ["5", "not-a-number"])
    assert summary["avg_rating"] == 5.0


# --- LLM path ----------------------------------------------------------------


def test_llm_summary_used_when_valid():
    def fake_llm(prompt):
        assert "Book A" in prompt
        return json.dumps({
            "summary": "Readers mostly loved it, one hated it.",
            "pros": ["Brilliant and funny", "Moving story"],
            "cons": ["Boring for one reviewer"],
        })

    summary, meta = summarize_product(
        "Book A",
        [r["review"] for r in SAMPLE_ROWS if r["title"] == "Book A"],
        ["5", "5", "1"], llm_client=fake_llm)
    assert meta == {"source": "llm+fallback"}
    assert summary["summary"] == "Readers mostly loved it, one hated it."
    assert summary["pros"] == ["Brilliant and funny", "Moving story"]
    assert summary["cons"] == ["Boring for one reviewer"]
    # counts still come from the offline path
    assert summary["review_count"] == 3
    assert summary["avg_rating"] == 3.67


def test_llm_fenced_json_block_accepted():
    def fake_llm(prompt):
        return "Here it is:\n```json\n{\"summary\": \"Fine.\", \"pros\": [\"Good\"], \"cons\": []}\n```"

    summary, meta = summarize_product("Book A", ["Loved it, brilliant."],
                                      llm_client=fake_llm)
    assert meta == {"source": "llm+fallback"}
    assert summary["summary"] == "Fine."
    assert summary["pros"] == ["Good"]


def test_llm_partial_reply_keeps_offline_fields():
    def fake_llm(prompt):
        return json.dumps({"summary": "Mostly good.", "pros": "not a list"})

    summary, meta = summarize_product(
        "Book A", ["Loved it, brilliant.", "Terrible, boring."],
        llm_client=fake_llm)
    assert meta == {"source": "llm+fallback"}
    assert summary["summary"] == "Mostly good."
    assert summary["pros"]  # offline pros kept, not overwritten
    assert summary["cons"]


def test_llm_failure_falls_back_with_error():
    def broken_llm(prompt):
        raise RuntimeError("boom")

    summary, meta = summarize_product(
        "Book A", ["Loved it, brilliant."], llm_client=broken_llm)
    assert meta["source"] == "fallback"
    assert meta["llm_error"] == "boom"
    assert summary["pros"]


def test_llm_garbage_output_falls_back():
    def fake_llm(prompt):
        return "no json here at all"

    _, meta = summarize_product(
        "Book A", ["Loved it, brilliant."], llm_client=fake_llm)
    assert meta["source"] == "fallback"
    assert "llm_error" in meta


def test_build_prompt_mentions_limits():
    prompt = build_prompt("Book A", ["Loved it."], max_pros=5, max_cons=2)
    assert "at most 5" in prompt
    assert "at most 2" in prompt
    assert "Loved it." in prompt


# --- CSV end to end ----------------------------------------------------------


def test_summarize_csv_two_products(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS)
    summaries, meta = summarize_csv(path)
    assert [s["product"] for s in summaries] == ["Book A", "Book B"]
    assert summaries[0]["review_count"] == 3
    assert summaries[1]["review_count"] == 2
    assert summaries[1]["avg_rating"] == 3.5
    assert meta == {"Book A": {"source": "fallback"},
                    "Book B": {"source": "fallback"}}


def test_summarize_csv_sample_reviews_file():
    sample = Path(__file__).parent / "sample_data" / "sample_reviews.csv"
    summaries, _ = summarize_csv(sample, group_column="review",
                                 text_column="review", rating_column="rating")
    # sample file has no title column: grouping by the review text itself
    # puts every distinct review in its own group
    assert len(summaries) == 8
    assert all(s["review_count"] == 1 for s in summaries)


def test_summarize_csv_missing_text_column(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS,
                      fieldnames=("title", "rating"))
    with pytest.raises(ValueError, match="column 'review' not in"):
        summarize_csv(path)


def test_summarize_csv_missing_group_column(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS,
                      fieldnames=("review", "rating"))
    with pytest.raises(ValueError, match="column 'title' not in"):
        summarize_csv(path)


def test_summarize_csv_missing_rating_column_is_ignored(tmp_path):
    path = _write_csv(tmp_path, SAMPLE_ROWS,
                      fieldnames=("title", "review"))
    summaries, _ = summarize_csv(path)
    assert summaries[0]["avg_rating"] is None
    assert summaries[0]["review_count"] == 3


def test_cli_writes_json(tmp_path):
    import subprocess
    csv_path = _write_csv(tmp_path, SAMPLE_ROWS)
    out_path = tmp_path / "summaries.json"
    result = subprocess.run(
        [sys.executable, "review_summary.py", "--input", str(csv_path),
         "--output", str(out_path)],
        cwd=str(Path(__file__).parent),
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data) == 2
    assert data[0]["product"] == "Book A"
    assert "summary sources" in result.stderr

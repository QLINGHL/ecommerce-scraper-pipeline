"""Tests for csv_to_sqlite.py (CSV -> SQLite export).

Run:  python -m pytest test_csv_to_sqlite.py -q
"""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from csv_to_sqlite import (  # noqa: E402
    default_table_name,
    export_csv_to_sqlite,
    infer_column_type,
    main,
    normalize_headers,
)

BOOKS_CSV = (
    "title,price,rating,stock_count,upc\n"
    "It's Only the Himalayas,45.17,2,19,A22124811BFA8350\n"
    "Libertarianism for Beginners,51.33,2,19,A18A4F574854ACED\n"
    "Free Sample,0,5,,00123\n"
)


def write_csv(tmp_path, text=BOOKS_CSV, name="books.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def query(db_path, sql):
    connection = sqlite3.connect(db_path)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


def test_infer_column_type():
    assert infer_column_type(["1", "2", "-3", ""]) == "INTEGER"
    assert infer_column_type(["45.17", "0", "1e3"]) == "REAL"
    assert infer_column_type(["GBP", "USD"]) == "TEXT"
    assert infer_column_type(["1", "two"]) == "TEXT"
    assert infer_column_type(["", ""]) == "TEXT"


def test_leading_zero_codes_stay_text():
    # "00123" is an identifier, not the number 123.
    assert infer_column_type(["00123", "00456"]) == "TEXT"
    assert infer_column_type(["0", "7"]) == "INTEGER"


def test_export_infers_types_and_converts_values(tmp_path):
    csv_path = write_csv(tmp_path)
    summary = export_csv_to_sqlite(csv_path)
    assert summary["table"] == "books"
    assert summary["rows"] == 3
    assert summary["database"] == str(tmp_path / "books.db")
    types = {c["name"]: c["type"] for c in summary["columns"]}
    assert types == {
        "title": "TEXT",
        "price": "REAL",
        "rating": "INTEGER",
        "stock_count": "INTEGER",
        "upc": "TEXT",
    }
    rows = query(
        summary["database"],
        "SELECT title, price, rating, stock_count, upc FROM books ORDER BY price",
    )
    assert rows[0] == ("Free Sample", 0.0, 5, None, "00123")
    assert rows[1][1] == 45.17 and isinstance(rows[1][1], float)
    assert rows[1][2] == 2 and isinstance(rows[1][2], int)


def test_empty_cells_become_null(tmp_path):
    csv_path = write_csv(tmp_path)
    summary = export_csv_to_sqlite(csv_path)
    assert query(
        summary["database"],
        "SELECT COUNT(*) FROM books WHERE stock_count IS NULL",
    ) == [(1,)]


def test_no_infer_stores_text_verbatim(tmp_path):
    csv_path = write_csv(tmp_path)
    summary = export_csv_to_sqlite(csv_path, infer_types=False)
    assert {c["type"] for c in summary["columns"]} == {"TEXT"}
    rows = query(summary["database"], "SELECT price, rating FROM books LIMIT 1")
    assert rows == [("45.17", "2")]


def test_default_table_name_sanitizes_stem():
    assert default_table_name("output/books.csv") == "books"
    assert default_table_name("my-books 2026.csv") == "my_books_2026"
    assert default_table_name("2026-books.csv") == "table_2026_books"


def test_invalid_table_name_rejected(tmp_path):
    csv_path = write_csv(tmp_path)
    with pytest.raises(ValueError, match="invalid table name"):
        export_csv_to_sqlite(csv_path, table="books; DROP TABLE books")


def test_normalize_headers_handles_blanks_and_duplicates():
    assert normalize_headers(["title", "", "title", " title "]) == [
        "title",
        "column_2",
        "title_2",
        "title_3",
    ]


def test_duplicate_and_blank_headers_export(tmp_path):
    csv_path = write_csv(tmp_path, "name,,name\na,1,b\n")
    summary = export_csv_to_sqlite(csv_path)
    assert [c["name"] for c in summary["columns"]] == [
        "name",
        "column_2",
        "name_2",
    ]
    assert query(summary["database"], "SELECT * FROM books") == [("a", 1, "b")]


def test_header_only_csv_creates_empty_table(tmp_path):
    csv_path = write_csv(tmp_path, "title,price\n")
    summary = export_csv_to_sqlite(csv_path)
    assert summary["rows"] == 0
    assert query(summary["database"], "SELECT COUNT(*) FROM books") == [(0,)]


def test_empty_file_rejected(tmp_path):
    csv_path = write_csv(tmp_path, "")
    with pytest.raises(ValueError, match="no header row"):
        export_csv_to_sqlite(csv_path)


def test_row_with_extra_fields_rejected_with_line_number(tmp_path):
    csv_path = write_csv(tmp_path, "a,b\n1,2\n3,4,5\n")
    with pytest.raises(ValueError, match="line 3 has 3 fields"):
        export_csv_to_sqlite(csv_path)


def test_short_row_padded_with_null(tmp_path):
    csv_path = write_csv(tmp_path, "a,b,c\n1,2\n")
    summary = export_csv_to_sqlite(csv_path)
    assert query(summary["database"], "SELECT * FROM books") == [(1, 2, None)]


def test_if_exists_fail_is_default(tmp_path):
    csv_path = write_csv(tmp_path)
    export_csv_to_sqlite(csv_path)
    with pytest.raises(ValueError, match="already exists"):
        export_csv_to_sqlite(csv_path)


def test_if_exists_replace_reloads(tmp_path):
    csv_path = write_csv(tmp_path)
    export_csv_to_sqlite(csv_path)
    summary = export_csv_to_sqlite(csv_path, if_exists="replace")
    assert query(summary["database"], "SELECT COUNT(*) FROM books") == [(3,)]


def test_if_exists_append_adds_rows(tmp_path):
    csv_path = write_csv(tmp_path)
    export_csv_to_sqlite(csv_path)
    summary = export_csv_to_sqlite(csv_path, if_exists="append")
    assert summary["rows"] == 3
    assert query(summary["database"], "SELECT COUNT(*) FROM books") == [(6,)]


def test_append_with_mismatched_columns_rejected(tmp_path):
    csv_path = write_csv(tmp_path)
    export_csv_to_sqlite(csv_path)
    other = write_csv(tmp_path, "title,price\nX,1.5\n", name="other.csv")
    with pytest.raises(ValueError, match="do not match"):
        export_csv_to_sqlite(
            other, output_path=tmp_path / "books.db",
            table="books", if_exists="append",
        )


def test_index_created_on_requested_column(tmp_path):
    csv_path = write_csv(tmp_path)
    summary = export_csv_to_sqlite(csv_path, indexes=["upc"])
    assert summary["indexes"] == ["upc"]
    names = query(
        summary["database"],
        "SELECT name FROM sqlite_master WHERE type = 'index'",
    )
    assert names == [("idx_books_upc",)]


def test_unknown_index_column_rejected(tmp_path):
    csv_path = write_csv(tmp_path)
    with pytest.raises(ValueError, match="not in CSV header"):
        export_csv_to_sqlite(csv_path, indexes=["isbn"])


def test_bom_and_quoted_commas_survive(tmp_path):
    path = tmp_path / "books.csv"
    path.write_bytes(b'\xef\xbb\xbftitle,price\n"Life, After Life",10.5\n')
    summary = export_csv_to_sqlite(path)
    assert [c["name"] for c in summary["columns"]] == ["title", "price"]
    assert query(summary["database"], "SELECT title FROM books") == [
        ("Life, After Life",)
    ]


def test_cli_main_round_trip(tmp_path, capsys):
    csv_path = write_csv(tmp_path)
    assert main(["--input", str(csv_path), "--index", "upc"]) == 0
    out = capsys.readouterr().out
    assert '"table": "books"' in out
    assert '"rows": 3' in out
    # Second run without --if-exists fails cleanly with exit code 2.
    assert main(["--input", str(csv_path)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert main(["--input", str(csv_path), "--if-exists", "replace"]) == 0

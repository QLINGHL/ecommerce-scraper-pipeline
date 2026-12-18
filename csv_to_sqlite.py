#!/usr/bin/env python3
"""Export a scraped CSV dataset into a SQLite database.

The crawl writes flat files (``output/books.csv`` / ``books.json``),
which are fine for eyeballing but awkward the moment a question
needs a filter, a join, or an aggregate. This module loads a CSV
into a SQLite table so the dataset can be queried with SQL, while
keeping the same stdlib-only, no-key-needed spirit as
``sentiment.py`` and ``near_duplicates.py``.

Column types are inferred from the data, conservatively:

* ``INTEGER`` -- every non-empty value is an integer literal
  (``rating``, ``stock_count``).
* ``REAL`` -- every non-empty value is numeric and at least one
  has a decimal point or exponent (``price``).
* ``TEXT`` -- anything else, including digit strings with a
  leading zero (``"00123"`` is a code, not the number 123) and
  columns that are empty in every row.

Empty cells become SQL ``NULL``; with ``--no-infer`` every column
is ``TEXT`` and values are stored exactly as they appear in the
file (empty cells still become ``NULL``). A row with *more* fields
than the header is an error naming the line, rather than silently
dropping data; a short row is padded with ``NULL``.

Usage::

    # output/books.csv -> output/books.db, table "books"
    python csv_to_sqlite.py --input output/books.csv

    # explicit database / table, index the lookup column
    python csv_to_sqlite.py --input output/books.csv \\
        --output output/books.db --table books --index upc

    # then query it
    sqlite3 output/books.db \\
        "SELECT rating, COUNT(*), AVG(price) FROM books GROUP BY rating"

Re-running against an existing table fails by default; pass
``--if-exists replace`` to drop and reload, or ``--if-exists
append`` to add rows to a table whose columns match.
"""

import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

_INT_RE = re.compile(r"^[+-]?\d+$")
_REAL_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_TABLE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

IF_EXISTS_MODES = ("fail", "replace", "append")


def _is_int_literal(value):
    """True for integer literals, but not leading-zero codes.

    ``"0"`` and ``"-7"`` are integers; ``"00123"`` is an identifier
    that happens to be all digits and must stay TEXT so the zeros
    survive the round trip.
    """
    if not _INT_RE.match(value):
        return False
    digits = value.lstrip("+-")
    return len(digits) == 1 or not digits.startswith("0")


def _is_real_literal(value):
    if _is_int_literal(value):
        return True
    if not _REAL_RE.match(value):
        return False
    # Require a decimal point or exponent so plain digit strings
    # that failed the integer check (leading zeros) stay TEXT.
    return "." in value or "e" in value or "E" in value


def infer_column_type(values):
    """Infer INTEGER / REAL / TEXT from a column's raw strings."""
    present = [v for v in values if v != ""]
    if not present:
        return "TEXT"
    if all(_is_int_literal(v) for v in present):
        return "INTEGER"
    if all(_is_real_literal(v) for v in present):
        return "REAL"
    return "TEXT"


def _convert(value, column_type):
    if value == "":
        return None
    if column_type == "INTEGER":
        return int(value)
    if column_type == "REAL":
        return float(value)
    return value


def normalize_headers(headers):
    """Make header names usable as distinct column names.

    Blank headers become ``column_N`` (1-based position) and
    duplicates get ``_2``, ``_3`` ... suffixes, so no column is
    silently merged or dropped.
    """
    names = []
    seen = {}
    for position, header in enumerate(headers, start=1):
        name = (header or "").strip() or f"column_{position}"
        count = seen.get(name, 0) + 1
        seen[name] = count
        names.append(name if count == 1 else f"{name}_{count}")
    return names


def default_table_name(input_path):
    """Table name from the CSV file stem, made identifier-safe."""
    stem = Path(input_path).stem
    name = re.sub(r"[^A-Za-z0-9_]", "_", stem)
    if not name or name[0].isdigit():
        name = f"table_{name}" if name else "table"
    return name


def _quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def read_csv(input_path):
    """Return (headers, rows) with rows as lists of raw strings."""
    with open(input_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            headers = next(reader)
        except StopIteration:
            raise ValueError(f"{input_path}: empty file, no header row") from None
        if not headers or all(not h.strip() for h in headers):
            raise ValueError(f"{input_path}: header row is empty")
        rows = []
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue  # tolerate blank lines between records
            if len(row) > len(headers):
                raise ValueError(
                    f"{input_path}: line {line_number} has {len(row)} fields, "
                    f"header has {len(headers)}"
                )
            rows.append(row + [""] * (len(headers) - len(row)))
    return normalize_headers(headers), rows


def export_csv_to_sqlite(input_path, output_path=None, table=None,
                         if_exists="fail", infer_types=True, indexes=()):
    """Load *input_path* into a SQLite table; return a summary dict.

    ``output_path`` defaults to the input path with a ``.db``
    suffix and ``table`` to the sanitized file stem. ``indexes``
    names columns to index after the load.
    """
    if if_exists not in IF_EXISTS_MODES:
        raise ValueError(
            f"if_exists must be one of {IF_EXISTS_MODES}, got {if_exists!r}"
        )
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path else input_path.with_suffix(".db")
    table = table or default_table_name(input_path)
    if not _TABLE_RE.match(table):
        raise ValueError(
            f"invalid table name {table!r}: use letters, digits and "
            "underscores, starting with a letter or underscore"
        )

    headers, rows = read_csv(input_path)
    unknown = [name for name in indexes if name not in headers]
    if unknown:
        raise ValueError(
            f"index column(s) not in CSV header: {', '.join(unknown)} "
            f"(header: {', '.join(headers)})"
        )
    types = [
        infer_column_type([row[i] for row in rows]) if infer_types else "TEXT"
        for i in range(len(headers))
    ]

    connection = sqlite3.connect(output_path)
    try:
        with connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            if exists and if_exists == "fail":
                raise ValueError(
                    f"table {table!r} already exists in {output_path}; "
                    "pass if_exists='replace' or 'append' to reuse it"
                )
            if exists and if_exists == "append":
                existing = [
                    row[1]
                    for row in connection.execute(
                        f"PRAGMA table_info({_quote(table)})"
                    )
                ]
                if existing != headers:
                    raise ValueError(
                        f"cannot append to table {table!r}: existing columns "
                        f"{existing} do not match CSV header {headers}"
                    )
            if exists and if_exists == "replace":
                connection.execute(f"DROP TABLE {_quote(table)}")
                exists = None
            if not exists:
                columns = ", ".join(
                    f"{_quote(name)} {column_type}"
                    for name, column_type in zip(headers, types)
                )
                connection.execute(f"CREATE TABLE {_quote(table)} ({columns})")
            placeholders = ", ".join("?" * len(headers))
            connection.executemany(
                f"INSERT INTO {_quote(table)} VALUES ({placeholders})",
                [
                    [_convert(value, types[i]) for i, value in enumerate(row)]
                    for row in rows
                ],
            )
            for name in indexes:
                index_name = f"idx_{table}_{name}"
                connection.execute(
                    f"CREATE INDEX IF NOT EXISTS {_quote(index_name)} "
                    f"ON {_quote(table)} ({_quote(name)})"
                )
    finally:
        connection.close()

    return {
        "database": str(output_path),
        "table": table,
        "rows": len(rows),
        "columns": [
            {"name": name, "type": column_type}
            for name, column_type in zip(headers, types)
        ],
        "indexes": list(indexes),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export a CSV file into a SQLite database table."
    )
    parser.add_argument("--input", required=True, help="input CSV file")
    parser.add_argument(
        "--output",
        help="SQLite database file (default: input path with .db suffix)",
    )
    parser.add_argument(
        "--table", help="table name (default: sanitized CSV file stem)"
    )
    parser.add_argument(
        "--if-exists",
        choices=IF_EXISTS_MODES,
        default="fail",
        help="what to do when the table already exists (default: fail)",
    )
    parser.add_argument(
        "--no-infer",
        action="store_true",
        help="store every column as TEXT, exactly as written in the CSV",
    )
    parser.add_argument(
        "--index",
        action="append",
        default=[],
        metavar="COLUMN",
        help="create an index on this column (repeatable)",
    )
    args = parser.parse_args(argv)
    try:
        summary = export_csv_to_sqlite(
            args.input,
            output_path=args.output,
            table=args.table,
            if_exists=args.if_exists,
            infer_types=not args.no_infer,
            indexes=args.index,
        )
    except (OSError, ValueError, sqlite3.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

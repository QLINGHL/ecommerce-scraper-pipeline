# E-commerce Web Scraper & Data Pipeline

A production-style [Scrapy](https://scrapy.org/) project that crawls the full
product catalogue of [books.toscrape.com](https://books.toscrape.com),
cleans and deduplicates the raw HTML data through a three-stage item
pipeline, and exports tidy **CSV** and **JSON** datasets.

> **Target site note:** books.toscrape.com is a public sandbox created
> specifically for practising web scraping — no real store is scraped.
> The crawler still behaves politely (delay + AutoThrottle + robots.txt),
> the way it would against a real shop.

## What it does

1. **Crawl** — walks all 50 catalogue listing pages (~1,000 books),
   following the pager, then visits every book's detail page.
2. **Extract** — per book: title, price, star rating, availability,
   product URL, and the UPC (which only exists on the detail page).
3. **Clean** — a pipeline chain normalizes the messy raw strings:
   - price `£51.77` → `price=51.77`, `currency=GBP`
   - rating word `Three` → `3`
   - availability `In stock (22 available)` → `In stock`, `stock_count=22`
   - whitespace collapsed, UPC upper-cased
4. **Deduplicate** — records are deduplicated by UPC across the crawl.
5. **Validate** — incomplete records (missing title / price / UPC / URL)
   are dropped instead of polluting the export.
6. **Export** — feed exporters write `output/books.csv` and
   `output/books.json` automatically at the end of the crawl.

## Tech stack

- **Python 3.10+**
- **Scrapy 2.11+** — spider, item pipelines, feed exporters, AutoThrottle
- No database required; the pipeline pattern ports directly to
  pandas / SQL / Airflow-style ETL jobs.

## Project layout

```
ecommerce-scraper-pipeline/
├── scrapy.cfg
├── requirements.txt
├── bookstore_scraper/
│   ├── items.py                 # BookItem schema (raw + cleaned fields)
│   ├── pipelines.py             # clean -> dedupe -> validate stages
│   ├── settings.py              # politeness, pipelines, feed exports
│   └── spiders/
│       └── books_spider.py      # catalogue + detail page spider
├── sentiment.py                 # offline lexicon sentiment classifier (negation + intensifiers, stdlib only)
├── test_sentiment.py          # tests for sentiment.py
├── review_summary.py            # per-product review summary: LLM summary + pros/cons, offline extractive fallback (stdlib only)
├── test_review_summary.py     # tests for review_summary.py
├── theme_clusters.py            # review theme clustering: keyword themes + per-theme counts/sentiment/examples, LLM label refinement (stdlib only)
├── test_theme_clusters.py     # tests for theme_clusters.py
├── theme_discovery.py           # automatic theme discovery: recurring-term co-occurrence clustering, no fixed keyword map, LLM naming (stdlib only)
├── test_theme_discovery.py      # tests for theme_discovery.py
├── dataset_summary.py           # regenerate output/dataset_summary.md from books.csv (overview, rating distribution, price histogram, top-5, quality checks)
├── test_dataset_summary.py    # tests for dataset_summary.py
├── llm_extract.py               # LLM structured extraction: page text -> unified product JSON (offline parser fallback, no key needed)
├── test_llm_extract.py          # tests for llm_extract.py (fake LLM client, no key needed)
├── near_duplicates.py           # near-duplicate detection: word-frequency cosine similarity + union-find grouping (stdlib only)
├── test_near_duplicates.py      # tests for near_duplicates.py
├── csv_to_sqlite.py             # CSV -> SQLite export: conservative type inference, NULL for empty cells (stdlib only)
├── test_csv_to_sqlite.py        # tests for csv_to_sqlite.py
├── extract_emails.py            # standalone email-extraction utility
├── sample_data/
│   ├── sample_page.html         # sample input for extract_emails.py
│   └── sample_reviews.csv       # sample review input for sentiment.py
├── test_pipeline.py             # pipeline unit check on fake raw items
└── output/                      # books.csv / books.json / dataset_summary.md
                                 # books_with_sentiment.csv (derived: title-word sentiment)
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full crawl (~1,000 books, ~20 minutes at the polite default delay)
scrapy crawl books

# Quick smoke run — stop after 10 items
scrapy crawl books -s CLOSESPIDER_ITEMCOUNT=10
```

Results:

- `output/books.csv`
- `output/books.json`

## Review sentiment classification (offline lexicon)

`sentiment.py` classifies review text into positive / neutral /
negative with a small English polarity lexicon, negation handling
("not good" → negative) and intensifiers ("very good" scores higher
than "good"). No model, no key, stdlib only:

```bash
python sentiment.py --text "I loved this book, brilliant and funny"
# {"label": "positive", "score": 3.0, "positive": 3, "negative": 0}

# enrich any CSV that has a text column
python sentiment.py --input reviews.csv --text-column review \
    --output reviews_with_sentiment.csv
# adds sentiment + sentiment_score columns, prints the label summary

# demo on the bundled sample reviews (8 rows)
python sentiment.py --input sample_data/sample_reviews.csv \
    --text-column review --output /tmp/reviews_with_sentiment.csv
# summary: positive 4, negative 3, neutral 1

# tests (no key needed)
python -m pytest test_sentiment.py -q
```

One honest caveat, documented here rather than hidden: **the books
dataset itself has no review text** — books.toscrape.com ships no
reviews, and the crawl only collects title / price / rating /
availability / UPC. So `output/books_with_sentiment.csv` is a derived
file that classifies **title words** (e.g. "perfect", "dark") instead
of reviews, and it shows exactly what that limitation predicts:
1000 rows, **68 positive, 26 negative, 906 neutral** — titles carry
little sentiment. The classifier itself is built for real review text
(see `sample_data/sample_reviews.csv`); point it at a dataset that
actually has a review column and the same command works unchanged.

## Per-product review summaries

`review_summary.py` groups review rows by product and writes one
summary per product — a short paragraph, a pros list and a cons list,
plus review count, average rating and the sentiment breakdown from
`sentiment.py`. It complements that module rather than duplicating
it: `sentiment.py` classifies one text at a time; this one aggregates
a product's reviews into something readable. With no key it runs an
**extractive fallback**: each sentence is scored by its lexicon
sentiment plus a bonus for theme words (words recurring across the
product's reviews), and the highest-scoring positive / negative
sentences become pros / cons. With `OPENAI_API_KEY` set, `--llm`
asks an OpenAI-compatible model for the same JSON shape and validates
the reply — a bad or missing field keeps the offline value, and a
model failure degrades to the fallback instead of losing the summary:

```bash
python review_summary.py --input reviews.csv --group-column title
# [{"product": "...", "review_count": 8, "avg_rating": 3.25,
#   "sentiment": {"positive": 4, "negative": 3, "neutral": 1, "total": 8},
#   "summary": "8 reviews, average rating 3.2/5. Overall mixed: ...",
#   "pros": [...], "cons": [...], "source": "fallback"}]

python review_summary.py --input reviews.csv --group-column title \
    --llm --max-pros 5 --output summaries.json

# tests (no key needed; the LLM path uses a fake client)
python -m pytest test_review_summary.py -q
```

On the 8 bundled sample reviews (grouped under one product) the
fallback gives: 8 reviews, average rating 3.2/5, overall mixed
(4 positive, 3 negative, 1 neutral), top pro "Never boring, really
clever and engaging throughout.", top con "Not good at all, boring
and disappointing."

## Review theme clustering

`theme_clusters.py` shows *what* reviewers talk about: it assigns
each review sentence to one or more themes from a curated keyword
map (`plot`, `writing style`, `characters`, `pacing`, `emotional
impact`, `humor`, `value for money`, `physical quality`) and reports,
per theme, how many reviews mention it, how many sentences mention
it, the sentiment split of those mentions (from `sentiment.py`), and
the strongest example quotes. A sentence can belong to several
themes, so per-theme counts overlap -- they are mention counts, not
a partition. With `OPENAI_API_KEY` set, `--llm` asks an
OpenAI-compatible model to refine the theme *labels* only -- rename
a clumsy one, or merge two that mean the same thing. The model never
invents themes or changes counts: unknown labels are ignored, a
merge just adds the two clusters' counts together, and a model
failure keeps the offline labels:

```bash
python theme_clusters.py --input sample_data/sample_reviews.csv
# [{"product": "", "review_count": 8, "themes": [
#   {"theme": "plot", "review_count": 3, "mention_count": 3,
#    "sentiment": {"positive": 2, "negative": 1, "neutral": 0, "total": 3},
#    "examples": ["A wonderful, moving story."]}, ...]}]

python theme_clusters.py --input reviews.csv --group-column title \\
    --llm --max-examples 3 --output themes.json

# tests (no key needed; the LLM path uses a fake client)
python -m pytest test_theme_clusters.py -q
```

On the 8 bundled sample reviews the fallback finds 5 themes: plot
and pacing (3 reviews each, both 2 positive / 1 negative),
emotional impact (2 reviews, split 1 / 1), humor (1 review,
positive) and value for money (1 review, negative).

## Automatic theme discovery

`theme_clusters.py` needs its themes named in advance;
`theme_discovery.py` finds them. Content words (stopwords and pure
sentiment words removed, plurals folded) that recur in at least
`--min-count` reviews (default 2 -- a topic one reviewer mentioned
is an anecdote, not a theme) become candidates, terms that keep
co-occurring in the same sentence are clustered together, and each
cluster is reported like a `theme_clusters.py` theme: keyword list
with per-term review counts, review / mention counts, sentiment
split and strongest example quotes. Offline the label is the top
terms themselves (`battery / charge`); with `OPENAI_API_KEY` set,
`--llm` asks an OpenAI-compatible model to name each cluster
("battery life") or merge two that are one topic -- it never
invents a theme or changes a count, a merge unions the underlying
reviews, and a model failure keeps the term labels:

```bash
python theme_discovery.py --input reviews.csv
# [{"product": "", "review_count": 7, "themes": [
#   {"theme": "battery / charge",
#    "keywords": [{"term": "battery", "review_count": 3}, ...],
#    "review_count": 3, "mention_count": 3,
#    "sentiment": {"positive": 0, "negative": 2, "neutral": 1,
#                  "total": 3},
#    "examples": ["Battery life is terrible, ..."]}, ...]}]

python theme_discovery.py --input reviews.csv --group-column title \
    --llm --max-themes 5 --min-count 3 --output themes.json

# tests (no key needed; the LLM path uses a fake client)
python -m pytest test_theme_discovery.py -q
```

Honest limit: this is word co-occurrence, not a trained topic
model -- synonyms that never share a sentence ("battery" /
"runtime") land in different themes, and the 8 bundled sample
reviews share no recurring content word, so discovery on them
correctly returns no themes at the default `--min-count 2`.

## Dataset summary (with price histogram)

`dataset_summary.py` regenerates `output/dataset_summary.md` from the
crawl output — overview stats, rating distribution, top-5 most
expensive books, data-quality checks — plus a **price-distribution
histogram** (£5 bins, ASCII bar chart + counts table):

```bash
python dataset_summary.py
# Wrote output/dataset_summary.md (1000 books, 10 price bins)

python dataset_summary.py --bin-width 10 --output /tmp/summary.md

# tests (no key needed)
python -m pytest test_dataset_summary.py -q
```

The 1000-book catalogue is roughly uniform across £10–£60: every £5
bin holds 8–11% of the books, so no price point dominates.

## LLM structured extraction

`llm_extract.py` turns raw product-page text into the same unified
JSON record the pipeline produces. With no key it runs the offline
parser (same price / rating / availability rules as `pipelines.py`);
with `OPENAI_API_KEY` set, `--llm` sends the text to an
OpenAI-compatible model and cross-checks the reply against the offline
parser — a model failure never loses the record:

```bash
python llm_extract.py --input page.txt
cat page.txt | python llm_extract.py
python llm_extract.py --input page.txt --llm --output product.json

# tests (no key needed)
python -m pytest test_llm_extract.py -q
```

`extract_product` returns `(record, meta)`, where `meta` carries a
per-field `confidence` map over the eight record fields, so downstream
code can tell which values are confirmed and which need a human look:

- `high` — the model and the offline parser agree on the field;
- `low` — the model disagrees (the parser value is kept and the field
  is listed in `meta["uncertain_fields"]`), or the model alone supplied
  the value where the parser found nothing (unconfirmed);
- `none` — the model said nothing usable for this field;
- `parser-only` — no model ran, or the model path failed, so the field
  comes from the offline parser alone.

The parser is authoritative by design: a model reply can confirm a
field or fill a gap the parser missed, but it can never overwrite a
value the parser found.

## Near-duplicate detection

`near_duplicates.py` catches the duplicates UPC dedupe misses: same
product re-listed with slightly different text. It scores two texts
by **term-frequency cosine similarity** (word order ignored, case and
punctuation ignored) and groups rows at or above a threshold
(default 0.85) with union-find, so a chain A~B, B~C becomes one
group. Stdlib only, no key needed:

```bash
python near_duplicates.py --text-a "red leather wallet" \
    --text-b "red leather wallet handmade"
# {"similarity": 0.8660254037844387}

# report duplicate groups among the crawled titles
python near_duplicates.py --input output/books.csv \
    --text-column title --threshold 0.85 --report

# or write the CSV back with a duplicate_group column (0 = unique)
python near_duplicates.py --input output/books.csv \
    --text-column title --output output/books_deduped.csv

# tests (no key needed)
python -m pytest test_near_duplicates.py -q
```

On the real 1,000-title catalogue it finds 3 groups of 2 at 0.85 —
two of them honest borderline calls, documented here rather than
hidden: "Life" vs "Life After Life" (a one-word title clears the
threshold almost by definition) and two volumes of the same series
("The Wicked + The Divine, Vol. 1" vs "Vol. 3"). Short titles need
a higher threshold, or a minimum-word filter, before this is trusted
to auto-delete rows — the tool flags candidates; a human (or the
UPC check) makes the call.

## CSV → SQLite export

Flat CSV is fine for eyeballing, awkward for filtering or
aggregating. `csv_to_sqlite.py` loads a CSV into a SQLite table
(stdlib only) with conservative type inference: a column is
`INTEGER` or `REAL` only when every non-empty value parses as one,
digit strings with a leading zero (`"00123"`) stay `TEXT` so codes
survive, and empty cells become `NULL`. `--no-infer` stores
everything as `TEXT` verbatim.

```bash
# output/books.csv -> output/books.db, table "books", index on upc
python csv_to_sqlite.py --input output/books.csv --index upc

sqlite3 output/books.db \
    "SELECT rating, COUNT(*), ROUND(AVG(price), 2) FROM books GROUP BY rating"

# re-running against an existing table fails by default;
# reload from scratch or append rows instead:
python csv_to_sqlite.py --input output/books.csv --if-exists replace
python csv_to_sqlite.py --input output/books.csv --if-exists append

# tests (no key needed)
python -m pytest test_csv_to_sqlite.py -q
```

On the real catalogue it infers `price REAL`, `rating` /
`stock_count INTEGER`, everything else `TEXT`, and the loaded
table reproduces the dataset summary exactly (1,000 rows, average
price £35.07, £10.00–£59.99, 1,000 distinct UPCs). A row with more
fields than the header is rejected with its line number rather
than silently truncated; short rows are padded with `NULL`, and
duplicate or blank headers are renamed (`name_2`, `column_2`)
instead of being merged.

The copies in `output/` are from a **full crawl of all 1,000 books**
(no items dropped by validation). Headline numbers: prices run
£10.00–£59.99 (average £35.07), ratings spread across all five star
levels, 0 duplicate UPCs. The full breakdown — rating distribution,
top-5 most expensive, data-quality checks — is in
**[output/dataset_summary.md](output/dataset_summary.md)**.

### Sample output

First rows of the full-crawl `books.csv`:

| title | price | currency | rating | availability | stock_count | upc |
|---|---|---|---|---|---|---|
| It's Only the Himalayas | 45.17 | GBP | 2 | In stock | 19 | A22124811BFA8350 |
| Libertarianism for Beginners | 51.33 | GBP | 2 | In stock | 19 | A18A4F574854ACED |
| Mesaerion: The Best Science Fiction Stories 1800-1849 | 37.59 | GBP | 1 | In stock | 19 | E30F54CEA9B38190 |

Fields: `title`, `price` (float), `currency`, `rating` (1–5 int),
`availability`, `stock_count`, `upc`, `product_url`.

## Bonus utility: `extract_emails.py`

A small standalone script (no Scrapy needed) that extracts and dedupes
email addresses from any text/HTML file — handy for lead-list cleanup.
It lowercases addresses, strips trailing punctuation, and unwraps the
common `name [at] domain [dot] com` obfuscation.

```bash
python extract_emails.py sample_data/sample_page.html --stdout
# jane.doe@example-shop.com, sales@…, support@…, … (5 unique)
```

## Tests

```bash
python test_pipeline.py
```

Feeds fake raw items (including a duplicate and an incomplete record)
through the same clean → dedupe → validate logic the spider uses and
asserts the cleaned output.

## Politeness & ethics

- Descriptive user agent, `ROBOTSTXT_OBEY = True`
- `DOWNLOAD_DELAY = 1.0` with AutoThrottle, low concurrency
- HTTP cache enabled during development to avoid repeat hits
- The target is a designated practice site; point this spider at a real
  shop only with the owner's permission and that site's terms in mind.

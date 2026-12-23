"""Clean the extracted speeches and write PROCESSED_DIR/speeches.parquet.

Reads INTERIM_DIR/speeches_raw.parquet (from extract.py) and, for each speech:
  - turns the HTML into plain text, with one line per paragraph
  - works out how much of it was originally spoken in French
  - merges Reform, Canadian Alliance and PC with today's Conservatives (party_label)
  - tidies the section heading (section)

It drops rulings by the Chair, written questions and answers, formulaic procedural lines,
speeches under MIN_WORDS words and exact repeats. Independents and parties too small to
model are kept, with in_model = False. Run with:  python -m src.clean
"""

import html
import re
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from src.config import INTERIM_DIR, PROCESSED_DIR

IN_PATH = INTERIM_DIR / "speeches_raw.parquet"
OUT_PATH = PROCESSED_DIR / "speeches.parquet"

MIN_WORDS = 40
MAX_FORMULAIC_WORDS = 150  # longer speeches are kept even if they open with a set phrase
BATCH_ROWS = 10_000
WORKERS = 4

CONSERVATIVE = "Conservative lineage"
PARTY_LABELS = {
    "Conservative": CONSERVATIVE,
    "Reform": CONSERVATIVE,
    "Canadian Alliance": CONSERVATIVE,
    "Progressive Conservative": CONSERVATIVE,
}
# The Greens have only had 5 MPs, too few to hold speakers out.
MODEL_PARTIES = {"Liberal", CONSERVATIVE, "NDP", "Bloc"}

KEEP_COLUMNS = [
    "statement_id", "date", "session_id", "parliament", "session", "document_id", "sequence",
    "politician_id", "politician_name", "party", "riding", "province",
]
SCHEMA = pa.schema([
    ("statement_id", pa.int64()),
    ("date", pa.date32()),
    ("session_id", pa.string()),
    ("parliament", pa.int16()),
    ("session", pa.int16()),
    ("document_id", pa.int64()),
    ("sequence", pa.int32()),
    ("politician_id", pa.int64()),
    ("politician_name", pa.string()),
    ("party", pa.string()),
    ("riding", pa.string()),
    ("province", pa.string()),
    ("party_label", pa.string()),
    ("in_model", pa.bool_()),
    ("section", pa.string()),
    ("topic", pa.string()),
    ("french_share", pa.float32()),      # null when Hansard has no language tags (before 2006)
    ("french_original", pa.bool_()),     # mostly French; null when french_share is
    ("n_words", pa.int32()),
    ("text", pa.string()),
])

# --- Text -----------------------------------------------------------------------------

BLOCK_TAG = re.compile(r"</?(?:p|blockquote|br|li|ol|ul|div|h\d|table|tr|td)\b[^>]*>", re.I)
ANY_TAG = re.compile(r"</?[a-z][^>]*>", re.I)
ESCAPED_TAG = re.compile(r"</?em>")  # some 1990s speeches have these escaped as text
EDITOR_NOTE = re.compile(
    r"\[(?:Translation|English|French|Member spoke in [^\]]*|Technical difficulty[^\]]*)\]", re.I
)
# Lines such as "(Motion agreed to)", added by the Hansard editors rather than spoken.
STAGE_DIRECTION = re.compile(
    r"^\((?:Motions?|Amendments?|Clauses?|On clause|Title|Bill|Section|The House divided|"
    r"The sitting of the House|Questions answered orally)\b[^)\n]*\)$", re.M
)
SPACES = re.compile(r"[^\S\n]+")
LINE_BREAKS = re.compile(r"\s*\n\s*")
LANG_ATTR = re.compile(r'<[^>]*\bdata-originallang="(\w+)"[^>]*>')


def to_text(content: str) -> str:
    text = BLOCK_TAG.sub("\n", content.replace("\n", " "))
    text = html.unescape(ANY_TAG.sub("", text))
    text = EDITOR_NOTE.sub(" ", ESCAPED_TAG.sub("", text))
    text = LINE_BREAKS.sub("\n", SPACES.sub(" ", text)).strip()
    return LINE_BREAKS.sub("\n", STAGE_DIRECTION.sub("", text)).strip()


def french_share(content: str) -> float | None:
    """Share of the tagged words that were spoken in French, or None if nothing is tagged."""
    parts = LANG_ATTR.split(content)  # [before, lang, text, lang, text, ...]
    words = Counter()
    for lang, chunk in zip(parts[1::2], parts[2::2]):
        words[lang] += len(ANY_TAG.sub(" ", chunk).split())
    total = sum(words.values())
    return words["fr"] / total if total else None


# --- Headings -------------------------------------------------------------------------

SECTIONS = [(re.compile(pattern, re.I), name) for pattern, name in [
    (r"^oral questions?\b", "Oral Questions"),
    (r"^statements by members", "Statements by Members"),
    (r"^gover\w* (?:orders|business)|^business of supply", "Government Orders"),
    (r"^routines? proceedings", "Routine Proceedings"),
    (r"^private member", "Private Members' Business"),
    (r"adjournment", "Adjournment Proceedings"),
    (r"^(?:emergency|special) debate", "Emergency Debate"),
    (r"^speech from the throne", "Speech from the Throne"),
    (r"^orders of the day", "Orders of the Day"),
]]


def section_name(h1: str) -> str:
    return next((name for pattern, name in SECTIONS if pattern.search(h1.strip())), "Other")


# --- What to drop ---------------------------------------------------------------------

# "The Speaker", "The Assistant Deputy Chair", "Mr. Speaker Rota"; not the MP Ray Speaker.
CHAIR = re.compile(
    r"^(?:The |Mr\. |Madam )?(?:(?:Assistant|Deputy|Acting) )*(?:Speaker|Chair(?:man)?)\b", re.I
)
WRITTEN_QUESTION = re.compile(
    r"^\W*(?:questions? (?:on the order paper|passed as orders?\b|no\b)|starred questions)", re.I
)
FORMULAIC = re.compile("|".join([
    # applying one recorded vote to the next
    r"members who voted on the previous motion",
    r"\bappl(?:y|ying) (?:the )?(?:results? (?:of|from) )?(?:the |this |that )?(?:previous |last )?vote",
    r"(?:agrees?|consents?) (?:to|with) apply",
    # tabling reports, treaties and appointments
    r"I (?:have the honour|am pleased) to (?:present|table|lay)\b.{0,60}"
    r"in both official languages",
    r"pursuant to Standing Orders? (?:32|34|109)\b",
    # scheduling
    r"agreements? (?:could not be|has not been|have not been) reached under the provisions of "
    r"Standing Orders?",
    r"I ask that (?:all|the remaining) (?:the )?(?:remaining )?(?:questions|notices)\b.{0,60}stand",
    r"That, in relation to its study (?:on|of)",
]), re.I | re.S)


def drop_reason(who: str, h2: str, text: str, n_words: int) -> str | None:
    if CHAIR.match(who):
        return "chair"
    if WRITTEN_QUESTION.match(h2):
        return "written question or answer"
    if n_words < MIN_WORDS:
        return f"under {MIN_WORDS} words"
    if n_words <= MAX_FORMULAIC_WORDS and FORMULAIC.search(text):
        return "formulaic procedure"
    return None


# --- Pipeline -------------------------------------------------------------------------

def clean_batch(batch: pa.RecordBatch) -> tuple[list[dict], Counter]:
    kept, dropped = [], Counter()
    for row in batch.to_pylist():
        text = to_text(row["content_en"])
        n_words = len(text.split())
        reason = drop_reason(row["who_en"], row["h2"], text, n_words)
        if reason:
            dropped[reason] += 1
            continue
        label = PARTY_LABELS.get(row["party"], row["party"])
        share = french_share(row["content_en"])
        out = {c: row[c] for c in KEEP_COLUMNS}
        out.update(
            party_label=label,
            in_model=label in MODEL_PARTIES,
            section=section_name(row["h1"]),
            topic=row["h2"],
            french_share=share,
            french_original=None if share is None else share >= 0.5,
            n_words=n_words,
            text=text,
        )
        kept.append(out)
    return kept, dropped


def cleaned_batches(source: pq.ParquetFile):
    """Clean batches in parallel, in order, holding only a few in memory at a time."""
    columns = KEEP_COLUMNS + ["who_en", "h1", "h2", "content_en"]
    with ProcessPoolExecutor(WORKERS) as pool:
        pending = deque()
        for batch in source.iter_batches(BATCH_ROWS, columns=columns):
            pending.append(pool.submit(clean_batch, batch))
            if len(pending) > WORKERS * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_PATH.with_suffix(".parquet.tmp")
    source = pq.ParquetFile(IN_PATH)
    start, dropped, seen, total = time.time(), Counter(), set(), 0

    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        for rows, batch_dropped in cleaned_batches(source):
            dropped += batch_dropped
            unique = []
            for row in rows:
                key = hash((row["date"], row["politician_id"], row["text"]))
                if key in seen:
                    dropped["exact repeat"] += 1
                else:
                    seen.add(key)
                    unique.append(row)
            writer.write_table(pa.Table.from_pylist(unique, schema=SCHEMA))
            total += len(unique)

    n_raw = source.metadata.num_rows
    assert total + sum(dropped.values()) == n_raw, "some speeches are unaccounted for"
    check(tmp_path, total)
    tmp_path.replace(OUT_PATH)  # only replace the old file once the new one passes

    print(f"\nRead {n_raw:,} speeches")
    for reason, n in dropped.most_common():
        print(f"  dropped {n:>7,} ({n / n_raw:5.1%})  {reason}")
    print(f"Wrote {total:,} speeches to {OUT_PATH} in {time.time() - start:.0f}s")


def check(path, expected_rows: int) -> None:
    """Fail loudly if the file is not what the rest of the pipeline expects."""
    df = pq.read_table(
        path, columns=["statement_id", "date", "party", "party_label", "in_model", "n_words",
                       "section", "french_original", "politician_id"],
    ).to_pandas()
    assert len(df) == expected_rows, "row count mismatch"
    assert df["statement_id"].is_unique, "duplicate statement ids"
    assert df["n_words"].min() >= MIN_WORDS, "short speeches got through"
    assert set(df.loc[df["in_model"], "party_label"]) == MODEL_PARTIES, "unexpected model parties"
    assert not df["party_label"].isin(PARTY_LABELS).any(), "unmerged Conservative parties"

    print("Speeches and MPs per party label:")
    print(df.groupby("party_label").agg(
        speeches=("statement_id", "size"), mps=("politician_id", "nunique"),
        in_model=("in_model", "first"),
    ).sort_values("speeches", ascending=False).to_string())
    print("\nSpeeches per section:")
    print(df["section"].value_counts().to_string())
    tagged = df[df["french_original"].notna()]
    print(f"\nLanguage known for {len(tagged) / len(df):.0%} of speeches; "
          f"originally French: {tagged['french_original'].astype(bool).mean():.1%}")


if __name__ == "__main__":
    main()

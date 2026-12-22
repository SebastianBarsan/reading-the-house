"""Extract House of Commons speeches with each MP's party into a Parquet file.

Reads the local openparliament database and writes INTERIM_DIR/speeches_raw.parquet:
one row per non-procedural statement by a sitting MP in a House debate (committee
evidence is left out). The party is the one the MP sat for on the day of the speech,
taken from the MP's term record (core_electedmember) the statement links to.

Text is kept as the original HTML; cleaning, filtering and party merging happen in
clean.py. Run with:  python -m src.extract
"""

import time

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import create_engine, text

from src.config import INTERIM_DIR, db_url

OUT_PATH = INTERIM_DIR / "speeches_raw.parquet"
CHUNK_ROWS = 50_000

QUERY = text("""
    SELECT
        s.id              AS statement_id,
        d.date            AS date,
        s.time            AS time,
        d.session_id      AS session_id,
        se.parliamentnum  AS parliament,
        se.sessnum        AS session,
        s.document_id     AS document_id,
        s.sequence        AS sequence,
        s.politician_id   AS politician_id,
        po.name           AS politician_name,
        s.who_en          AS who_en,
        pa.short_name_en  AS party,
        r.name_en         AS riding,
        r.province        AS province,
        s.statement_type  AS statement_type,
        s.h1_en           AS h1,
        s.h2_en           AS h2,
        s.wordcount       AS wordcount,
        s.content_en      AS content_en
    FROM hansards_statement s
    JOIN hansards_document d   ON d.id = s.document_id
    JOIN core_session se       ON se.id = d.session_id
    JOIN core_electedmember m  ON m.id = s.member_id
    JOIN core_party pa         ON pa.id = m.party_id
    JOIN core_politician po    ON po.id = s.politician_id
    LEFT JOIN core_riding r    ON r.id = m.riding_id
    WHERE d.document_type = 'D'
      AND NOT s.procedural
      AND s.content_en IS NOT NULL
    ORDER BY d.date, s.document_id, s.sequence
""")

SCHEMA = pa.schema([
    ("statement_id", pa.int64()),
    ("date", pa.date32()),
    ("time", pa.timestamp("us", tz="UTC")),
    ("session_id", pa.string()),
    ("parliament", pa.int16()),
    ("session", pa.int16()),
    ("document_id", pa.int64()),
    ("sequence", pa.int32()),
    ("politician_id", pa.int64()),
    ("politician_name", pa.string()),
    ("who_en", pa.string()),
    ("party", pa.string()),
    ("riding", pa.string()),
    ("province", pa.string()),
    ("statement_type", pa.string()),
    ("h1", pa.string()),
    ("h2", pa.string()),
    ("wordcount", pa.int32()),
    ("content_en", pa.string()),
])


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_PATH.with_suffix(".parquet.tmp")
    engine = create_engine(db_url())
    start, total = time.time(), 0

    # Stream with a server-side cursor so the ~1.3 GB of text never sits in memory at once.
    with engine.connect() as conn, pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        result = conn.execution_options(stream_results=True, yield_per=CHUNK_ROWS).execute(QUERY)
        cols = list(result.keys())
        for rows in result.partitions():
            table = pa.Table.from_pylist([dict(zip(cols, row)) for row in rows], schema=SCHEMA)
            writer.write_table(table)
            total += len(rows)
            print(f"  {total:>9,} rows  ({time.time() - start:5.0f}s)", flush=True)
    engine.dispose()

    tmp_path.replace(OUT_PATH)  # only replace the old file once the new one is complete
    check(OUT_PATH, total)
    print(f"Wrote {total:,} speeches to {OUT_PATH} in {time.time() - start:.0f}s")


def check(path, expected_rows: int) -> None:
    """Fail loudly if the file is not what the rest of the pipeline expects."""
    t = pq.read_table(path, columns=["statement_id", "party", "date"])
    assert t.num_rows == expected_rows, "row count mismatch"
    assert t.column("party").null_count == 0, "speeches without a party"
    ids = t.column("statement_id")
    assert len(ids.unique()) == len(ids), "duplicate statement ids"
    df = t.to_pandas()
    print("\nSpeeches per party:")
    print(df["party"].value_counts().to_string())
    print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")


if __name__ == "__main__":
    main()

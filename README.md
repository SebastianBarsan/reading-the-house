# Reading the House

Can a model tell an MP's party from what they say in the House of Commons? And has that
gotten easier since 1994? This project trains party classifiers on Canadian Hansard
speeches and uses how well they do in each parliamentary session as a measure of
polarization.

**Status:** work in progress.

## Questions

1. How accurately can a model predict an MP's party from a single speech, and which words
   give each party away?
2. Has party language become more distinct since 1994, and did it shift around elections,
   minority governments or the pandemic?

## Data

All speeches come from the [openparliament.ca](https://openparliament.ca/data-download/)
database dump, which covers every House of Commons Hansard since 1994. Thanks to
openparliament.ca for making this data available.

The data is **not** stored in this repo. Scripts read and write under `DATA_DIR`
(default `C:/data/reading-the-house`, set in `.env`), which should be outside any
synced folder such as OneDrive.

## Setup

```bash
cp .env.example .env          # edit DATA_DIR if needed
uv sync --extra dev           # or: pip install -e ".[dev]"
docker compose up -d          # Postgres with data stored under DATA_DIR
```

Restoring the dump and building `speeches.parquet` is covered in the pipeline scripts
under `src/` (coming soon).

## Layout

```
src/            pipeline: extract, clean, split, baseline, train, polarization
notebooks/      exploration and error analysis
app/            Streamlit dashboard
reports/figures charts for the write-up
```

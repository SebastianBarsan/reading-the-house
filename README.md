# Reading the House

**Try it now: [reading-the-house-docs.vercel.app](https://reading-the-house-docs.vercel.app)**

Can a model tell an MP's party from what they say in the House of Commons? And has that
gotten easier since 1994? This project trains party classifiers on Canadian Hansard
speeches and uses how well they do in each parliamentary session as a measure of
polarization.

The results are written up as a web page in `docs/`, where you can also try the model on
your own text. It runs in the browser, so nothing you type leaves the page.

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

You need Python 3.12 or newer, PostgreSQL 17, and Git Bash (for the restore script).
Node.js is only needed to check the web page. The commands below are for PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

PostgreSQL runs locally as a Windows service, with its data directory under
`DATA_DIR/pgdata`. Install it with:

```powershell
winget install --id PostgreSQL.PostgreSQL.17 --override "--mode unattended --superpassword <password> --datadir C:\data\reading-the-house\pgdata --disable-components stackbuilder"
```

Put that password in `.env` as `PG_SUPERPASSWORD`, and choose another one as `PGPASSWORD`
for the ordinary role that owns the database. Then create both, as the `postgres` user:

```sql
CREATE ROLE rth LOGIN PASSWORD '<PGPASSWORD>';
CREATE DATABASE openparliament OWNER rth;
```

Download the dump to `DATA_DIR/raw/openparliament.public.sql.bz2` and restore it from Git
Bash with `bash scripts/restore.sh`.

## Running the pipeline

Run these from the top of the repo, in this order. Each script's docstring explains what it
does and its options.

```powershell
# Data
python -m src.extract            # database -> speeches_raw.parquet
python -m src.clean              # plain text, party labels, filtering
python -m src.mask               # hide party, MP and riding names
python -m src.split              # train, validation and test

# Party classifier
python -m src.baseline --split speaker --text masked
python -m src.language           # estimate which speeches were given in French
python -m src.baseline --split speaker --text masked --balance-language   # the main model
python -m src.combine_speeches   # several speeches by one MP
python -m src.error_analysis

# Comparisons
python -m src.baseline --split speaker --text original
python -m src.baseline --split speaker --text masked --french-only
python -m src.baseline --split time --text masked
python -m src.baseline --split time --text original
python -m src.french_check

# Polarization
python -m src.polarization
python -m src.plot_polarization

# Web page
python -m src.export_web
python -m tests.check_web        # the page's model and numbers match the originals
```

`src.export_web` also reads `reports/error_causes.csv`, which no script creates: it gives a
cause for each of the 50 mistakes that `src.error_analysis` samples.

To see the page, run `python -m http.server --directory docs` and open
<http://localhost:8000>.

## Layout

```
src/             the pipeline
scripts/         restore the database dump, free up disk space
tests/           checks for the web page
reports/         result tables
reports/figures/ charts
docs/            the web page
```

## Licence

The code is under the [MIT License](LICENSE). It does not cover the speeches in
`docs/results/examples.json`, which come from the House of Commons Hansard via
openparliament.ca and are reproduced under the
[Speaker's permission](https://www.ourcommons.ca/en/important-notices) for non-commercial use.
Names in them have been masked. This is not an official publication of the House of Commons.

The fonts and D3 in `docs/` have their own licences, included beside them.

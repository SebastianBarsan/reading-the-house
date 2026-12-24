"""Export the results, the model and the example speeches used by the web page in docs/.

Every number on the page comes from here, so rerun this after rerunning an analysis. The model
is stored compactly (16-bit weights) and the masking rules are translated from Python to
JavaScript regular expressions; tests/check_web.py confirms both behave like the originals.

Run with:  python -m src.export_web
"""

import json

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import mask
from src.baseline import REPORTS_DIR
from src.config import MODELS_DIR, PROCESSED_DIR, REPO_DIR

OUT_DIR = REPO_DIR / "docs" / "results"
MODEL_PATH = MODELS_DIR / "baseline_speaker_masked_balanced.joblib"
SHORT = {"Conservative lineage": "Conservative"}

# Held-out MPs only, chosen by hand to be readable. The model gets 15 of the 16 quiz speeches
# right, better than its real 65%: they are examples, not a random sample.
QUIZ = [730690, 4153498, 4832675, 4789229, 4038574, 4836174, 594732, 4118863,
        4884393, 4118275, 4021471, 643425, 5126094, 4175704, 3988483, 4421464]
TRIPLES = [  # three speeches by one MP in one session
    [4196767, 4144295, 4208121],
    [5102724, 5075474, 4798061],
    [4592863, 4520529, 4604280],
    [713923, 737464, 714239],
]


# --- Masking rules --------------------------------------------------------------------

LETTER = r"\p{L}\p{N}_"
BOUNDARY = rf"(?:(?<![{LETTER}])(?=[{LETTER}])|(?<=[{LETTER}])(?![{LETTER}]))"


def to_js(pattern: str) -> str:
    """Translate one of src.mask's patterns to JavaScript (with the "u" flag), where \\w and
    \\b only know ASCII letters and needless escapes are errors."""
    out, i, in_class = [], 0, False
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            e = pattern[i + 1]
            i += 2
            if e == "w":
                out.append(LETTER if in_class else f"[{LETTER}]")
            elif e == "b":
                out.append(BOUNDARY)
            elif e in "sd" or e in r"^$\.*+?()[]{}|/" or (e == "-" and in_class):
                out.append("\\" + e)
            else:
                assert not e.isalnum(), f"untranslated escape \\{e}"
                out.append(e)
            continue
        if c == "[" and not in_class:
            in_class = True
        elif c == "]" and in_class:
            in_class = False
        out.append(c)
        i += 1
    return "".join(out)


def masking_rules() -> list[dict]:
    """The steps of Masker.__call__, in order, for the current Parliament."""
    names = pq.read_table(PROCESSED_DIR / "speeches.parquet", columns=["politician_name", "riding"])
    m = mask.Masker(*(names.column(c).unique().to_pylist() for c in names.column_names))
    steps = [(m.compound, "[RIDING]"), (m.referred, "$1[RIDING]"),
             (mask.UNLISTED_RIDING, "$1for [RIDING]"), (m.full_name, "[MP]"),
             (m.titled, "$1[MP]"), (m.shared, "[MP]"), (m.leader, "[MP]"),
             (mask.PARTY, "[PARTY]")]
    return [{"pattern": to_js(p.pattern), "replace": r} for p, r in steps]


# --- Model ----------------------------------------------------------------------------

def write_model() -> dict:
    saved = joblib.load(MODEL_PATH)
    model, vectorizer = saved["model"], saved["vectorizer"]
    # Only differences between parties matter, so centring changes no prediction.
    weights = model.coef_ - model.coef_.mean(axis=0)
    table = np.vstack([vectorizer.idf_, weights])  # one row for idf, then one per party
    scale = np.abs(table).max(axis=1) / 32767
    (OUT_DIR / "weights.bin").write_bytes(
        np.round(table / scale[:, None]).astype("<i2").tobytes())
    terms = vectorizer.get_feature_names_out()
    assert not any("\n" in t for t in terms)
    (OUT_DIR / "terms.txt").write_bytes("\n".join(terms).encode("utf-8"))
    return {"parties": [SHORT.get(c, c) for c in model.classes_], "terms": len(terms),
            "scale": scale.tolist(), "intercept": model.intercept_.tolist()}


# --- Results and examples -------------------------------------------------------------

def table(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / f"{name}.csv").replace(SHORT).rename(
        columns=lambda c: c.replace("Conservative lineage", "Conservative"))


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def results() -> dict:
    index = table("polarization_index")
    keep = ["main", "opposition", "lib_con", "party_pooled"]
    causes = table("error_causes")["cause"].value_counts()
    speeches = pq.read_table(PROCESSED_DIR / "speeches.parquet",
                             columns=["in_model", "politician_id", "date", "n_words"]).to_pandas()
    speeches = speeches[speeches["in_model"]]
    return {
        "facts": {"speeches": len(speeches), "mps": int(speeches["politician_id"].nunique()),
                  "words": int(speeches["n_words"].sum()),
                  "first": str(speeches["date"].min()), "last": str(speeches["date"].max())},
        "index": records(index[index["variant"].isin(keep)][
            ["variant", "session", "start", "end", "government", "index", "low", "high",
             "chance", "fewest_mps"]]),
        "trend": records(table("polarization_trend")),
        "transfer": records(table("polarization_transfer")[
            ["trained_on", "tested_on", "accuracy", "low", "high"]]),
        "control": records(table("government_control")),
        "combined": records(table("combined_speeches")),
        "confusion": records(table("confusion_matrix")),
        "by_government": records(table("errors_by_government")),
        "causes": [{"cause": c, "count": int(n)} for c, n in causes.items()],
    }


def examples() -> dict:
    ids = QUIZ + [i for group in TRIPLES for i in group]
    meta = pq.read_table(PROCESSED_DIR / "speeches.parquet", columns=[
        "statement_id", "date", "session_id", "politician_id", "politician_name", "party",
        "party_label", "text"], filters=[("statement_id", "in", ids)]).to_pandas()
    masked = pq.read_table(PROCESSED_DIR / "masked.parquet", columns=[
        "statement_id", "text_masked"], filters=[("statement_id", "in", ids)]).to_pandas()
    splits = pd.read_parquet(PROCESSED_DIR / "splits.parquet")
    df = meta.merge(masked).merge(splits).set_index("statement_id")
    assert (df["speaker_split"] == "test").all(), "examples must come from held-out MPs"

    def one(i):
        r = df.loc[i]
        return {"id": i, "date": str(r["date"]), "session": r["session_id"],
                "mp": r["politician_name"], "party": r["party"],
                "label": SHORT.get(r["party_label"], r["party_label"]), "text": r["text_masked"]}

    for group in TRIPLES:
        g = df.loc[group]
        assert g["politician_id"].nunique() == g["session_id"].nunique() == 1
    return {"quiz": [one(i) for i in QUIZ], "triples": [[one(i) for i in g] for g in TRIPLES]}


def write_json(name: str, value) -> None:
    (OUT_DIR / name).write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")),
                                encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json("model.json", {**write_model(), "masking": masking_rules()})
    write_json("results.json", results())
    write_json("examples.json", examples())
    for path in sorted(OUT_DIR.iterdir()):
        print(f"{path.name:<15} {path.stat().st_size / 1024:8.0f} KB")


if __name__ == "__main__":
    main()

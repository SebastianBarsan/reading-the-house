"""Baselines: majority class, then TF-IDF + logistic regression.

For one split and one version of the text, this learns the vocabulary and weights from the
training speeches, picks the regularization strength on the validation speeches, and scores
the chosen model once on the test speeches. Scores are appended to reports/baseline_results.csv
and the top words per party are written next to it. Run with:

    python -m src.baseline --split speaker --text masked
    python -m src.baseline --split time --text original
    python -m src.baseline --split speaker --text masked --french-only
    python -m src.baseline --split speaker --text masked --balance-language
"""

import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One thread per process: the fits run side by side, and extra threads only slow them down.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from src.config import INTERIM_DIR, MODELS_DIR, PROCESSED_DIR, REPO_DIR

REPORTS_DIR = REPO_DIR / "reports"
RESULTS_PATH = REPORTS_DIR / "baseline_results.csv"
SOURCES = {"original": ("speeches.parquet", "text"), "masked": ("masked.parquet", "text_masked")}

# Words of two letters or more (no bare numbers), plus the mask tokens.
TOKEN = r"\[(?:party|mp|riding)\]|[^\W\d_][\w'’]+"
VOCAB_SAMPLE = 50_000    # training speeches used to choose the vocabulary
MAX_FEATURES = 50_000    # words and two-word phrases
MIN_MPS = 15             # a term must be used by this many MPs, so it can't identify one person
ALPHAS = [3.0, 1.0, 0.3]  # regularization strengths to try, strong to weak
MAX_ITER, TOL = 500, 1e-4  # a stricter tolerance gave the same validation score
TEXT_WORKERS, FIT_WORKERS = 5, 3
PARTS = ["train", "val", "test"]
SEED = 0


# --- Features -------------------------------------------------------------------------

def read_texts(source: str, row_group: int, rows: np.ndarray) -> list[str]:
    file, column = SOURCES[source]
    table = pq.ParquetFile(PROCESSED_DIR / file).read_row_group(row_group, columns=[column])
    return table.column(0).take(rows).to_pylist()


def by_row_group(df: pd.DataFrame):
    for group, part in df.groupby("row_group", sort=True):
        yield group, part["row"].to_numpy()


def choose_vocabulary(df: pd.DataFrame, source: str) -> TfidfVectorizer:
    """Fit TF-IDF on a training sample, keeping the commonest terms that enough MPs use."""
    train = df[df["part"] == "train"]
    sample = train.sample(min(VOCAB_SAMPLE, len(train)), random_state=SEED).sort_index()
    texts = (t for group, rows in by_row_group(sample) for t in read_texts(source, group, rows))
    vectorizer = CountVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), dtype=np.int32,
                                 min_df=15, binary=True)
    used = vectorizer.fit_transform(texts)
    mp, _ = pd.factorize(sample["politician_id"])
    mp_rows = sp.csr_matrix((np.ones(len(mp), np.int32), (mp, np.arange(len(mp)))))
    n_mps = (mp_rows @ used).getnnz(axis=0)
    n_speeches = np.asarray(used.sum(axis=0)).ravel()
    enough = np.flatnonzero(n_mps >= min(MIN_MPS, 0.1 * mp_rows.shape[0]))
    top = enough[np.argsort(-n_speeches[enough], kind="stable")[:MAX_FEATURES]]
    vocabulary = sorted(vectorizer.get_feature_names_out()[top])
    texts = (t for group, rows in by_row_group(sample) for t in read_texts(source, group, rows))
    return TfidfVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), dtype=np.float32,
                           vocabulary=vocabulary, sublinear_tf=True).fit(texts)


def tfidf_chunk(args) -> sp.csr_matrix:
    source, row_group, rows, vectorizer = args
    return vectorizer.transform(read_texts(source, row_group, rows))


def write_features(df: pd.DataFrame, source: str, folder: Path) -> TfidfVectorizer:
    """Save the TF-IDF matrix of each part to disk, so it never has to fit in memory.

    The vocabulary and IDF weights come from training speeches only.
    """
    vectorizer = choose_vocabulary(df, source)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    with ProcessPoolExecutor(TEXT_WORKERS) as pool:
        for part in PARTS:
            jobs = [(source, group, rows, vectorizer)
                    for group, rows in by_row_group(df[df["part"] == part])]
            lengths = [np.zeros(1, np.int64)]
            with open(folder / f"{part}_data", "wb") as data, \
                    open(folder / f"{part}_indices", "wb") as indices:
                for X in pool.map(tfidf_chunk, jobs):
                    X.data.astype(np.float32).tofile(data)
                    X.indices.astype(np.int32).tofile(indices)
                    lengths.append(np.diff(X.indptr))
            np.concatenate(lengths).cumsum().astype(np.int32).tofile(folder / f"{part}_indptr")
    joblib.dump(vectorizer, folder / "vectorizer.joblib")
    return vectorizer


def load_features(folder: Path, part: str, n_terms: int) -> sp.csr_matrix:
    """Open a saved matrix without reading it into memory; processes share the same pages."""
    data = np.memmap(folder / f"{part}_data", np.float32, "r")
    indices = np.memmap(folder / f"{part}_indices", np.int32, "r")
    indptr = np.fromfile(folder / f"{part}_indptr", np.int32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, n_terms), copy=False)


def fit(args) -> LogisticRegression:
    folder, n_terms, y_train, alpha, *weights = args
    X = load_features(folder, "train", n_terms)
    if weights and weights[0] is not None:
        model = LogisticRegression(alpha=alpha, max_iter=MAX_ITER, tol=TOL)
        return model.fit(X, y_train, sample_weight=weights[0])
    # Balanced weights: parties count equally in training, whatever their number of seats.
    model = LogisticRegression(class_weight="balanced", alpha=alpha, max_iter=MAX_ITER, tol=TOL)
    return model.fit(X, y_train)


def language_weights(y: np.ndarray, french_prob: np.ndarray) -> np.ndarray:
    """Weights that make French and English count equally within each party but the Bloc.

    Parties still count equally overall. The Bloc speaks French almost only, so it cannot be
    balanced, but this makes French speeches by other parties common enough that sounding
    translated is much weaker evidence for the Bloc.
    """
    weights = np.empty(len(y))
    for party in np.unique(y):
        rows = y == party
        french = french_prob[rows]
        share = np.ones(rows.sum())
        if party != "Bloc":
            share = french / french.sum() + (1 - french) / (1 - french).sum()
        weights[rows] = share / share.sum() * len(y) / len(np.unique(y))
    return weights


# --- Scores ---------------------------------------------------------------------------

def scores_from(cm: np.ndarray) -> dict:
    """Accuracy, macro F1 and per-class F1 from a confusion matrix (rows are the truth)."""
    hits = np.diagonal(cm, axis1=-2, axis2=-1)
    f1 = 2 * hits / np.maximum(cm.sum(-1) + cm.sum(-2), 1)
    return {"accuracy": hits.sum(-1) / cm.sum((-2, -1)), "macro_f1": f1.mean(-1), "f1": f1}


def evaluate(y, pred, mps, classes) -> dict:
    """Scores with a 95% interval from resampling MPs, since one MP's speeches are alike."""
    out = scores_from(confusion_matrix(y, pred, labels=classes))
    codes, _ = pd.factorize(mps)
    k = len(classes)
    index = {c: i for i, c in enumerate(classes)}
    cell = pd.Series(y).map(index).to_numpy() * k + pd.Series(pred).map(index).to_numpy()
    per_mp = np.zeros((codes.max() + 1, k * k))
    np.add.at(per_mp, (codes, cell), 1)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(per_mp), np.full(len(per_mp), 1 / len(per_mp)), size=1000)
    boot = scores_from((draws @ per_mp).reshape(-1, k, k))["macro_f1"]
    out["low"], out["high"] = np.percentile(boot, [2.5, 97.5])
    return out


# --- Main -----------------------------------------------------------------------------

def load_rows(split: str, french_only: bool) -> pd.DataFrame:
    meta = pq.read_table(PROCESSED_DIR / "speeches.parquet", columns=[
        "statement_id", "politician_id", "party_label", "french_original"]).to_pandas()
    source = pq.ParquetFile(PROCESSED_DIR / "speeches.parquet").metadata
    sizes = [source.row_group(i).num_rows for i in range(source.num_row_groups)]
    meta["row_group"] = np.repeat(np.arange(len(sizes)), sizes)
    meta["row"] = np.concatenate([np.arange(n) for n in sizes])
    splits = pd.read_parquet(PROCESSED_DIR / "splits.parquet",
                             columns=["statement_id", f"{split}_split"])
    df = meta.merge(splits.rename(columns={f"{split}_split": "part"}), on="statement_id")
    if french_only:
        df = df[df["french_original"].eq(True).fillna(False).astype(bool)]
    # Same order as the saved features: part, then position in the file.
    df["part"] = pd.Categorical(df["part"], PARTS, ordered=True)
    return df.sort_values(["part", "row_group", "row"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["speaker", "time"], default="speaker")
    parser.add_argument("--text", choices=list(SOURCES), default="masked")
    parser.add_argument("--french-only", action="store_true",
                        help="only speeches given in French (known from 2006 on)")
    parser.add_argument("--balance-language", action="store_true",
                        help="stop translated French from pointing to the Bloc (needs src.language)")
    parser.add_argument("--val-only", action="store_true",
                        help="tune only: leave the test speeches alone and save no results")
    parser.add_argument("--reuse-features", action="store_true",
                        help="load the features this run saved last time, if nothing changed")
    args = parser.parse_args()
    name = f"{args.split}_{args.text}" + ("_french" if args.french_only else "")
    features_name = name
    if args.balance_language:
        name += "_balanced"
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:4.0f}s] {message}", flush=True)

    df = load_rows(args.split, args.french_only)
    y, mps = df["party_label"].to_numpy(dtype=object), df["politician_id"].to_numpy()
    classes = sorted(set(y))
    part = {p: np.flatnonzero(df["part"] == p) for p in PARTS}
    log(f"{name}: " + ", ".join(f"{p} {len(i):,}" for p, i in part.items()))

    folder = INTERIM_DIR / "features" / features_name
    if args.reuse_features and (folder / "vectorizer.joblib").exists():
        vectorizer = joblib.load(folder / "vectorizer.joblib")
    else:
        vectorizer = write_features(df, args.text, folder)
    n_terms = len(vectorizer.vocabulary_)
    X_val, X_test = (load_features(folder, p, n_terms) for p in ("val", "test"))
    assert (X_val.shape[0], X_test.shape[0]) == (len(part["val"]), len(part["test"]))
    log(f"features ready: {n_terms:,} terms")

    weights = None
    if args.balance_language:
        language = pd.read_parquet(PROCESSED_DIR / "language.parquet")
        prob = df[["statement_id"]].merge(language, on="statement_id", how="left")["french_prob"]
        assert prob.notna().all(), "language.parquet is out of date"
        weights = language_weights(y[part["train"]], prob.to_numpy()[part["train"]])

    best, val_f1 = None, -1.0
    with ProcessPoolExecutor(FIT_WORKERS) as pool:
        jobs = [(folder, n_terms, y[part["train"]], alpha, weights) for alpha in ALPHAS]
        for alpha, model in zip(ALPHAS, pool.map(fit, jobs)):
            s = evaluate(y[part["val"]], model.predict(X_val), mps[part["val"]], classes)
            log(f"alpha {alpha:g}: validation macro F1 {s['macro_f1']:.3f}, "
                f"accuracy {s['accuracy']:.3f} ({model.n_iter_[0]} steps)")
            if s["macro_f1"] > val_f1:
                best, val_f1 = model, s["macro_f1"]
    if args.val_only:
        return

    y_test, mps_test = y[part["test"]], mps[part["test"]]
    pred = best.predict(X_test)
    majority = pd.Series(y[part["train"]]).mode()[0]
    rows = []
    for label, guess in (("majority", np.full(len(y_test), majority, dtype=object)),
                         ("tfidf_logreg", pred)):
        s = evaluate(y_test, guess, mps_test, classes)
        rows.append({
            "model": label, "split": args.split, "text": args.text,
            "french_only": args.french_only,
            "language_balanced": args.balance_language, "n_train": len(part["train"]), "n_test": len(y_test),
            "alpha": best.alpha if label != "majority" else None,
            "val_macro_f1": val_f1 if label != "majority" else None,
            "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
            "macro_f1_low": s["low"], "macro_f1_high": s["high"],
            **{f"f1_{c}": v for c, v in zip(classes, s["f1"])},
        })
        log(f"TEST {label}: accuracy {s['accuracy']:.3f}, macro F1 {s['macro_f1']:.3f} "
            f"({s['low']:.3f}-{s['high']:.3f}), "
            + ", ".join(f"{c} {v:.2f}" for c, v in zip(classes, s["f1"])))
    print(pd.DataFrame(confusion_matrix(y_test, pred, labels=classes),
                       index=[f"true {c}" for c in classes], columns=classes).to_string())

    # Among non-Bloc speeches, does being translated from French make "Bloc" more likely?
    french = df["french_original"].iloc[part["test"]]
    for language, value in (("French", True), ("English", False)):
        rows_in = french.eq(value).fillna(False).to_numpy(dtype=bool) & (y_test != "Bloc")
        if rows_in.any() and "Bloc" in classes:
            log(f"non-Bloc speeches given in {language}: "
                f"{(pred[rows_in] == 'Bloc').mean():.1%} mistaken for Bloc")

    save(name, rows, best, vectorizer)
    log("saved")


def save(name, rows, model, vectorizer) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "vectorizer": vectorizer},
                MODELS_DIR / f"baseline_{name}.joblib")

    results = pd.DataFrame(rows)
    if RESULTS_PATH.exists():  # replace earlier rows for the same run
        old = pd.read_csv(RESULTS_PATH)
        key = ["split", "text", "french_only", "language_balanced"]
        old["language_balanced"] = old.get("language_balanced", pd.Series(False, old.index))\
            .fillna(False).astype(bool)
        same = old[key].astype(str).agg("|".join, axis=1).isin(
            results[key].astype(str).agg("|".join, axis=1))
        results = pd.concat([old[~same], results]) if (~same).any() else results
    results.round(4).to_csv(RESULTS_PATH, index=False)

    terms = vectorizer.get_feature_names_out()
    centered = model.coef_ - model.coef_.mean(axis=0)
    top = pd.concat([
        pd.DataFrame({"party": c, "rank": range(1, 51), "term": terms[order],
                      "weight": centered[i][order].round(3)})
        for i, c in enumerate(model.classes_) for order in [np.argsort(-centered[i])[:50]]
    ])
    top.to_csv(REPORTS_DIR / f"top_words_{name}.csv", index=False)


if __name__ == "__main__":
    main()

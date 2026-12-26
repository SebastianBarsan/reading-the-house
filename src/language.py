"""Estimate which speeches were given in French, and write PROCESSED_DIR/language.parquet.

Hansard only tags the original language from 2006 on, but the text is always in English, so
speeches given in French read slightly differently: they are translations. Nearly all Bloc
speeches are, which a party classifier can exploit. This learns to spot translations from
tagged speeches, leaving the Bloc out so it learns style and not Bloc politics, and gives
every untagged speech a probability. Tagged speeches keep their real tag (0 or 1).

Uses the features saved by "python -m src.baseline --split speaker --text masked".
Run with:  python -m src.language
"""

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.baseline import PARTS, SEED, load_features, load_rows
from src.config import BLOC, INTERIM_DIR, PROCESSED_DIR

OUT_PATH = PROCESSED_DIR / "language.parquet"
MAX_TRAIN = 120_000


def main() -> None:
    df = load_rows("speaker", french_only=False)
    dates = pq.read_table(PROCESSED_DIR / "speeches.parquet",
                          columns=["statement_id", "date"]).to_pandas()
    year = pd.to_datetime(df[["statement_id"]].merge(dates, on="statement_id")["date"]).dt.year
    year = year.to_numpy()
    tagged = df["french_original"].notna().to_numpy()
    french = df["french_original"].eq(True).fillna(False).to_numpy(dtype=bool)
    usable = tagged & (df["party_label"] != BLOC).to_numpy()
    is_part = {p: (df["part"] == p).to_numpy() for p in PARTS}

    folder = INTERIM_DIR / "features" / "speaker_masked"
    n_terms = len(joblib.load(folder / "vectorizer.joblib").vocabulary_)
    X = {p: load_features(folder, p, n_terms) for p in PARTS}
    assert all(X[p].shape[0] == is_part[p].sum() for p in PARTS), "features are out of date"

    def train(rows: np.ndarray) -> LogisticRegression:
        rows = np.flatnonzero(rows)  # training speeches come first, so rows index X["train"]
        rng = np.random.default_rng(SEED)
        rows = np.sort(rng.choice(rows, min(MAX_TRAIN, len(rows)), replace=False))
        model = LogisticRegression(class_weight="balanced", alpha=1.0, max_iter=300, tol=1e-4)
        return model.fit(X["train"][rows], french[rows])

    # Does it carry over to older speeches? Learn from 2010 on, then score the closest years
    # we have to the untagged ones, on MPs it has not seen.
    model = train(usable & is_part["train"] & (year >= 2010))
    val = is_part["val"]
    check = tagged[val] & (year[val] <= 2007)
    prob, truth = model.predict_proba(X["val"][np.flatnonzero(check)])[:, 1], french[val][check]
    auc = roc_auc_score(truth, prob)
    print(f"Trained on 2010+, scored on 2006-07 (new MPs): AUC {auc:.3f}, "
          f"finds {(prob[truth] > 0.5).mean():.0%} of French speeches, "
          f"wrongly flags {(prob[~truth] > 0.5).mean():.0%} of English ones")
    assert auc > 0.9, "the detector does not carry over to older speeches"

    model = train(usable & is_part["train"])
    prob = np.concatenate([model.predict_proba(X[p])[:, 1] for p in PARTS])
    prob = np.where(tagged, french.astype(float), prob)
    out = pd.DataFrame({"statement_id": df["statement_id"], "french_prob": prob.astype("float32"),
                        "tagged": tagged})
    out.to_parquet(OUT_PATH, index=False)

    print("\nAverage French share by party")
    print(out.assign(party=df["party_label"], period=np.where(tagged, "tagged", "estimated"))
          .pivot_table(index="party", columns="period", values="french_prob").round(2).to_string())
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

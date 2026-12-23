"""Assign speeches to train, validation and test, and write PROCESSED_DIR/splits.parquet.

Two splits, covering the speeches with in_model = True:
  - speaker_split (main): every MP is in exactly one of train, val or test, about 80/10/10
    of each party's speeches. Tests whether the model learned the party or the person.
  - time_split: train before 2024, validate on 2024, test on the 45th Parliament (2025 on).
    Tests whether the patterns last. MPs do appear on both sides of this one.

Run with:  python -m src.split
"""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import PROCESSED_DIR

IN_PATH = PROCESSED_DIR / "speeches.parquet"
OUT_PATH = PROCESSED_DIR / "splits.parquet"

SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 0
CANDIDATES = 2000

TIME_VAL_START = pd.Timestamp("2024-01-01")
TIME_TEST_PARLIAMENT = 45


def speaker_split(df: pd.DataFrame) -> pd.Series:
    """Try many random splits of the MPs and keep the best balanced one.

    A few MPs speak so much that one unlucky draw could fill most of a party's test set.
    Only speech counts are used to choose, never model results.
    """
    names = list(SHARES)
    target = np.array(list(SHARES.values()))
    counts = (df.groupby(["politician_id", "party_label", "parliament"]).size()
              .unstack(["party_label", "parliament"], fill_value=0))
    party = df.groupby("politician_id")["party_label"].agg(lambda s: s.mode()[0])
    party = party.reindex(counts.index).to_numpy()
    cells = counts.to_numpy(dtype=float)                       # MP x (party, parliament)
    cell_party = counts.columns.get_level_values("party_label")
    by_party = np.stack([cells[:, cell_party == p].sum(1) for p in np.unique(party)], axis=1)

    rng = np.random.default_rng(SEED)
    best, best_score = None, np.inf
    for _ in range(CANDIDATES):
        groups = np.empty(len(party), dtype=int)
        for p in np.unique(party):  # 80/10/10 of the MPs within each party
            members = rng.permutation(np.flatnonzero(party == p))
            cuts = (np.cumsum(target)[:-1] * len(members)).round().astype(int)
            for g, part in enumerate(np.split(members, cuts)):
                groups[part] = g
        one_hot = np.eye(len(names))[groups]
        party_share = one_hot.T @ by_party / by_party.sum(0)
        cell_share = one_hot.T @ cells / cells.sum(0)
        largest = max((by_party[groups == g] / by_party[groups == g].sum(0)).max()
                      for g in (1, 2))  # biggest single MP in any party's val or test set
        score = (np.abs(party_share - target[:, None]).max()
                 + 0.5 * np.abs(cell_share - target[:, None]).mean()
                 + 0.1 * largest)
        if score < best_score:
            best, best_score = groups, score
    return df["politician_id"].map(dict(zip(counts.index, np.array(names)[best])))


def time_split(df: pd.DataFrame) -> pd.Series:
    out = pd.Series("train", index=df.index)
    out[pd.to_datetime(df["date"]) >= TIME_VAL_START] = "val"
    out[df["parliament"] >= TIME_TEST_PARLIAMENT] = "test"
    return out


def check(df: pd.DataFrame) -> None:
    """Fail loudly if an MP leaks between groups or a party is badly represented."""
    assert df.groupby("politician_id")["speaker_split"].nunique().eq(1).all(), "MP in two groups"
    assert df["statement_id"].is_unique and df.notna().all().all()
    shares = pd.crosstab(df["party_label"], df["speaker_split"], normalize="index")
    assert (shares[["val", "test"]] > 0.05).all().all(), "a party is under-represented"
    last_train = df.loc[df["time_split"] == "train", "date"].max()
    first_val = df.loc[df["time_split"] == "val", "date"].min()
    last_val = df.loc[df["time_split"] == "val", "date"].max()
    first_test = df.loc[df["time_split"] == "test", "date"].min()
    assert last_train < first_val <= last_val < first_test, "time split overlaps"

    for split in ("speaker_split", "time_split"):
        table = df.groupby(["party_label", split]).agg(
            speeches=("statement_id", "size"), mps=("politician_id", "nunique")
        ).unstack()
        print(f"\n{split}\n{table.reindex(columns=list(SHARES), level=1).to_string()}")


def main() -> None:
    df = pq.read_table(IN_PATH, columns=[
        "statement_id", "date", "parliament", "politician_id", "party_label", "in_model",
    ]).to_pandas()
    df = df[df["in_model"]].reset_index(drop=True)
    df["speaker_split"] = speaker_split(df)
    df["time_split"] = time_split(df)
    check(df)
    df[["statement_id", "speaker_split", "time_split"]].to_parquet(OUT_PATH, index=False)
    print(f"\nWrote {len(df):,} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()

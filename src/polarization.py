"""Polarization index: how easily can a model tell the parties apart in each session?

For every session, draw the same number of masked speeches per party, train TF-IDF + logistic
regression, and score it on MPs it has not seen (5 folds, split by MP). The index is balanced
accuracy: the average share of each party's speeches recognized. Everything that could move it
without a real change in language is held fixed or checked with a variant:

  main         Conservative lineage, Liberal, NDP; 500 speeches each
  bloc         the same plus the Bloc (skips sessions where it had too few MPs)
  lib_con      Liberal against Conservative lineage only
  opposition   the NDP against the other large opposition party, so nobody is in government
  main_mps     same number of MPs per party (7) and speeches per MP in every session
  lib_con_mps  the same for Liberal against Conservative lineage (25 MPs)
  main_short   every speech cut to its first 60 words
  main_english only speeches given in English (estimated before 2006)
  shuffled     parties shuffled between MPs: must score at chance

Government-vs-opposition control: one session has one governing party, so role and party can't
be separated inside it. Instead, a Liberal-vs-Conservative model trained on each session is
tested on every other one (still on unseen MPs), including those where the roles are swapped.
A pooled model then learns from as many speeches under Liberal as Conservative governments, so
role says nothing about party: "party_pooled" is how well party alone can be told in each
session, and "role_pooled" does the reverse for government against opposition.

Intervals resample MPs. They do not cover retraining, so they are too narrow where a party has
few MPs. Needs src.mask and src.language. The first run saves word counts for every speech
(about 1.6 GB in INTERIM_DIR); --rebuild redoes them after masked.parquet changes. Run with:

    python -m src.polarization
"""

import argparse
import os
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression

from src.baseline import TOKEN
from src.config import BLOC, CON, INTERIM_DIR, LIB, NDP, PROCESSED_DIR, REPORTS_DIR

THREE, TWO = [CON, LIB, NDP], [CON, LIB]
SPEECHES = 500        # per party, session and draw
FOLDS = 5
MIN_DF = 3            # a term must be in this many training speeches
SHORT_WORDS = 60
COUNTS_DIR = INTERIM_DIR / "features" / "polarization"
N_HASH = 2**21
HITS = [INTERIM_DIR / "polarization_index_hits.parquet",
        INTERIM_DIR / "polarization_transfer_hits.parquet"]
MIN_MPS = 7           # skip a session if a party has fewer MPs than this
SKIP = {"40-1"}       # lasted about two weeks
BOOTSTRAPS = 1000
SEED = 0

# Extra draws where each one uses only a few MPs.
DRAW_FACTOR = {"main_mps": 4, "lib_con_mps": 4}

# parties, optional (MPs per party, speeches per MP), options
VARIANTS = {
    "main": (THREE, None, ""),
    "bloc": (THREE + [BLOC], None, ""),
    "lib_con": (TWO, None, ""),
    "opposition": ([NDP, "other opposition"], None, "opposition"),
    "main_mps": (THREE, (7, 30), ""),
    "lib_con_mps": (TWO, (25, 20), ""),
    "main_short": (THREE, None, "short"),
    "main_english": (THREE, None, "english"),
    "shuffled": (THREE, None, "shuffled"),
}


# --- Sampling -------------------------------------------------------------------------

def load_meta() -> pd.DataFrame:
    """One row per model speech, with its position in masked.parquet."""
    meta = pq.read_table(PROCESSED_DIR / "speeches.parquet", columns=[
        "statement_id", "session_id", "date", "politician_id", "party_label", "in_model",
    ]).to_pandas()
    file = pq.ParquetFile(PROCESSED_DIR / "masked.parquet")
    ids = file.read(columns=["statement_id"]).column(0).to_numpy()
    assert (ids == meta["statement_id"].to_numpy()).all(), "masked.parquet is out of date"
    meta["position"] = np.arange(len(meta))
    language = pd.read_parquet(PROCESSED_DIR / "language.parquet",
                               columns=["statement_id", "french_prob"])
    df = meta[meta["in_model"] & ~meta["session_id"].isin(SKIP)].merge(
        language, on="statement_id", how="left", validate="1:1")
    assert df["french_prob"].notna().all(), "language.parquet is out of date"
    return df


def draw(rows: pd.DataFrame, parties: list, per_mp, rng) -> pd.DataFrame | None:
    """Equal speeches per party, spread as evenly over its MPs as possible."""
    picked = []
    for party in parties:
        r = rows[rows["party_label"] == party]
        r = r.iloc[rng.permutation(len(r))]
        turn = r.groupby("politician_id").cumcount()  # 0 for each MP's first speech, and so on
        if per_mp:
            n_mps, n_each = per_mp
            counts = r["politician_id"].value_counts()
            able = np.sort(counts.index[counts >= n_each].to_numpy())
            if len(able) < n_mps:
                return None
            chosen = rng.choice(able, n_mps, replace=False)
            r = r[r["politician_id"].isin(chosen) & (turn < n_each)]
        else:
            if len(r) < SPEECHES or r["politician_id"].nunique() < MIN_MPS:
                return None
            r = r.iloc[np.argsort(turn.to_numpy(), kind="stable")[:SPEECHES]]
        picked.append(r)
    return pd.concat(picked)


def assign_folds(sample: pd.DataFrame, rng) -> np.ndarray:
    """Deal the MPs of each party into folds, so no MP is in both training and test."""
    party = sample.groupby("politician_id")["party_label"].first()
    fold = {}
    for p in np.unique(party):
        members = rng.permutation(party.index[party == p].to_numpy())
        fold.update({mp: i % FOLDS for i, mp in enumerate(members)})
    return sample["politician_id"].map(fold).to_numpy()


# --- Features and models --------------------------------------------------------------

def count_group(group: int):
    """Word and word-pair counts for one row group, for full and shortened speeches."""
    table = pq.ParquetFile(PROCESSED_DIR / "masked.parquet").read_row_group(
        group, columns=["text_masked"])
    texts = table.column(0).to_pylist()
    # Hashing needs no vocabulary, so nothing about the test speeches leaks into training.
    hasher = HashingVectorizer(token_pattern=TOKEN, ngram_range=(1, 2), n_features=N_HASH,
                               alternate_sign=False, norm=None, dtype=np.float32)
    out = []
    for version in (texts, [" ".join(t.split()[:SHORT_WORDS]) for t in texts]):
        X = hasher.transform(version)
        out.append((np.minimum(X.data, 255).astype(np.uint8), X.indices.astype(np.int32),
                    np.diff(X.indptr)))
    return out


def counted_groups(groups: int, workers: int):
    """Count row groups in parallel, in order, holding only a few in memory at a time."""
    with ProcessPoolExecutor(workers) as pool:
        pending = deque()
        for group in range(groups):
            pending.append(pool.submit(count_group, group))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def write_counts(workers: int) -> None:
    """Count every speech once and keep the counts on disk, so they never fill the memory."""
    building = COUNTS_DIR.with_name("polarization_building")
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)
    names = ["full", "short"]
    files = [(open(building / f"{n}_data", "wb"), open(building / f"{n}_indices", "wb"))
             for n in names]
    lengths = [[np.zeros(1, np.int64)] for _ in names]
    groups = pq.ParquetFile(PROCESSED_DIR / "masked.parquet").num_row_groups
    for versions in counted_groups(groups, workers):
        for (data, indices), sizes, (d, i, n) in zip(files, lengths, versions):
            d.tofile(data)
            i.tofile(indices)
            sizes.append(n)
    for (data, indices), sizes, name in zip(files, lengths, names):
        data.close()
        indices.close()
        np.save(building / f"{name}_indptr.npy", np.concatenate(sizes).cumsum())
    shutil.rmtree(COUNTS_DIR, ignore_errors=True)
    building.rename(COUNTS_DIR)


def load_counts(name: str, positions: np.ndarray) -> sp.csr_matrix:
    indptr = np.load(COUNTS_DIR / f"{name}_indptr.npy", mmap_mode="r")
    data = np.memmap(COUNTS_DIR / f"{name}_data", np.uint8, "r")
    indices = np.memmap(COUNTS_DIR / f"{name}_indices", np.int32, "r")
    spans = [slice(indptr[p], indptr[p + 1]) for p in positions]
    return sp.csr_matrix((np.concatenate([data[s] for s in spans]).astype(np.float32),
                          np.concatenate([indices[s] for s in spans]),
                          np.cumsum([0] + [s.stop - s.start for s in spans])),
                         shape=(len(positions), N_HASH))


def fit_predict(X_train, y_train, X_test) -> np.ndarray:
    columns = np.flatnonzero(X_train.getnnz(axis=0) >= MIN_DF)
    tfidf = TfidfTransformer(sublinear_tf=True)
    A = tfidf.fit_transform(X_train[:, columns])
    B = tfidf.transform(X_test[:, columns])
    model = LogisticRegression(class_weight="balanced", alpha=1.0, max_iter=500, tol=1e-4)
    return model.fit(A, y_train).predict(B)


def cross_validate(args) -> np.ndarray:
    name, positions, y, fold = args
    X = load_counts(name, positions)
    hit = np.zeros(len(y), bool)
    for f in range(FOLDS):
        test = fold == f
        hit[test] = fit_predict(X[~test], y[~test], X[test]) == y[test]
    return hit


def transfer(args) -> np.ndarray:
    """Train on one session, test on all; each speech is scored by a model without its MP."""
    positions, y, fold, session, source = args
    X = load_counts("full", positions)
    hit = np.zeros(len(y), bool)
    for f in range(FOLDS):
        train, test = (session == source) & (fold != f), fold == f
        hit[test] = fit_predict(X[train], y[train], X[test]) == y[test]
    return hit


def pooled(args) -> np.ndarray:
    """Learn a label from both kinds of government, with as many training speeches from each
    label x government cell, so the label can't be guessed from the government or the reverse.
    Reweighting is not enough: the kind with more sessions would still teach its cues better."""
    positions, y, fold, con_government, f = args
    X = load_counts("full", positions)
    train = np.flatnonzero(fold != f)
    cell = pd.Series(y[train]).astype(str) + pd.Series(con_government[train]).astype(str)
    order = np.random.default_rng([SEED, f]).permutation(len(train))
    turn = cell.iloc[order].groupby(cell.iloc[order]).cumcount().sort_index().to_numpy()
    train = train[turn < cell.value_counts().min()]
    return fit_predict(X[train], y[train], X[fold == f]) == y[fold == f]


# --- Scores ---------------------------------------------------------------------------

def bootstrap_weights(mps: np.ndarray) -> np.ndarray:
    """MP x replicate weights; column 0 is the plain estimate. One MP has the same weight in
    every session, so comparisons between sessions allow for MPs who serve in several."""
    weights = np.random.default_rng(SEED).exponential(size=(len(mps), BOOTSTRAPS + 1))
    weights[:, 0] = 1
    return weights


def balanced_accuracy(rows: pd.DataFrame, mps: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Mean over parties of the share recognized, for each bootstrap replicate."""
    recalls = []
    for _, r in rows.groupby("party_label"):
        g = r.groupby("politician_id")["hit"].agg(["sum", "size"])
        w = weights[np.searchsorted(mps, g.index.to_numpy())]
        recalls.append((g["sum"].to_numpy() @ w) / (g["size"].to_numpy() @ w))
    return np.mean(recalls, axis=0)


def interval(values: np.ndarray) -> tuple:
    return (values[0], *np.percentile(values[1:], [2.5, 97.5]))


# --- Main -----------------------------------------------------------------------------

def run_models(df, sessions, con_gov, args, log) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit everything; returns one row per scored speech for the index and the transfer test."""
    by_session = {s: r for s, r in df.groupby("session_id")}
    samples = []
    for v, (name, (parties, per_mp, option)) in enumerate(VARIANTS.items()):
        for i, session in enumerate(sessions):
            rows = by_session[session]
            if option == "english":
                rows = rows[rows["french_prob"] < 0.5]
            if option == "opposition":
                other = LIB if con_gov[session] else CON
                rows = rows[rows["party_label"].isin([NDP, other])]
                rows = rows.assign(party_label=rows["party_label"].replace(
                    other, "other opposition"))
            for d in range(args.draws * DRAW_FACTOR.get(name, 1)):
                rng = np.random.default_rng([SEED, v, i, d])
                sample = draw(rows, parties, per_mp, rng)
                if sample is None:
                    log(f"{name}: skipping {session}, too few MPs or speeches")
                    break
                if option == "shuffled":
                    party = sample.groupby("politician_id")["party_label"].first()
                    mixed = dict(zip(party.index, rng.permutation(party.to_numpy())))
                    sample = sample.assign(party_label=sample["politician_id"].map(mixed))
                samples.append(sample.assign(variant=name, draw=d,
                                             fold=assign_folds(sample, rng)))
    # The transfer test needs one fold per MP across all sessions.
    pairs = []
    for d in range(args.draws):
        rng = np.random.default_rng([SEED, 99, d])
        sample = pd.concat([draw(by_session[s], TWO, None, rng) for s in sessions])
        pairs.append(sample.assign(draw=d, fold=assign_folds(sample, rng)))

    if args.rebuild or not COUNTS_DIR.exists():
        write_counts(args.workers)
        log("word counts saved")
    n_counts = len(np.load(COUNTS_DIR / "full_indptr.npy", mmap_mode="r")) - 1
    n_rows = pq.ParquetFile(PROCESSED_DIR / "masked.parquet").metadata.num_rows
    assert n_counts == n_rows, "saved word counts are out of date: use --rebuild"

    def columns(sample, *names):
        return tuple(sample[n].to_numpy(dtype=object if n in ("party_label", "session_id")
                                        else None) for n in names)

    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [("short" if VARIANTS[s["variant"].iloc[0]][2] == "short" else "full",
                 *columns(s, "position", "party_label", "fold")) for s in samples]
        hits = pool.map(cross_validate, jobs, chunksize=4)
        scored = [s.assign(hit=h) for s, h in zip(samples, hits)]
        log("index models done")

        jobs = [(*columns(s, "position", "party_label", "fold", "session_id"), source)
                for s in pairs for source in sessions]
        keys = [(s, source) for s in pairs for source in sessions]
        moved = pd.concat([s.assign(hit=h, trained_on=source)
                           for (s, source), h in zip(keys, pool.map(transfer, jobs))])
        log("transfer models done")

        jobs, keys = [], []
        for s in pairs:
            government = s["session_id"].map(con_gov).to_numpy()
            in_power = (s["party_label"] == CON).to_numpy() == government
            role = np.where(in_power, "government", "opposition").astype(object)
            for name, label in (("party_pooled", s["party_label"].to_numpy(dtype=object)),
                                ("role_pooled", role)):
                for f in range(FOLDS):
                    jobs.append((*columns(s, "position"), label, s["fold"].to_numpy(),
                                 government, f))
                    keys.append((s.assign(variant=name, party_label=label), f))
        for (s, f), h in zip(keys, pool.map(pooled, jobs)):
            scored.append(s[s["fold"] == f].assign(hit=h))
        scored = pd.concat(scored)
        log("pooled models done")
    return scored, moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true", help="print results, save nothing")
    parser.add_argument("--rebuild", action="store_true", help="redo the saved word counts")
    parser.add_argument("--summarize-only", action="store_true",
                        help="redo the tables from the last run's predictions")
    args = parser.parse_args()
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:4.0f}s] {message}", flush=True)

    df = load_meta()
    sessions = sorted(df["session_id"].unique())
    dates = df.groupby("session_id")["date"].agg(["min", "max"]).apply(pd.to_datetime)
    middle = dates["min"] + (dates["max"] - dates["min"]) / 2
    # The governing party never changes within a session.
    con_gov = {s: "39-1" <= s <= "41-2" for s in sessions}

    if args.summarize_only:
        scored, moved = (pd.read_parquet(path) for path in HITS)
    else:
        scored, moved = run_models(df, sessions, con_gov, args, log)
        keep = ["session_id", "politician_id", "party_label", "hit"]
        scored, moved = scored[["variant", "draw", *keep]], moved[["trained_on", "draw", *keep]]
        if not args.dry_run:
            scored.to_parquet(HITS[0], index=False)
            moved.to_parquet(HITS[1], index=False)

    mps = np.sort(df["politician_id"].unique())
    weights = bootstrap_weights(mps)

    # Index by session, and its trend.
    index_rows, trend_rows = [], []
    names = [*VARIANTS, "party_pooled", "role_pooled"]
    for name in names:
        part = scored[scored["variant"] == name]
        boots, used = [], []
        for session, rows in part.groupby("session_id"):
            b = balanced_accuracy(rows, mps, weights)
            by_draw = rows.groupby(["draw", "party_label"])["hit"].mean().groupby("draw").mean()
            value, low, high = interval(b)
            recall = rows.groupby("party_label")["hit"].mean()
            index_rows.append({
                "variant": name, "session": session, "start": dates["min"][session].date(),
                "end": dates["max"][session].date(),
                "government": "Conservative" if con_gov[session] else "Liberal",
                "index": value, "low": low, "high": high, "draw_sd": by_draw.std(),
                "chance": 1 / rows["party_label"].nunique(),
                "fewest_mps": rows.groupby("party_label")["politician_id"].nunique().min(),
                **{f"recall_{p}": r for p, r in recall.items()}})
            boots.append(b)
            used.append(session)
        years = middle[used].map(lambda t: t.year + t.day_of_year / 365).to_numpy()
        slope = np.polyfit(years, np.array(boots), 1)[0] * 10
        value, low, high = interval(slope)
        # Sessions also vary for reasons beyond who spoke, so show the ordinary fit error too.
        _, cov = np.polyfit(years, np.array(boots)[:, 0], 1, cov=True)
        # Same roles at both ends: sessions under Liberal governments, before 2006 and after 2015.
        early = np.array([s < "39-1" for s in used])
        late = np.array([s > "41-2" for s in used])
        change = interval(np.array(boots)[late].mean(0) - np.array(boots)[early].mean(0))
        trend_rows.append({"variant": name, "sessions": len(used), "change_per_decade": value,
                           "low": low, "high": high, "fit_se": np.sqrt(cov[0, 0]) * 10,
                           "late_minus_early": change[0], "late_minus_early_low": change[1],
                           "late_minus_early_high": change[2]})
    index, trend = pd.DataFrame(index_rows), pd.DataFrame(trend_rows)

    # Transfer: accuracy for every pair of sessions, then the cost of swapping roles.
    pair_rows, boots = [], []
    for (source, target), rows in moved.groupby(["trained_on", "session_id"]):
        b = balanced_accuracy(rows, mps, weights)
        value, low, high = interval(b)
        pair_rows.append({"trained_on": source, "tested_on": target, "accuracy": value,
                          "low": low, "high": high,
                          "roles_swapped": con_gov[source] != con_gov[target],
                          "years_apart": abs((middle[target] - middle[source]).days) / 365.25})
        boots.append(b)
    pair = pd.DataFrame(pair_rows)
    boots = np.array(boots)
    other = (pair["trained_on"] != pair["tested_on"]).to_numpy()
    swapped, gap = pair["roles_swapped"].to_numpy(), pair["years_apart"].to_numpy()
    control = []
    for label, low_gap, high_gap in [("0-5", 0, 5), ("5-10", 5, 10), ("10-15", 10, 15),
                                     ("15+", 15, 99), ("all", 0, 99)]:
        near = other & (gap >= low_gap) & (gap < high_gap)
        for kind, mask in (("same roles", near & ~swapped), ("swapped roles", near & swapped)):
            if mask.any():
                value, low, high = interval(boots[mask].mean(0))
                control.append({"years_apart": label, "comparison": kind, "pairs": mask.sum(),
                                "accuracy": value, "low": low, "high": high})
    design = np.column_stack([np.ones(other.sum()), gap[other], swapped[other]])
    effect = np.linalg.lstsq(design, boots[other], rcond=None)[0]
    for label, row in (("per year apart", 1), ("swapping roles, same distance", 2)):
        value, low, high = interval(effect[row])
        control.append({"years_apart": "regression", "comparison": label, "pairs": other.sum(),
                        "accuracy": value, "low": low, "high": high})
    control = pd.DataFrame(control)

    print(index.pivot(index="session", columns="variant", values="index")[names]
          .round(3).to_string())
    print(f"\nTypical spread between draws: {index['draw_sd'].median():.3f}")
    print("\n" + index[index["variant"].isin(["main", "opposition", "party_pooled"])].round(3).to_string())
    print("\n" + trend.round(4).to_string())
    print("\n" + pair.pivot(index="trained_on", columns="tested_on", values="accuracy")
          .round(2).to_string())
    print("\n" + control.round(4).to_string())

    # A leak or a bug would lift the shuffled runs above chance.
    shuffled = index.loc[index["variant"] == "shuffled", "index"].mean()
    log(f"shuffled parties score {shuffled:.3f} on average (chance 0.333)")
    if args.draws >= 3:
        assert abs(shuffled - 1 / 3) < 0.03, "shuffled parties do not score at chance"
    if not args.dry_run:
        REPORTS_DIR.mkdir(exist_ok=True)
        index.round(4).to_csv(REPORTS_DIR / "polarization_index.csv", index=False)
        trend.round(4).to_csv(REPORTS_DIR / "polarization_trend.csv", index=False)
        pair.round(4).to_csv(REPORTS_DIR / "polarization_transfer.csv", index=False)
        control.round(4).to_csv(REPORTS_DIR / "government_control.csv", index=False)
        log("saved")


if __name__ == "__main__":
    main()

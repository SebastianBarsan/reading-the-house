"""How much better does the party classifier get when it reads several speeches by one MP?

Uses the main model from src.baseline (masked text, language-balanced) with no retraining. The
speeches of each held-out MP are shuffled within a session and dealt into groups of N; the
model scores each speech, and the group gets the party with the highest total log-probability.
Leftover speeches that don't fill a group are dropped, so MPs with fewer than N speeches in a
session are not counted. To check that this doesn't just leave easier MPs, "one_speech_accuracy"
scores the same grouped speeches one at a time.

The grouping is repeated and averaged. Intervals resample MPs. Writes
reports/combined_speeches.csv and reports/figures/combined_speeches.png. Run with:

    python -m src.baseline --split speaker --text masked --balance-language   (once)
    python -m src.combine_speeches
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.ticker import PercentFormatter

from src.baseline import SEED, load_features, load_rows, scores_from
from src.config import FIGURES_DIR, INTERIM_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR

GROUP_SIZES = [1, 2, 3, 5, 10, 20]
REPEATS = 20
BOOTSTRAPS = 1000
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"


def score_speeches(part: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    model = joblib.load(MODELS_DIR / "baseline_speaker_masked_balanced.joblib")["model"]
    df = load_rows("speaker", french_only=False)
    df = df[df["part"] == part].reset_index(drop=True)
    X = load_features(INTERIM_DIR / "features" / "speaker_masked", part, model.coef_.shape[1])
    assert X.shape[0] == len(df), "saved features are out of date: rerun src.baseline"
    sessions = pq.read_table(PROCESSED_DIR / "speeches.parquet",
                             columns=["statement_id", "session_id"]).to_pandas()
    df = df.merge(sessions, on="statement_id", how="left", validate="1:1")
    return df, model.predict_log_proba(X), model.classes_


def deal(owner: np.ndarray, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle each owner's speeches into full groups of n; returns the rows and group numbers."""
    order = rng.permutation(len(owner))
    order = order[np.argsort(owner[order], kind="stable")]
    sizes = np.bincount(owner)
    turn = np.arange(len(owner)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    order = order[turn < np.repeat(sizes // n * n, sizes)]
    return order, np.arange(len(order)) // n


def combine(df: pd.DataFrame, log_prob: np.ndarray, classes: np.ndarray, n: int) -> dict:
    k = len(classes)
    truth = np.searchsorted(classes, df["party_label"].to_numpy(dtype=object).astype(str))
    mp = pd.factorize(df["politician_id"])[0]
    # An MP who changed party mid-session is grouped separately under each one.
    owner = df.groupby(["politician_id", "session_id", "party_label"]).ngroup().to_numpy()
    single = log_prob.argmax(1) == truth
    per_mp = np.zeros((mp.max() + 1, k * k))
    accuracy, alone = [], []
    for repeat in range(REPEATS):
        rows, group = deal(owner, n, np.random.default_rng([SEED, n, repeat]))
        assert (owner[rows].reshape(-1, n) == owner[rows[::n]][:, None]).all()
        total = np.zeros((len(rows) // n, k))
        np.add.at(total, group, log_prob[rows])
        first = rows[::n]
        predicted = total.argmax(1)
        accuracy.append((predicted == truth[first]).mean())
        alone.append(single[rows].mean())
        np.add.at(per_mp, (mp[first], truth[first] * k + predicted), 1 / REPEATS)
    counted = per_mp[per_mp.sum(1) > 0]
    draws = np.random.default_rng(SEED).multinomial(
        len(counted), np.full(len(counted), 1 / len(counted)), size=BOOTSTRAPS)
    boot = scores_from((draws @ counted).reshape(-1, k, k))["accuracy"]
    cm = counted.sum(0).reshape(k, k)
    scores = scores_from(cm)
    hits = counted.reshape(-1, k, k).diagonal(axis1=1, axis2=2).sum(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"speeches": n, "accuracy": scores["accuracy"], "low": low, "high": high,
            "regrouping_sd": np.std(accuracy), "macro_f1": scores["macro_f1"],
            "one_speech_accuracy": np.mean(alone), "biggest_party": cm.sum(1).max() / cm.sum(),
            "average_mp": (hits / counted.sum(1)).mean(), "mps": len(counted),
            "groups": round(cm.sum()),
            **{f"recall_{c}": r for c, r in zip(classes, np.diag(cm) / cm.sum(1))}}


def plot(table: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(table))
    ax.fill_between(x, table["low"], table["high"], color=BLUE, alpha=0.12, lw=0)
    ax.plot(x, table["accuracy"], color=BLUE, lw=2)
    ax.scatter(x, table["accuracy"], s=60, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
    for i, value in enumerate(table["accuracy"]):
        ax.annotate(f"{value:.0%}", (i, value), xytext=(0, 11), textcoords="offset points",
                    ha="center", fontweight="bold")
    for value, name in ((table["biggest_party"].iloc[0], "always guessing the biggest party"),
                        (0.25, "random guessing")):
        ax.axhline(value, color=MUTED, lw=1.5, ls=(0, (4, 3)))
        ax.annotate(f"{name}: {value:.0%}", (1, value), xycoords=("axes fraction", "data"),
                    xytext=(-4, 5), textcoords="offset points", ha="right", color=MUTED)
    ax.set_xticks(x, table["speeches"])
    ax.set_xlabel("Speeches read, all by the same MP in the same session")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle("The more an MP says, the easier their party is to name", x=0.015, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(0.015, 0.015, "Share of guesses that name the right party out of four, on MPs the "
             "model has not seen, with names and\nridings masked. Band: 95%, resampling MPs. "
             "Data: openparliament.ca.", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.99))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "combined_speeches.png", dpi=160)


def main() -> None:
    df, log_prob, classes = score_speeches("test")
    assert (np.sort(classes.astype(str)) == classes.astype(str)).all()
    table = pd.DataFrame([combine(df, log_prob, classes.astype(str), n) for n in GROUP_SIZES])
    saved = pd.read_csv(REPORTS_DIR / "baseline_results.csv")
    saved = saved[(saved["model"] == "tfidf_logreg") & (saved["split"] == "speaker")
                  & (saved["text"] == "masked") & saved["language_balanced"]]["accuracy"].item()
    assert abs(table["accuracy"][0] - saved) < 1e-3, "does not match src.baseline"
    print(table.round(4).T.to_string(header=False))
    table.round(4).to_csv(REPORTS_DIR / "combined_speeches.csv", index=False)
    plot(table)


if __name__ == "__main__":
    main()

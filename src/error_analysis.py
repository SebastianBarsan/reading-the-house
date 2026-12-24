"""Where does the party classifier go wrong, and how much is about who governs?

Uses the main model (masked, language-balanced) on the held-out MPs of the speaker split.
Writes to reports/: the confusion matrix, accuracy and mistakes by party and government, and a
confusion chart. Also draws 50 random mistakes, at most one per MP, with the words that pushed
the model to the wrong party. Those contain speech text, so they go to INTERIM_DIR, not the repo.

Run with:  python -m src.error_analysis
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.colors import LinearSegmentedColormap

from src.baseline import REPORTS_DIR, SEED, load_features, read_texts
from src.combine_speeches import INK, MUTED, score_speeches
from src.config import FIGURES_DIR, INTERIM_DIR, MODELS_DIR, PROCESSED_DIR

SAMPLE = 50
SAMPLE_PATH = INTERIM_DIR / "error_sample.csv"
CON, LIB = "Conservative lineage", "Liberal"
NAMES = {CON: "Conservative"}
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0"])


def load() -> tuple[pd.DataFrame, np.ndarray]:
    df, log_prob, classes = score_speeches("test")
    extra = pq.read_table(PROCESSED_DIR / "speeches.parquet", columns=[
        "statement_id", "date", "section", "topic", "n_words", "politician_name"]).to_pandas()
    df = df.merge(extra, on="statement_id", how="left", validate="1:1")
    df["predicted"] = classes[log_prob.argmax(1)]
    df["confidence"] = np.exp(log_prob.max(1))
    df["correct"] = df["predicted"] == df["party_label"]
    df["government"] = np.where(df["session_id"].between("39-1", "41-2"), CON, LIB)
    df["role"] = np.where(df["party_label"] == df["government"], "government", "opposition")
    return df, classes


def by_government(df: pd.DataFrame) -> pd.DataFrame:
    keys = [df["party_label"], df["government"]]
    out = pd.crosstab(keys, df["predicted"], normalize="index").add_prefix("called_")
    out.insert(0, "accuracy", df.groupby(["party_label", "government"])["correct"].mean())
    out.insert(0, "mps", df.groupby(["party_label", "government"])["politician_id"].nunique())
    out.insert(0, "speeches", df.groupby(["party_label", "government"]).size())
    return out


def draw_mistakes(df: pd.DataFrame) -> pd.DataFrame:
    """Random mistakes, one per MP, with the terms that favoured the wrong party most."""
    wrong = df[~df["correct"]].sample(frac=1, random_state=SEED)
    sample = wrong.drop_duplicates("politician_id").head(SAMPLE)
    saved = joblib.load(MODELS_DIR / "baseline_speaker_masked_balanced.joblib")
    model, terms = saved["model"], saved["vectorizer"].get_feature_names_out()
    X = load_features(INTERIM_DIR / "features" / "speaker_masked", "test", len(terms))
    index = {c: i for i, c in enumerate(model.classes_)}
    rows = []
    for position, r in sample.iterrows():
        x = X[position]
        pull = x.data * (model.coef_[index[r["predicted"]]] -
                         model.coef_[index[r["party_label"]]])[x.indices]
        order = np.argsort(-pull)
        rows.append({
            "statement_id": r["statement_id"], "date": r["date"], "mp": r["politician_name"],
            "true": r["party_label"], "predicted": r["predicted"], "role": r["role"],
            "confidence": round(r["confidence"], 2), "section": r["section"],
            "topic": r["topic"], "n_words": r["n_words"],
            "pushed_wrong": ", ".join(terms[x.indices[order[:7]]]),
            "pushed_right": ", ".join(terms[x.indices[order[::-1][:4]]]),
            "text": read_texts("masked", r["row_group"], np.array([r["row"]]))[0]})
    return pd.DataFrame(rows)


def plot(share: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": INK,
                         "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.pcolormesh(share.to_numpy(), cmap=BLUES, vmin=0, vmax=0.85, edgecolor="white", lw=2)
    for i in range(len(share)):
        for j in range(len(share)):
            ax.text(j + 0.5, i + 0.5, f"{share.iat[i, j]:.0%}", ha="center", va="center",
                    fontsize=14, fontweight="bold" if i == j else "normal")
    labels = [NAMES.get(c, c) for c in share.index]
    ticks = np.arange(len(share)) + 0.5
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Party the model named")
    ax.set_ylabel("Actual party")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.suptitle("Which parties get mistaken for which", x=0.02, ha="left", fontsize=14,
                 fontweight="bold")
    fig.text(0.02, 0.02, "Each row adds up to 100% of that party's speeches. One speech at a "
             "time, on MPs the model\nhas not seen. Data: openparliament.ca.", color=MUTED,
             fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.99))
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=160)


def main() -> None:
    df, _ = load()
    counts = pd.crosstab(df["party_label"], df["predicted"])
    share = counts.div(counts.sum(axis=1), axis=0)
    print(f"Accuracy {df['correct'].mean():.4f}\n{share.round(3).to_string()}\n")
    table = by_government(df)
    print(table.round(3).to_string())
    two = df[df["party_label"].isin([CON, LIB])]
    print("\nLiberals and Conservatives by role\n"
          + two.groupby("role")["correct"].agg(["mean", "size"]).round(3).to_string())
    # Mistakes that name the party holding this speaker's role under the other government.
    wrong = two[~two["correct"]]
    print("\nTheir mistakes that name the other of the two\n"
          + wrong["predicted"].isin([CON, LIB]).groupby([wrong["party_label"],
                                                          wrong["government"]])
          .mean().round(3).to_string())
    confident = df[df["confidence"] >= 0.8]
    print(f"\nAt least 80% confident: {len(confident) / len(df):.1%} of speeches, "
          f"{confident['correct'].mean():.1%} right")

    counts.to_csv(REPORTS_DIR / "confusion_matrix.csv")
    table.round(4).reset_index().to_csv(REPORTS_DIR / "errors_by_government.csv", index=False)
    draw_mistakes(df).to_csv(SAMPLE_PATH, index=False, encoding="utf-8")
    plot(share)


if __name__ == "__main__":
    main()

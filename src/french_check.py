"""Compare the speaker-split models by original language: is "Bloc" just translated French?

Scores the saved models on speeches with a real language tag (2006 on) and writes
reports/french_check.csv. Run with:  python -m src.french_check
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.baseline import REPORTS_DIR, load_features, load_rows, scores_from
from src.config import INTERIM_DIR, MODELS_DIR

MODELS = {  # model name: (trained on French speeches only, folder with its features)
    "speaker_masked": (False, "speaker_masked"),
    "speaker_masked_balanced": (False, "speaker_masked"),
    "speaker_masked_french": (True, "speaker_masked_french"),
}


def main() -> None:
    rows = []
    for name, (french_only, features) in MODELS.items():
        model = joblib.load(MODELS_DIR / f"baseline_{name}.joblib")["model"]
        df = load_rows("speaker", french_only)
        for part in ("val", "test"):
            d = df[df["part"] == part]
            X = load_features(INTERIM_DIR / "features" / features, part, model.coef_.shape[1])
            assert X.shape[0] == len(d), "features are out of date"
            y, pred = d["party_label"].to_numpy(dtype=object), model.predict(X)
            for language, value in (("French", True), ("English", False)):
                rows_in = d["french_original"].eq(value).fillna(False).to_numpy(dtype=bool)
                if not rows_in.any():
                    continue
                t, p = y[rows_in], pred[rows_in]
                s = scores_from(confusion_matrix(t, p, labels=model.classes_))
                f1 = dict(zip(model.classes_, s["f1"]))
                few_bloc = (t == "Bloc").sum() < 100  # almost no Bloc speeches are in English
                rows.append({
                    "model": name, "part": part, "language": language, "speeches": len(t),
                    "others_called_bloc": (p[t != "Bloc"] == "Bloc").mean(),
                    "bloc_found": np.nan if few_bloc else (p[t == "Bloc"] == "Bloc").mean(),
                    "bloc_f1": np.nan if few_bloc else f1["Bloc"],
                    "other_parties_f1": np.mean([v for c, v in f1.items() if c != "Bloc"]),
                })
    out = pd.DataFrame(rows).round(3).sort_values(["part", "language", "model"])
    out.to_csv(REPORTS_DIR / "french_check.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

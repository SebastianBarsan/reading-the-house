"""Check the web page: its model must match the Python one, and its numbers the result tables.

Runs docs/js/model.js in Node on random held-out speeches. Numbers in
the article carry a data-n tag naming their source, such as "combined?speeches=3#accuracy|pp".
Run with:  python -m tests.check_web
"""

import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq

from src.config import PROCESSED_DIR, REPO_DIR
from src.export_web import MODEL_PATH
from src.mask import Masker

SAMPLE = 3000
CURRENT_PARLIAMENT = 45  # the page masks text as it would be masked today

NODE = """
import fs from "node:fs";
import { createModel } from "%s";
const dir = "%s/";
const model = createModel(JSON.parse(fs.readFileSync(dir + "model.json", "utf8")),
  fs.readFileSync(dir + "terms.txt", "utf8"),
  new Uint8Array(fs.readFileSync(dir + "weights.bin")).buffer);
const texts = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
console.log(JSON.stringify(texts.map(t => {
  const masked = model.mask(t);
  return { masked, scores: model.read(masked).scores };
})));
"""


FORMATS = {"pct": lambda v: f"{v * 100:.0f}%", "int": lambda v: f"{v:,}",
           "pp": lambda v: f"{v * 100:.1f}".replace("-", "−")}


def check_numbers() -> None:
    results = json.loads((REPO_DIR / "docs/results/results.json").read_text(encoding="utf-8"))
    page = (REPO_DIR / "docs/index.html").read_text(encoding="utf-8")
    tags = re.findall(r'<(\w+)[^>]* data-n="([^"]+)"[^>]*>([^<]*)</\1>', page)
    assert len(tags) == page.count("data-n="), "a data-n tag could not be read"
    wrong = []
    for _, spec, shown in tags:
        path, _, form = html.unescape(spec).partition("|")
        counting, path = path.startswith("count:"), path.removeprefix("count:")
        path, _, field = path.partition("#")
        name, _, query = path.partition("?")
        found = results[name]
        if query:
            want = dict(q.split("=") for q in query.split("&"))
            found = [r for r in found if all(str(r[k]) == v for k, v in want.items())]
        if counting:
            value = len(found)
        else:
            if query:
                assert len(found) == 1, f"{spec} matches {len(found)} rows"
                found = found[0]
            value = found[field]
        expected = FORMATS[form or "pct"](value)
        if expected != shown:
            wrong.append(f"{spec}: page says {shown}, results say {expected}")
    print(f"{len(tags)} numbers in the article checked, {len(wrong)} wrong")
    assert not wrong, "\n".join(wrong)


def main() -> None:
    check_numbers()
    source = pq.ParquetFile(PROCESSED_DIR / "speeches.parquet")
    names = pq.read_table(PROCESSED_DIR / "speeches.parquet", columns=["politician_name", "riding"])
    masker = Masker(*(names.column(c).unique().to_pylist() for c in names.column_names))
    rng = np.random.default_rng(1)
    texts = []
    for group in np.sort(rng.choice(source.num_row_groups, 15, replace=False)):
        column = source.read_row_group(int(group), columns=["text"]).column(0)
        rows = np.sort(rng.choice(len(column), SAMPLE // 15, replace=False))
        texts += column.take(rows).to_pylist()
    # Names and accents typed in ways the speeches rarely use.
    texts += ["Mr. Poilievre and the member for Saanich--Gulf Islands met the NDP in Québec.",
              "Justin Trudeau's Liberals and the Bloc Quebecois voted. Hon. Chrystia Freeland spoke.",
              "", "12 34 !!"]
    masked = [masker(t, CURRENT_PARLIAMENT)[0] for t in texts]
    saved = joblib.load(MODEL_PATH)
    expected = saved["model"].predict_log_proba(saved["vectorizer"].transform(masked))

    docs = REPO_DIR / "docs"
    with tempfile.TemporaryDirectory() as folder:
        script, data = Path(folder, "run.mjs"), Path(folder, "texts.json")
        script.write_text(NODE % ((docs / "js/model.js").as_uri(),
                                  (docs / "results").as_posix()), encoding="utf-8")
        data.write_text(json.dumps(texts), encoding="utf-8")
        out = subprocess.run(["node", str(script), str(data)], capture_output=True, check=True)
    got = json.loads(out.stdout.decode("utf-8"))

    different = [i for i, g in enumerate(got) if g["masked"] != masked[i]]
    scores = np.array([g["scores"] for g in got])
    gap = np.abs(np.exp(scores) - np.exp(expected)).max()
    same = (scores.argmax(1) == expected.argmax(1)).mean()
    print(f"{len(texts):,} speeches: {len(different)} masked differently, same party "
          f"{same:.2%}, largest probability gap {gap:.5f}")
    for i in different[:5]:
        a, b = masked[i], got[i]["masked"]
        at = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"  python: {a[max(0, at - 40):at + 40]!r}\n  page:   {b[max(0, at - 40):at + 40]!r}")
    assert not different and gap < 0.005 and same > 0.999


if __name__ == "__main__":
    main()

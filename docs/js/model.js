// The party classifier, run in the browser: mask names, count words, add up weights.
// Same steps as src/mask.py and src/baseline.py. Nothing typed in ever leaves the page.

const TOKEN = /\[(?:party|mp|riding)\]|[\p{L}\p{Nl}\p{No}][\p{L}\p{N}_'’]+/giu;

export function createModel(info, termsText, weightsBuffer) {
  const terms = termsText.split("\n");
  const index = new Map(terms.map((term, i) => [term, i]));
  const raw = new Int16Array(weightsBuffer);
  const n = info.terms;
  const rules = info.masking.map(r => [new RegExp(r.pattern, "gu"), r.replace]);
  const idf = i => raw[i] * info.scale[0];
  const weight = (party, i) => raw[(party + 1) * n + i] * info.scale[party + 1];

  function mask(text) {
    for (const [pattern, replacement] of rules) text = text.replace(pattern, replacement);
    return text;
  }

  // Scores for one masked speech, and how much each word pushed towards each party.
  function read(masked) {
    const tokens = [];
    for (const m of masked.matchAll(TOKEN)) {
      tokens.push({ word: m[0].toLowerCase(), start: m.index, end: m.index + m[0].length });
    }
    const uses = new Map(); // term -> positions of its first word
    const add = (term, at, length) => {
      const i = index.get(term);
      if (i === undefined) return;
      if (!uses.has(i)) uses.set(i, []);
      uses.get(i).push([at, length]);
    };
    tokens.forEach((t, at) => {
      add(t.word, at, 1);
      if (at + 1 < tokens.length) add(`${t.word} ${tokens[at + 1].word}`, at, 2);
    });
    let norm = 0;
    const values = new Map();
    for (const [i, places] of uses) {
      const value = (1 + Math.log(places.length)) * idf(i);
      values.set(i, value);
      norm += value * value;
    }
    norm = Math.sqrt(norm) || 1;

    const scores = [...info.intercept];
    const pull = tokens.map(() => info.parties.map(() => 0));
    for (const [i, places] of uses) {
      for (let p = 0; p < scores.length; p++) {
        const push = weight(p, i) * values.get(i) / norm;
        scores[p] += push;
        // Share a term's push over the places it was used, and over both words of a pair.
        for (const [at, length] of places) {
          for (let k = 0; k < length; k++) pull[at + k][p] += push / places.length / length;
        }
      }
    }
    const known = [...uses.keys()].length;
    return { scores: logSoftmax(scores), tokens, pull, known };
  }

  // Several speeches by one MP: add the log-probabilities, as in src/combine_speeches.py.
  function combine(readings) {
    return softmax(info.parties.map((_, p) => readings.reduce((s, r) => s + r.scores[p], 0)));
  }

  return { parties: info.parties, mask, read, combine };
}

function logSoftmax(x) {
  const top = Math.max(...x);
  const total = Math.log(x.reduce((s, v) => s + Math.exp(v - top), 0)) + top;
  return x.map(v => v - total);
}

function softmax(x) {
  return logSoftmax(x).map(Math.exp);
}

export async function loadModel(base = "results/") {
  const get = async name => {
    const response = await fetch(base + name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return response;
  };
  const [info, terms, weights] = await Promise.all([
    get("model.json").then(r => r.json()),
    get("terms.txt").then(r => r.text()),
    get("weights.bin").then(r => r.arrayBuffer()),
  ]);
  return createModel(info, terms, weights);
}

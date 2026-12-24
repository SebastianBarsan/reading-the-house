import { loadModel } from "./model.js";
import { drawFigures } from "./figures.js";

const $ = id => document.getElementById(id);
const pct = x => `${Math.round(x * 100)}%`;
const colour = party => `var(--${party})`;
const json = name => fetch(`results/${name}.json`).then(r => {
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r.json();
});

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// Names appear as black bars; with a reading, words are underlined in the colour of the party
// they point to most, thicker for a stronger push.
function setSpeech(node, masked, reading, parties) {
  const marks = new Map();
  if (reading) {
    const strength = reading.pull.map(p => Math.max(...p));
    const cut = Math.max(0.04, [...strength].sort((a, b) => b - a)[Math.min(10, strength.length - 1)]);
    reading.tokens.forEach((t, i) => {
      if (strength[i] >= cut) {
        marks.set(t.start, { party: parties[reading.pull[i].indexOf(strength[i])], s: strength[i], end: t.end });
      }
    });
  }
  node.replaceChildren();
  let offset = 0;
  for (const line of masked.split("\n")) {
    const p = el("p");
    for (const m of line.matchAll(/\[(PARTY|MP|RIDING)\]|[\p{L}\p{N}_][\p{L}\p{N}_'’]*|[^\p{L}\p{N}_[]+|\[/gu)) {
      const mark = marks.get(offset + m.index);
      const piece = m[1] ? el("span", { className: "bar", textContent: m[1].toLowerCase() }) : m[0];
      if (mark) {
        const node = el("mark", { title: `Points to ${mark.party}` }, piece);
        node.style.setProperty("--c", colour(mark.party));
        node.style.setProperty("--w", `${Math.min(6, 2 + mark.s * 9)}px`);
        p.append(node);
      } else p.append(piece);
    }
    node.append(p);
    offset += line.length + 1;
  }
}

function bars(shares, parties) {
  const box = el("div", { className: "bars" });
  parties.map((party, i) => [party, shares[i]]).sort((a, b) => b[1] - a[1]).forEach(([party, share]) => {
    const fill = el("span");
    fill.style.cssText = `width:${share * 100}%;--c:${colour(party)}`;
    box.append(el("div", {}, party, el("div", { style: "padding:0;display:block" }, fill), el("b", { textContent: pct(share) })));
  });
  return box;
}

const longDate = iso => new Date(`${iso}T12:00:00`).toLocaleDateString("en-CA", { year: "numeric", month: "long", day: "numeric" });

function startQuiz(model, speeches) {
  const order = ["Liberal", "Conservative", "NDP", "Bloc"];
  let at = 0, you = 0, it = 0;
  const show = () => {
    const speech = speeches[at];
    $("quiz-folio").textContent = `Speech ${at + 1} of ${speeches.length}`;
    $("quiz-score").textContent = `You ${you}, model ${it}`;
    $("quiz-prompt").textContent = "Which party is speaking? Pick one.";
    setSpeech($("quiz-text"), speech.text);
    $("quiz-verdict").hidden = true;
    $("quiz-choices").replaceChildren(...order.map(party => {
      const button = el("button", { type: "button", textContent: party, className: party === "NDP" || party === "Bloc" ? "dark" : "" });
      button.style.setProperty("--c", colour(party));
      button.onclick = () => answer(party, button);
      return button;
    }));
  };
  const answer = (guess, button) => {
    const speech = speeches[at];
    const reading = model.read(speech.text);
    const shares = model.combine([reading]);
    const best = Math.max(...shares), named = model.parties[shares.indexOf(best)];
    you += guess === speech.label;
    it += named === speech.label;
    button.classList.add("picked");
    for (const b of $("quiz-choices").children) {
      b.disabled = true;
      b.classList.toggle("answer-key", b.textContent === speech.label);
    }
    $("quiz-score").textContent = `You ${you}, model ${it}`;
    $("quiz-prompt").textContent = `Answer: ${speech.label}`;
    setSpeech($("quiz-text"), speech.text, reading, model.parties);
    const last = at === speeches.length - 1;
    const next = el("button", { type: "button", textContent: last ? "Play again" : "Next speech" });
    next.onclick = () => { at = last ? 0 : at + 1; if (last) you = it = 0; show(); };
    $("quiz-verdict").replaceChildren(
      el("p", {}, el("b", { textContent: guess === speech.label ? "You’re right. " : "Not this time. " }),
        `This was ${speech.mp} (${speech.party}), ${longDate(speech.date)}.`),
      el("p", {}, `The model said ${named}, ${pct(best)} sure, and was ${named === speech.label ? "right" : "wrong"}. Words are underlined in the colour of the party they point to.`),
      next);
    $("quiz-verdict").hidden = false;
  };
  show();
}

function startBench(model, triples) {
  const MAX = 5;
  let texts = [""], source = null;
  const drawSlots = () => {
    $("slots").replaceChildren(...texts.map((text, i) => {
      const area = el("textarea", { id: `speech-${i + 1}`, value: text, spellcheck: false,
        placeholder: "Mr. Speaker, …" });
      area.oninput = () => { texts[i] = area.value; source = null; press(); read(); };
      return el("div", {}, el("label", { htmlFor: area.id, textContent: `Speech ${i + 1}` }), area);
    }));
    $("add").hidden = texts.length >= MAX;
  };
  const press = () => [...$("examples").children].forEach((b, i) =>
    b.setAttribute("aria-pressed", String(source === triples[i])));

  const read = () => {
    const used = texts.filter(t => t.trim());
    const out = $("reading");
    if (!used.length) {
      out.replaceChildren(el("p", { textContent: "The model’s reading will appear here as you type." }));
      return;
    }
    const masked = used.map(t => model.mask(t));
    const readings = masked.map(t => model.read(t));
    if (!readings.some(r => r.known)) {
      out.replaceChildren(el("p", { textContent: "None of these words are in the model’s vocabulary." }));
      return;
    }
    const shares = model.combine(readings), best = Math.max(...shares);
    const named = model.parties[shares.indexOf(best)];
    const words = Math.min(...used.map(t => t.trim().split(/\s+/).length));
    const parts = [el("p", { className: "answer", textContent: best < 0.45 ? `Unsure, leaning ${named}` : `Sounds ${named === "Bloc" ? "like the Bloc" : named === "NDP" ? "like the NDP" : named}` }),
      bars(shares, model.parties)];
    if (source) {
      const s = source[0];
      parts.push(el("p", {}, `These were given by ${s.mp} (${s.party}) between ${longDate([...source].map(x => x.date).sort()[0])} and ${longDate([...source].map(x => x.date).sort().at(-1))}. The model is ${named === s.label ? "right" : "wrong"}.`,
        s.label === "Liberal" && named !== s.label ? " The Liberals were in opposition at the time, which is where it does worst." : ""));
    }
    if (words < 40) parts.push(el("p", { className: "small", textContent: "Speeches under 40 words were left out of training, so treat this as a rough guess." }));
    if (readings.length > 1) parts.push(el("p", { className: "small", textContent: "With several speeches the percentages run too confident. See Limitations." }));
    masked.forEach((text, i) => {
      const speech = el("div", { className: "speech" });
      setSpeech(speech, text, readings[i], model.parties);
      const alone = Math.max(...model.combine([readings[i]]));
      speech.prepend(el("h3", { textContent: `Speech ${i + 1}${masked.length > 1 ? `, on its own: ${model.parties[model.combine([readings[i]]).indexOf(alone)]}, ${pct(alone)}` : ""}` }));
      parts.push(speech);
    });
    out.replaceChildren(...parts);
  };
  const open = triple => { source = triple; texts = triple.map(s => s.text); drawSlots(); press(); read(); };
  $("examples").replaceChildren(...triples.map(t => {
    const button = el("button", { type: "button", textContent: `${t[0].mp}, ${t[0].date.slice(0, 4)}` });
    button.onclick = () => open(t);
    return button;
  }));
  $("add").onclick = () => { texts.push(""); source = null; drawSlots(); press(); $(`speech-${texts.length}`).focus(); };
  $("clear").onclick = () => { texts = [""]; source = null; drawSlots(); press(); read(); $("speech-1").focus(); };
  open(triples[0]);
}

function followSections() {
  const links = [...document.querySelectorAll(".contents a")];
  const seen = new IntersectionObserver(entries => {
    for (const e of entries) if (e.isIntersecting) {
      links.forEach(a => a.classList.toggle("here", a.hash === `#${e.target.id}`));
    }
  }, { rootMargin: "-25% 0px -70% 0px" });
  links.forEach(a => seen.observe(document.querySelector(a.hash)));
}

followSections();
json("results").then(drawFigures).catch(error => {
  console.error(error);
  document.querySelectorAll(".plot").forEach(p => p.append(el("p", { textContent: "This figure could not be loaded. The page needs to be opened through a web server." })));
});
Promise.all([loadModel(), json("examples")]).then(([model, examples]) => {
  startQuiz(model, examples.quiz);
  startBench(model, examples.triples);
}).catch(error => {
  console.error(error);
  $("quiz-text").textContent = $("reading").textContent = "The model could not be loaded. The page needs to be opened through a web server.";
});

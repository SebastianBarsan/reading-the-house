// The article's figures. Each redraws at its own width, and carries a table of its values.
const pct = x => `${Math.round(x * 100)}%`;
const GREEN = "#1c6b50", INK = "#16191a", SOFT = "#59605f", RULE = "#d4dad7", PLUM = "#a8327d";
const PARTIES = ["Bloc", "Conservative", "Liberal", "NDP"];
const colour = p => `var(--${p})`;
const label = s => { const [p, n] = s.split("-"); return `${p}th Parliament, session ${n}`; };

const EXAMPLES = {
  "nothing partisan in it": ["Nothing partisan in it", "A tribute to a former town councillor"],
  "criticism any opposition party could make": ["Criticism any opposition party could make", "“Why did it take the government two months to be recalled?”"],
  "speaks for the government, wrong governing party": ["Speaks for the government, wrong governing party", "A Conservative announcing sports funding in 2012, called Liberal"],
  "topic the model ties to another party": ["Topic the model ties to another party", "A Bloc speech on housing and homelessness, called NDP"],
  "has a clue a reader would catch": ["Other", "A Conservative attacking “reckless spending”, called NDP"],
};

const tip = document.getElementById("tip");
function hover(selection, text) {
  selection.on("pointerenter pointermove", (event, d) => {
    tip.textContent = text(d);
    tip.hidden = false;
    const x = Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8);
    const y = event.clientY - tip.offsetHeight - 12;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${y < 8 ? event.clientY + 18 : y}px`;
  }).on("pointerleave", () => { tip.hidden = true; });
}
addEventListener("scroll", () => { tip.hidden = true; }, { passive: true });

function figure(id, draw, columns, rows) {
  const root = document.getElementById(id), plot = root.querySelector(".plot");
  let width = 0;
  const redraw = () => {
    const w = Math.round(plot.clientWidth);
    if (!w || w === width) return;
    width = w;
    plot.replaceChildren();
    draw(d3.select(plot), w);
  };
  new ResizeObserver(redraw).observe(plot);
  redraw();
  const details = d3.select(root).append("details");
  details.append("summary").text("Table of values");
  const table = details.append("div").attr("class", "scroll").append("table");
  table.append("thead").append("tr").selectAll("th").data(columns).join("th").attr("scope", "col").text(d => d);
  table.append("tbody").selectAll("tr").data(rows).join("tr").selectAll("td").data(d => d).join("td").text(d => d);
}
const canvas = (plot, w, h) => plot.append("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("height", h).attr("aria-hidden", "true");
const text = (g, x, y, s, cls = "", anchor = "start") =>
  g.append("text").attr("x", x).attr("y", y).attr("class", cls).attr("text-anchor", anchor).text(s);

function combined(rows) {
  figure("fig-combined", (plot, w) => {
    const h = 340, m = { t: 30, r: 26, b: 48, l: 44 };
    const svg = canvas(plot, w, h);
    const x = d3.scalePoint(rows.map(d => d.speeches), [m.l + 24, w - m.r]);
    const y = d3.scaleLinear([0.2, 1], [h - m.b, m.t]);
    for (const t of [0.2, 0.4, 0.6, 0.8, 1]) {
      svg.append("line").attr("x1", m.l).attr("x2", w).attr("y1", y(t)).attr("y2", y(t)).attr("stroke", RULE);
      text(svg, m.l - 8, y(t) + 4, pct(t), "", "end");
    }
    for (const [v, s] of [[rows[0].biggest_party, "Always guessing the largest party"], [0.25, "Random guessing"]]) {
      svg.append("line").attr("x1", m.l).attr("x2", w).attr("y1", y(v)).attr("y2", y(v)).attr("stroke", SOFT).attr("stroke-dasharray", "5 4");
      text(svg, w, y(v) + (v > 0.3 ? 16 : -7), `${s}: ${pct(v)}`, "", "end");
    }
    svg.append("path").attr("d", d3.area().x(d => x(d.speeches)).y0(d => y(d.low)).y1(d => y(d.high))(rows)).attr("fill", GREEN).attr("opacity", 0.14);
    svg.append("path").attr("d", d3.line().x(d => x(d.speeches)).y(d => y(d.accuracy))(rows)).attr("fill", "none").attr("stroke", GREEN).attr("stroke-width", 2.5);
    svg.selectAll("circle").data(rows).join("circle").attr("cx", d => x(d.speeches)).attr("cy", d => y(d.accuracy)).attr("r", d => d.speeches === 3 ? 8 : 5).attr("fill", GREEN).attr("stroke", "#fff").attr("stroke-width", 2);
    for (const d of rows) {
      text(svg, x(d.speeches), y(d.accuracy) - 15, pct(d.accuracy), "strong", "middle").style("font-size", d.speeches === 3 ? "19px" : "14px");
      text(svg, x(d.speeches), h - m.b + 20, d.speeches, "strong", "middle");
    }
    text(svg, (m.l + w) / 2, h - 6, "Speeches read, all by one MP in one session", "", "middle");
    const step = x.step();
    hover(svg.append("g").selectAll("rect").data(rows).join("rect").attr("x", d => x(d.speeches) - step / 2).attr("y", 0).attr("width", step).attr("height", h - m.b).attr("fill", "transparent"),
      d => `${d.speeches} ${d.speeches === 1 ? "speech" : "speeches"}: ${(d.accuracy * 100).toFixed(1)}%\n95% interval ${(d.low * 100).toFixed(1)} to ${(d.high * 100).toFixed(1)}%\nTypical MP: ${pct(d.average_mp)}`);
  }, ["Speeches", "Accuracy", "95% interval", "Macro F1", ...PARTIES],
  rows.map(d => [d.speeches, `${(d.accuracy * 100).toFixed(1)}%`, `${(d.low * 100).toFixed(1)}–${(d.high * 100).toFixed(1)}%`, d.macro_f1.toFixed(3), ...PARTIES.map(p => pct(d[`recall_${p}`]))]));
}

function confusion(rows) {
  const cells = rows.flatMap(r => {
    const total = d3.sum(PARTIES, p => r[p]);
    return PARTIES.map(p => ({ truth: r.party_label, named: p, share: r[p] / total, n: r[p] }));
  });
  figure("fig-confusion", (plot, w) => {
    const left = 104, top = 52, cell = (w - left) / 4, high = Math.min(74, cell);
    const svg = canvas(plot, w, top + high * 4 + 4);
    text(svg, left, 14, "The model said");
    const at = p => PARTIES.indexOf(p);
    for (const p of PARTIES) {
      text(svg, left + cell * (at(p) + 0.5), 40, w < 430 ? p.replace("Conservative", "Cons.") : p, "strong", "middle");
      text(svg, left - 12, top + high * (at(p) + 0.5) + 5, p, "strong", "end");
    }
    const g = svg.selectAll("g").data(cells).join("g").attr("transform", d => `translate(${left + cell * at(d.named)},${top + high * at(d.truth)})`);
    const shade = d3.scaleLinear([0, 0.8], ["#fff", GREEN]).clamp(true);
    g.append("rect").attr("x", 1.5).attr("y", 1.5).attr("width", cell - 3).attr("height", high - 3).attr("fill", d => shade(d.share)).attr("stroke", d => d.truth === d.named ? INK : RULE).attr("stroke-width", d => d.truth === d.named ? 2 : 1);
    g.append("text").attr("x", cell / 2).attr("y", high / 2 + 6).attr("text-anchor", "middle").style("font-size", "17px").style("font-weight", d => d.truth === d.named ? 700 : 400).style("fill", d => d.share > 0.45 ? "#fff" : INK).text(d => pct(d.share));
    hover(g, d => `${d.truth} speeches called ${d.named}: ${pct(d.share)}\n${d.n.toLocaleString("en-CA")} speeches`);
  }, ["Actual party", ...PARTIES.map(p => `Called ${p}`)], rows.map(r => [r.party_label, ...PARTIES.map(p => r[p].toLocaleString("en-CA"))]));
}

function indexPanels(all) {
  const panels = [["main", "Three parties", "Conservative, Liberal, NDP"], ["opposition", "Opposition only", "NDP against the other large opposition party"], ["party_pooled", "Role balanced out", "Liberal against Conservative"]];
  const day = d3.utcParse("%Y-%m-%d");
  for (const d of all) d.mid = new Date((+day(d.start) + +day(d.end)) / 2);
  figure("fig-index", (plot, w) => {
    const across = w >= 780, pw = across ? (w - 56) / 3 : w, ph = across ? 330 : 270;
    const svg = canvas(plot, w, across ? ph : ph * 3 + 40);
    panels.forEach(([key, title, sub], i) => {
      const g = svg.append("g").attr("transform", across ? `translate(${i * (pw + 28)},0)` : `translate(0,${i * (ph + 20)})`);
      const rows = all.filter(d => d.variant === key), m = { t: 62, r: 30, b: 28, l: 38 };
      const x = d3.scaleUtc([day("1994-01-01"), day("2026-12-31")], [m.l, pw - m.r]);
      const y = d3.scaleLinear([0.3, 0.8], [ph - m.b, m.t]);
      text(g, 0, 15, title, "strong").style("font-size", "16px");
      text(g, 0, 35, sub);
      g.append("rect").attr("x", x(day("2006-02-06"))).attr("width", x(day("2015-11-04")) - x(day("2006-02-06"))).attr("y", m.t).attr("height", ph - m.b - m.t).attr("fill", "#e9edeb");
      for (const t of [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]) {
        g.append("line").attr("x1", m.l).attr("x2", pw - m.r + 24).attr("y1", y(t)).attr("y2", y(t)).attr("stroke", RULE);
        text(g, m.l - 7, y(t) + 4, pct(t), "", "end");
      }
      for (const year of [1995, 2005, 2015, 2025]) text(g, x(day(`${year}-01-01`)), ph - 6, year, "", "middle");
      const c = rows[0].chance;
      g.append("line").attr("x1", m.l).attr("x2", pw - m.r + 24).attr("y1", y(c)).attr("y2", y(c)).attr("stroke", SOFT).attr("stroke-width", 1.5).attr("stroke-dasharray", "5 4");
      text(g, m.l + 4, y(c) - 7, "Chance");
      g.append("path").attr("d", d3.area().x(d => x(d.mid)).y0(d => y(d.low)).y1(d => y(d.high))(rows)).attr("fill", GREEN).attr("opacity", 0.16);
      g.append("path").attr("d", d3.line().x(d => x(d.mid)).y(d => y(d.index))(rows)).attr("fill", "none").attr("stroke", GREEN).attr("stroke-width", 2.25);
      g.selectAll("circle").data(rows).join("circle").attr("cx", d => x(d.mid)).attr("cy", d => y(d.index)).attr("r", 4.2).attr("fill", d => d.fewest_mps < 10 ? "#fff" : GREEN).attr("stroke", d => d.fewest_mps < 10 ? GREEN : "#fff").attr("stroke-width", d => d.fewest_mps < 10 ? 2 : 1.2);
      const [first, last] = [rows[0], rows.at(-1)];
      text(g, x(first.mid) + 4, y(first.low) + 17, pct(first.index), "strong", "middle");
      text(g, x(last.mid) + 2, y(last.high) - 9, pct(last.index), "strong", "middle");
      const near = d3.Delaunay.from(rows, d => x(d.mid), d => y(d.index)).voronoi([m.l, m.t, pw, ph - m.b]);
      hover(g.append("g").selectAll("path").data(rows).join("path").attr("d", (d, k) => near.renderCell(k)).attr("fill", "transparent"),
        d => `${label(d.session)}, ${d.start.slice(0, 4)}–${d.end.slice(0, 4)}\n${(d.index * 100).toFixed(1)}% (${(d.low * 100).toFixed(1)} to ${(d.high * 100).toFixed(1)}%)\n${d.government} government\nFewest MPs in a party: ${d.fewest_mps}`);
    });
  }, ["Session", "Dates", "Government", ...panels.map(p => p[1])], all.filter(d => d.variant === "main").map(d =>
    [d.session, `${d.start} to ${d.end}`, d.government, ...panels.map(([k]) => { const r = all.find(o => o.variant === k && o.session === d.session); return r ? `${(r.index * 100).toFixed(1)}%` : "–"; })]));
}

function transfer(rows) {
  const sessions = [...new Set(rows.map(d => d.trained_on))].sort();
  const cuts = [0, sessions.indexOf("39-1"), sessions.indexOf("42-1"), sessions.length];
  const names = ["Liberal government", "Conservative", "Liberal"];
  figure("fig-transfer", (plot, w) => {
    const size = Math.min(w, 760), left = 52, top = 62, cell = (size - left) / sessions.length;
    const svg = canvas(plot, w, top + cell * sessions.length + 8);
    const defs = svg.append("defs");
    defs.append("pattern").attr("id", "hatch").attr("width", 5).attr("height", 5).attr("patternUnits", "userSpaceOnUse").attr("patternTransform", "rotate(45)").append("line").attr("y2", 5).attr("stroke", "#fff").attr("stroke-width", 1.6).attr("stroke-opacity", 0.75);
    const at = s => sessions.indexOf(s);
    const shade = d3.scaleLinear([0.2, 0.5, 0.82], [PLUM, "#f4f4f2", GREEN]).clamp(true);
    text(svg, left, 14, "Tested on");
    names.forEach((n, i) => text(svg, left + cell * (cuts[i] + cuts[i + 1]) / 2, 34, size < 560 ? n.split(" ")[0].slice(0, 8).replace("Conserva", "Cons.") : n, "strong", "middle"));
    sessions.forEach((s, i) => {
      if (size >= 560 || i % 3 === 0) {
        text(svg, left + cell * (i + 0.5), 54, s, "", "middle").style("font-size", "11.5px");
        text(svg, left - 7, top + cell * (i + 0.5) + 4, s, "", "end").style("font-size", "11.5px");
      }
    });
    const g = svg.append("g").selectAll("g").data(rows).join("g").attr("transform", d => `translate(${left + cell * at(d.tested_on)},${top + cell * at(d.trained_on)})`);
    g.append("rect").attr("width", cell - 1).attr("height", cell - 1).attr("fill", d => shade(d.accuracy));
    g.filter(d => d.accuracy < 0.5).append("rect").attr("width", cell - 1).attr("height", cell - 1).attr("fill", "url(#hatch)");
    hover(g, d => `Trained on ${d.trained_on}, tested on ${d.tested_on}\n${(d.accuracy * 100).toFixed(1)}% right (chance is 50%)`);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      const block = rows.filter(d => at(d.trained_on) >= cuts[r] && at(d.trained_on) < cuts[r + 1] && at(d.tested_on) >= cuts[c] && at(d.tested_on) < cuts[c + 1]);
      const x = left + cell * (cuts[c] + cuts[c + 1]) / 2, y = top + cell * (cuts[r] + cuts[r + 1]) / 2, big = size < 560 ? 17 : 25;
      svg.append("rect").attr("x", x - big * 1.25).attr("y", y - big * 0.72).attr("width", big * 2.5).attr("height", big * 1.44).attr("fill", "#fff").attr("pointer-events", "none");
      text(svg, x, y + big * 0.36, pct(d3.mean(block, d => d.accuracy)), "strong", "middle").style("font-size", `${big}px`).attr("pointer-events", "none");
      svg.append("rect").attr("x", left + cell * cuts[c] - 0.5).attr("y", top + cell * cuts[r] - 0.5).attr("width", cell * (cuts[c + 1] - cuts[c])).attr("height", cell * (cuts[r + 1] - cuts[r])).attr("fill", "none").attr("stroke", INK).attr("stroke-width", 1.5).attr("pointer-events", "none");
    }
    if (w - size > 200) {
      const k = svg.append("g").attr("transform", `translate(${size + 34},${top})`);
      const notes = ["Read across a row: a model", "trained on that session,", "tested on all the others.", "", "Green: it names the right", "party more often than not.", "", "Plum, hatched: it is wrong", "more often than right."];
      notes.forEach((s, i) => text(k, 0, 12 + i * 20, s).style("font-size", "14px"));
    }
  }, ["Trained on", ...sessions], sessions.map(s => [s, ...sessions.map(t => pct(rows.find(d => d.trained_on === s && d.tested_on === t).accuracy))]));
}

function roles(rows) {
  const value = (p, inGov) => rows.find(d => d.party_label === p && (d.government === p) === inGov);
  const lines = ["Liberal", "Conservative"].map(p => ({ p, gov: value(p, true), opp: value(p, false) }));
  figure("fig-roles", (plot, w) => {
    const h = 330, x1 = 118, x2 = w - 118, y = d3.scaleLinear([0.25, 0.82], [h - 16, 48]);
    const svg = canvas(plot, w, h);
    text(svg, x1, 18, "In government", "strong", "middle");
    text(svg, x2, 18, "In opposition", "strong", "middle");
    for (const x of [x1, x2]) svg.append("line").attr("x1", x).attr("x2", x).attr("y1", 32).attr("y2", h - 8).attr("stroke", RULE);
    for (const d of lines) {
      const g = svg.append("g");
      g.append("line").attr("x1", x1).attr("x2", x2).attr("y1", y(d.gov.accuracy)).attr("y2", y(d.opp.accuracy)).style("stroke", colour(d.p)).attr("stroke-width", 3);
      g.selectAll("circle").data([[x1, d.gov], [x2, d.opp]]).join("circle").attr("cx", e => e[0]).attr("cy", e => y(e[1].accuracy)).attr("r", 6).style("fill", colour(d.p)).attr("stroke", "#fff").attr("stroke-width", 2);
      text(g, x1 - 13, y(d.gov.accuracy) - 1, pct(d.gov.accuracy), "strong", "end").style("font-size", "18px");
      text(g, x1 - 13, y(d.gov.accuracy) + 16, d.p, "", "end");
      text(g, x2 + 13, y(d.opp.accuracy) - 1, pct(d.opp.accuracy), "strong").style("font-size", "18px");
      text(g, x2 + 13, y(d.opp.accuracy) + 16, d.p);
      hover(g.datum(d), e => `${e.p}\nIn government: ${pct(e.gov.accuracy)} of ${e.gov.speeches.toLocaleString("en-CA")} speeches, ${e.gov.mps} MPs\nIn opposition: ${pct(e.opp.accuracy)} of ${e.opp.speeches.toLocaleString("en-CA")} speeches, ${e.opp.mps} MPs`);
    }
  }, ["Party", "Governing party", "Accuracy", "Speeches", "MPs"], rows.map(d => [d.party_label, d.government, pct(d.accuracy), d.speeches.toLocaleString("en-CA"), d.mps]));
}

function causes(rows) {
  const row = d3.select("#fig-causes .tally").selectAll("div").data(rows).join("div");
  row.append("strong").text(d => EXAMPLES[d.cause][0]);
  row.append("b").text(d => d.count);
  row.append("i").attr("aria-hidden", "true").selectAll("u").data(d => d3.range(d.count)).join("u");
  row.append("em").text(d => EXAMPLES[d.cause][1]);
}

export function drawFigures(r) {
  combined(r.combined);
  confusion(r.confusion);
  indexPanels(r.index);
  transfer(r.transfer);
  roles(r.by_government);
  causes(d3.sort(r.causes, d => EXAMPLES[d.cause][0] === "Other"));
}

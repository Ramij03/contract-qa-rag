// The whole UI: library, questions, clause viewer. Talks only to this app's own HTTP API.
// Contract text and names are untrusted, so they reach the page only as text nodes (see el()), never as HTML.
import { blocks, contractName, findQuote, mergeRanges, numberCitations, pages, sectionName } from "./text.mjs";

const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  "Is there a cap on liability?",
  "Can either party terminate without cause, and with how much notice?",
  "Which law governs the agreement?",
  "Is consent required to assign the contract?",
];
const INDEX_TIMEOUT_MS = 180_000;
const state = { docs: [], picked: new Set(), busy: false };
const wide = matchMedia("(min-width: 1181px)");

function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids.filter(Boolean));
  return node;
}

async function api(path, options) {
  let r;
  try {
    r = await fetch(path, options);
  } catch {
    throw new Error("The server isn’t responding. Check that it’s running, then try again.");
  }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `The request failed (error ${r.status}).`);
  return body;
}

// --- Library ---

async function loadDocs() {
  try {
    state.docs = await api("documents");
    drawDocs();
  } catch (e) {
    const retry = el("button", { type: "button", textContent: "Try again", onclick: loadDocs });
    $("docs").replaceChildren(el("li", { className: "note" }, e.message, retry));
  }
}

function drawDocs() {
  const many = state.docs.length > 8;
  $("filter").hidden = !many;
  const find = many ? $("filter").value.trim().toLowerCase() : "";
  const rows = state.docs.map(({ doc_id }, i) => {
    const { name, detail } = contractName(doc_id);
    if (!`${name} ${detail}`.toLowerCase().includes(find)) return null;
    const box = el("input", { type: "checkbox", id: `doc-${i}`, checked: state.picked.has(doc_id) });
    box.onchange = () => {
      state.picked[box.checked ? "add" : "delete"](doc_id);
      drawScope();
    };
    const remove = el("button", { type: "button", className: "remove", title: "Delete", ariaLabel: `Delete ${name}`, onclick: () => confirmDelete(doc_id) });
    return el("li", {}, box, el("label", { htmlFor: box.id }, el("strong", { textContent: name }), detail && el("span", { textContent: detail })), remove);
  }).filter(Boolean);
  if (!rows.length) {
    rows.push(el("li", { className: "note" }, find ? "No contract matches that name." : "No contracts yet. Add a PDF below to start."));
  }
  $("docs").replaceChildren(...rows);
  drawScope();
}

function scopeText(ids) {
  const searched = ids.length ? ids : state.docs.map((d) => d.doc_id);
  if (searched.length === 1) return contractName(searched[0]).name;
  return `${ids.length ? "" : "all "}${searched.length} contracts`;
}

function drawScope() {
  $("scope").textContent = state.docs.length ? `Searching ${scopeText([...state.picked])}` : "";
  $("rail-title").textContent = state.docs.length ? `${state.docs.length} contract${state.docs.length > 1 ? "s" : ""}` : "Contracts";
  $("clear").hidden = !state.picked.size;
  $("rail-hint").textContent = state.picked.size
    ? `${state.picked.size} picked. Answers are most reliable with one.`
    : "Pick one or more to narrow the search.";
}

$("clear").onclick = () => { state.picked.clear(); drawDocs(); };
$("filter").oninput = drawDocs;
$("rail-toggle").onclick = () => $("rail-toggle").setAttribute("aria-expanded", document.body.classList.toggle("rail-open"));

// --- Delete ---

function confirmDelete(docId) {
  const { name, detail } = contractName(docId);
  $("c-name").textContent = name;
  $("c-detail").textContent = detail;
  $("c-error").hidden = true;
  $("c-yes").onclick = async () => {
    $("c-yes").disabled = true;
    try {
      await api(`documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      state.picked.delete(docId);
      state.docs = state.docs.filter((d) => d.doc_id !== docId);
      document.querySelectorAll("#uploads li:not(.busy)").forEach((li) => li.remove());  // "… is ready to search" may no longer be true
      drawDocs();
      $("confirm").close();
      $("rail-title").focus();  // the button that opened the dialog is gone
      $("live").textContent = `${name} was deleted`;
    } catch (e) {
      $("c-error").textContent = e.message;
      $("c-error").hidden = false;
    } finally {
      $("c-yes").disabled = false;
    }
  };
  $("confirm").showModal();
}
$("c-no").onclick = () => $("confirm").close();

// --- Upload: 202 means "queued", so watch the library until the contract shows up ---

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function upload(file) {
  const row = el("li", { className: "busy", textContent: `Uploading ${file.name}` });
  $("uploads").append(row);
  const done = (text) => { row.className = ""; row.textContent = text; };
  try {
    const body = new FormData();
    body.append("file", file);
    const { doc_id } = await api("ingest", { method: "POST", body });
    const { name } = contractName(doc_id);
    if (state.docs.some((d) => d.doc_id === doc_id)) {
      return done(`${name} was already here. The new file is queued to replace it.`);
    }
    row.textContent = `Indexing ${name}`;
    let seen = 0;
    for (const end = Date.now() + INDEX_TIMEOUT_MS; Date.now() < end;) {
      await sleep(2000);
      const docs = await api("documents");
      const chunks = docs.find((d) => d.doc_id === doc_id)?.chunks ?? 0;
      if (chunks && chunks === seen) {  // long contracts arrive in batches: ready once the count stops growing
        state.docs = docs;
        state.picked = new Set([doc_id]);
        drawDocs();
        return done(`${name} is ready to search.`);
      }
      seen = chunks;
    }
    done(`${name} still isn’t indexed. It may be a scan with no selectable text.`);
  } catch (e) {
    done(`${file.name}: ${e.message}`);
  }
}

$("file").onchange = (e) => { [...e.target.files].forEach(upload); e.target.value = ""; };
let depth = 0;  // dragenter/leave fire for every child element
const hasFiles = (e) => e.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (e) => { if (hasFiles(e)) document.body.classList.toggle("dragging", ++depth > 0); });
addEventListener("dragleave", (e) => { if (hasFiles(e)) document.body.classList.toggle("dragging", --depth > 0); });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  depth = 0;
  document.body.classList.remove("dragging");
  [...e.dataTransfer.files].forEach(upload);
});

// --- Clause viewer ---

let opener = null;

function openSource(source, trigger, quoteIndex = 0) {
  document.querySelectorAll(".source[aria-current]").forEach((b) => b.removeAttribute("aria-current"));
  source.row.setAttribute("aria-current", "true");

  const { name, detail } = contractName(source.doc_id);
  $("v-name").textContent = name;
  $("v-detail").textContent = detail;
  const list = blocks(source.section_text);
  const found = source.quotes.map((q) => findQuote(list, q));
  const ranges = found.flat();
  let target = null;  // the highlight to scroll to
  const body = list.map((b, i) => {
    const p = el("p", { className: b.kind });
    let from = 0;
    for (const r of mergeRanges(ranges.filter((x) => x.block === i))) {
      p.append(b.text.slice(from, r.s));
      const mark = el("mark", { textContent: b.text.slice(r.s, r.e) });
      const starts = ([x]) => x?.block === i && x.s >= r.s && x.s < r.e;
      if (found.some(starts)) {  // flag goes after the first letter, so it sits on the highlight's first line even when it wraps
        mark.firstChild.splitText(1).before(el("span", { className: "flag", textContent: source.n, ariaHidden: "true" }));
      }
      if (starts(found[quoteIndex])) target = mark;
      p.append(mark);
      from = r.e;
    }
    p.append(b.text.slice(from));
    return p;
  });
  $("clause").replaceChildren(...body, el("p", { className: "folio", textContent: pages(source) }));
  $("specimen").toggleAttribute("hidden", true);
  $("clause").hidden = $("v-note").hidden = false;

  const desk = $("desk");
  desk.scrollTop = target ? target.getBoundingClientRect().top - desk.getBoundingClientRect().top + desk.scrollTop - desk.clientHeight * 0.3 : 0;
  if (trigger && !wide.matches) {
    opener = trigger;
    setDrawer(true);
    $("viewer").focus();
  }
}

function setDrawer(open) {
  document.body.classList.toggle("reading", open);
  $("scrim").hidden = !open;
  document.querySelector("main").inert = $("library").inert = open;  // keyboard stays in the drawer
}

function closeViewer() {
  if (!document.body.classList.contains("reading")) return;
  setDrawer(false);
  opener?.focus();
}
$("v-close").onclick = $("scrim").onclick = closeViewer;
addEventListener("keydown", (e) => { if (e.key === "Escape") closeViewer(); });
wide.onchange = closeViewer;

// --- Questions ---

/** One entry per cited clause, numbered in the order the answer mentions them. */
function groupSources(citations, order) {
  return order.map((id, i) => {
    const own = citations.filter((c) => c.source_id === id);
    return { ...own[0], n: i + 1, quotes: own.map((c) => c.quote) };
  });
}

const secs = (ms) => `${(ms / 1000).toFixed(1)} s`;
const took = (ms = 0) => (ms < 100 ? `${Math.round(ms)} ms` : secs(ms));

function details(res) {
  const rows = [
    ["Total time", took(res.timings_ms.total)],
    ["Search", took(res.timings_ms.search)],
    res.llm_called && ["Writing the answer", took(res.timings_ms.llm)],
    ["Clauses read", res.llm_called ? res.sources_used : "None close enough to read"],
    ["Best match", `${(res.top_similarity ?? 0).toFixed(2)} similarity`],
    res.llm_called && ["Model", `${res.model}, ${(res.tokens.input ?? 0).toLocaleString()} tokens in, ${(res.tokens.output ?? 0).toLocaleString()} out`],
  ].filter(Boolean);
  return el("details", {}, el("summary", { textContent: "How this was answered" }),
    el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])));
}

function copyButton(question, answerText, sources) {
  const button = el("button", { type: "button", textContent: "Copy with sources" });
  button.onclick = async () => {
    const refs = sources.map((s) =>
      `[${s.n}] ${contractName(s.doc_id).name}, ${sectionName(s.section_title)}, ${pages(s).toLowerCase()}: ${s.quotes.map((q) => `“${q}”`).join(" ")}`);
    try {
      await navigator.clipboard.writeText([question, answerText, ...refs].join("\n\n"));
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copying was blocked by the browser";
    }
    setTimeout(() => (button.textContent = "Copy with sources"), 2000);
  };
  return button;
}

function drawAnswer(turn, res) {
  const { parts, order } = numberCitations(res.answer, res.citations);
  const sources = groupSources(res.citations, order);
  const byId = Object.fromEntries(order.map((id, i) => [id, sources[i]]));
  const out = [];

  if (res.status === "not_found") {
    out.push(el("div", { className: "verdict" }, el("strong", { textContent: "Not found in these contracts" }),
      res.llm_called ? res.answer : "Nothing came close enough to your question. Rewording it with terms the contract would use often helps."));
  } else {
    if (res.status === "unsupported") {
      out.push(el("div", { className: "verdict warn" }, el("strong", { textContent: "No quote backs this up" }),
        "The model gave an answer, but none of its quotes could be found in the contracts. Check it yourself before relying on it."));
    }
    out.push(el("p", { className: "answer" }, ...parts.map((p) => {
      if (typeof p === "string") return p;
      if (!p.n) return el("span", { className: "flag bad", textContent: "?", title: "The quote for this could not be found in the contract" });
      const chip = el("button", { type: "button", className: "flag", textContent: p.n, ariaLabel: `Open source ${p.n}` });
      chip.onclick = () => openSource(byId[p.id], chip);
      return chip;
    })));
  }

  for (const s of sources) {
    const { name } = contractName(s.doc_id);
    s.row = el("button", { type: "button", className: "source" },
      el("span", { className: "flag", textContent: s.n }),
      el("span", {}, el("strong", { textContent: sectionName(s.section_title) }),
        el("small", { textContent: `${name}, ${pages(s).toLowerCase()}` }),
        ...s.quotes.map((q) => el("q", { textContent: q }))));
    s.row.onclick = (e) => openSource(s, s.row, Math.max(0, [...s.row.querySelectorAll("q")].indexOf(e.target)));
  }
  if (sources.length) out.push(el("div", { className: "sources" }, ...sources.map((s) => s.row)));
  if (res.rejected_citations && res.status === "answered") {
    const many = res.rejected_citations > 1;
    out.push(el("div", { className: "verdict warn" },
      `${res.rejected_citations} more ${many ? "quotes were" : "quote was"} dropped because ${many ? "they aren’t" : "it isn’t"} in the contract word for word.`));
  }
  const plain = parts.map((p) => (typeof p === "string" ? p : ` [${p.n ?? "unverified"}]`)).join("");
  out.push(el("div", { className: "foot" }, details(res), res.status !== "not_found" && copyButton(res.question, plain, sources)));
  turn.append(...out);
  if (sources.length) openSource(sources[0]);
}

async function ask(question, docIds) {
  if (state.busy) return;
  state.busy = $("send").disabled = true;
  document.querySelector("main").classList.add("asked");
  document.body.classList.remove("rail-open");
  $("rail-toggle").setAttribute("aria-expanded", "false");

  const clock = el("span");
  const wait = el("div", { className: "wait" }, el("span", { textContent: "Finding the clauses and checking every quote " }), clock, el("i"), el("i"), el("i"));
  const turn = el("article", { className: "turn" }, el("h3", { textContent: question }), el("p", { className: "where", textContent: `Asked of ${scopeText(docIds)}` }), wait);
  $("thread").append(turn);
  turn.scrollIntoView({ block: "start" });
  $("live").textContent = "Searching the contracts";
  const t0 = performance.now();
  const timer = setInterval(() => (clock.textContent = secs(performance.now() - t0)), 100);

  try {
    const res = await api("query", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, doc_ids: docIds.length ? docIds : null }),
    });
    wait.remove();
    drawAnswer(turn, res);
    turn.scrollIntoView({ block: "start" });
    $("live").textContent = res.status === "not_found" ? "Not found in these contracts" : `Answer ready with ${res.citations.length} verified quotes`;
  } catch (e) {
    const retry = el("button", { type: "button", textContent: "Try again" });
    retry.onclick = () => { turn.remove(); ask(question, docIds); };
    wait.replaceWith(el("div", { className: "verdict warn" }, el("strong", { textContent: "No answer this time" }), e.message, el("br"), retry));
    $("live").textContent = "The question failed";
  } finally {
    clearInterval(timer);
    state.busy = $("send").disabled = false;
  }
}

$("ask").onsubmit = (e) => {
  e.preventDefault();
  const q = $("question").value.trim();
  if (q.length < 3 || state.busy) return;
  $("question").value = "";
  ask(q, [...state.picked]);
};
$("question").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("ask").requestSubmit(); }
};
$("examples").append(...EXAMPLES.map((q) =>
  el("li", {}, el("button", { type: "button", textContent: q, onclick: () => ask(q, [...state.picked]) }))));

loadDocs();

// Pure text logic for the UI (no DOM): readable names, clause layout, finding a quote inside its clause.
// Tested with `node --test tests/ui_text.test.mjs`.

const SMALL = new Set(["a", "an", "and", "by", "for", "in", "of", "on", "or", "the", "to", "with"]);

/** CUAD file names carry the SEC filing: "EmbarkComInc_19991008_S-1A_EX-10.10_648_EX-10.10_Co-Branding Agreement". */
export function contractName(docId) {
  const m = docId.match(/^([^_]+)_(\d{4})\d{4}_.*_EX-[\d.]+_(.+)$/);
  if (!m) return { name: docId.replace(/[_\s]+/g, " ").trim(), detail: "" };
  const party = m[1].replace(/([a-z\d])([A-Z])/g, "$1 $2").replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2");
  return { name: party, detail: `${m[3].replace(/\s*_\s*/g, ", ")}, filed ${m[2]}` };
}

/** "13.MISCELLANEOUS: (part 1)" -> "13. Miscellaneous (part 1)" */
export function sectionName(title) {
  const t = clean(title).replace(/^([\d.]*\d)\.(?=[A-Z])/i, "$1. ").replace(/[:.](?=\s*(\(part \d+\))?$)/, "");
  const letters = t.replace(/\(part \d+\)/, "").replace(/[^a-z]/gi, "");
  if (!letters) return t || "Untitled section";
  if (letters !== letters.toUpperCase()) return t;
  return t.toLowerCase().replace(/[a-z][a-z'’]*/g, (w, i) =>
    (SMALL.has(w) && /[a-z]/i.test(t.slice(0, i))) || w === "part" ? w : w[0].toUpperCase() + w.slice(1));
}

export const pages = (c) => (c.page_start === c.page_end ? `Page ${c.page_start}` : `Pages ${c.page_start}–${c.page_end}`);

const clean = (s) =>
  s.replace(/^\s*#+\s*/, "").replace(/<br\s*\/?>/gi, " ").replace(/\*\*|__(?!_)(?<!___)|~~/g, "")
    .replace(/(^|[\s(“"])_([^_\n]+)_(?=\W|$)/g, "$1$2").replace(/\s+/g, " ").trim();

/** Clause markdown (from the PDF parser) -> blocks to lay out on the page. */
export function blocks(markdown) {
  return markdown.split(/\n\s*\n/).flatMap((part) => {
    if (part.trim().startsWith("|"))  // table: one line per row, |---| rulers dropped
      return part.split("\n").filter((r) => /[a-z0-9]/i.test(r))
        .map((r) => ({ kind: "row", text: r.split("|").map(clean).filter(Boolean).join("   ") }));
    const text = clean(part);
    const kind = /^\s*#/.test(part) ? "head" : /^\(?[a-z0-9]{1,4}\)\s/i.test(text) ? "sub" : "para";
    return [{ kind, text }];
  }).filter((b) => b.text);
}

const words = (t) => [...t.matchAll(/[a-z0-9]+/gi)].map((m) => ({ w: m[0].toLowerCase(), s: m.index, e: m.index + m[0].length }));

/** Where a quote sits: [{block, s, e}], one range per block it touches. Same rule as the API's check
 *  (quote_in_source): words and digits must match exactly, punctuation may differ. [] = not found. */
export function findQuote(blockList, quote) {
  const hay = blockList.flatMap((b, block) => words(b.text).map((x) => ({ ...x, block })));
  const q = words(clean(quote.normalize("NFKC"))).map((x) => x.w);
  const at = q.length ? hay.findIndex((_, i) => q.every((w, j) => hay[i + j]?.w === w)) : -1;
  if (at < 0) return [];
  const out = [];
  for (const x of hay.slice(at, at + q.length)) {
    const last = out.at(-1);
    if (last?.block === x.block) last.e = x.e;
    else out.push({ block: x.block, s: x.s, e: x.e });
  }
  for (const r of out) {  // take the brackets and punctuation that hug the words
    const t = blockList[r.block].text;
    r.s -= t.slice(0, r.s).match(/[([“"‘]*$/)[0].length;
    r.e += t.slice(r.e).match(/^[.,;:)\]”"’]*/)[0].length;
  }
  return out;
}

/** Overlapping or touching ranges in one block become one highlight. */
export function mergeRanges(ranges) {
  const out = [];
  for (const r of [...ranges].sort((a, b) => a.s - b.s)) {
    const last = out.at(-1);
    if (last && r.s <= last.e) last.e = Math.max(last.e, r.e);
    else out.push({ ...r });
  }
  return out;
}

/** The model cites by search rank ([3], [7]); readers get 1, 2, 3 in order of appearance.
 *  Returns {parts: [text | {id, n}], order: [source_id…]}; n is null when that quote failed verification. */
export function numberCitations(answer, citations) {
  const verified = new Set(citations.map((c) => c.source_id));
  const order = [], parts = [];
  const n = (id) => (order.includes(id) || order.push(id), order.indexOf(id) + 1);
  let from = 0;
  const text = answer.replace(/\*\*/g, "");
  for (const m of text.matchAll(/\s*\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
    parts.push(text.slice(from, m.index));
    for (const id of m[1].split(",").map(Number)) parts.push({ id, n: verified.has(id) ? n(id) : null });
    from = m.index + m[0].length;
  }
  parts.push(text.slice(from));
  for (const id of verified) n(id);
  return { parts: parts.filter((p) => p !== ""), order };
}

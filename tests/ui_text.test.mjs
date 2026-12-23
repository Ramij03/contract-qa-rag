import assert from "node:assert/strict";
import test from "node:test";
import { blocks, contractName, findQuote, mergeRanges, numberCitations, sectionName } from "../ui/text.mjs";

test("file names become readable, unknown patterns stay recognisable", () => {
  assert.deepEqual(contractName("DigitalCinemaDestinationsCorp_20111220_S-1_EX-10.10_7346719_EX-10.10_Affiliate Agreement"),
    { name: "Digital Cinema Destinations Corp", detail: "Affiliate Agreement, filed 2011" });
  assert.deepEqual(contractName("Master SaaS_Agreement"), { name: "Master SaaS Agreement", detail: "" });
});

test("section titles", () => {
  assert.equal(sectionName("13.MISCELLANEOUS: (part 1)"), "13. Miscellaneous (part 1)");
  assert.equal(sectionName("6.2 LIMITATION OF LIABILITY"), "6.2 Limitation of Liability");
  assert.equal(sectionName("Section 10.5 Limitations."), "Section 10.5 Limitations");
  assert.equal(sectionName(""), "Untitled section");
});

test("a quote is found across paragraphs, ignoring punctuation and markup", () => {
  const b = blocks("# 8. TERM\n\n(a) Either party may **terminate** on sixty (60) days’ notice.\n\n(b) Fees survive.");
  assert.deepEqual(b.map((x) => x.kind), ["head", "sub", "sub"]);
  const r = findQuote(b, "terminate on sixty (60) days' notice (b) Fees");
  assert.deepEqual(r.map((x) => b[x.block].text.slice(x.s, x.e)), ["terminate on sixty (60) days’ notice.", "(b) Fees"]);
});

test("a changed number is not highlighted", () => {
  assert.deepEqual(findQuote(blocks("on sixty (60) days notice"), "on thirty (30) days notice"), []);
  assert.deepEqual(findQuote(blocks("some text"), "…"), []);
});

test("overlapping highlights merge", () => {
  assert.deepEqual(mergeRanges([{ s: 5, e: 9 }, { s: 0, e: 6 }, { s: 12, e: 14 }]), [{ s: 0, e: 9 }, { s: 12, e: 14 }]);
});

test("citations renumber by appearance; unverified ones are flagged, not hidden", () => {
  const r = numberCitations("Capped [7]. Mutual [3, 7]. Waived [9].", [{ source_id: 3 }, { source_id: 7 }]);
  assert.deepEqual(r.order, [7, 3]);
  assert.deepEqual(r.parts, ["Capped", { id: 7, n: 1 }, ". Mutual", { id: 3, n: 2 }, { id: 7, n: 1 }, ". Waived", { id: 9, n: null }, "."]);
});

// The Monitor's checkpoint-tree card (serve/web/ckpt-tree.js) in Node.  The card file whole, as the page loads it, with
// stand-ins for what it finds around it: the page (the elements it asks for, by id or selector - the same selector gives
// the same element, so what a render leaves stays for the assertions), the six of app.js the card reads, and app.js's
// renderConvCache, which hands over to it.  Nothing else of app.js is there: a name of app.js the card took to using would
// be a ReferenceError here.  The state is what the serve layer makes of the engine's own test lines (the Python test that
// runs this writes it out: test_ckpt_tree.py) - the card runs on a real /metrics' conversation_cache, the shape included.
//
// Usage: node test_web_ckpt_tree.js <serve/web> <state.json>
"use strict";
const fs = require("fs");
const vm = require("vm");
const [web, stateFile] = process.argv.slice(2);
if (!web || !stateFile) { console.error("usage: node test_web_ckpt_tree.js <serve/web> <state.json>"); process.exit(2); }
const app = fs.readFileSync(web + "/app.js", "utf8");
const card = fs.readFileSync(web + "/ckpt-tree.js", "utf8");

const escaped = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
function grab(name) {                              // one top-level function of app.js
  const m = app.match(new RegExp("^function " + escaped(name) + "\\(.*?^}", "ms"));
  if (!m) throw new Error("app.js has no function " + name);
  return m[0];
}
function grabConst(name) {                         // one top-level const of app.js (a whole line: an HTML entity holds a semicolon)
  const m = app.match(new RegExp("^const " + escaped(name) + " = .*$", "m"));
  if (!m) throw new Error("app.js has no const " + name);
  return m[0];
}

// ---- the page ----
function mkEl(key) {
  const kids = {};
  return {
    _key: key, hidden: false, innerHTML: "", textContent: "", className: "", style: {}, dataset: {},
    children: [],
    classList: { toggle() {}, add() {}, remove() {}, contains: () => false },
    appendChild(c) { this.children.push(c); return c; },
    addEventListener() {}, removeEventListener() {},
    setAttribute(k, v) { this[k] = v; },
    getAttribute(k) { return this[k]; },
    clientWidth: 0, clientHeight: 0,
    querySelector: (s) => (kids[s] = kids[s] || mkEl(s)),
    querySelectorAll: () => [],
    closest: () => null,
  };
}
const els = {};
const byId = (id) => (els[id] = els[id] || mkEl(id));
const page = {
  console,
  innerWidth: 1440, innerHeight: 900,
  document: {
    getElementById: byId,
    querySelector: () => null,
    createElement: () => mkEl("new"),
    head: mkEl("head"), body: mkEl("body"),
  },
  ResizeObserver: class { observe() {} disconnect() {} },
  addEventListener() {},
};
const ctx = vm.createContext(page);
new vm.Script(card, { filename: "ckpt-tree.js" }).runInContext(ctx);          // as the page loads it: before app.js
new vm.Script([grabConst("$"), grabConst("esc"), grabConst("fmt"), grabConst("kfmt"), grabConst("gb"), grab("since"),
  grab("facts"), grab("renderConvCache")].join("\n"), { filename: "app.js" }).runInContext(ctx);
const renderConv = vm.runInContext("renderConvCache", ctx);

let checks = 0, fails = 0;
const ok = (cond, what, got) => {
  ++checks;
  console.log((cond ? "  ok   " : "  FAIL ") + what + (got !== undefined ? "  -> " + got : ""));
  if (!cond) ++fails;
};

const { view: c0, requests: reqs } = JSON.parse(fs.readFileSync(stateFile, "utf8"));
const clone = (x) => JSON.parse(JSON.stringify(x));
const t = c0.tree;
ok(t.on === true, "the state is the tree's (on)");

// ---- the tree is on ----
renderConv(clone(c0), reqs);
const t1 = c0.tree;
ok(byId("cc-card").querySelector(".card-title").textContent === "Checkpoint tree", "the card is titled for the tree");
ok(els["cc-bars"].hidden === true && els["cc-facts"].hidden === true && els["cc-note"].hidden === true,
  "the parking slots, the facts and the note of the conversation cache give way");
ok(/^(Captured|Mounted) .+ tokens · .+/.test(els["cc-sum"].textContent), "the card's summary is the tree's last event", els["cc-sum"].textContent);
ok(els["cc-tree"].hidden === false, "the tree's panel shows");

// the numbers' column
const share = (100 * c0.reused_tokens) / c0.prompt_tokens;
ok(byId("cct-reuse-pct").textContent === `${share.toFixed(1)}%`, "the reuse ring's share", byId("cct-reuse-pct").textContent);
ok(byId("cct-tok-bar").style.width === `${share}%`, "the tokens' bar", byId("cct-tok-bar").style.width);
ok(byId("cct-tok-val").textContent === `${(c0.reused_tokens / 1e6).toFixed(2)}M / ${(c0.prompt_tokens / 1e6).toFixed(2)}M`,
  "the tokens' amounts", byId("cct-tok-val").textContent);
ok(byId("cct-req-val").textContent === `${c0.requests_reused} / ${c0.requests}`, "the requests' count", byId("cct-req-val").textContent);
const memPct = Math.min(100, (100 * t1.bytes) / (t1.budget_mib * 1048576));
ok(byId("cct-mem-bar").style.width === `${memPct}%`, "the memory's bar", byId("cct-mem-bar").style.width);
ok(byId("cct-mem-prog").dataset.tone === (memPct >= 90 ? "warn" : ""), "the memory's tone: amber near the budget, never red",
  byId("cct-mem-prog").dataset.tone);
ok(/GB host RAM/.test(byId("cct-mem-sub").textContent), "the memory's line", byId("cct-mem-sub").textContent);
const cap = t1.captures;
ok(byId("cct-cap-sum").textContent === String(cap.root + cap.prompt_end + cap.generation_end + cap.stopped), "the captures' count",
  byId("cct-cap-sum").textContent);
ok(byId("cct-mnt-sum").textContent === String(t1.mounts.session_end + t1.mounts.node + t1.mounts.nothing), "the mounts' count",
  byId("cct-mnt-sum").textContent);
ok(byId("cct-mnt-kv").textContent === "802", "the K/V moved back, in tokens", byId("cct-mnt-kv").textContent);
ok(byId("cct-mnt-kvn").textContent === String(t1.mounts_kv), "the mounts that moved K/V", byId("cct-mnt-kvn").textContent);
ok(/ms$/.test(byId("cct-mnt-last").textContent) && /ms$/.test(byId("cct-mnt-max").textContent), "the mount times");
{   // 12-12: the staging area's line under the cells - the mounts that took their K/V from an image, the pool on the card
  const line = byId("cct-mnt-stage").textContent;
  const head = t1.mounts_image ? `${t1.mounts_image} from an image · ` : "";
  const pl = t1.pool_live;
  const amt = (b) => (b >= 1073741824 ? `${(b / 1073741824).toFixed(1)} GB` : `${(b / 1048576).toFixed(1)} MB`);
  ok(t1.images_mib > 0 && !!pl && line.startsWith(head) &&
     line.includes(`pool ${amt(pl.mib * 1048576)} / ${amt(t1.images_mib * 1048576)} on the card · ${pl.images} image`),
     "the staging area's line: the mounts from an image, the pool on the card", line);
}
const extra = byId("cct-extra");
ok(extra.hidden === false && extra.dataset.tone === "danger", "the engine's lines have skips, failures and differences: the extra line says so, in red",
  extra.textContent);
for (const note of ["2 by budget · 3 other — last: ", "2 read-back differences", "2 mount failures", "1 reads after a stopped prefill"])
  ok(extra.textContent.includes(note), "the extra line has: " + note);
const quiet = clone(c0);
Object.assign(quiet.tree, {skipped: 0, skipped_by: {}, differs: 0, mount_failures: 0, stopped_reads: 0});
renderConv(quiet, reqs);
ok(extra.hidden === true && !("tone" in extra.dataset), "nothing unusual: no extra line, no tone");
const newer = clone(c0);
newer.tree.unclaimed = 3;
newer.tree.last_unclaimed = "the thing a newer engine does (7 things)";
renderConv(newer, reqs);
ok(/3 log lines of a format this page does not know/.test(extra.textContent), "a line the reader does not know is said on the card",
  extra.textContent);
renderConv(clone(c0), reqs);                                                    // (back to the engine's own lines)

// the shape
const st = t1.structure;
ok(st && st.nodes.length > 0, "the engine's shape is there", st && st.nodes.length);
const host = els["cc-tree"].querySelector(".cct-left");
const html = host.innerHTML;
const nShown = st.nodes.filter((n) => n.state).length;
const nDrawn = (html.match(/class="cct-node/g) || []).length;
ok(nDrawn === nShown, "a vertex with its state is drawn, and only those", `${nDrawn} / ${nShown}`);
ok(/cct-ping/.test(html), "the tip pulses");
const chips = html.match(/<g class="cct-score[\s\S]*?<\/g>/g) || [];
ok(chips.length > 0 && chips.every((g) => /<rect class="f"/.test(g) && !/<text/.test(g)), "under a leaf: the order it goes in, not the score",
  `${chips.length} leaves`);
ok(/style="stroke-width:/.test(html), "an edge's width carries its K/V");
ok(!/\d+\.\d+k/.test(html) && !/>undefined</.test(html) && !/>null</.test(html), "one measure for the tokens; nothing undefined");
ok(!/cct-legend/.test(html) && !/cct-note/.test(html), "no legend and no note under the canvas");
ok(/<div class="cct-canvas"><div class="cct-stage">/.test(html) && !/style="height:/.test(html), "the canvas takes the height it is given");
const shell = els["cc-tree"].innerHTML;
ok(/cct-ring-fill/.test(shell) && /cct-cap-rows/.test(shell) && /cct-mnt-rows/.test(shell) && /cct-cells/.test(shell) && /cct-tree-ratio/.test(shell),
  "the shell: reuse, memory, captures, mounts, housekeeping, the tree's size");
ok((shell.match(/class="cct-key"/g) || []).length === 4, "four letters: R, P, G, S");
ok((shell.match(/cct-key--dot/g) || []).length === 3, "the mounts' three kinds");
ok(/Recent requests/.test(shell) && /Where checkpoints are parked/.test(shell) && /Where resumes happen/.test(shell), "the columns' titles");
ok(/data-tip=/.test(shell), "a hover explains a row and a cell");
const spark = byId("cct-spark").innerHTML;
ok((spark.match(/cct-spark-b/g) || []).length === reqs.length && (spark.match(/cct-spark-b miss/g) || []).length === reqs.filter((r) => !(r.reused > 0)).length,
  "one bar a recent request, a cold one grey", `${(spark.match(/cct-spark-b/g) || []).length} bars`);
// the window is a fixed cap: Show all hands over everything the server keeps, the strip stays at the newest
// CCT_SPARK_MAX and its last bar is the newest request's
const CAP = vm.runInContext("CCT_SPARK_MAX", ctx);
const many = [];
for (let i = 0; i < CAP + 12; ++i) many.push({ id: 9000 + i, time: 1700000000 + i * 60, prompt_tokens: 1000, reused: i % 3 ? 500 : 0 });
renderConv(clone(c0), many);
const sparkM = byId("cct-spark").innerHTML;
const nBarsM = (sparkM.match(/cct-spark-b/g) || []).length;
const lastWhen = new Date(many[many.length - 1].time * 1000).toTimeString().slice(0, 8);
ok(nBarsM === CAP && sparkM.includes(`data-tip-title="${lastWhen}"`), "the strip caps at the newest " + CAP + " bars", `${nBarsM} bars`);
ok(byId("cct-tree-ratio").textContent === `${t1.nodes} / ${t1.vertices}`, "states / vertices", byId("cct-tree-ratio").textContent);

// ---- --batch: the slots' tips (the dump's `others`) are live paths too ----
// the fixture's last shape: two roots (0 = chat A's, childless after a prune; 1 = chat B's), chat B's chain 1→2→3→4
// (vertex 2's state was cleared by an arrival — it folds into an edge, it is not drawn), tip 4.  A slot holds chat
// A's root: its path lights up, its tip pulses, and the tail under it is no kick-out candidate.  The green counts
// are worked out from the fixture's own nodes (which of them are drawn and on a live path), not hardcoded
const batched = clone(c0);
batched.tree.structure.others = [0];
renderConv(batched, reqs);
const bhtml = host.innerHTML;
const stb = batched.tree.structure;
const byIdB = {};
stb.nodes.forEach((n) => { byIdB[n.id] = n; });
const pathFrom = (start) => { const s = new Set(); for (let a = start; a != null && a >= 0; a = byIdB[a] ? byIdB[a].par : -1) s.add(a); return s; };
const greenB = stb.nodes.filter((n) => n.state && (pathFrom(stb.tip).has(n.id) || pathFrom(0).has(n.id))).length;
ok((bhtml.match(/cct-ping/g) || []).length === 2, "two tips pulse: the main session's and the slot's");
ok((bhtml.match(/class="cct-node resident"/g) || []).length === greenB, "the slot's path is green too: every node on a live path", `${greenB} of ${stb.nodes.filter((n) => n.state).length} drawn`);
const bchips = bhtml.match(/<g class="cct-score[\s\S]*?<\/g>/g) || [];
ok(bchips.length === 0, "the tail through the slot's tip is protected: no kick-out chip under it");
const unbatched = clone(c0);
renderConv(unbatched, reqs);                                                    // (and the same shape without the slot: one tip, one pulse)
const greenU = stb.nodes.filter((n) => n.state && pathFrom(stb.tip).has(n.id)).length;
ok((host.innerHTML.match(/cct-ping/g) || []).length === 1, "one tip, one pulse");
ok((host.innerHTML.match(/class="cct-node resident"/g) || []).length === greenU, "only the main session's path is green", `${greenU}`);
ok((host.innerHTML.match(/<g class="cct-score[\s\S]*?<\/g>/g) || []).length === 1, "the childless root is a kick-out candidate again");
// a slot holding an ancestor of the main tip: the main session grew past it on the same chain (1 → 2 → 3 → 4) —
// the overtaken tip stays green but does not pulse: one pulse per chain head
const overtaken = clone(c0);
overtaken.tree.structure.others = [1];
renderConv(overtaken, reqs);
ok((host.innerHTML.match(/cct-ping/g) || []).length === 1, "a slot tip the main session grew past does not pulse: one pulse per chain head");
ok((host.innerHTML.match(/class="cct-node resident"/g) || []).length === greenU, "and its path stays green all the same");

// ---- the shape is not there yet ----
const noShape = clone(c0);
noShape.tree.structure = null;
renderConv(noShape, reqs);
ok(/Waiting for the engine/.test(els["cc-tree"].querySelector(".cct-left").innerHTML), "no shape yet: the card says it waits");

// ---- the tree is off: the conversation cache's card again ----
renderConv({ enabled: true, budget_mib: 32768, slots: 4, parked: 2, bytes: 3 * 1073741824,
  requests: 9, requests_reused: 8, reused_tokens: 1000, prompt_tokens: 2000, last_event: "parked",
  last_tokens: 500, last_at: Date.now() / 1000, last_prompt: 300, last_reused: 250, parks: 4, restores: 2, evictions: 1 }, reqs);
ok(byId("cc-card").querySelector(".card-title").textContent === "Conversation cache", "the title is the conversation cache's again");
ok(els["cc-bars"].hidden === false && els["cc-facts"].hidden === false && els["cc-note"].hidden === false, "its slots, facts and note are back");
ok(els["cc-tree"].hidden === true, "the tree's panel is hidden");
ok((els["cc-facts"].innerHTML.match(/<dt>/g) || []).length > 0, "the facts are written");

// ---- an older server ----
renderConv(null, reqs);
ok(els["cc-card"].hidden === true, "no conversation cache at all: the card is hidden, and nothing is thrown");

console.log(fails ? `test_web_ckpt_tree: ${checks} checks, ${fails} FAILED` : `test_web_ckpt_tree: ${checks} checks, 0 failures`);
process.exit(fails ? 1 : 0);

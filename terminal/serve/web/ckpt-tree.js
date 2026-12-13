// serve/web/ckpt-tree.js - the Monitor's Conversation cache card while the engine keeps its conversation cache as the
// checkpoint tree (our fork's --ckpt-tree-mib, docs/CKPT_TREE.md): the tree's shape and its numbers side by side
// (2026-12-08).  The state is /metrics' conversation_cache.tree (serve/ckpt_tree_metrics.py reads the engine's log for
// it): `tree.on` says the tree is on, `tree.structure` is the engine's latest shape dump, and renderConvCache (app.js)
// hands over to renderTreeCache then.  A classic script beside app.js, which it reads $, esc, fmt, gb, kfmt and since
// from - and nothing else.
"use strict";
function renderTreeCache(c, t, reqs) {
  const card = $("cc-card");
  const title = card.querySelector(".card-title");
  if (title) title.textContent = "Checkpoint tree";
  $("cc-bars").hidden = true;                                          // the tree's own numbers take the card's place
  $("cc-facts").hidden = true;
  $("cc-note").hidden = true;
  card.classList.add("is-tree");
  $("cc-sum").textContent = t.last_event
    ? `${t.last_event === "captured" ? "Captured" : "Mounted"} ${kfmt(t.last_tokens)} tokens · ${since(t.last_at)}`
    : "";
  let host = $("cc-tree");
  if (!host) { host = document.createElement("div"); host.id = "cc-tree"; card.appendChild(host); }
  host.hidden = false;
  cctCss();
  if (!host._built) {                                                  // the shell is built once: the ring and the bars
    host.innerHTML = `<div class="cct-left"></div><div class="cct-stats">${cctStatsShell()}</div>`;   // animate in place
    host._built = true;
  }
  const left = host.querySelector(".cct-left");
  cctHot(left, t);                                                     // the VRAM staging band: built once, figures every poll
  if (t.structure) renderTreeShape(left, t);
  else cctCanvasMsg(left, "Waiting for the engine’s first structure dump…");
  cctSeam(left, t);                                                    // cross-tier seam strip & honest transient flow
  cctTipBind(host);
  cctStats(host.querySelector(".cct-stats"), c, t, reqs);
}
// A message in place of the tree, inside the canvas frame (the staging band above it is a sibling and stays).
// An existing canvas is reused — a node test's stand-in page has neither remove() nor insertAdjacentHTML, and a
// canvas it already handed out is where its assertions will look.
function cctCanvasMsg(left, msg) {
  let cv = left.querySelector(".cct-canvas");
  if (cv && cv._msg === msg) return;
  if (!cv) {
    left.insertAdjacentHTML("beforeend", '<div class="cct-canvas"></div>');
    cv = left.querySelector(".cct-canvas");
  }
  cv._msg = msg;
  cv.innerHTML = `<p class="muted small">${esc(msg)}</p>`;
}
// The VRAM staging area (the engine's --ckpt HOST:IMAGES:RING, the design doc's §19): a band above the canvas, tied
// to the tree below it, that names what sits on the card — 12-13, the fourth design: the bar-and-ruler band was
// thrown out for a shelf of things. A ring slot's holder and a pool image are both "a vertex of the tree on the
// card", so both are the same chip: a round letter badge (the tree draws its vertices round) with the vertex's
// position, and for an image its size; a free slot is a dashed empty chip. The two rows share one grid (label,
// things, amount), so they line up by construction. A chip carries the vertex's id: hovering it glows the vertex on
// the tree, and the tree's hover comes back (cctTipBind / the canvas's own handler). Blue (--st-info) is what sits
// on the card; green stays the live path's.
function cctHotShell() {
  return `<div class="cct-hot" id="cct-vram-band">
    <span class="cct-hot-tag">VRAM</span>
    <div class="cct-hot-grid">
      <div class="cct-hot-row" id="cct-ring-row" hidden><span class="cct-hot-lbl">State ring</span><span class="cct-items" id="cct-vram-ring"></span><b class="cct-hot-val" id="cct-ring-val">–</b></div>
      <div class="cct-hot-row" id="cct-pool-row" hidden><span class="cct-hot-lbl">Mirror pool</span><span class="cct-items" id="cct-vram-pool"></span><b class="cct-hot-val" id="cct-pool-val">–</b></div>
    </div>
  </div>
  <div class="cct-seam" id="cct-seam" hidden>
    <div class="cct-seam-l">
      <span class="cct-seam-badge" id="cct-seam-badge"><i class="cct-seam-dot"></i><span id="cct-seam-dir">VRAM ⇄ RAM</span></span>
      <span class="cct-seam-num" id="cct-seam-num">–</span>
    </div>
    <span class="cct-seam-when" id="cct-seam-when">idle</span>
  </div>`;
}
// one chip: the vertex's letter in a round badge, its position, and whatever else the row has to say (an image's size)
function cctChip(n, kind, attrs, tail = "") {
  return `<i class="cct-item is-${kind}${n ? "" : " is-gone"}"${attrs}><b class="cct-item-k">${n ? CCT_LETTER[n.point] || "?" : "·"}</b>` +
    (n ? `<span class="cct-item-pos">${cctK(n.pos)}</span>` : "") + tail + `</i>`;
}
function cctHot(left, t) {
  // everything by id: the node test's stand-in page hands the same element to $("id") every time, so the figures
  // land where its assertions read them (and the browser's getElementById is no different)
  if (!$("cct-vram-band")) left.insertAdjacentHTML("afterbegin", cctHotShell());
  const band = $("cct-vram-band");
  const hasVram = !(t.images_mib == null && t.ring_slots == null);     // an engine without the staging area at all
  band.hidden = !hasVram;
  const seam = $("cct-seam");
  if (seam) seam.hidden = !hasVram;
  if (left.classList) left.classList.toggle("has-vram", hasVram);
  const st = t.structure || {nodes: [], images: []}, byId = {};
  st.nodes.forEach(n => { byId[n.id] = n; });
  const ringOrder = {}, ringIn = {};
  // the state ring: capacity in slots, holders from the dump. The dump's tag is a counter that names a slot, not
  // its place (the engine hands slots out by age), so the holders line up oldest first — the newest capture's state
  // sits at the right end — and the free slots follow as dashed chips.  When more vertices are tagged than the ring
  // holds, the newest `slots` win the row: the engine overwrites a capture's slot six captures later, so the older
  // tags' states have been evicted from the card already (the engine finds out at restore and reads them from RAM).
  const slots = t.ring_slots || 0;
  const ring = $("cct-vram-ring"), ringRow = $("cct-ring-row");
  ringRow.hidden = ring.hidden = !slots;
  if (slots) {
    const holders = st.nodes.filter(n => n.tag > 0).sort((a, b) => a.tag - b.tag).slice(-slots);
    holders.forEach((n, i) => { ringOrder[n.id] = i + 1; ringIn[n.id] = n.tag; });
    ring.innerHTML = holders.map((n, i) => cctChip(n, "ring",
      ` data-id="${n.id}" data-kind="ring" data-slot="${i + 1}" data-tip-title="State ring" data-tip="D2D state"` +
      ` aria-label="the ring holds ${CCT_LETTER[n.point]} at ${fmt(n.pos)}"`))
      .join("") + Array.from({length: slots - holders.length}, () => '<i class="cct-item is-ring is-free" aria-hidden="true"></i>').join("");
    ring.dataset.tipTitle = "State ring";
    ring.dataset.tip = `${holders.length} / ${slots} slots · ~445 MB max`;
    $("cct-ring-val").textContent = `${holders.length} / ${slots}`;
  }
  // the mirror pool: an image a chip, its tip's position and its size; the amount is the engine's own account
  // against the budget. An image whose tip the tree has let go keeps its chip, dashed — it leaves when the pool
  // needs the room.
  const pool = $("cct-vram-pool"), poolRow = $("cct-pool-row");
  const budget = (t.images_mib || 0) * 1048576;
  poolRow.hidden = pool.hidden = !budget;
  if (budget) {
    const live = t.pool_live;
    pool.innerHTML = (st.images || []).map(im => {
      const n = im.tip >= 0 ? byId[im.tip] : null;
      const sz = `<span class="cct-item-sz">${cctAmtTrim(im.mib * 1048576)}</span>`;                   // 145 MB, not 145.0 MB
      return cctChip(n, "pool", ` data-kind="mirror" data-mib="${im.mib}" data-tip-title="Mirror" data-tip="D2D K/V"${n ? ` data-id="${im.tip}"` : ""}`, sz);
    }).join("") || '<span class="cct-items-empty">no image yet — one is made for a path past 16k tokens</span>';
    $("cct-pool-val").textContent = live ? `${cctAmt(live.mib * 1048576)} / ${cctAmt(budget)}` : cctAmt(budget);
    pool.dataset.tipTitle = "Image pool";
    pool.dataset.tip = live ? `${fmt(live.images)} images · ${cctAmtTrim(live.mib * 1048576)} / ${cctAmtTrim(budget)}` : `${cctAmtTrim(budget)} budget`;
  }
  left._cctHot = {
    slots, holders: Object.keys(ringOrder).length, ringOrder, inRing: ringIn,
    budget, live: t.pool_live || null, pool: t.pool || {}, arena: t.arena || null,
    images: st.images || [], byId, staged: t.staged || 0,
  };
}
// Cross-tier seam strip & honest transient flow: shows the latest VRAM ↔ RAM movement in compact symbols + figures.
// Animated edge flow runs only for ~2.4s after a newly observed event delta — never looped forever on stale counters.
const CCT_SEAM_SPEC = {
  mount_image:    { dir: "↗ VRAM → GPU",  tone: "blue", tag: "D2D" },
  mount_host:     { dir: "↑ RAM → GPU",   tone: "warn", tag: "PCIe" },
  mount_state:    { dir: "↗ State → GPU", tone: "blue", tag: "D2D" },
  capture_staged: { dir: "↓ VRAM → RAM",  tone: "blue", tag: "draining" },
  capture_host:   { dir: "↓ GPU → RAM",   tone: "",     tag: "sync" },
  mounted:        { dir: "↗ Mounted",     tone: "",     tag: "" },
  idle:           { dir: "VRAM ⇄ RAM",    tone: "idle", tag: "idle" },
};
function cctSeamApply(left, op, live, lastAt) {
  const seam = $("cct-seam"), badge = $("cct-seam-badge"), dir = $("cct-seam-dir"), num = $("cct-seam-num"), when = $("cct-seam-when");
  if (!seam || !badge || !dir || !num || !when) return;
  const spec = CCT_SEAM_SPEC[op ? op.kind : "idle"] || CCT_SEAM_SPEC.idle;
  dir.textContent = spec.dir;
  badge.className = "cct-seam-badge" + (spec.tone ? " is-" + spec.tone : "") + (live ? " is-live" : "");
  seam.className = "cct-seam" + (live && spec.tone ? " is-" + spec.tone : "");
  if (!op || op.kind === "idle") {
    num.textContent = "–";
    when.textContent = "idle";
  } else {
    const span = op.from != null && op.pos != null && op.from < op.pos ? `${cctK(op.from)}→${cctK(op.pos)}` : (op.pos != null ? cctK(op.pos) : "");
    const ms = op.ms != null ? `${fmt(op.ms, op.ms < 10 ? 1 : 0)} ms` : "";
    num.textContent = [span, ms].filter(Boolean).join(" · ") || "–";
    when.textContent = live ? (spec.tag || "active") : (lastAt ? since(lastAt) : "");
  }
}
function cctFlowPaint(left) {
  const layer = left.querySelector && left.querySelector(".cct-flow-layer");
  const data = left._cct;
  if (!layer || !data) return;
  const fl = left._cctFlow;
  if (!fl || !fl.edges || !fl.edges.length) { layer.innerHTML = ""; return; }
  layer.innerHTML = fl.edges.filter(eid => data.edgeD[eid])
    .map(eid => `<path class="cct-flow ${fl.cls}" d="${data.edgeD[eid]}"/>`).join("");
}
function cctSeam(left, t) {
  if (!$("cct-bridge")) left.insertAdjacentHTML("beforeend", '<svg class="cct-bridge" id="cct-bridge" aria-hidden="true"></svg>');
  const cap = t.captures || {};
  const caps = (cap.root || 0) + (cap.prompt_end || 0) + (cap.generation_end || 0) + (cap.stopped || 0);
  const cur = { mi: t.mounts_image || 0, mk: t.mounts_kv || 0, mn: (t.mounts && t.mounts.node) || 0, st: t.staged || 0, caps };
  const prev = left._cctPrev;
  left._cctPrev = cur;
  let pulse = null;
  if (prev) {                                                          // delta vs previous poll: only real new events animate
    const data = left._cct;
    const tipShown = data ? data.tipShown : -1;
    const tipChain = () => {
      const out = [];
      if (!data || tipShown < 0) return out;
      for (let a = tipShown; a >= 0; a = data.dispPar[a]) if (data.dispPar[a] >= 0) out.push(a);
      return out;
    };
    if (cur.mi > prev.mi) {
      pulse = { kind: "mount_image", edges: tipChain(), cls: "is-up-blue", pos: t.last_tokens, from: t.last_op && t.last_op.from, ms: t.mount_ms_last };
    } else if (cur.mk > prev.mk) {
      pulse = { kind: "mount_host", edges: tipChain(), cls: "is-up-warn", pos: t.last_tokens, from: t.last_op && t.last_op.from, ms: t.mount_ms_last };
    } else if (cur.st > prev.st) {
      const edges = (data && tipShown >= 0 && data.dispPar[tipShown] >= 0) ? [tipShown] : [];
      pulse = { kind: "capture_staged", edges, cls: "is-down", pos: t.last_tokens, from: null, ms: t.capture_ms_last };
    } else if (cur.mn > prev.mn) {
      pulse = { kind: "mount_state", edges: [], cls: "", pos: t.last_tokens, from: null, ms: t.mount_ms_last };
    } else if (cur.caps > prev.caps) {
      pulse = { kind: "capture_host", edges: [], cls: "", pos: t.last_tokens, from: null, ms: t.capture_ms_last };
    }
  }
  if (pulse) {
    if (left._cctFlowTimer && typeof clearTimeout === "function") clearTimeout(left._cctFlowTimer);
    left._cctFlow = pulse;
    left._cctLastOp = pulse;
    const lastAt = t.last_at;
    if (typeof setTimeout === "function") {
      const tid = setTimeout(() => {
        left._cctFlow = null;
        left._cctFlowTimer = null;
        cctFlowPaint(left);
        cctSeamApply(left, left._cctLastOp, false, lastAt);
      }, 2400);
      if (tid && tid.unref) tid.unref();                               // never keep Node unit tests open waiting on a visual timer
      left._cctFlowTimer = tid;
    }
  }
  // resolve what to display in the seam: active pulse > parser's last_op > safe inference from counters
  let op = left._cctFlow || t.last_op || left._cctLastOp || null;
  if (!op && t.last_event) {
    if (t.last_event === "captured") {
      const likelyStaged = (t.staged || 0) > 0 && t.structure && (t.structure.images || []).length > 0 && (t.last_tokens || 0) >= 16384;
      op = { kind: likelyStaged ? "capture_staged" : "capture_host", pos: t.last_tokens, from: null, ms: t.capture_ms_last };
    } else if (t.last_event === "mounted") {
      const kind = (t.mounts_image > 0 && !t.mounts_kv) ? "mount_image" : (t.mounts_kv > 0 && !t.mounts_image) ? "mount_host" : "mounted";
      op = { kind, pos: t.last_tokens, from: null, ms: t.mount_ms_last };
    }
  }
  cctSeamApply(left, op || { kind: "idle" }, Boolean(left._cctFlow), t.last_at);
  cctFlowPaint(left);
}
// Unified cross-tier focus & tether overlay: hovering a chip or a VRAM-resident vertex lights both tiers together
// (fixing the old single-row glow), highlights the full mirrored root→tip sheath, dims unrelated branches, and draws
// a clean geometric tether (solid = K/V mirror path, dashed = single-vertex state ring) across the seam.
function cctBridgeDraw(left) {
  const bridge = $("cct-bridge");
  const f = left._cctFocus;
  if (!bridge) return;
  if (!f || !left.getBoundingClientRect) { bridge.innerHTML = ""; return; }
  const cv = left.querySelector(".cct-canvas");
  const data = left._cct;
  if (!cv || !data || !cv.getBoundingClientRect) { bridge.innerHTML = ""; return; }
  const sr = left.getBoundingClientRect(), cr = cv.getBoundingClientRect();
  if (!sr.width || !sr.height) { bridge.innerHTML = ""; return; }
  const pairs = [];
  if (f.kind === "mirror") {
    const chip = left.querySelector(`.cct-item.is-pool[data-id="${f.id}"]`);
    const gid = data.tipAt && data.tipAt[f.id] != null ? data.tipAt[f.id] : f.id;
    if (chip) pairs.push({ chip, nodeId: gid, kind: "mirror" });
  } else if (f.kind === "ring") {
    const chip = left.querySelector(`.cct-item.is-ring[data-id="${f.id}"]`);
    if (chip) pairs.push({ chip, nodeId: f.id, kind: "ring" });
  } else if (f.kind === "node") {
    const mirrors = (data.nodeMirrors && data.nodeMirrors[f.id]) || [];
    mirrors.forEach(m => {
      const chip = left.querySelector(`.cct-item.is-pool[data-id="${m.tip}"]`);
      if (chip) pairs.push({ chip, nodeId: f.id, kind: "mirror" });
    });
    if (data.ringTags && data.ringTags[f.id]) {
      const chip = left.querySelector(`.cct-item.is-ring[data-id="${f.id}"]`);
      if (chip) pairs.push({ chip, nodeId: f.id, kind: "ring" });
    }
  }
  if (!pairs.length) { bridge.innerHTML = ""; return; }
  const minX = cr.left - sr.left + 8, maxX = cr.right - sr.left - 8;
  const minY = cr.top - sr.top + 6, maxY = cr.bottom - sr.top - 6;
  let out = "";
  pairs.forEach(p => {
    const target = p.kind === "ring"
      ? (left.querySelector(`.cct-ringdot[data-rdot="${p.nodeId}"]`) || left.querySelector(`.cct-node[data-id="${p.nodeId}"] circle.cct-body`))
      : left.querySelector(`.cct-node[data-id="${p.nodeId}"] circle.cct-body`);
    if (!target || !target.getBoundingClientRect) return;
    const rc = p.chip.getBoundingClientRect(), rn = target.getBoundingClientRect();
    const x1 = rc.left + rc.width / 2 - sr.left;
    const y1 = rc.bottom - sr.top;
    const ncx = rn.left + rn.width / 2 - sr.left, ncy = rn.top + rn.height / 2 - sr.top, nr = rn.width / 2;
    const side = p.kind === "ring" ? 1 : (x1 <= ncx ? -1 : 1);         // approach from the chip's flank so the arc clears parent nodes & edge labels
    const tx = p.kind === "ring" ? ncx : ncx + side * nr * 0.78;
    const ty = p.kind === "ring" ? ncy : ncy - nr * 0.62;
    const x2 = Math.max(minX, Math.min(maxX, tx));
    const y2 = Math.max(minY, Math.min(maxY, ty));
    const dy = Math.max(36, y2 - y1);
    const flank = Math.min(58, Math.max(28, Math.abs(x2 - x1) * 0.34));
    const cx1 = x1 + (p.kind === "ring" && pairs.length > 1 ? 10 : 0);
    const cy1 = y1 + dy * 0.52;
    const cx2 = x2 + side * flank;
    const cy2 = y2 - dy * 0.24;
    const cls = p.kind === "mirror" ? "cct-arc-m" : "cct-arc-r";
    out += `<path class="${cls}" d="M${x1.toFixed(1)} ${y1.toFixed(1)} C${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}"/>`;
    out += `<circle class="cct-arc-dot" cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="2.6"/>`;
    out += `<circle class="cct-arc-dot" cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="${p.kind === "mirror" ? 3 : 2.4}"/>`;
  });
  bridge.innerHTML = out;
}
function cctFocus(left, focus) {
  const prev = left._cctFocus;
  if (!focus && !prev) return;
  if (focus && prev && focus.kind === prev.kind && focus.id === prev.id) return;
  left._cctFocus = focus || null;
  if (left.querySelectorAll) left.querySelectorAll(".cct-hi").forEach(el => el.classList.remove("cct-hi"));
  const data = left._cct;
  if (!focus || !data) {
    if (left.classList) left.classList.remove("cct-focus");
    cctBridgeDraw(left);
    return;
  }
  const hiNodes = new Set(), hiEdges = new Set(), hiCaps = new Set();
  let dim = false;
  if (focus.kind === "mirror") {
    const chip = left.querySelector(`.cct-item.is-pool[data-id="${focus.id}"]`);
    if (chip && chip.classList) chip.classList.add("cct-hi");
    const nSet = data.mirrorNodes && data.mirrorNodes[focus.id];
    const eSet = data.mirrorEdges && data.mirrorEdges[focus.id];
    if (nSet) { nSet.forEach(nid => { hiNodes.add(nid); hiCaps.add(nid); }); dim = true; }
    if (eSet) eSet.forEach(eid => hiEdges.add(eid));
  } else if (focus.kind === "ring") {
    const chip = left.querySelector(`.cct-item.is-ring[data-id="${focus.id}"]`);
    if (chip && chip.classList) chip.classList.add("cct-hi");
    hiNodes.add(focus.id);
    dim = true;
  } else if (focus.kind === "node") {
    const id = focus.id;
    hiNodes.add(id);
    const mirrors = (data.nodeMirrors && data.nodeMirrors[id]) || [];
    const inRing = Boolean(data.ringTags && data.ringTags[id]);
    mirrors.forEach(m => {
      const chip = left.querySelector(`.cct-item.is-pool[data-id="${m.tip}"]`);
      if (chip && chip.classList) chip.classList.add("cct-hi");
    });
    if (inRing) {
      const chip = left.querySelector(`.cct-item.is-ring[data-id="${id}"]`);
      if (chip && chip.classList) chip.classList.add("cct-hi");
    }
    if (mirrors.length) {                                              // light the reusable prefix root → node
      for (let a = id; a >= 0; a = data.dispPar[a]) {
        hiNodes.add(a); hiCaps.add(a);
        if (data.dispPar[a] >= 0) hiEdges.add(a);
      }
    }
    dim = mirrors.length > 0 || inRing;                                // plain RAM node stays calm without dimming the tree
  }
  if (left.classList) left.classList.toggle("cct-focus", dim);
  hiNodes.forEach(nid => {
    const g = left.querySelector(`.cct-node[data-id="${nid}"]`);
    if (g && g.classList) g.classList.add("cct-hi");
    const sc = left.querySelector(`.cct-score[data-id="${nid}"]`);
    if (sc && sc.classList) sc.classList.add("cct-hi");
  });
  hiEdges.forEach(eid => {
    if (left.querySelectorAll) left.querySelectorAll(`[data-edge="${eid}"]`).forEach(el => el.classList.add("cct-hi"));
  });
  hiCaps.forEach(nid => {
    const c = left.querySelector(`.cct-sheath-cap[data-cap="${nid}"]`);
    if (c && c.classList) c.classList.add("cct-hi");
  });
  cctBridgeDraw(left);
}
// Graphic-first compact tooltip for VRAM chips & tracks: figures, progress bars and short pills — no prose blocks.
function cctHotTipHtml(el, left) {
  const hot = left && left._cctHot;
  if (!hot) return null;
  if (el.classList && el.classList.contains("cct-item")) {
    const kind = el.dataset.kind;
    const rawId = el.getAttribute && el.getAttribute("data-id");
    const n = rawId != null ? hot.byId[Number(rawId)] : null;
    if (kind === "mirror") {
      const mib = Number(el.dataset.mib || 0), b = mib * 1048576;
      const pct = hot.budget ? Math.min(100, (100 * b) / hot.budget) : 0;
      const posText = n ? `${fmt(n.pos)} tok` : "tip pruned";
      const pill = n ? `<span class="cct-tip-pill is-info">Root → ${CCT_LETTER[n.point] || "?"} ${cctK(n.pos)}</span><span class="cct-tip-pill is-muted">D2D K/V</span>`
                     : `<span class="cct-tip-pill is-muted">Waiting evict</span>`;
      return `<div class="cct-tip-title">Mirror<span class="cct-tip-pos">${posText}</span></div>` +
        `<div class="cct-tip-row"><div class="cct-split-head"><span class="cct-k">Pool</span><span class="cct-v">${cctAmtTrim(b)} / ${cctAmtTrim(hot.budget)} · ${Math.round(pct)}%</span></div>` +
        `<div class="st-progress" data-tone="info"><div class="st-progress__bar" style="width:${pct}%"></div></div></div>` +
        `<div class="cct-tip-pills">${pill}</div>`;
    }
    if (kind === "ring" && n) {
      const slot = Number(el.dataset.slot || 0);
      const isNew = slot > 0 && slot === hot.holders;
      return `<div class="cct-tip-title">${CCT_NAME[n.point] || "Node"}<span class="cct-tip-pos">${fmt(n.pos)} tok</span></div>` +
        `<div class="cct-tip-pills"><span class="cct-tip-pill is-info">Ring ${slot}/${hot.slots}</span><span class="cct-tip-pill is-muted">D2D state</span>${isNew ? '<span class="cct-tip-pill is-muted">newest</span>' : ""}</div>`;
    }
  }
  if (el.id === "cct-vram-ring") {
    const pct = hot.slots ? Math.min(100, (100 * hot.holders) / hot.slots) : 0;
    return `<div class="cct-tip-title">State ring<span class="cct-tip-pos">${hot.holders} / ${hot.slots}</span></div>` +
      `<div class="cct-tip-row"><div class="st-progress" data-tone="info"><div class="st-progress__bar" style="width:${pct}%"></div></div></div>` +
      `<div class="cct-tip-pills"><span class="cct-tip-pill is-info">~445 MB max</span><span class="cct-tip-pill is-muted">round-robin</span></div>`;
  }
  if (el.id === "cct-vram-pool") {
    const used = hot.live ? hot.live.mib * 1048576 : hot.images.reduce((s, im) => s + im.mib * 1048576, 0);
    const pct = hot.budget ? Math.min(100, (100 * used) / hot.budget) : 0;
    const p = hot.pool || {}, a = hot.arena || {};
    const pills = [];
    if (p.made) pills.push(`<span class="cct-tip-pill is-muted">+${fmt(p.made)} made</span>`);
    if (p.evicted) pills.push(`<span class="cct-tip-pill is-muted">${fmt(p.evicted)} evicted</span>`);
    if (a.mib && a.s) pills.push(`<span class="cct-tip-pill is-info">WB ${cctAmtTrim(a.mib * 1048576 / a.s)}/s</span>`);
    return `<div class="cct-tip-title">Mirror pool<span class="cct-tip-pos">${cctAmtTrim(used)} / ${cctAmtTrim(hot.budget)}</span></div>` +
      `<div class="cct-tip-row"><div class="st-progress" data-tone="info"><div class="st-progress__bar" style="width:${pct}%"></div></div></div>` +
      (pills.length ? `<div class="cct-tip-pills">${pills.join("")}</div>` : "");
  }
  return null;
}
function cctTipBind(host) {
  if (host._tipBound) return;
  host._tipBound = true;
  const getLeft = () => host.querySelector(".cct-left");
  host.addEventListener("mousemove", e => {
    if (e.target.closest && e.target.closest(".cct-canvas")) return;   // the canvas owns its node tip; don't fight it
    const el = e.target.closest ? e.target.closest("[data-tip]") : null;
    const tip = cctTip();
    const left = getLeft();
    if (!el) { tip.hidden = true; if (left) cctFocus(left, null); return; }
    const rawId = el.getAttribute ? el.getAttribute("data-id") : null;
    const kind = el.dataset && el.dataset.kind;
    if (left) cctFocus(left, rawId != null && (kind === "mirror" || kind === "ring") ? { kind, id: Number(rawId) } : null);
    const rich = cctHotTipHtml(el, left);
    tip.innerHTML = rich || `<div class="cct-tip-title">${el.dataset.tipTitle || ""}</div><div>${el.dataset.tip}</div>`;
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8)}px`;
  });
  host.addEventListener("mouseleave", () => { cctTip().hidden = true; const left = getLeft(); if (left) cctFocus(left, null); });
}
const CCT_LETTER = ["R", "P", "G", "S"];                                 // root, prompt end, generation end, stopped
const CCT_NAME = ["Root", "Prompt end", "Generation end", "Stopped"];
const CCT_TIP = ["the system block’s end — the tree’s base; every branch hangs off it", "the prompt just sent, parked at its last tokens — a follow-up that re-sends it resumes here", "after the answer is written — the next turn resumes here", "where a cancelled read was interrupted — a retry resumes here"];   // what each capture point means, on hover
const CCT_ARC = 235.6, CCT_CIRC = 314.2;                               // the 270° gauge arc, as Context fill uses it
const CCT_SPARK_MAX = 48;                                              // the sparkline draws at most this many of the newest requests
// 12-08 第七轮：token 数统一成一个量纲（≥1000 一律整数 k，不再一半 "262.4k" 一半 "2,295"），精度交给悬停
const cctK = n => (n >= 1e6 ? (n / 1e6).toFixed(1).replace(/\.0$/, "") + "M" : n >= 1000 ? `${Math.round(n / 1000)}k` : fmt(n));
const cctM = n => (n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : fmt(n));
const cctDur = s => (s < 1 ? `${Math.round(s * 1000)} ms` : s < 60 ? `${fmt(s)} s` : s < 3600 ? `${fmt(s / 60)} min` : `${fmt(s / 3600, 1)} h`);
const cctAmt = b => (b >= 1073741824 ? `${gb(b)} GB` : `${(b / 1048576).toFixed(1)} MB`);
const cctAmtTrim = b => cctAmt(b).replace(/\.0 /, " ");
function cctTip() {
  let el = document.querySelector(".cct-tip");
  if (!el) { el = document.createElement("div"); el.className = "cct-tip"; el.hidden = true; document.body.appendChild(el); }
  return el;
}
function cctViewApply(host) {
  const st = host.querySelector ? host.querySelector(".cct-stage") : null;
  const v = host._cctView;
  if (!st || !v) return;
  st.style.transform = `translate(${v.tx}px, ${v.ty}px) scale(${v.s})`;
  if (host._cctFocus) cctBridgeDraw(host);                             // keep the cross-tier tether locked during pan/zoom
}
function cctViewFit(host) {
  const cv = host.querySelector ? host.querySelector(".cct-canvas") : null;
  const svg = host.querySelector ? host.querySelector(".cct-canvas svg") : null;
  if (!cv || !svg) return;
  const W = Number(svg.getAttribute("width")) || 1, H = Number(svg.getAttribute("height")) || 1;
  const cw = cv.clientWidth || 0, ch = cv.clientHeight || 0;
  if (!cw || !ch) return;                                               // not laid out yet: the observer fits it once it is
  const s = Math.min(cw / W, ch / H);
  host._cctView = { s, tx: (cw - s * W) / 2, ty: (ch - s * H) / 2 };
  cctViewApply(host);
}
function cctCss() {
  if (document.getElementById("cc-tree-style")) return;
  const el = document.createElement("style");
  el.id = "cc-tree-style";
  el.textContent = `
/* 2026-12-08 (user): the card goes side by side. The canvas is no longer capped at 480px — it takes the height the
   numbers on the right need (align-items:stretch + flex:1), with 420px as the floor when they are short. */
#cc-tree{display:grid;grid-template-columns:minmax(0,1fr) minmax(320px,380px);gap:var(--st-s-4);align-items:stretch}
#cc-tree[hidden]{display:none}
#cc-tree .cct-left{display:flex;flex-direction:column;gap:var(--st-s-2);min-width:0}
#cc-tree .cct-left.has-vram{position:relative;gap:0;border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);overflow:hidden;background:var(--st-surface)}
#cc-tree .cct-canvas{position:relative;flex:1 1 auto;min-height:420px;overflow:hidden;border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);background-image:radial-gradient(var(--st-line-soft) 1px,transparent 1px);background-size:22px 22px;cursor:grab;user-select:none;-webkit-user-select:none}
#cc-tree .cct-left.has-vram .cct-canvas{border:none;border-radius:0}
#cc-tree .cct-canvas.dragging{cursor:grabbing}
/* 12-08 用户反馈滚动条碍事、想要画布感 → 视口改 overflow:hidden（无滚动条），舞台绝对定位 + transform 平移缩放：
   拖动平移、滚轮朝光标缩放、双击或 fit 钮回全览。transform-origin 0 0，缩放数学围绕画布坐标做、光标下的点不动 */
#cc-tree .cct-stage{position:absolute;left:0;top:0;transform-origin:0 0;will-change:transform}
#cc-tree svg{display:block}
#cc-tree .cct-ram-tag{position:absolute;top:8px;left:12px;z-index:2;display:inline-flex;align-items:center;gap:6px;padding:2px 8px;font-size:10px;font-weight:var(--st-fw-bold);letter-spacing:.06em;line-height:1.4;color:var(--st-ink-muted);background:color-mix(in srgb,var(--st-surface) 88%,transparent);border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);pointer-events:none}
#cc-tree .cct-ram-tag b{font-family:var(--st-font-mono);font-weight:var(--st-fw-medium);letter-spacing:0;font-variant-numeric:tabular-nums;color:var(--st-ink-soft)}
#cc-tree .cct-fit{position:absolute;top:8px;right:14px;z-index:2;padding:2px 8px;font-family:var(--st-font-mono);font-size:10px;line-height:1.4;color:var(--st-ink-muted);background:var(--st-surface);border:1px solid var(--st-line);border-radius:var(--st-r-sm);cursor:pointer}
#cc-tree .cct-fit:hover{color:var(--st-ink);border-color:var(--st-focus)}
#cc-tree text{font-family:var(--st-font-mono);font-size:10px;fill:var(--st-ink-muted)}
#cc-tree .cct-glyph{font-family:var(--st-font);font-size:9.5px;font-weight:700;fill:var(--st-ink-soft);pointer-events:none}
/* 12-07 深夜定稿：绿只留给 live path（环 + 粗边 + 脉冲）。12-08 深夜起 boundary 不再是展示概念：
   节点的编码只剩「有状态（圆）/ 已清（折边）/ live（绿环粗边脉冲）/ 已剪（斜体）」 */
#cc-tree .cct-edge{fill:none;stroke:var(--st-line);stroke-width:1.6px}
#cc-tree .cct-edge.resident{stroke:var(--st-accent);stroke-width:2.4px}
#cc-tree .cct-elab{font-size:9px;font-variant-numeric:tabular-nums;paint-order:stroke;stroke:var(--st-surface);stroke-width:3px;stroke-linejoin:round}
#cc-tree .cct-node circle.cct-body{fill:var(--st-surface);stroke:var(--st-ink-muted);stroke-width:1.6px;transition:stroke var(--st-dur) var(--st-ease)}
#cc-tree .cct-node.resident circle.cct-body{stroke:var(--st-accent);stroke-width:2.4px}
#cc-tree .cct-node:hover circle.cct-body{stroke:var(--st-focus);stroke-width:2.6px}
#cc-tree .cct-ping{fill:none;stroke:var(--st-accent);stroke-width:1.5px;transform-box:fill-box;transform-origin:center;animation:cct-ping 2.2s var(--st-ease) infinite}
@keyframes cct-ping{0%{transform:scale(.6);opacity:.9}70%{transform:scale(2.1);opacity:0}100%{transform:scale(2.1);opacity:0}}
@media (prefers-reduced-motion:reduce){#cc-tree .cct-ping{animation:none;opacity:.35}}
/* 12-08 第七轮：叶下不再印原始分数，改「剪除顺位条」——底轨 + 按顺位填充的短条，色沿用卡片已有的 tone */
#cc-tree .cct-score .t{fill:var(--st-line)}
#cc-tree .cct-score .f{fill:var(--st-ink-muted);transition:width 400ms var(--st-ease)}
#cc-tree .cct-score.danger .f{fill:var(--st-danger)}
#cc-tree .cct-score.warn .f{fill:var(--st-warn)}
#cc-tree .cct-note{margin:0;font-size:var(--st-fs-xs);color:var(--st-ink-muted);letter-spacing:.01em}
/* the numbers' column: modules separated by a hairline, headers in the app's small-caps idiom */
#cc-tree .cct-stats{display:flex;flex-direction:column;gap:var(--st-s-4);min-width:0}
#cc-tree .cct-mod{display:flex;flex-direction:column;gap:var(--st-s-2);min-width:0}
#cc-tree .cct-mod + .cct-mod{border-top:1px solid var(--st-line-soft);padding-top:var(--st-s-4)}
#cc-tree .cct-mod-h{display:flex;align-items:baseline;justify-content:space-between;gap:var(--st-s-2);font-size:var(--st-fs-xs);font-weight:var(--st-fw-bold);letter-spacing:.04em;text-transform:uppercase;color:var(--st-ink-muted)}
#cc-tree .cct-mod-n{font-family:var(--st-font-mono);font-weight:var(--st-fw-medium);letter-spacing:0;text-transform:none;color:var(--st-ink-soft);font-variant-numeric:tabular-nums}
#cc-tree .cct-sub{font-size:var(--st-fs-xs);color:var(--st-ink-muted);line-height:1.5;font-variant-numeric:tabular-nums}
#cc-tree .cct-sub:empty{display:none}
#cc-tree .cct-sub[data-tone="danger"]{color:var(--st-danger-text)}
/* 12-08 第六轮：环的高度拉到与右栏三条（两条比例条 + sparkline）同高对齐，不再居中悬空 */
#cc-tree .cct-reuse{display:flex;align-items:stretch;gap:var(--st-s-4)}
#cc-tree .cct-ring-wrap{position:relative;width:112px;flex:none}
#cc-tree .cct-ring{width:100%;height:100%}
#cc-tree .cct-ring-track{stroke:var(--st-line)}
#cc-tree .cct-ring-fill{stroke:var(--st-accent);transition:stroke-dasharray 400ms var(--st-ease)}
#cc-tree .cct-ring-label{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:1px}
#cc-tree .cct-ring-label b{font-size:var(--st-fs-lg);font-weight:var(--st-fw-black);line-height:1.1;font-variant-numeric:tabular-nums}
#cc-tree .cct-ring-label span{font-size:10px;line-height:1.2;color:var(--st-ink-muted);text-align:center}
/* 12-08 第四轮：复用侧的三行小字换成两条带数值的比例条；第五轮再对齐——标签行在条上方、条占满右栏宽、
   数值右对齐，两条与 sparkline 同列同宽，环居中在左 */
#cc-tree .cct-reuse-t{display:flex;flex-direction:column;gap:8px;min-width:0;flex:1}
#cc-tree .cct-split-row{display:flex;flex-direction:column;gap:4px;min-width:0}
#cc-tree .cct-split-head{display:flex;justify-content:space-between;align-items:baseline;gap:var(--st-s-2);font-size:var(--st-fs-xs)}
#cc-tree .cct-split-head .cct-k{color:var(--st-ink-muted);white-space:nowrap}
#cc-tree .cct-split-head .cct-v{font-family:var(--st-font-mono);color:var(--st-ink-soft);font-variant-numeric:tabular-nums;white-space:nowrap}
#cc-tree .cct-rows{display:flex;flex-direction:column;gap:5px}
#cc-tree .cct-row{display:grid;grid-template-columns:16px minmax(0,1fr) auto 72px;align-items:center;gap:var(--st-s-2);font-size:var(--st-fs-xs)}
#cc-tree .cct-row.is-zero{opacity:.45}
#cc-tree .cct-key{display:grid;place-items:center;width:16px;height:16px;border-radius:5px;background:var(--st-surface-2);border:1px solid var(--st-line);font-family:var(--st-font-mono);font-size:9px;font-weight:700;color:var(--st-ink-soft);font-style:normal}
#cc-tree .cct-key--dot{background:var(--st-line);border-color:transparent}
#cc-tree .cct-k{color:var(--st-ink-soft);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#cc-tree .cct-v{font-family:var(--st-font-mono);font-weight:var(--st-fw-medium);font-variant-numeric:tabular-nums;color:var(--st-ink)}
#cc-tree .cct-bar{height:6px;border-radius:var(--st-r-pill);background:var(--st-surface-2);border:1px solid var(--st-line-soft);overflow:hidden}
#cc-tree .cct-bar i{display:block;height:100%;background:var(--st-ink-muted);border-radius:inherit;transition:width 400ms var(--st-ease)}
#cc-tree .cct-cells{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--st-s-2)}
#cc-tree .cct-cell{display:flex;flex-direction:column;gap:2px;min-width:0;padding:6px 8px;border-radius:var(--st-r-sm);background:var(--st-surface-2)}
#cc-tree .cct-cell span{font-size:10px;color:var(--st-ink-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#cc-tree .cct-cell b{font-family:var(--st-font-mono);font-size:var(--st-fs-sm);font-weight:var(--st-fw-medium);font-variant-numeric:tabular-nums}
/* 12-08 第三轮：说明性小字不留浮着的灰句子——纯说明升成正经小标题（h2），代表数据的交给图 */
#cc-tree .cct-mod-h2{font-size:var(--st-fs-sm);font-weight:var(--st-fw-medium);color:var(--st-ink-soft);margin-top:-2px;letter-spacing:.01em}
/* 12-08 第六轮：sparkline 不加底框（用户嫌发光背景），与上面两条同列同宽严格对齐 */
#cc-tree .cct-spark{display:flex;align-items:flex-end;gap:2px;height:26px;min-width:0}
/* 12-08 第八轮：柱子不再卡 2px 下限。Show all 把上百条请求全塞进来时，「2px 柱 + 2px 缝」的硬下限
   （4N−2 px）比右栏宽还大，flex 缩不下去、整条溢出卡片右缘；改成可缩到亚像素，缝宽在渲染时按条数定 */
#cc-tree .cct-spark-b{flex:1 1 0;min-width:0;min-height:4px;background:var(--st-accent);border-radius:2px 2px 0 0;opacity:.8}
#cc-tree .cct-spark-b.miss{background:var(--st-ink-muted);opacity:.45}
#cc-tree .cct-row[data-tip],#cc-tree .cct-cell[data-tip],#cc-tree .cct-mod-n[data-tip]{cursor:help}
@media (prefers-reduced-motion:reduce){#cc-tree .cct-ring-fill,#cc-tree .cct-bar i{transition:none}}
@media (max-width:900px){#cc-tree{grid-template-columns:minmax(0,1fr)}}
.cct-tip{position:fixed;z-index:50;max-width:280px;padding:10px 12px;border-radius:var(--st-r-sm);background:var(--st-surface);border:1px solid var(--st-line);box-shadow:var(--st-sh-pop);font-size:var(--st-fs-xs);pointer-events:none}
.cct-tip[hidden]{display:none}
/* 12-08 第五轮：节点悬浮卡片图形化——标题带位置芯片，两条比例条，live path 一枚药丸 */
.cct-tip .cct-tip-pos{font-family:var(--st-font-mono);font-size:var(--st-fs-xs);font-weight:400;color:var(--st-ink-muted);margin-left:8px}
.cct-tip .cct-tip-row{margin-top:8px}
.cct-tip .cct-split-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-size:var(--st-fs-xs);margin-bottom:4px}
.cct-tip .cct-split-head .cct-k{color:var(--st-ink-muted)}
.cct-tip .cct-split-head .cct-v{font-family:var(--st-font-mono);color:var(--st-ink-soft);font-variant-numeric:tabular-nums}
.cct-tip .cct-tip-pills{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}
.cct-tip .cct-tip-pill{display:inline-flex;align-items:center;gap:5px;padding:2px 7px;border-radius:var(--st-r-pill);background:var(--st-accent-tint);color:var(--st-accent-text);font-size:10px;font-weight:700;font-variant-numeric:tabular-nums}
.cct-tip .cct-tip-pill::before{content:"";width:5px;height:5px;border-radius:50%;background:currentColor}
.cct-tip .cct-tip-pill.is-info{background:var(--st-info-tint);color:var(--st-info-text)}
.cct-tip .cct-tip-pill.is-muted{background:var(--st-surface-2);color:var(--st-ink-muted);font-weight:600}
.cct-tip .cct-tip-pill.is-muted::before{display:none}
.cct-tip .cct-tip-title{font-weight:var(--st-fw-bold);color:var(--st-ink);margin-bottom:6px;font-size:var(--st-fs-sm)}
/* 12-13 第四版（用户：推翻重来，优雅地展示 mirror pool 的 images 与 state ring）：带是一排货架上的物件。
   外层 flex = 「VRAM」竖居中的标记 + 一个两行网格（标签 / 物件 / 数量，列共享所以两行天然对齐）；行是
   display:contents，哪一行没有就直接消失、不留空隙。物件 = 芯片：圆形字母徽章（树上的顶点是圆的）+ 位置
   （+ 镜像的大小），空槽是虚线胶囊。蓝只给卡上的东西 */
#cc-tree .cct-hot{display:flex;align-items:center;gap:14px;padding:9px 14px 9px 12px;border:1px solid color-mix(in srgb,var(--st-info) 28%,var(--st-line-soft));border-radius:var(--st-r-sm);background:var(--st-info-tint)}
#cc-tree .cct-left.has-vram .cct-hot{border:none;border-bottom:1px solid color-mix(in srgb,var(--st-info) 26%,var(--st-line-soft));border-radius:0}
#cc-tree .cct-hot[hidden]{display:none}
#cc-tree .cct-hot-tag{flex:none;font-size:11px;font-weight:var(--st-fw-bold);letter-spacing:.08em;color:var(--st-info-text)}
#cc-tree .cct-hot-grid{flex:1;min-width:0;display:grid;grid-template-columns:72px minmax(0,1fr) max-content;column-gap:12px;row-gap:7px;align-items:center}
#cc-tree .cct-hot-row{display:contents}
#cc-tree .cct-hot-row[hidden]{display:none}
#cc-tree .cct-hot-lbl{font-size:var(--st-fs-xs);color:var(--st-ink-muted);white-space:nowrap}
#cc-tree .cct-hot-val{font-family:var(--st-font-mono);font-size:var(--st-fs-sm);font-weight:var(--st-fw-medium);font-variant-numeric:tabular-nums;color:var(--st-ink-soft);white-space:nowrap;text-align:right}
#cc-tree .cct-items{display:flex;flex-wrap:wrap;gap:6px;min-width:0}
#cc-tree .cct-items-empty{font-size:var(--st-fs-xs);color:var(--st-ink-muted);opacity:.8;line-height:26px}
#cc-tree .cct-item{display:inline-flex;align-items:center;gap:7px;height:26px;padding:0 10px 0 4px;border:1px solid color-mix(in srgb,var(--st-info) 38%,var(--st-line));border-radius:var(--st-r-pill);background:var(--st-surface);font-family:var(--st-font-mono);font-size:11px;font-style:normal;line-height:1;color:var(--st-ink);white-space:nowrap;cursor:help;transition:border-color var(--st-dur) var(--st-ease),background var(--st-dur) var(--st-ease),box-shadow var(--st-dur) var(--st-ease)}
#cc-tree .cct-item-k{display:grid;place-items:center;width:18px;height:18px;border-radius:50%;background:color-mix(in srgb,var(--st-info) 20%,var(--st-surface));color:var(--st-info-text);font-size:10px;font-weight:700}
#cc-tree .cct-item-pos{font-variant-numeric:tabular-nums}
#cc-tree .cct-item-sz{margin-left:3px;color:var(--st-ink-muted);font-variant-numeric:tabular-nums}
#cc-tree .cct-item.is-free{width:32px;padding:0;border-style:dashed;border-color:color-mix(in srgb,var(--st-info) 35%,var(--st-line-soft));background:transparent;cursor:default}
#cc-tree .cct-item.is-gone{border-style:dashed;border-color:var(--st-line);color:var(--st-ink-muted)}
#cc-tree .cct-item.is-gone .cct-item-k{background:var(--st-surface-2);color:var(--st-ink-muted)}
#cc-tree .cct-item.is-pool:hover,#cc-tree .cct-item.is-ring:hover,#cc-tree .cct-item.cct-hi{border-color:var(--st-info);background:color-mix(in srgb,var(--st-info) 9%,var(--st-surface));box-shadow:0 0 0 2px color-mix(in srgb,var(--st-info) 20%,transparent)}
#cc-tree .cct-left.cct-focus .cct-item:not(.cct-hi):not(.is-free){opacity:.42}

/* 12-13 第五版（VRAM ↔ HOST RAM 跨层交互）：极简通道接缝带、整路镜像护套、单点环徽点、诚实瞬态流光与跨层牵引桥 */
#cc-tree .cct-seam{display:flex;align-items:center;justify-content:space-between;gap:10px;min-height:28px;padding:3px 14px 3px 12px;background:var(--st-surface-2);border-bottom:1px solid var(--st-line-soft);font-family:var(--st-font-mono);font-size:11px;font-variant-numeric:tabular-nums;transition:background var(--st-dur) var(--st-ease)}
#cc-tree .cct-seam[hidden]{display:none}
#cc-tree .cct-seam.is-blue{background:color-mix(in srgb,var(--st-info) 10%,var(--st-surface-2))}
#cc-tree .cct-seam.is-warn{background:color-mix(in srgb,var(--st-warn) 12%,var(--st-surface-2))}
#cc-tree .cct-seam-l{display:flex;align-items:center;gap:10px;min-width:0}
#cc-tree .cct-seam-badge{display:inline-flex;align-items:center;gap:5px;padding:1px 7px;border-radius:var(--st-r-pill);border:1px solid var(--st-line);background:var(--st-surface);color:var(--st-ink-soft);font-size:10px;font-weight:700;white-space:nowrap}
#cc-tree .cct-seam-badge.is-blue{border-color:color-mix(in srgb,var(--st-info) 42%,var(--st-line));background:var(--st-info-tint);color:var(--st-info-text)}
#cc-tree .cct-seam-badge.is-warn{border-color:color-mix(in srgb,var(--st-warn) 48%,var(--st-line));background:var(--st-warn-tint);color:var(--st-warn-text)}
#cc-tree .cct-seam-badge.is-idle{border-color:var(--st-line-soft);color:var(--st-ink-muted);font-weight:600}
#cc-tree .cct-seam-dot{width:5px;height:5px;border-radius:50%;background:currentColor;opacity:.7}
#cc-tree .cct-seam-badge.is-live .cct-seam-dot{opacity:1;animation:cct-blink 700ms ease-in-out infinite}
#cc-tree .cct-seam-num{color:var(--st-ink-soft);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#cc-tree .cct-seam-when{color:var(--st-ink-muted);font-size:10px;white-space:nowrap}
@keyframes cct-blink{0%,100%{opacity:1}50%{opacity:.22}}

/* 树上三条正交通道：绿主线 = live path；底层柔和蓝护套 = Mirror pool 整条根→tip 路径；右上洁净蓝点 = State ring 单节点 */
#cc-tree .cct-sheath{fill:none;stroke:var(--st-info);stroke-width:11px;stroke-linecap:round;opacity:.14;transition:opacity var(--st-dur) var(--st-ease),stroke-width var(--st-dur) var(--st-ease)}
#cc-tree .cct-sheath-cap{fill:var(--st-info);opacity:.14;transition:opacity var(--st-dur) var(--st-ease)}
#cc-tree .cct-ringdot{fill:var(--st-info);stroke:var(--st-surface);stroke-width:1.5px;transition:r var(--st-dur) var(--st-ease)}
/* 诚实的瞬态流光（只在真有新事件到来时播 ~2.4s，结束后归于静默） */
#cc-tree .cct-flow{fill:none;stroke-linecap:round;pointer-events:none}
#cc-tree .cct-flow.is-down{stroke:var(--st-info);stroke-width:2.8px;stroke-dasharray:4 7;animation:cct-flow-d 700ms linear infinite}
#cc-tree .cct-flow.is-up-blue{stroke:var(--st-info);stroke-width:3px;stroke-dasharray:8 8;animation:cct-flow-u 480ms linear infinite}
#cc-tree .cct-flow.is-up-warn{stroke:var(--st-warn);stroke-width:3px;stroke-dasharray:6 7;animation:cct-flow-u 920ms linear infinite}
@keyframes cct-flow-d{to{stroke-dashoffset:-22}}
@keyframes cct-flow-u{to{stroke-dashoffset:26}}
/* 跨层牵引桥 SVG 覆盖层（实弧 = 镜像 K/V 路径，虚弧 = State 环单点，零文字噪音） */
#cc-tree .cct-bridge{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:4;overflow:visible}
#cc-tree .cct-arc-m{fill:none;stroke:var(--st-info);stroke-width:1.8px;opacity:.85}
#cc-tree .cct-arc-r{fill:none;stroke:var(--st-info);stroke-width:1.5px;stroke-dasharray:4 3;opacity:.78}
#cc-tree .cct-arc-dot{fill:var(--st-surface);stroke:var(--st-info);stroke-width:1.8px}
/* 焦点聚光灯：悬停带 VRAM 映射的芯片或节点时，无关分支柔暗，目标护套与节点浮出 */
#cc-tree .cct-left.cct-focus .cct-edge:not(.cct-hi),#cc-tree .cct-left.cct-focus .cct-elab:not(.cct-hi),#cc-tree .cct-left.cct-focus .cct-node:not(.cct-hi),#cc-tree .cct-left.cct-focus .cct-score:not(.cct-hi){opacity:.3}
#cc-tree .cct-left.cct-focus .cct-sheath:not(.cct-hi),#cc-tree .cct-left.cct-focus .cct-sheath-cap:not(.cct-hi){opacity:.05}
#cc-tree .cct-sheath.cct-hi{opacity:.32;stroke-width:14px}
#cc-tree .cct-sheath-cap.cct-hi{opacity:.28}
#cc-tree .cct-node.cct-hi circle.cct-body{stroke:var(--st-info);stroke-width:3px}
#cc-tree .cct-node.resident.cct-hi circle.cct-body{stroke:var(--st-accent);stroke-width:3px}
#cc-tree .cct-node.cct-hi .cct-glyph{fill:var(--st-ink)}
@media (prefers-reduced-motion:reduce){#cc-tree .cct-flow,#cc-tree .cct-seam-badge.is-live .cct-seam-dot{animation:none}}
/* 采集的四步成本（sync / state / K/V / image）与挂载的两路来源（image / host），一条堆叠条的两种用法：
    段色统一语汇——蓝段永远是「在卡上做的事」，灰阶是主机侧 */
#cc-tree .cct-splitbar{display:flex;height:6px;border-radius:var(--st-r-pill);background:var(--st-surface-2);border:1px solid var(--st-line-soft);overflow:hidden}
#cc-tree .cct-splitbar i{transition:width 400ms var(--st-ease)}
#cc-tree .cct-splitbar .s1{background:var(--st-line)}
#cc-tree .cct-splitbar .s3{background:var(--st-ink-muted)}
#cc-tree .cct-splitbar .blue{background:var(--st-info)}
#cc-tree .cct-splitbar.is-zero{opacity:.45}
#cc-tree .cct-cell.is-zero{opacity:.55}
/* the host tree's bar reads grey, not the accent green: green stays the live path's, blue the card's
   (an empty data-tone="" is still an attribute, so the exception must be warn's value, not its presence) */
#cc-tree #cct-mem-host:not([data-tone="warn"]) .st-progress__bar{background:var(--st-ink-muted)}
`;
  document.head.appendChild(el);
}
// The right column, built once and then updated in place: rebuilding it every poll would restart the ring's and the
// bars' transitions, and the animation is the point. Rows and cells are a fixed set, so an update is textContent and
// a width.
function cctStatsShell() {
  const row = (key, label, tip) =>
    `<div class="cct-row" data-tip="${esc(tip)}" data-tip-title="${label}"><i class="cct-key${key ? "" : " cct-key--dot"}">${key}</i><span class="cct-k">${label}</span>` +
    `<b class="cct-v">–</b><span class="cct-bar"><i style="width:0%"></i></span></div>`;
  const cell = (label, tip) => `<div class="cct-cell" data-tip="${esc(tip)}" data-tip-title="${label}"><span>${label}</span><b>–</b></div>`;
  const capRows = CCT_LETTER.map((L, i) => row(L, CCT_NAME[i], CCT_TIP[i])).join("");
  const mntRows = row("", "Session end", "the request continued the resident sequence — no tree lookup, the cheapest resume") +
    row("", "Tree node", "resumed from a checkpoint in the tree — only the tokens after it were read") +
    row("", "Cold read", "nothing matched — the whole prompt was read again");
  const cells = [
    ["Cleared", "state dropped when a later request arrived past it; the K/V stays, folded into an edge. Counts events, not current nodes."],
    ["Tool turns", "requests whose last round was a tool result — they leave a boundary the cleanup stops at."],
    ["Prunes", "tails evicted once over budget, highest score first."],
    ["Skipped", "captures refused — over budget or for another reason."],
  ].map(([l, tp]) => cell(l, tp)).join("");
  return `
    <section class="cct-mod">
      <div class="cct-mod-h"><span>Reuse</span></div>
      <div class="cct-reuse">
        <div class="cct-ring-wrap">
          <svg class="cct-ring" viewBox="0 0 120 120" aria-hidden="true">
            <circle class="cct-ring-track" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="${CCT_ARC} ${CCT_CIRC}" transform="rotate(135 60 60)"/>
            <circle class="cct-ring-fill" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="0 ${CCT_CIRC}" transform="rotate(135 60 60)"/>
          </svg>
          <div class="cct-ring-label"><b id="cct-reuse-pct">–</b><span>of prompt<br>tokens</span></div>
        </div>
        <div class="cct-reuse-t">
          <div class="cct-split-row">
            <div class="cct-split-head"><span class="cct-k">Prompt tokens</span><span class="cct-v" id="cct-tok-val">–</span></div>
            <div class="st-progress"><div class="st-progress__bar" id="cct-tok-bar" style="width:0%"></div></div>
          </div>
          <div class="cct-split-row">
            <div class="cct-split-head"><span class="cct-k">Requests</span><span class="cct-v" id="cct-req-val">–</span></div>
            <div class="st-progress"><div class="st-progress__bar" id="cct-req-bar" style="width:0%"></div></div>
          </div>
          <div class="cct-mod-h2">Recent requests</div>
          <div class="cct-spark" id="cct-spark"></div>
        </div>
      </div>
    </section>
    <section class="cct-mod">
      <div class="cct-mod-h"><span>Memory</span></div>
      <div class="cct-split-row">
        <div class="cct-split-head"><span class="cct-k">On the card</span><span class="cct-v" id="cct-mem-card-val">–</span></div>
        <div class="st-progress" data-tone="info"><div class="st-progress__bar" id="cct-mem-card-bar" style="width:0%"></div></div>
      </div>
      <div class="cct-split-row">
        <div class="cct-split-head"><span class="cct-k">Host tree</span><span class="cct-v" id="cct-mem-host-val">–</span></div>
        <div class="st-progress" id="cct-mem-host"><div class="st-progress__bar" id="cct-mem-host-bar" style="width:0%"></div></div>
      </div>
      <div class="cct-cells">
        <div class="cct-cell" id="cct-ring-cell"><span>State ring</span><b id="cct-ring-n">–</b></div>
        <div class="cct-cell" id="cct-wb-cell"><span>Write-back</span><b id="cct-wb-n">–</b></div>
      </div>
    </section>
    <section class="cct-mod">
      <div class="cct-mod-h"><span>Captures</span><span class="cct-mod-n" id="cct-cap-sum">–</span></div>
      <div class="cct-mod-h2">Where checkpoints are parked</div>
      <div class="cct-rows" id="cct-cap-rows">${capRows}</div>
      <div class="cct-splitbar" id="cct-cap-steps" data-tip-title="Capture steps"><i class="s1" id="cct-step-sync" style="width:0%"></i><i class="blue" id="cct-step-state" style="width:0%"></i><i class="s3" id="cct-step-kv" style="width:0%"></i><i class="blue" id="cct-step-image" style="width:0%"></i></div>
    </section>
    <section class="cct-mod">
      <div class="cct-mod-h"><span>Mounts</span><span class="cct-mod-n" id="cct-mnt-sum">–</span></div>
      <div class="cct-mod-h2">Where resumes happen</div>
      <div class="cct-rows" id="cct-mnt-rows">${mntRows}</div>
      <div class="cct-splitbar" id="cct-mnt-split" data-tip-title="K/V source"><i class="blue" id="cct-kv-img-bar" style="width:0%"></i><i class="s3" id="cct-kv-host-bar" style="width:0%"></i></div>
      <div class="cct-cells" id="cct-mnt-cells">
        <div class="cct-cell" data-tip="resumes whose K/V came from an image of the pool on the card — device to device, ~315 GB/s on the test bench" data-tip-title="From image"><span>From image</span><b id="cct-mnt-img">–</b></div>
        <div class="cct-cell" data-tip="resumes whose K/V came up from the host tree's branches — host RAM at a few GB/s, the slow path the staging area exists to spare" data-tip-title="From host"><span>From host</span><b id="cct-mnt-host">–</b></div>
        <div class="cct-cell" data-tip="time the most recent mount took" data-tip-title="last mount"><span>last mount</span><b id="cct-mnt-last">–</b></div>
        <div class="cct-cell" data-tip="slowest mount so far" data-tip-title="slowest mount"><span>slowest</span><b id="cct-mnt-max">–</b></div>
      </div>
      <div class="cct-sub" id="cct-mnt-stage"></div>
    </section>
    <section class="cct-mod">
      <div class="cct-mod-h"><span>Tree</span><span class="cct-mod-n" id="cct-tree-ratio">–</span></div>
      <div class="cct-cells" id="cct-cells">${cells}</div>
      <div class="cct-sub" id="cct-extra" hidden></div>
    </section>`;
}
function cctStats(el, c, t, reqs) {
  const set = (id, v) => { const n = $(id); if (n && v != null) n.textContent = v; };
  const cap = t.captures || {}, mounts = t.mounts || {}, sb = t.skipped_by || {};
  // reuse: the share of all prompt tokens the engine did not have to read again
  const reused = c.reused_tokens || 0, prompt = c.prompt_tokens || 0;
  const share = prompt ? Math.min(100, (100 * reused) / prompt) : 0;
  const fill = el.querySelector(".cct-ring-fill");
  if (fill) fill.setAttribute("stroke-dasharray", `${(CCT_ARC * share / 100).toFixed(1)} ${CCT_CIRC}`);
  set("cct-reuse-pct", prompt ? `${share.toFixed(1)}%` : "–");
  const tokBar = $("cct-tok-bar");
  if (tokBar) tokBar.style.width = `${share}%`;
  set("cct-tok-val", prompt ? `${cctM(reused)} / ${cctM(prompt)}` : "–");
  const reqShare = c.requests ? Math.min(100, (100 * c.requests_reused) / c.requests) : 0;
  const reqBar = $("cct-req-bar");
  if (reqBar) reqBar.style.width = `${reqShare}%`;
  set("cct-req-val", c.requests ? `${fmt(c.requests_reused)} / ${fmt(c.requests)}` : "–");
  // the recent requests, one bar each: height = the share reused, grey = a cold read. Rebuilt only when the
  // set of requests changes, so a hover is not yanked out from under the cursor every poll.
  const spark = $("cct-spark");
  if (spark && reqs && reqs.length) {
    const key = reqs.map(r => r.id).join(",");
    if (spark._key !== key) {
      spark._key = key;
      // 12-09: a fixed window, not a width-derived one — the server keeps up to 100 requests and a strip that
      // grows denser with the day stops reading as bars; the newest stay legible at any column width.
      const shown = reqs.slice(-CCT_SPARK_MAX);
      spark.style.gap = (spark.clientWidth || 340) / shown.length >= 8 ? "2px" : "1px";
      spark.innerHTML = shown.map(r => {
        const p = r.prompt_tokens || 0, u = r.reused || 0;
        const pct = p ? Math.min(100, (100 * u) / p) : 0;
        const when = new Date(r.time * 1000).toTimeString().slice(0, 8);
        return `<i class="cct-spark-b${u ? "" : " miss"}" style="height:${Math.max(4, pct)}%" data-tip="${fmt(u)} of ${fmt(p)} prompt tokens reused" data-tip-title="${when}"></i>`;
      }).join("");
    }
  }
  // memory, in its two tiers since the staging area (§19): what sits on the card (the pool of images — the state
  // ring's ~445 MiB is lazy and not in these figures) over what the tree holds in host RAM against its budget;
  // near the top of the host bar the engine starts pruning tails
  const cardLive = t.pool_live, cardBudget = (t.images_mib || 0) * 1048576;
  set("cct-mem-card-val", cardBudget ? (cardLive ? `${cctAmt(cardLive.mib * 1048576)} / ${cctAmt(cardBudget)}` : cctAmt(cardBudget)) : null);
  const cardBar = $("cct-mem-card-bar");
  if (cardBar) cardBar.style.width = cardBudget && cardLive ? `${Math.min(100, (100 * cardLive.mib * 1048576) / cardBudget)}%` : "0%";
  const bytes = t.bytes || 0, budget = (t.budget_mib || 0) * 1048576;
  const pct = budget ? Math.min(100, (100 * bytes) / budget) : 0;
  const hostBar = $("cct-mem-host-bar");
  if (hostBar) hostBar.style.width = `${pct}%`;
  const hostProg = $("cct-mem-host");
  // 贴预算是常态（树长满就开始按分数剪尾），不是故障 → 只到琥珀，不跳红
  if (hostProg) hostProg.dataset.tone = pct >= 90 ? "warn" : "";
  set("cct-mem-host-val", budget ? `${cctAmt(bytes)} / ${cctAmt(budget)}` : null);
  const hostCell = $("cct-mem-host");
  if (hostCell) hostCell.dataset.tip = budget
    ? `${cctAmt(bytes)} of ${cctAmt(budget)} host RAM · ~${fmt(bytes / Math.max(1, t.nodes || 1) / 1048576)} MiB per state node; over budget the engine prunes tails by their idle-over-rebuild score`
    : "the tree's budget in host RAM";
  const cardCell = $("cct-mem-card");
  if (cardCell) cardCell.dataset.tip = cardBudget
    ? `what the pool of images holds on the card now (the engine's figures, every 32 captures) against its ${cctAmt(cardBudget)} budget${cardLive ? ` — ${fmt(cardLive.images)} image${cardLive.images === 1 ? "" : "s"} now` : ""}`
    : "the image pool's share of the card";
  const ringCell = $("cct-ring-cell");
  if (ringCell) ringCell.dataset.tip = "the state ring on the card: one slot per recent capture's running state, filled round-robin and read back at mounts; lazily allocated, ~445 MiB with all slots full";
  set("cct-ring-n", t.ring_slots ? `${t.ring_slots} slots` : null);
  const wbCell = $("cct-wb-cell");
  if (wbCell) {
    wbCell.dataset.tip = "captured branches written back into the host tree in the background while the engine decodes" +
      (t.writeback_failed ? ` — ${fmt(t.writeback_failed)} failed: their nodes and branches were dropped` : " (a failed one drops its branch's nodes)");
    wbCell.classList.toggle("is-zero", !t.staged);
  }
  set("cct-wb-n", t.staged ? `${fmt(t.staged)} staged` : fmt(0));
  // captures by point, mounts by kind — the letters are the tree's glyphs; the bars read as shares of the group
  const rows = (host, vals, total) => {
    const kids = host.children;
    for (let i = 0; i < kids.length; i++) {
      kids[i].querySelector(".cct-v").textContent = fmt(vals[i]);
      kids[i].querySelector(".cct-bar i").style.width = `${total ? (100 * vals[i]) / total : 0}%`;
      kids[i].classList.toggle("is-zero", !vals[i]);
    }
  };
  const capVals = [cap.root || 0, cap.prompt_end || 0, cap.generation_end || 0, cap.stopped || 0];
  const capSum = capVals.reduce((a, b) => a + b, 0);
  set("cct-cap-sum", capSum ? fmt(capSum) : null);
  rows($("cct-cap-rows"), capVals, capSum);
  // the captures' cost, in its four steps (format 4 up): the same amounts the engine logs per capture, added up.
  // Blue is the card's share (the mirror copy); the greys are the host side.
  const cm = t.capture_ms || {}, stepSum = cm.sync + cm.state + cm.kv + cm.image;
  const stepBar = $("cct-cap-steps");
  if (stepBar) {
    const share = v => `${stepSum ? Math.min(100, (100 * v) / stepSum) : 0}%`;
    const seg = (id, v) => { const n = $(id); if (n) n.style.width = share(v); };
    seg("cct-step-sync", cm.sync);
    seg("cct-step-state", cm.state);
    seg("cct-step-kv", cm.kv);
    seg("cct-step-image", cm.image);
    stepBar.dataset.tip = `where the capture time went, over ${fmt(cm.sum || 0)} ms of captures: device sync ${fmt(cm.sync)} ms · state into the ring ${fmt(cm.state)} ms · branch K/V ${fmt(cm.kv)} ms · image copy ${fmt(cm.image)} ms`;
    stepBar.classList.toggle("is-zero", !stepSum);
  }
  const mntVals = [mounts.session_end || 0, mounts.node || 0, mounts.nothing || 0];
  const mntSum = mntVals.reduce((a, b) => a + b, 0);
  set("cct-mnt-sum", mntSum ? fmt(mntSum) : null);
  rows($("cct-mnt-rows"), mntVals, mntSum);
  // the K/V a mount moved back, by where it came from: an image of the pool (device to device) or the host tree's
  // branches. The split bar's denominator is the two together — the share of K/V the card spared the host RAM path.
  const imgTok = t.image_tokens || 0, hostTok = t.kv_tokens_moved || 0, allTok = imgTok + hostTok;
  set("cct-mnt-img", t.mounts_image ? `${fmt(t.mounts_image)} · ${cctM(imgTok)}` : "0");
  set("cct-mnt-host", t.mounts_kv ? `${fmt(t.mounts_kv)} · ${cctM(hostTok)}` : "0");
  const split = $("cct-mnt-split");
  if (split) {
    const imgSeg = $("cct-kv-img-bar"), hostSeg = $("cct-kv-host-bar");
    if (imgSeg) imgSeg.style.width = `${allTok ? Math.min(100, (100 * imgTok) / allTok) : 0}%`;
    if (hostSeg) hostSeg.style.width = `${allTok ? Math.min(100, (100 * hostTok) / allTok) : 0}%`;
    split.dataset.tip = `K/V moved back at mounts, by source: ${fmt(t.mounts_image || 0)} mounts / ${cctM(imgTok)} tokens from images, ${fmt(t.mounts_kv || 0)} / ${cctM(hostTok)} from the host tree (${allTok ? Math.round((100 * imgTok) / allTok) : 0}% of tokens via the card)`;
    split.classList.toggle("is-zero", !allTok);
  }
  set("cct-mnt-last", `${fmt(t.mount_ms_last)} ms`);
  set("cct-mnt-max", `${fmt(t.mount_ms_max)} ms`);
  // tree size in the header (state / vertices), the rest as counters with hover explanations
  const ratio = $("cct-tree-ratio");
  if (ratio) {
    ratio.textContent = t.vertices ? `${fmt(t.nodes)} / ${fmt(t.vertices)}` : "–";
    ratio.dataset.tip = `${fmt(t.nodes)} of ${fmt(t.vertices)} vertices hold K/V in RAM now`;
  }
  const vals = [t.cleared, t.tool_turns, t.prunes, t.skipped];
  const kids = $("cct-cells").children;
  for (let i = 0; i < kids.length; i++) kids[i].querySelector("b").textContent = vals[i] == null ? "–" : fmt(vals[i]);
  const extra = [];
  if (t.skipped) extra.push(`${fmt(sb.budget || 0)} by budget · ${fmt(sb.other || 0)} other — last: ${t.last_skipped || "?"}`);
  if (t.differs) extra.push(`${fmt(t.differs)} read-back differences`);
  if (t.writeback_failed) extra.push(`${fmt(t.writeback_failed)} write-backs failed — their nodes and branches were dropped`);
  if (t.mount_failures) extra.push(`${fmt(t.mount_failures)} mount failures`);
  if (t.stopped_reads) extra.push(`${fmt(t.stopped_reads)} reads after a stopped prefill`);
  if (t.unclaimed) extra.push(`${fmt(t.unclaimed)} log line${t.unclaimed === 1 ? "" : "s"} of a format this page does not know`);
  const ex = $("cct-extra");
  if (ex) {
    ex.hidden = !extra.length;
    ex.textContent = extra.join(" · ");
    if (t.differs || t.mount_failures || t.writeback_failed) ex.dataset.tone = "danger"; else delete ex.dataset.tone;
  }
}
// The tree's shape from /metrics' conversation_cache.tree.structure (the engine's latest `structure` dump): a
// vertical SVG, y = depth, x = leaf order. Drawn nodes are the tree's state nodes; vertices whose state was cleared
// keep their K/V and fold into the edge below them. Kick-out scores mirror CkptTree::prune_one over the raw
// structure (§7.3): idle time over rebuild cost, the largest first to go — a boundary plays no part. The live path
// (green) is the main session's tip's path plus the batch slots' tips' paths (the dump's `others`) — the same union
// prune_one's live_path is made of. Idle times are the
// dump's own, aged by the page's clock against the dump's epoch anchor; the SVG is rebuilt only when the shape
// changes, so the tip's pulse keeps running while the score chips tick with the clock.
function renderTreeShape(host, t) {
  const st = t.structure;
  const nodes = st.nodes || [];
  const shown = nodes.filter(n => n.state);
  if (!shown.length) { cctCanvasMsg(host, "The tree is empty."); return; }
  const age = Math.max(0, Date.now() / 1000 - st.at);
  const byId = {};
  nodes.forEach(n => { byId[n.id] = n; });
  const rawKids = {};
  nodes.forEach(n => { if (n.par >= 0) (rawKids[n.par] = rawKids[n.par] || []).push(n.id); });
  const dispPar = {};                                               // the nearest state ancestor (-1: the tree's own root)
  shown.forEach(n => { let p = n.par; while (p >= 0 && !byId[p].state) p = byId[p].par; dispPar[n.id] = p; });
  const fold = {};                                                  // what the edge below a shown node carries
  shown.forEach(n => {
    let tok = 0, byt = 0;
    for (let a = n.id; a !== dispPar[n.id] && a >= 0; a = byId[a].par) { tok += byId[a].tokens; byt += byId[a].bytes; }
    fold[n.id] = { tokens: tok, bytes: byt };
  });
  // the live paths: the main session's tip and — with --batch — the slots' tips (the dump's `others`, the engine's
  // others_): every one of them is never pruned through, exactly as prune_one sees it (its live_path is tip + others)
  const liveStarts = [st.tip].concat(st.others || []).filter(a => a != null && a >= 0);
  const onPath = {};
  for (const t0 of liveStarts)
    for (let a = t0; a >= 0; a = byId[a] ? byId[a].par : -1) onPath[a] = true;
  // A tip another tip grew past is not a head: with --batch the main session can overtake a slot's held tip on the
  // same chain (the slot keeps holding the older one), and two pulses on one chain read as two heads. Only the
  // deepest tip of a chain pulses; the overtaken one stays green (it is still never pruned through).
  const above = (t, s) => { for (let a = s; a >= 0; a = byId[a] ? byId[a].par : -1) if (a === t) return true; return false; };
  const pulsing = liveStarts.filter(t => !liveStarts.some(s => s !== t && above(t, s)));
  const cands = [];
  for (const n of nodes) {
    if ((rawKids[n.id] || []).length) continue;                     // only a raw leaf starts a tail
    let cells = 0, idle = Infinity, live = false;
    for (let a = n.id; a >= 0; a = byId[a].par) {
      const v = byId[a];
      const isBoundary = v.point === 0 || v.point === 2;              // root, generation end
      if (a !== n.id && ((rawKids[a] || []).length >= 2 || isBoundary)) break;
      if (onPath[a]) { live = true; break; }
      cells += v.tokens; idle = Math.min(idle, v.idle + age);
    }
    if (live || cells <= 0) continue;
    cands.push({ id: n.id, cells, idle, rebuild: cells / st.rate, score: idle / (cells / st.rate) });
  }
  cands.sort((a, b) => b.score - a.score || b.cells - a.cells);   // the engine's order (§7.3)
  const rank = {};
  cands.forEach((c, i) => { rank[c.id] = i + 1; });
  const vkids = {};
  shown.forEach(n => { if (dispPar[n.id] >= 0) (vkids[dispPar[n.id]] = vkids[dispPar[n.id]] || []).push(n.id); });
  const xs = {}, depth = {};
  let slot = 0;
  const dfs = (id, d) => {
    depth[id] = d;
    const ch = vkids[id] || [];
    if (!ch.length) { xs[id] = slot++; return; }
    ch.forEach(c => dfs(c, d + 1));
    xs[id] = ch.reduce((s, c) => s + xs[c], 0) / ch.length;
  };
  shown.filter(n => dispPar[n.id] < 0).forEach(n => dfs(n.id, 0));
  // 横向间距自适应：上限 48（12-07 深夜用户反馈 72 太宽、收紧），叶子多时再按画布宽度往下压、
  // 下限 40 保住芯片与边标签的宽度；缩得越小字越糊
  const leaves = shown.filter(n => !(vkids[n.id] || []).length).length;
  const dx = Math.max(40, Math.min(48, ((host.clientWidth || 1200) - 152) / Math.max(1, leaves - 1))), rh = 60, rad = 9;
  const X = id => 56 + xs[id] * dx, Y = id => 44 + depth[id] * rh;
  const width = Math.max(...shown.map(n => X(n.id))) + 96;
  const height = Math.max(...shown.map(n => Y(n.id))) + 44;
  // 12-08 第七轮：边的粗细也带上 K/V 的量（sqrt 标度，轻边细、重边粗），「这条边扛着多少」不必先读数字
  const maxTok = Math.max(1, ...shown.map(n => fold[n.id].tokens));
  // Mirror pool covers the whole root→tip path (matching CkptServe::image_for's on_path(node, tip)); State ring
  // holds a single vertex's running state. Draw mirrors as an underlying blue path sheath and ring slots as a clean
  // top-right dot so the two channels never collide with the green live path or its pulse.
  const shownSet = new Set(shown.map(n => n.id));
  const tipAt = {}, mirrorEdges = {}, mirrorNodes = {}, nodeMirrors = {};
  const mirroredEdge = new Set(), mirroredNode = new Set();
  for (const im of st.images || []) {
    let a = im.tip;
    while (a >= 0 && !shownSet.has(a)) a = byId[a] ? byId[a].par : -1;
    if (a < 0) continue;
    tipAt[im.tip] = a;
    const eSet = new Set(), nSet = new Set();
    for (let cur = a; cur >= 0; cur = dispPar[cur]) {
      nSet.add(cur);
      mirroredNode.add(cur);
      (nodeMirrors[cur] = nodeMirrors[cur] || []).push({ tip: im.tip, dispTip: a, mib: im.mib });
      if (dispPar[cur] >= 0) { eSet.add(cur); mirroredEdge.add(cur); }
    }
    mirrorEdges[im.tip] = eSet;
    mirrorNodes[im.tip] = nSet;
  }
  const imgTips = new Set(Object.values(tipAt));
  // The ring physically holds `ring_slots` states, and the dump's tag is the counter a capture was stamped with at
  // its taking — the engine never clears it when the slot is reused for a newer capture (it finds the staleness at
  // restore and reads the state from host RAM instead). So a tag only means "on the card" for the ring's current
  // occupants, the same few the band's row names: dot those, not every tagged vertex. (Production grew to 18 state
  // vertices and every one of them wore a stale dot before this.)
  const ringTags = {}, inRing = (host._cctHot && host._cctHot.inRing) || {};
  nodes.forEach(n => { if (n.state && inRing[n.id]) ringTags[n.id] = n.tag; });
  let tipShown = st.tip != null ? st.tip : -1;
  while (tipShown >= 0 && !shownSet.has(tipShown)) tipShown = byId[tipShown] ? byId[tipShown].par : -1;
  const edgeD = {};
  for (const n of shown) {
    const p = dispPar[n.id];
    if (p < 0) continue;
    const x1 = X(p), y1 = Y(p), x2 = X(n.id), y2 = Y(n.id);
    edgeD[n.id] = `M${x1} ${y1} C${x1} ${y1 + (y2 - y1) * 0.4}, ${x2} ${y2 - (y2 - y1) * 0.4}, ${x2} ${y2}`;
  }
  let out = "";
  // Layer 1: underlying blue path sheath for every mirrored root→tip chain
  for (const n of shown) {
    if (edgeD[n.id] && mirroredEdge.has(n.id))
      out += `<path class="cct-sheath" data-edge="${n.id}" d="${edgeD[n.id]}"/>`;
  }
  for (const nid of mirroredNode) {
    out += `<circle class="cct-sheath-cap" data-cap="${nid}" cx="${X(nid)}" cy="${Y(nid)}" r="${imgTips.has(nid) ? rad + 5.5 : rad + 3.5}"/>`;
  }
  // Layer 2: main tree edges (green = live path, grey = host RAM)
  for (const n of shown) {
    if (!edgeD[n.id]) continue;
    const f = fold[n.id];
    const ew = onPath[n.id] ? 2.6 : (1.0 + 1.4 * Math.sqrt(Math.max(0, f.tokens) / maxTok)).toFixed(2);
    out += `<path class="cct-edge${onPath[n.id] ? " resident" : ""}" data-edge="${n.id}" style="stroke-width:${ew}px" d="${edgeD[n.id]}"/>`;
  }
  // Layer 3: honest transient cross-tier flow (populated by cctFlowPaint only during a fresh event)
  out += '<g class="cct-flow-layer"></g>';
  // Layer 4: edge labels
  for (const n of shown) {
    if (!edgeD[n.id]) continue;
    const f = fold[n.id];
    // 数字贴着子节点画、不画在边中点：同一父节点扇出的几条边中点挤在一起，字会叠。贴子节点则按叶间距
    // 错开，去掉 " tok" 后缀后每个标签比间距更窄；光晕（paint-order:stroke）保证压过网格点与边线仍可读。
    if (f.tokens) out += `<text class="cct-elab" data-edge="${n.id}" x="${X(n.id)}" y="${Y(n.id) - rad - 4}" text-anchor="middle">${cctK(f.tokens)}</text>`;
  }
  for (const n of shown) {
    const x = X(n.id), y = Y(n.id);
    const cls = "cct-node" + (onPath[n.id] ? " resident" : "");
    const label = `${CCT_NAME[n.point] || "Node"} at ${fmt(n.pos)} tokens${onPath[n.id] ? ", on the live path" : ""}${nodeMirrors[n.id] ? ", mirrored on the card" : ""}${ringTags[n.id] ? ", state in the ring" : ""}`;
    out += `<g class="${cls}" data-id="${n.id}" role="img" aria-label="${label}">`;
    if (pulsing.includes(n.id)) out += `<circle class="cct-ping" cx="${x}" cy="${y}" r="${rad + 1}"/>`;   // the chain's head pulses: a tip another tip grew past stays green but still
    out += `<circle class="cct-body" cx="${x}" cy="${y}" r="${rad}"/>`;
    if (ringTags[n.id]) out += `<circle class="cct-ringdot" data-rdot="${n.id}" cx="${(x + rad * 0.78).toFixed(1)}" cy="${(y - rad * 0.78).toFixed(1)}" r="2.8"/>`;
    out += `<text class="cct-glyph" x="${x}" y="${y}" dy=".35em" text-anchor="middle">${CCT_LETTER[n.point] || "?"}</text></g>`;
    // 12-08 第七轮：叶下不再印原始分数——实测分数头部是次席的 154 倍（1.16M vs 7.5k），一串数字读不出差别；
    // 换成「剪除顺位条」：条长 = 顺位（越靠前越满），色沿用卡片已有的 tone（#1 红、#2 琥珀、其余灰）。
    // 位置仍在叶下方居中（右上角会和右邻节点的边标签挤成一条）；原分数与空闲/重建耗时进悬停。
    // live path 的叶不画——绿环 + 脉冲已经标了它，它本来就不会被剪。
    if (!(rawKids[n.id] || []).length && !onPath[n.id] && rank[n.id]) {
      const rk = rank[n.id], nc = cands.length;
      const cls = rk === 1 ? "danger" : rk === 2 ? "warn" : "";
      const bw = 26, x0 = x - bw / 2, y0 = y + 14;
      out += `<g class="cct-score ${cls}" data-id="${n.id}"><rect class="t" x="${x0}" y="${y0}" width="${bw}" height="4" rx="2"/><rect class="f" x="${x0}" y="${y0}" width="${(bw * (nc - rk + 1)) / nc}" height="4" rx="2"/></g>`;
    }
  }
  // 12-08 第三轮：画布下方不再留任何说明文字——字母含义在右栏 Where checkpoints are parked 的行徽标里，
  // green / chip / number 的语义在节点悬停里（live path、kick-out score、branch below）
  const ramCap = (t.budget_mib || 0) * 1048576;
  const ramTxt = ramCap ? `${cctAmtTrim(t.bytes || 0)} / ${cctAmtTrim(ramCap)}` : "";
  const shapeKey = st.tip + "|" + (st.others || []).join(",") + "|" + shown.map(n => `${n.id}.${n.par}.${n.pos}.${n.tag || 0}`).join(",") + "|" + (st.images || []).map(im => `${im.tip}.${im.mib}`).join(",");
  if (host._cctKey !== shapeKey) {
    host._cctKey = shapeKey;
    let cv = host.querySelector(".cct-canvas");                      // the staging band above is a sibling: keep it
    if (!cv) {
      host.insertAdjacentHTML("beforeend", '<div class="cct-canvas"></div>');
      cv = host.querySelector(".cct-canvas");
    }
    cv._msg = null;
    cv.innerHTML = `<div class="cct-stage"><svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="group" aria-label="The conversation cache tree">${out}</svg></div><span class="cct-ram-tag" id="cct-ram-tag">HOST RAM${ramTxt ? ` <b>${ramTxt}</b>` : ""}</span><button class="cct-fit" type="button" title="Fit the whole tree into the viewport">fit</button>`;
    if (!host._cctTouched) cctViewFit(host);                         // until the user moves the view, keep the tree framed
    cctViewApply(host);
    if (!host._cctBound) {                                          // delegation on the host survives the rebuilds
      host._cctBound = true;
      host.addEventListener("mousemove", e => {
        if (!e.target.closest || !e.target.closest(".cct-canvas")) return;   // leave the VRAM band to cctTipBind
        if (host._cctDrag) { cctTip().hidden = true; return; }       // no tooltip mid-pan
        const g = e.target.closest(".cct-node");
        const data = host._cct;
        const tip = cctTip();
        if (!g || !data) { tip.hidden = true; cctFocus(host, null); return; }
        const n = data.byId[Number(g.dataset.id)];
        cctFocus(host, { kind: "node", id: n.id });
        const f = data.fold[n.id] || { tokens: n.tokens, bytes: n.bytes };
        const c = data.cands.find(x => x.id === n.id);
        // 12-08 第五轮：悬浮卡片不再是一列小字，改成与卡片同一套条形语汇——分支与踢出分各一条比例条、
        // live path 给一枚药丸。第七轮起踢出分那条与画布上的顺位条同一把尺（条长 = 顺位），
        // 右侧的数值换成分数的两半：空闲时长 ÷ 重建耗时——比一个无单位的比值好读
        const bp = f.tokens ? Math.min(100, (100 * f.tokens) / data.maxBranch) : 0;
        const sp = data.onPath[n.id] || !c ? 0 : (100 * (data.cands.length - data.rank[n.id] + 1)) / data.cands.length;
        const tone = data.onPath[n.id] ? "" : (data.rank[n.id] === 1 ? "danger" : data.rank[n.id] === 2 ? "warn" : "");
        const mirrors = (data.nodeMirrors && data.nodeMirrors[n.id]) || [];
        const hot = host._cctHot;
        const pills = [];
        if (data.onPath[n.id]) pills.push('<span class="cct-tip-pill">Live</span>');
        if (mirrors.length) {
          const m = mirrors[0], tn = data.byId[m.tip] || data.byId[m.dispTip];
          const via = m.dispTip === n.id ? "" : ` via ${CCT_LETTER[tn.point] || "?"} ${cctK(tn.pos)}`;
          pills.push(`<span class="cct-tip-pill is-info">Mirror${via} · ${cctAmtTrim(m.mib * 1048576)}</span>`);
        }
        if (data.ringTags[n.id]) {
          const ord = hot && hot.ringOrder && hot.ringOrder[n.id];
          pills.push(`<span class="cct-tip-pill is-info">Ring${ord && hot.slots ? ` ${ord}/${hot.slots}` : ""}</span>`);
        }
        if (!mirrors.length && !data.ringTags[n.id]) pills.push('<span class="cct-tip-pill is-muted">Host RAM</span>');
        tip.innerHTML = `<div class="cct-tip-title">${CCT_NAME[n.point] || "Node"}<span class="cct-tip-pos">${fmt(n.pos)} tok</span></div>` +
          `<div class="cct-tip-row"><div class="cct-split-head"><span class="cct-k">Branch below</span><span class="cct-v">${f.tokens ? `${cctK(f.tokens)} tok · ${fmt(f.bytes / 1048576)} MiB` : "—"}</span></div><div class="st-progress"><div class="st-progress__bar" style="width:${bp}%"></div></div></div>` +
          `<div class="cct-tip-row"><div class="cct-split-head"><span class="cct-k">Kick-out</span><span class="cct-v">${data.onPath[n.id] ? "live" : c ? `#${data.rank[n.id]} · ${cctDur(c.idle)} / ${cctDur(c.rebuild)}` : "—"}</span></div><div class="st-progress"${tone ? ` data-tone="${tone}"` : ""}><div class="st-progress__bar" style="width:${sp}%"></div></div></div>` +
          `<div class="cct-tip-pills">${pills.join("")}</div>`;
        tip.hidden = false;
        tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
        tip.style.top = `${Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8)}px`;
      });
      // pan / zoom: drag pans, the wheel zooms toward the cursor, double-click or the fit button refits
      host.addEventListener("mousedown", e => {
        const cv = e.target.closest ? e.target.closest(".cct-canvas") : null;
        if (!cv || e.button !== 0 || (e.target.closest && e.target.closest(".cct-fit"))) return;
        const v = host._cctView; if (!v) return;
        host._cctDrag = { x: e.clientX, y: e.clientY, tx: v.tx, ty: v.ty };
        host._cctTouched = true;
        cv.classList.add("dragging");
        e.preventDefault();
      });
      host.addEventListener("mousemove", e => {
        const d = host._cctDrag; if (!d) return;
        const v = host._cctView;
        v.tx = d.tx + (e.clientX - d.x); v.ty = d.ty + (e.clientY - d.y);
        cctViewApply(host);
      });
      const cctEndDrag = () => { host._cctDrag = null; const cv = host.querySelector(".cct-canvas"); if (cv) cv.classList.remove("dragging"); };
      host.addEventListener("mouseup", cctEndDrag);
      host.addEventListener("mouseleave", () => { cctEndDrag(); cctTip().hidden = true; cctFocus(host, null); });
      host.addEventListener("wheel", e => {
        const cv = e.target.closest ? e.target.closest(".cct-canvas") : null;
        const v = host._cctView; if (!cv || !v) return;
        const s2 = Math.min(4, Math.max(0.2, v.s * Math.exp(-e.deltaY * 0.0015)));
        if (s2 === v.s) return;                                      // already at the zoom limit: leave the wheel to the page
        e.preventDefault();
        host._cctTouched = true;
        const r = cv.getBoundingClientRect();
        const px = e.clientX - r.left, py = e.clientY - r.top, k = s2 / v.s;
        v.tx = px - k * (px - v.tx); v.ty = py - k * (py - v.ty); v.s = s2;
        cctViewApply(host);
      }, { passive: false });
      host.addEventListener("dblclick", e => {
        if (e.target.closest && e.target.closest(".cct-canvas")) { host._cctTouched = false; cctViewFit(host); }
      });
      host.addEventListener("click", e => {
        if (e.target.closest && e.target.closest(".cct-fit")) { host._cctTouched = false; cctViewFit(host); e.preventDefault(); }
      });
      // the viewport follows the canvas until the user has moved it themselves. The observer catches the card
      // first appearing (the first fit can run before the layout settles), the window resizing, and the numbers'
      // column changing height under the canvas.
      const cctRefit = () => { if (!host._cctTouched) cctViewFit(host); else if (host._cctFocus) cctBridgeDraw(host); };
      addEventListener("resize", cctRefit);
      if (typeof ResizeObserver !== "undefined") new ResizeObserver(cctRefit).observe(host);
    }
  }
  const ramTag = $("cct-ram-tag");
  if (ramTag) ramTag.innerHTML = `HOST RAM${ramTxt ? ` <b>${ramTxt}</b>` : ""}`;
  const maxBranch = Math.max(1, ...shown.map(n => fold[n.id].tokens));
  host._cct = { byId, dispPar, fold, onPath, rank, cands, maxBranch, imgTips, ringTags, tipAt, mirrorEdges, mirrorNodes, nodeMirrors, edgeD, tipShown };
  if (host._cctFocus) { const keep = host._cctFocus; host._cctFocus = null; cctFocus(host, keep); }
  host.querySelectorAll(".cct-score[data-id]").forEach(g => {       // the bars tick with the clock between dumps
    const id = Number(g.dataset.id);
    if (onPath[id]) return;
    const rk = rank[id];
    if (!rk) return;
    const fill = g.querySelector(".f");
    if (fill) fill.setAttribute("width", String((26 * (cands.length - rk + 1)) / cands.length));
    g.setAttribute("class", `cct-score ${rk === 1 ? "danger" : rk === 2 ? "warn" : ""}`);
  });
}

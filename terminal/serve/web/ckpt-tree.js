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
  if (t.structure) renderTreeShape(left, t);
  else left.innerHTML = '<p class="muted small">Waiting for the engine’s first structure dump…</p>';
  cctTipBind(host);
  cctStats(host.querySelector(".cct-stats"), c, t, reqs);
}
// hover explanations for the numbers' column: anything carrying data-tip. The canvas keeps its own node tip.
function cctTipBind(host) {
  if (host._tipBound) return;
  host._tipBound = true;
  host.addEventListener("mousemove", e => {
    if (e.target.closest && e.target.closest(".cct-canvas")) return;   // the canvas owns its node tip; don't fight it
    const el = e.target.closest ? e.target.closest("[data-tip]") : null;
    const tip = cctTip();
    if (!el) { tip.hidden = true; return; }
    tip.innerHTML = `<div class="cct-tip-title">${el.dataset.tipTitle || ""}</div><div>${el.dataset.tip}</div>`;
    tip.hidden = false;
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8)}px`;
  });
  host.addEventListener("mouseleave", () => { cctTip().hidden = true; });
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
#cc-tree .cct-canvas{position:relative;flex:1 1 auto;min-height:420px;overflow:hidden;border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);background-image:radial-gradient(var(--st-line-soft) 1px,transparent 1px);background-size:22px 22px;cursor:grab;user-select:none;-webkit-user-select:none}
#cc-tree .cct-canvas.dragging{cursor:grabbing}
/* 12-08 用户反馈滚动条碍事、想要画布感 → 视口改 overflow:hidden（无滚动条），舞台绝对定位 + transform 平移缩放：
   拖动平移、滚轮朝光标缩放、双击或 fit 钮回全览。transform-origin 0 0，缩放数学围绕画布坐标做、光标下的点不动 */
#cc-tree .cct-stage{position:absolute;left:0;top:0;transform-origin:0 0;will-change:transform}
#cc-tree svg{display:block}
#cc-tree .cct-fit{position:absolute;top:6px;right:6px;z-index:2;padding:2px 8px;font-family:var(--st-font-mono);font-size:10px;line-height:1.4;color:var(--st-ink-muted);background:var(--st-surface);border:1px solid var(--st-line);border-radius:var(--st-r-sm);cursor:pointer}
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
.cct-tip .cct-tip-pill{display:inline-flex;align-items:center;gap:6px;margin-top:8px;padding:2px 8px;border-radius:var(--st-r-pill);background:var(--st-accent-tint);color:var(--st-accent-text);font-size:10px;font-weight:700}
.cct-tip .cct-tip-pill::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.cct-tip .cct-tip-title{font-weight:var(--st-fw-bold);color:var(--st-ink);margin-bottom:6px;font-size:var(--st-fs-sm)}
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
      <div class="cct-mod-h"><span>Tree memory</span><span class="cct-mod-n" id="cct-mem-pct">–</span></div>
      <div class="st-progress" id="cct-mem-prog"><div class="st-progress__bar" id="cct-mem-bar" style="width:0%"></div></div>
      <div class="cct-sub" id="cct-mem-sub">–</div>
    </section>
    <section class="cct-mod">
      <div class="cct-mod-h"><span>Captures</span><span class="cct-mod-n" id="cct-cap-sum">–</span></div>
      <div class="cct-mod-h2">Where checkpoints are parked</div>
      <div class="cct-rows" id="cct-cap-rows">${capRows}</div>
    </section>
    <section class="cct-mod">
      <div class="cct-mod-h"><span>Mounts</span><span class="cct-mod-n" id="cct-mnt-sum">–</span></div>
      <div class="cct-mod-h2">Where resumes happen</div>
      <div class="cct-rows" id="cct-mnt-rows">${mntRows}</div>
      <div class="cct-cells" id="cct-mnt-cells">
        <div class="cct-cell" data-tip="tokens whose K/V was moved back into VRAM instead of re-read" data-tip-title="K/V moved"><span>K/V moved</span><b id="cct-mnt-kv">–</b></div>
        <div class="cct-cell" data-tip="resumes that actually moved K/V back (the rest only re-read state)" data-tip-title="with K/V"><span>with K/V</span><b id="cct-mnt-kvn">–</b></div>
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
  // memory: the tree against its budget; near the top the engine starts pruning tails
  const bytes = t.bytes || 0, budget = (t.budget_mib || 0) * 1048576;
  const pct = budget ? Math.min(100, (100 * bytes) / budget) : 0;
  const bar = $("cct-mem-bar");
  if (bar) bar.style.width = `${pct}%`;
  const prog = $("cct-mem-prog");
  // 贴预算是常态（树长满就开始按分数剪尾），不是故障 → 只到琥珀，不跳红
  if (prog) prog.dataset.tone = pct >= 90 ? "warn" : "";
  set("cct-mem-pct", budget ? `${pct.toFixed(1)}%` : "–");
  set("cct-mem-sub", budget
    ? `${gb(bytes)} / ${gb(budget)} GB host RAM · ~${fmt(bytes / Math.max(1, t.nodes || 1) / 1048576)} MiB per state node`
    : null);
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
  const mntVals = [mounts.session_end || 0, mounts.node || 0, mounts.nothing || 0];
  const mntSum = mntVals.reduce((a, b) => a + b, 0);
  set("cct-mnt-sum", mntSum ? fmt(mntSum) : null);
  rows($("cct-mnt-rows"), mntVals, mntSum);
  set("cct-mnt-kv", t.kv_tokens_moved ? cctM(t.kv_tokens_moved) : "0");
  set("cct-mnt-kvn", fmt(t.mounts_kv || 0));
  set("cct-mnt-last", `${fmt(t.mount_ms_last)} ms`);
  set("cct-mnt-max", `${fmt(t.mount_ms_max)} ms`);
  // 12-12: the staging area.  A mount may take its K/V from an image of the pool on the card (device to device) instead of
  // the host tree's branches — the cells above count the host's alone — so the images are said in one line under them,
  // and only while the engine has a pool of images (its budget comes of the startup line)
  const stage = $("cct-mnt-stage");
  if (stage) {
    const live = t.pool_live, poolBudget = (t.images_mib || 0) * 1048576;
    const amt = b => (b >= 1073741824 ? `${gb(b)} GB` : `${(b / 1048576).toFixed(1)} MB`);
    const said = [];
    if (t.mounts_image) said.push(`${fmt(t.mounts_image)} from an image${t.image_tokens ? ` · ${cctM(t.image_tokens)}` : ""}`);
    // (what the pool holds now comes with the engine's figures, every 32 captures: until the first of them, only its budget is known)
    if (poolBudget) said.push(live
      ? `pool ${amt(live.mib * 1048576)} / ${amt(poolBudget)} on the card${live.images ? ` · ${fmt(live.images)} image${live.images === 1 ? "" : "s"}` : ""}`
      : `pool up to ${amt(poolBudget)} on the card`);
    stage.textContent = said.join("  ·  ");
  }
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
  if (t.mount_failures) extra.push(`${fmt(t.mount_failures)} mount failures`);
  if (t.stopped_reads) extra.push(`${fmt(t.stopped_reads)} reads after a stopped prefill`);
  if (t.unclaimed) extra.push(`${fmt(t.unclaimed)} log line${t.unclaimed === 1 ? "" : "s"} of a format this page does not know`);
  const ex = $("cct-extra");
  if (ex) {
    ex.hidden = !extra.length;
    ex.textContent = extra.join(" · ");
    if (t.differs || t.mount_failures) ex.dataset.tone = "danger"; else delete ex.dataset.tone;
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
  if (!shown.length) { host.innerHTML = '<p class="muted small">The tree is empty.</p>'; return; }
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
  let out = "";
  for (const n of shown) {
    const p = dispPar[n.id];
    if (p < 0) continue;
    const x1 = X(p), y1 = Y(p), x2 = X(n.id), y2 = Y(n.id);
    const f = fold[n.id];
    const ew = onPath[n.id] ? 2.6 : (1.0 + 1.4 * Math.sqrt(Math.max(0, f.tokens) / maxTok)).toFixed(2);
    out += `<path class="cct-edge${onPath[n.id] ? " resident" : ""}" style="stroke-width:${ew}px" d="M${x1} ${y1} C${x1} ${y1 + (y2 - y1) * 0.4}, ${x2} ${y2 - (y2 - y1) * 0.4}, ${x2} ${y2}"/>`;
    // 数字贴着子节点画、不画在边中点：同一父节点扇出的几条边中点挤在一起，字会叠。贴子节点则按叶间距
    // 错开，去掉 " tok" 后缀后每个标签比间距更窄；光晕（paint-order:stroke）保证压过网格点与边线仍可读。
    if (f.tokens) out += `<text class="cct-elab" x="${x2}" y="${y2 - rad - 4}" text-anchor="middle">${cctK(f.tokens)}</text>`;
  }
  for (const n of shown) {
    const x = X(n.id), y = Y(n.id);
    const cls = "cct-node" + (onPath[n.id] ? " resident" : "");
    const label = `${CCT_NAME[n.point] || "Node"} at ${fmt(n.pos)} tokens${onPath[n.id] ? ", on the live path" : ""}`;
    out += `<g class="${cls}" data-id="${n.id}" role="img" aria-label="${label}">`;
    if (pulsing.includes(n.id)) out += `<circle class="cct-ping" cx="${x}" cy="${y}" r="${rad + 1}"/>`;   // the chain's head pulses: a tip another tip grew past stays green but still
    out += `<circle class="cct-body" cx="${x}" cy="${y}" r="${rad}"/>`;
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
  const shapeKey = st.tip + "|" + (st.others || []).join(",") + "|" + shown.map(n => `${n.id}.${n.par}.${n.pos}`).join(",");
  if (host._cctKey !== shapeKey) {
    host._cctKey = shapeKey;
    host.innerHTML = `<div class="cct-canvas"><div class="cct-stage"><svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="group" aria-label="The conversation cache tree">${out}</svg></div><button class="cct-fit" type="button" title="Fit the whole tree into the viewport">fit</button></div>`;
    if (!host._cctTouched) cctViewFit(host);                         // until the user moves the view, keep the tree framed
    cctViewApply(host);
    if (!host._cctBound) {                                          // delegation on the host survives the rebuilds
      host._cctBound = true;
      host.addEventListener("mousemove", e => {
        if (host._cctDrag) { cctTip().hidden = true; return; }       // no tooltip mid-pan
        const g = e.target.closest ? e.target.closest(".cct-node") : null;
        const data = host._cct;
        const tip = cctTip();
        if (!g || !data) { tip.hidden = true; return; }
        const n = data.byId[Number(g.dataset.id)];
        const f = data.fold[n.id] || { tokens: n.tokens, bytes: n.bytes };
        const c = data.cands.find(x => x.id === n.id);
        // 12-08 第五轮：悬浮卡片不再是一列小字，改成与卡片同一套条形语汇——分支与踢出分各一条比例条、
        // live path 给一枚药丸。第七轮起踢出分那条与画布上的顺位条同一把尺（条长 = 顺位），
        // 右侧的数值换成分数的两半：空闲时长 ÷ 重建耗时——比一个无单位的比值好读
        const bp = f.tokens ? Math.min(100, (100 * f.tokens) / data.maxBranch) : 0;
        const sp = data.onPath[n.id] || !c ? 0 : (100 * (data.cands.length - data.rank[n.id] + 1)) / data.cands.length;
        const tone = data.onPath[n.id] ? "" : (data.rank[n.id] === 1 ? "danger" : data.rank[n.id] === 2 ? "warn" : "");
        tip.innerHTML = `<div class="cct-tip-title">${CCT_NAME[n.point] || "Node"}<span class="cct-tip-pos">${fmt(n.pos)} tok</span></div>` +
          `<div class="cct-tip-row"><div class="cct-split-head"><span class="cct-k">Branch below</span><span class="cct-v">${f.tokens ? `${cctK(f.tokens)} tok · ${fmt(f.bytes / 1048576)} MiB` : "—"}</span></div><div class="st-progress"><div class="st-progress__bar" style="width:${bp}%"></div></div></div>` +
          `<div class="cct-tip-row"><div class="cct-split-head"><span class="cct-k">Kick-out</span><span class="cct-v">${data.onPath[n.id] ? "live" : c ? `#${data.rank[n.id]} · idle ${cctDur(c.idle)} · rebuild ${cctDur(c.rebuild)}` : "—"}</span></div><div class="st-progress"${tone ? ` data-tone="${tone}"` : ""}><div class="st-progress__bar" style="width:${sp}%"></div></div></div>` +
          (data.onPath[n.id] ? '<div class="cct-tip-pill">on the live path — never pruned</div>' : "");
        tip.hidden = false;
        tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
        tip.style.top = `${Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8)}px`;
      });
      host.addEventListener("mouseleave", () => { cctTip().hidden = true; });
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
      host.addEventListener("mouseleave", cctEndDrag);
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
      const cctRefit = () => { if (!host._cctTouched) cctViewFit(host); };
      addEventListener("resize", cctRefit);
      if (typeof ResizeObserver !== "undefined") new ResizeObserver(cctRefit).observe(host);
    }
  }
  const maxBranch = Math.max(1, ...shown.map(n => fold[n.id].tokens));
  host._cct = { byId, fold, onPath, rank, cands, maxBranch };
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

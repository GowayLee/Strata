#!/usr/bin/env python3
"""Put this checkout's checkpoint-tree card into a serve/web directory.

The card lives here as its own file (ckpt-tree.js) with three hooks in app.js and one script tag in index.html.  A serve/web
directory installed from upstream (the control package's) gets the same four things laid over it: the file is copied beside
app.js, and app.js / index.html take the hooks.  Idempotent; the anchors assert their match count, so an upstream change to
renderConvCache fails loudly and touches nothing.  A file that still carries the old whole-block patch (the markers of
`ckpt-tree card v3`) is upgraded: the block goes.

serve/web is read from disk for every request (Cache-Control: no-cache): a browser refresh shows the card, no restart.
`strata update` replaces the package: run this again afterwards.

Usage: deploy_ckpt_tree_card.py <serve/web dir>"""
import argparse
import shutil
import sys
from pathlib import Path

CARD = "ckpt-tree.js"
ANCHOR_FUNC = "function renderConvCache(c) {"
SIG_NEW = "function renderConvCache(c, reqs) {"
CALL_OLD, CALL_NEW = "renderConvCache(m.conversation_cache);", "renderConvCache(m.conversation_cache, m.requests);"
ANCHOR_BODY = "  if (!c) return;                                  // an older server\n"
BRANCH_MARK = "if (c.tree && c.tree.on) { renderTreeCache(c, c.tree, reqs); return; }"
BRANCH = (
    '  // ckpt-tree: undo the tree-mode relabelling (the tree can go off between two renders), then branch\n'
    '  const cardTitle = $("cc-card").querySelector(".card-title");\n'
    '  if (cardTitle) cardTitle.textContent = "Conversation cache";\n'
    '  const treeEl = $("cc-tree");\n'
    '  if (treeEl) treeEl.hidden = true;\n'
    '  $("cc-card").classList.remove("is-tree");\n'
    '  $("cc-bars").hidden = false;\n'
    '  $("cc-facts").hidden = false;\n'
    '  $("cc-note").hidden = false;\n'
    '  if (c.tree && c.tree.on) { renderTreeCache(c, c.tree, reqs); return; }')
TAG = '<script src="web/ckpt-tree.js"></script>\n'
TAG_APP = '<script src="web/app.js"></script>'
OLD_BEGIN, OLD_END = "// >>> ckpt-tree card v3 >>>", "// <<< ckpt-tree card v3 <<<"


def once(s, old, what, path):
    n = s.count(old)
    if n != 1:
        sys.exit("%s: the anchor %s matched %d times - upstream changed; nothing was written" % (path, what, n))


def patch_app(s, path):
    changed = []
    if OLD_BEGIN in s:                                   # the old patch: the card was a block inside app.js
        i, j = s.index(OLD_BEGIN), s.index(OLD_END) + len(OLD_END)
        s, _ = s[:i] + s[j + 1:], changed.append("the old card block removed")
    if SIG_NEW not in s:
        once(s, ANCHOR_FUNC, "renderConvCache's signature", path)
        s = s.replace(ANCHOR_FUNC, SIG_NEW)
        changed.append("signature")
    if CALL_NEW not in s:
        once(s, CALL_OLD, "renderConvCache's call", path)
        s = s.replace(CALL_OLD, CALL_NEW)
        changed.append("call site")
    if BRANCH_MARK not in s:
        once(s, ANCHOR_BODY, "the start of renderConvCache's body", path)
        s = s.replace(ANCHOR_BODY, ANCHOR_BODY + BRANCH + "\n")
        changed.append("tree branch")
    return s, changed


def patch_html(s, path):
    if TAG in s:
        return s, []
    once(s, TAG_APP, "app.js's script tag", path)
    return s.replace(TAG_APP, TAG + TAG_APP), ["script tag"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("web", type=Path, help="the serve/web directory")
    a = ap.parse_args()
    src = Path(__file__).resolve().parent / "web" / CARD
    if not src.is_file():
        sys.exit("no %s in %s" % (CARD, src.parent))
    if a.web.resolve() != src.parent.resolve():
        shutil.copyfile(src, a.web / CARD)               # the browser reads it from disk: no restart
    app = a.web / "app.js"
    s = app.read_text(encoding="utf-8")
    s, changed = patch_app(s, str(app))
    if changed:
        app.write_text(s, encoding="utf-8")
    print("app.js: " + ("; ".join(changed) if changed else "already hooked"))
    html = a.web / "index.html"
    s = html.read_text(encoding="utf-8")
    s, changed = patch_html(s, str(html))
    if changed:
        html.write_text(s, encoding="utf-8")
    print("index.html: " + ("; ".join(changed) if changed else "already hooked"))
    print("%s: in place (%d bytes)" % (CARD, (a.web / CARD).stat().st_size))


if __name__ == "__main__":
    main()

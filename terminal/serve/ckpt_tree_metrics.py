"""The checkpoint tree (the engine's --ckpt-tree-mib, engine/include/strata/core/ckpt_tree.hpp and docs/CKPT_TREE.md) as
the engine's log tells it: the state under /metrics' conversation_cache.tree, the strata:ckpt_tree_* metrics and the seam
log.

The tree is host memory in the engine, which writes what it does to stderr - the log (the serve layer keeps it): a line
that starts `strata serve: ckpt tree: ` (a batch slot's captures: `strata serve: ckpt tree (slot N): `).  ConvCacheLog
(server.py) knows the upstream conversation cache's lines and strata-inkling's, so while the tree is on the Monitor's
Conversation cache card and the strata:conversation_cache_* metrics would be empty.  install() hangs the tree on four
places of a serve layer:

  1. TreeLog reads the tree's lines the way ConvCacheLog reads its own (from the engine's current start in the log, whole
     lines, what is new) and keeps a state dict.  ConvCacheLog.poll's result gets a "tree" key: /metrics' conversation_cache.tree
     (the fields are _fresh()'s).  The latest `structure` line - the tree's shape, for the web card (web/ckpt-tree.js) - is
     carried as it is: its idle times count from the dump, the page's own clock moves them on.
  2. While the tree is on, the tree's counts fill the card's and the metrics' own fields (_map): a dashboard that reads
     them keeps its numbers.
  3. Service.prometheus ends with the strata:ckpt_tree_* metrics (strata:ckpt_tree_on 0 alone when the tree is off).
  4. SeamLog (docs/CKPT_TREE.md, the write-back seam): one engine request's prompt and the tokens it generated pass through
     StrataEngine.generate, so that is where a request that leaves the reply it follows inside that reply is noticed and
     written down - positions and counts, never a conversation's text.

The lines have a number: the engine's startup line says `log format N` (kLogFormat in engine/include/strata/program/
ckpt_tree_serve.hpp), and this reader is written for formats up to KNOWN_FORMAT.  Format 4 is the pool's: images of the
tree's paths in VRAM (--ckpt-tree-images; a capture's branch goes device to device into one and is written back into the
host tree in the background, a request that comes back through the path mounts from it), the host arena the tree's K/V
segments come out of (--ckpt-tree-arena), and a capture's times by step.  5 is the one --ckpt flag.  6 is the
structure dump's v2: a vertex's record carries the state ring's tag its state holds (which holders the webui lights),
and the line ends with the pool's mirrors - a tip in the dump's own numbering and a size, so the webui ties a shelf
slice to the path it holds; a v1 dump (an older engine's log still on the disk) reads as it did.  A `ckpt tree` line
that none of the patterns here knows is counted (`unclaimed`), and an engine with a newer format than this reader is
said so in the log once: the tree works either way, a number or two is missing.  The two sides are held together by
tests: the engine's ckpt_tree_serve_test hands out the lines it wrote (STRATA_CKPT_SERVE_TEST_LINES=<file>), and
serve/test_ckpt_tree.py reads a copy of them - a line changed on one side fails the other.

install(server) patches the module `import serve.server as server` gives.  The fork's own server.py calls it at its end;
our launcher (bin/qwen4-serve.py on the server) calls it for an installed package, whose files stay as they are."""
import copy
import os
import re
import threading
import time
from array import array
from collections import deque

MIB = 1048576
KNOWN_FORMAT = 6                    # the engine's kLogFormat this reader's patterns are written for
SEAM_MAX = 8 * MIB                  # the seam log: over this it is moved to .1 (a line per seam: it seldom grows here)
SEAM_KEEP = 8                       # SeamLog keeps the last engine requests: a request that comes back to a chain after others still finds its reply
SEAM_WINDOW = 64                    # how many tokens on either side of a seam are compared as text


def seam_path() -> str:
    """Where SeamLog writes: STRATA_CKPT_SEAM_LOG, else the state folder the terminal's other files go to (XDG_STATE_HOME)."""
    p = os.environ.get("STRATA_CKPT_SEAM_LOG")
    if p:
        return p
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "strata", "ckpt-seam.log")


def _fresh():
    """The tree's state: /metrics' conversation_cache.tree.  The counts start with the engine's current run."""
    return {"on": False,                     # the engine's startup line was read: its conversation cache is the tree
            "log_format": None,              # that line's `log format N` (KNOWN_FORMAT and less: every line is read here)
            "budget_mib": None,
            "images_mib": None,              # the startup line's `images N MiB` (the pool's budget in VRAM; None: no images)
            "ring_slots": None,              # the startup line's `state ring N slots` (0: the ring is off)
            "spec": None,                    # the startup line's `--ckpt` text as the engine took it
            "tool_roles": None, "user_roles": None,   # the startup line's: the token ids the engine takes for `tool` and `user`
            "vertices": 0, "nodes": 0, "bytes": 0,       # the last line's tree: ...
            "mounts": {"session_end": 0, "node": 0, "nothing": 0},    # at the session's end / at a node of the tree / the whole prompt read
            "mounts_kv": 0,                  # mounts that moved K/V back from the host tree
            "kv_tokens_moved": 0,            # that K/V, in tokens
            "mounts_image": 0,               # mounts that took the K/V from an image of the pool (device to device)
            "image_tokens": 0,               # that K/V, in tokens
            "pool": {"made": 0, "grown": 0, "evicted": 0, "covered": 0, "gone": 0, "refused": 0, "failed": 0, "declined": 0,
                     "last_refused": None, "last_declined": None},
                                             # images made for a path, grown, let go for a larger one, let go because a new
                                             # image of the same path holds all of them (covered), gone with their path;
                                             # not made for want of room (the last one's reason); a copy that failed
            "staged": 0,                     # captures whose branch the write-back took to the host tree in the background
            "writeback_failed": 0,           # ... and the write-backs that failed (the tree's nodes went with them)
            "arena": None,                   # the last `the arena:` figures (every 32 captures): {"resident_mib", "live_mib",
                                             # "segments", "segment_hits", "staged", "mib", "s", "flushes", "wait_ms"}
            "pool_live": None,              # ... with the pool's figures, when the engine has images: {"images", "mib", "budget_mib"}
            "capture_ms": {"sum": 0.0, "max": 0.0, "sync": 0.0, "state": 0.0, "kv": 0.0, "image": 0.0},
                                             # the captures' times by step (ms; a rate comes of them and the lines' positions)
            "mount_ms_last": None, "mount_ms_max": 0.0,
            "captures": {"root": 0, "prompt_end": 0, "generation_end": 0, "stopped": 0},
            "slot_captures": 0,              # generation ends taken from a batch slot's session (--batch)
            "captures_noop": 0,              # captures at a position that had its node already: nothing was moved
            "skipped": 0, "skipped_by": {"budget": 0, "other": 0}, "skipped_last": None, "last_skipped": None,
            "prunes": 0, "pruned_nodes": 0, "pruned_tokens": 0,
            "cleared": 0,                    # plain nodes cleared when a request arrived
            "tool_turns": 0,                 # requests that appended a tool result: no boundary is kept where they mount
            "stopped_reads": 0,              # reads stopped inside a chunk: the cells of what was read stay
            "mount_failures": 0, "verifies": 0, "verify_ms_max": 0.0, "differs": 0,
            "last_event": None, "last_tokens": None, "last_at": None,   # captured / mounted: a position, and when
            "last_op": None,                 # latest cross-tier op (mount_image|mount_host|mount_state|capture_staged|capture_host)
            "capture_ms_last": None,        # the last capture's whole time (ms)
            "unclaimed": 0, "last_unclaimed": None,   # ckpt tree lines no pattern here knows; the last one's text
            "structure": None}               # the last structure line's shape: {"at": the engine's epoch, "rate", "tip",
                                                 # "others" (the batch slots' tips), "images" (the pool's mirrors:
                                                 # a {"tip", "mib"} each, tips in the dump's own numbering; v2 only),
                                                 # "nodes"}; a node
                                                 # {id, par, point, pos, state, bytes, tokens, idle, tag}, the tag the
                                                 # state ring's slot it holds (0: host RAM alone; v2 only; idle from
                                                 # the dump on


class TreeLog:
    """The engine's ckpt tree lines, read as ConvCacheLog reads its own: from where the engine's current run starts in
    the log (`start`), whole lines, what is new since the last poll; another run (another path or start) starts over."""
    # format 5: the one --ckpt flag, the three budgets named and the flag echoed; the role words compiled in
    ON = re.compile(r"strata serve: ckpt tree: on, tree (\d+) MiB, images (\d+) MiB, state ring (\d+) slots "
                    r"\(--ckpt ([\d:]+)\); log format (\d+); a tool result is a round of tool or user turns with a tool "
                    r"turn in it \(the tokenizer's ids ([\d,]+) and ([\d,]+)\)")
    # formats 3 and 4 (an older log on the disk): the budgets were flags of their own and the role words came of
    # environment variables
    ON_FMT4 = re.compile(r"strata serve: ckpt tree: on, (\d+) MiB of host RAM \(--ckpt-tree-mib\); log format (\d+); "
                    r"a tool result is a round of tool or user turns with a tool turn in it \(the tokenizer's ids ([\d,]+), "
                    r"STRATA_CKPT_TREE_TOOL_ROLES, and ([\d,]+), STRATA_CKPT_TREE_USER_ROLES\)(?:; images (\d+) MiB "
                    r"\(--ckpt-tree-images\))?")
    HEAD = re.compile(r"strata serve: ckpt tree(?: \(slot (\d+)\))?: (.*)$")   # [the slot (a batch slot's capture), the line's text]
    TAIL = re.compile(r"tree: (\d+) vertices, (\d+) nodes, (\d+) MiB")
    STRUCT = re.compile(r"structure (v[12]) now ([\d.]+) rate ([\d.]+) tip (-?\d+)(?: others (-?[\d,]+))? n (\d+)(?: (.*))?$")
    MOUNT = re.compile(r"a request of (\d+) tokens mounts (the session's end|a node|nothing: read from token 0) "
                       r"\(reused (\d+); the cells agree to (\d+)\); (\d+) nodes? cleared(; a tool-result turn, no boundary is kept here)?")
    MOUNTED_KV = re.compile(r"mounted the node at (\d+) in ([\d.]+) ms: the K/V of \[(\d+), (\d+)\) \(the cells agreed to (\d+)\) "
                            r"from (\d+) branch(?:es)? of the host tree")
    MOUNTED_IMAGE = re.compile(r"mounted the node at (\d+) in ([\d.]+) ms: the K/V of \[(\d+), (\d+)\) \(the cells agreed to (\d+)\) "
                                r"from an image of the pool")
    MOUNTED_STATE = re.compile(r"mounted the node at (\d+) in ([\d.]+) ms: the state with it")
    IMAGE_NOT_COPIED = re.compile(r"the image of the path could not be copied into the session \((.*)\): the host tree is read")
    CANNOT = re.compile(r"the node at (\d+) cannot be mounted")
    TRANSFER_FAILED = re.compile(r"mounting the node at (\d+): the K/V transfer failed")
    VERIFIED = re.compile(r"verified the node at (\d+) in ([\d.]+) ms")
    DIFFERS = re.compile(r"the mount of the node at (\d+) DIFFERS from the tree")
    CAPTURE = re.compile(r"captured (the root|the prompt end|the generation end|a stopped request) at (\d+) "
                         r"\((K/V of the branch|no new K/V)(, the state)?(?: \(it was there\))?\) in ([\d.]+) ms"
                         r"(?:: sync ([\d.]+), state ([\d.]+), K/V ([\d.]+)(?:, image ([\d.]+))?"
                         r"(; the branch's K/V is written back in the background)?)?")
    # the pool of images: one made for a path, grown, let go by the budget, gone with its path; none for want of room
    IMAGE_MADE = re.compile(r"an image of the pool is made for the path up to (\d+) \((\d+) MiB of room\)")
    IMAGE_GROWN = re.compile(r"the image of the path up to (\d+) is grown \((\d+) MiB of room\)")
    # (the least recently used: the pool's rule before 12-13; for a larger one: since, a new image takes the place of
    # strictly smaller ones only - an engine of either rule may have written the log being read)
    IMAGE_EVICTED = re.compile(r"the pool lets an image go: the path up to (\d+) \((\d+) MiB\), (?:the least recently used|for a larger one)")
    IMAGE_COVERED = re.compile(r"the pool lets an image go: the path up to (\d+) \((\d+) MiB\): the image made for the path up to (\d+) holds all of it")
    IMAGE_GONE = re.compile(r"an image of the pool goes with its path: up to (\d+) \((\d+) MiB\)")
    NO_IMAGE = re.compile(r"no image with room for \d+ cells \(\d+ MiB\): (.*)$")
    IMAGE_FAILED = re.compile(r"the image of the path up to \d+ could not be (?:filled from the session|grown) \((.*)\)")
    NO_IMAGES = re.compile(r"no images \((?:--ckpt-tree-images )?\d+ MiB asked\): (.*)$")
    DECLINED = re.compile(r"the write-back declines the branch of the capture at (\d+) \((.*)\): it is copied out as before")
    # a write-back that failed: its reason (the engine's own line, with the copy's error) and what went with it
    WRITEBACK_FAILED = re.compile(r"a branch's write-back failed(?: \((.*)\))?"
                                  r"(?:: the tree's nodes and branches go too(?:, and the prompt is read from token 0)?)?")
    # the host arena (the engine's own lines: at its start, and the figures every 32 captures)
    ARENA_START = re.compile(r"the arena: (\d+) MiB reserved( on the card's NUMA node| on the engine's own node \(the card's was "
                             r"refused\)|, the node not known), no transparent huge pages(?: \(--ckpt-tree-arena none: the heap\))?")
    ARENA = re.compile(r"the arena: (\d+) MiB resident, (\d+) MiB in the tree's branches, (\d+) of (\d+) segments out of it; "
                       r"the write-back: (\d+) branches, (\d+) MiB copied in ([\d.]+) s, (\d+) flushes waited (\d+) ms in all"
                       r"(?:; the pool: (\d+) images?, (\d+) of (\d+) MiB on the card)?")
    ARENA_OFF = re.compile(r"the arena: off(?:: the tree's segments come from the heap| \(--ckpt-tree-arena none\))")
    SKIP = re.compile(r"the capture at (\d+) is skipped: (.*)$")
    PRUNE = re.compile(r"the budget lets a tail go: from the leaf at (\d+) up to (\d+), (\d+) tokens of K/V, (\d+) nodes?, "
                       r"idle ([\d.]+) s, (\d+) MiB")
    LEAVES = re.compile(r"the stopped read leaves the cells of this prompt's first (\d+) tokens")
    POINTS = {"the root": "root", "the prompt end": "prompt_end", "the generation end": "generation_end",
              "a stopped request": "stopped"}
    KINDS = {"the session's end": "session_end", "a node": "node", "nothing: read from token 0": "nothing"}
    READ_MAX = 1 << 20                      # as ConvCacheLog: at most the last MiB of new lines a poll (the first after a start reads all)

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()
        self.state = _fresh()
        self.said_newer = False

    def poll(self, path, start) -> dict:
        """The state once this poll's new lines are in (a copy)."""
        with self.lock:
            self._poll(path, start)
            return copy.deepcopy(self.state)

    def _poll(self, path, start):
        if not path or start is None:
            return
        first = self.key != (path, start)
        if first:                           # another start of the engine: its tree starts empty
            self.key, self.pos = (path, start), start
            self.state = _fresh()
        try:
            size = os.path.getsize(path)
            if size < self.pos:             # the log was emptied or replaced
                self.pos = 0
            if not first and size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return
        end = data.rfind(b"\n") + 1         # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            self._line(line, now)

    def _event(self, what, tokens, now):
        self.state["last_event"], self.state["last_tokens"], self.state["last_at"] = what, tokens, now

    def _structure(self, st, m):
        """The latest structure line: the tree's shape, carried as it is (idle counts from the dump; the page moves it on
        by `at` - the serve layer does not touch it, so every /metrics gives the same fields).  v2's records carry the
        state ring's tag, and after them the pool's mirrors; v1's (an older engine's log) read as they did.  The tokens
        of a node are not in the line: they are its position less its parent's, and are worked out here.  A line that
        is not the shape expected leaves the last one standing."""
        try:
            ver, at, rate, tip, n = m.group(1), float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(6))
            others = [int(x) for x in m.group(5).split(",")] if m.group(5) else []   # --batch: the slots' tips
            toks = m.group(7).split() if m.group(7) else []
            width, images = 7, []
            if ver == "v2":
                if len(toks) < n * 8 + 2 or toks[n * 8] != "img":
                    return
                mcount = int(toks[n * 8 + 1])
                rest = toks[n * 8 + 2:]
                if len(rest) != 2 * mcount:
                    return
                images = [{"tip": int(rest[i]), "mib": int(rest[i + 1])} for i in range(0, len(rest), 2)]
                width, toks = 8, toks[:n * 8]
            elif len(toks) != 7 * n:
                return
            nodes, pos_of = [], {}
            for i in range(0, len(toks), width):
                vid, par, point, pos = int(toks[i]), int(toks[i + 1]), int(toks[i + 2]), int(toks[i + 3])
                flags, byts, idle = int(toks[i + 4]), int(toks[i + 5]), float(toks[i + 6])
                tag = int(toks[i + 7]) if width == 8 else 0   # the state ring's slot the state holds (v2; 0: host RAM)
                pos_of[vid] = pos
                nodes.append({"id": vid, "par": par, "point": point, "pos": pos, "state": bool(flags & 1),
                              "bytes": byts, "tokens": 0, "idle": idle, "tag": tag})
            for nd in nodes:   # a vertex's own K/V is what lies between its parent's position and its (the tree's own root: 0)
                pp = 0 if nd["par"] < 0 else pos_of.get(nd["par"], 0)
                nd["tokens"] = max(0, nd["pos"] - pp)
            st["structure"] = {"at": at, "rate": rate, "tip": tip, "others": others, "images": images, "nodes": nodes}
        except (ValueError, IndexError):
            pass

    def _ids(self, text):
        return [int(x) for x in text.split(",") if x]

    def _newer_format(self, st):
        if st["log_format"] > KNOWN_FORMAT and not self.said_newer:
            self.said_newer = True
            print("[strata] ckpt_tree_metrics: the engine writes ckpt tree log format %d and this reader knows %d: a line "
                  "it does not know is counted, in conversation_cache.tree.unclaimed" % (st["log_format"], KNOWN_FORMAT),
                  flush=True)

    def _line(self, line, now):
        st = self.state
        m = self.ON.search(line)
        if m:
            st["on"], st["budget_mib"], st["images_mib"], st["ring_slots"] = True, int(m.group(1)), int(m.group(2)), int(m.group(3))
            st["spec"], st["log_format"] = m.group(4), int(m.group(5))
            st["tool_roles"], st["user_roles"] = self._ids(m.group(6)), self._ids(m.group(7))
            self._newer_format(st)
            return
        m = self.ON_FMT4.search(line)
        if m:
            st["on"], st["budget_mib"], st["log_format"] = True, int(m.group(1)), int(m.group(2))
            st["tool_roles"], st["user_roles"] = self._ids(m.group(3)), self._ids(m.group(4))
            st["images_mib"] = int(m.group(5)) if m.group(5) else None
            self._newer_format(st)
            return
        m = self.HEAD.search(line)
        if not m:
            return
        slot, text = (int(m.group(1)) if m.group(1) else None), m.group(2)
        m = self.TAIL.search(text)            # the arrival's and a capture's line end with the tree's size
        if m:
            st["vertices"], st["nodes"] = int(m.group(1)), int(m.group(2))
            st["bytes"] = int(m.group(3)) * MIB
        if not self._text(st, text, slot, now):
            st["unclaimed"] += 1
            st["last_unclaimed"] = text

    def _text(self, st, text, slot, now) -> bool:
        """One line's text without its head; True when a pattern here knew it."""
        m = self.STRUCT.search(text)
        if m:
            self._structure(st, m)
            return True
        m = self.MOUNT.search(text)
        if m:
            st["mounts"][self.KINDS[m.group(2)]] += 1
            st["cleared"] += int(m.group(5))
            if m.group(6):
                st["tool_turns"] += 1
            return True
        m = self.MOUNTED_KV.search(text)
        how = "host"
        if not m:
            m, how = self.MOUNTED_IMAGE.search(text), "image"
        if not m:
            m, how = self.MOUNTED_STATE.search(text), "state"
        if m:
            ms = float(m.group(2))
            st["mount_ms_last"], st["mount_ms_max"] = ms, max(st["mount_ms_max"], ms)
            if how == "host":
                st["mounts_kv"] += 1
                st["kv_tokens_moved"] += int(m.group(4)) - int(m.group(3))
                st["last_op"] = {"kind": "mount_host", "pos": int(m.group(1)), "from": int(m.group(3)), "ms": ms}
            elif how == "image":
                st["mounts_image"] += 1
                st["image_tokens"] += int(m.group(4)) - int(m.group(3))
                st["last_op"] = {"kind": "mount_image", "pos": int(m.group(1)), "from": int(m.group(3)), "ms": ms}
            else:
                st["last_op"] = {"kind": "mount_state", "pos": int(m.group(1)), "from": None, "ms": ms}
            self._event("mounted", int(m.group(1)), now)
            return True
        m = self.IMAGE_NOT_COPIED.search(text)
        if m:
            st["pool"]["failed"] += 1
            return True
        m = self.CAPTURE.search(text)
        if m:
            st["captures"][self.POINTS[m.group(1)]] += 1
            if slot is not None:
                st["slot_captures"] += 1
            if m.group(3) == "no new K/V" and not m.group(4):
                st["captures_noop"] += 1
            c, ms = st["capture_ms"], float(m.group(5))   # the whole time, of every capture
            st["capture_ms_last"] = ms
            c["sum"], c["max"] = c["sum"] + ms, max(c["max"], ms)
            if m.group(6):                    # and its steps (format 4): what the time was made of
                c["sync"], c["state"], c["kv"] = c["sync"] + float(m.group(6)), c["state"] + float(m.group(7)), c["kv"] + float(m.group(8))
                c["image"] = c["image"] + float(m.group(9) or 0.0)
                if m.group(10):
                    st["staged"] += 1
            st["last_op"] = {"kind": "capture_staged" if (m.group(6) and m.group(10)) else "capture_host",
                             "pos": int(m.group(2)), "from": None, "ms": ms}
            self._event("captured", int(m.group(2)), now)
            return True
        m = self.SKIP.search(text)
        if m:
            why = m.group(2)
            st["skipped"] += 1
            st["skipped_last"] = "budget" if "wanted" in why else "other"
            st["skipped_by"][st["skipped_last"]] += 1
            st["last_skipped"] = "at %s: %s" % (m.group(1), why)
            return True
        m = self.PRUNE.search(text)
        if m:
            st["prunes"] += 1
            st["pruned_nodes"] += int(m.group(4))
            st["pruned_tokens"] += int(m.group(3))
            return True
        m = self.VERIFIED.search(text)
        if m:
            st["verifies"] += 1
            st["verify_ms_max"] = max(st["verify_ms_max"], float(m.group(2)))
            return True
        if self.DIFFERS.search(text):
            st["differs"] += 1
            return True
        if self.CANNOT.search(text) or self.TRANSFER_FAILED.search(text):
            st["mount_failures"] += 1
            return True
        m = self.LEAVES.search(text)
        if m:
            st["stopped_reads"] += 1
            return True
        m = self.IMAGE_MADE.search(text)
        if m:
            st["pool"]["made"] += 1
            return True
        m = self.IMAGE_GROWN.search(text)
        if m:
            st["pool"]["grown"] += 1
            return True
        if self.IMAGE_EVICTED.search(text):
            st["pool"]["evicted"] += 1
            return True
        if self.IMAGE_COVERED.search(text):
            st["pool"]["covered"] += 1
            return True
        if self.IMAGE_GONE.search(text):
            st["pool"]["gone"] += 1
            return True
        m = self.NO_IMAGE.search(text)
        if m:
            st["pool"]["refused"] += 1
            st["pool"]["last_refused"] = m.group(1)
            return True
        m = self.DECLINED.search(text)
        if m:   # the write-back would not take the branch: the capture copied it out as before (said why)
            st["pool"]["declined"] += 1
            st["pool"]["last_declined"] = m.group(2)
            return True
        m = self.IMAGE_FAILED.search(text)
        if m:
            st["pool"]["failed"] += 1
            return True
        m = self.NO_IMAGES.search(text)
        if m:
            st["pool"]["last_refused"] = m.group(1)
            return True
        m = self.WRITEBACK_FAILED.search(text)
        if m:
            st["writeback_failed"] += 1
            if m.group(1):
                st["pool"]["last_refused"] = "the write-back: " + m.group(1)
            return True
        m = self.ARENA_START.search(text)
        if m:
            st["arena"] = {"reserved_mib": int(m.group(1)), "where": m.group(2).strip(", ")}
            return True
        m = self.ARENA.search(text)
        if m:
            try:
                st["arena"] = {"resident_mib": int(m.group(1)), "live_mib": int(m.group(2)), "segments": int(m.group(4)),
                               "segment_hits": int(m.group(3)), "staged": int(m.group(5)), "mib": int(m.group(6)),
                               "s": float(m.group(7)), "flushes": int(m.group(8)), "wait_ms": int(m.group(9))}
                if m.group(10) is not None:   # (the pool's figures ride along when the engine has images)
                    st["pool_live"] = {"images": int(m.group(10)), "mib": int(m.group(11)), "budget_mib": int(m.group(12))}
            except ValueError:
                pass
            return True
        if self.ARENA_OFF.search(text):
            st["arena"] = {"off": True}
            return True
        return False


def _lcp(a, b) -> int:
    """What two int32 arrays (as bytes) have in common, in tokens.  The whole span is one big integer, and the lowest bit
    they differ in is found with x & -x: at C's speed, a hundred microseconds for three hundred thousand tokens."""
    n = min(len(a), len(b)) >> 2
    if n == 0:
        return 0
    x = int.from_bytes(a[:n << 2], "little") ^ int.from_bytes(b[:n << 2], "little")
    return n if x == 0 else ((x & -x).bit_length() - 1) >> 5


def _common_bytes(a: bytes, b: bytes) -> int:
    """How many bytes two byte strings have in common at their start (the way of _lcp)."""
    n = min(len(a), len(b))
    x = int.from_bytes(a[:n], "little") ^ int.from_bytes(b[:n], "little")
    return n if x == 0 else ((x & -x).bit_length() - 1) >> 3


def _ordinal(n: int) -> str:
    """1st, 2nd, 3rd, then nth (from 1; 0 is 0th)."""
    if n % 100 in (11, 12, 13):
        return "%dth" % n
    return "%d%s" % (n, {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


class SeamLog:
    """The write-back seam (docs/CKPT_TREE.md, the seam).

    A client that writes the last reply back into the history may hand the engine tokens that are not the ones the model
    generated: the model made a word as an unusual split, and the history's text, split again, came out as other tokens.
    The next request then leaves the resident sequence inside the reply it follows: the tree cannot mount the reply's end,
    falls back to the prompt end before it and reads the reply again.  The engine has no tokenizer - ids in, ids out - and
    only the serve layer sees both texts, so the diagnosis lives here.

    The last engine requests are kept as their token sequences (`recent`).  A new request is compared with each: one whose
    prefix covers that request's prompt and breaks off inside its generation is a seam.  SEAM_WINDOW tokens on either side
    are joined with the tokenizer's token_bytes and compared as bytes: text that still agrees past the seam was split
    differently; text that differs from the first byte was rewritten by the client.

    Every seam is a line in the log - positions and counts, no conversation's text:
      <time> seam <the engine log's name>: a request of N tokens leaves the reply it follows (prompt P, G generated, finish F)
      at its Kth generated token: the texts agree for A bytes past it (64-token windows, X vs Y bytes); <in the reasoning |
      in the content | inside a tool call | after the tool calls>; R tokens follow
    "the reply it follows" is the record with the longest common prefix.  K counts from 0: K = 0 is a request that wrote
    something else where the prompt ended, not after the reply; a finish that is not `stop` was cut or stopped."""

    def __init__(self, path=None):
        self.path = path or seam_path()
        self.lock = threading.Lock()
        self.tok = None                    # the tokenizer (Service.tok): token_bytes(i) -> bytes, encode / decode
        self.recent = deque(maxlen=SEAM_KEEP)   # {"tag", "prompt" (int32 bytes), "seq" (the prompt and the generation, int32 bytes), "finish"}
        self.cur = None                    # the one in flight: {"tag", "prompt", "gen" (the token ids)}
        self.off = False                   # it failed: off, the requests go on

    def attach(self, tok):
        self.tok = tok

    def begin(self, ids, tag):
        """An engine request starts: its prompt is `ids`."""
        if self.off or self.tok is None:
            return
        try:
            self._begin(ids, tag)
        except Exception as e:             # a diagnosis must not fail a request
            self._off(e)

    def token(self, t):
        if self.cur is not None and type(t) is int:
            self.cur["gen"].append(t)

    def end(self, finish=None):
        """That request is over (what it generated is what it generated); `finish` is the engine's reason."""
        cur, self.cur = self.cur, None
        if cur is None or not cur["gen"] or self.off:
            return
        with self.lock:
            self.recent.append({"tag": cur["tag"], "prompt": cur["prompt"],
                                "seq": cur["prompt"] + array("i", cur["gen"]).tobytes(), "finish": finish})

    def _off(self, e):
        self.off, self.cur = True, None
        with self.lock:
            self.recent.clear()
        print("[strata] ckpt_tree_metrics: the seam log is off after %s: %s" % (type(e).__name__, e), flush=True)

    def _begin(self, ids, tag):
        prompt = array("i", ids).tobytes()
        self.cur = {"tag": tag, "prompt": prompt, "gen": []}
        with self.lock:
            recent = list(self.recent)
        # the record with the longest common prefix is its own chain's latest (of equals: the newer); only that one can
        # be left inside its generation - every later request of the chain leaves an older record of it there
        rec, c = None, -1
        for r in reversed(recent):
            k = _lcp(prompt, r["seq"])
            if k > c:
                rec, c = r, k
        if rec is not None and len(rec["prompt"]) <= (c << 2) < len(rec["seq"]) and len(prompt) > (c << 2):
            self._seam(rec, prompt, c)

    def _seam(self, rec, prompt, c):
        tok = self.tok
        p = len(rec["prompt"]) >> 2                        # the reply's prompt, in tokens
        gen = array("i")
        gen.frombytes(rec["seq"][p << 2:])
        g = len(gen)                                       # what the reply generated
        k = c - p                                          # where the request leaves it: its k-th generated token
        mine = b"".join(tok.token_bytes(i) for i in gen[k:k + SEAM_WINDOW])
        theirs = b"".join(tok.token_bytes(i) for i in array("i", prompt[c << 2:(c + SEAM_WINDOW) << 2]))
        agree = _common_bytes(mine, theirs)
        same = "the texts agree over the whole window" if agree == min(len(mine), len(theirs)) else \
            "the texts agree for %d bytes past it" % agree
        line = ("%s seam %s: a request of %d tokens leaves the reply it follows (prompt %d, %d generated, finish %s) at its %s "
                "generated token: %s (%d-token windows, %d vs %d bytes); %s; %d tokens follow"
                % (time.strftime("%Y-%m-%dT%H:%M:%S"), rec["tag"], len(prompt) >> 2, p, g, rec["finish"], _ordinal(k), same,
                   SEAM_WINDOW, len(mine), len(theirs), self._where(tok, rec["prompt"], gen, k), (len(prompt) >> 2) - c))
        self._write(line)

    def _where(self, tok, prompt, gen, k):
        """Which part of the reply the seam is in: the reasoning, the content, inside a tool call, or after them.  The
        control tokens are counted by id - the model generates each as one special token; the same words written in the
        reasoning are not them."""
        head = gen[:k]
        te = tok.encode("</think>", parse_special=True)
        if len(te) == 1 and te[0] not in head and prompt[-4:] != array("i", te).tobytes():
            return "in the reasoning"             # (a prompt that ends with </think>: thinking is off)
        op, cl = tok.encode("<tool_call>", parse_special=True), tok.encode("</tool_call>", parse_special=True)
        if len(op) == 1 and len(cl) == 1:
            if head.count(op[0]) > head.count(cl[0]):
                return "inside a tool call"
            if head.count(op[0]):
                return "after the tool calls"
        return "in the content"

    def _write(self, line):
        try:
            if os.path.getsize(self.path) > SEAM_MAX:
                os.replace(self.path, self.path + ".1")
        except OSError:
            pass
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)


def _map(st, t):
    """The tree is on: its counts go into the fields the card and the strata:conversation_cache_* metrics read.  Not
    `parked`: the card draws the parking slots by it (a count of conversations, not of slots), and parking is off with
    the tree - it stays 0.  `evictions` are the nodes the pruning took."""
    st["bytes"] = t["bytes"]
    st["parks"] = sum(t["captures"].values()) - t["captures_noop"]
    st["restores"] = t["mounts"]["node"]
    st["evictions"] = t["pruned_nodes"]
    st["refused"] = {k: v for k, v in t["skipped_by"].items() if v}   # the card lists the reasons that happened
    st["refused_total"], st["last_refused"] = t["skipped"], t["skipped_last"]
    if t["last_event"]:
        st["last_event"] = {"captured": "parked", "mounted": "restored"}[t["last_event"]]
        st["last_tokens"], st["last_at"] = t["last_tokens"], t["last_at"]


def _prometheus(tree) -> list:
    """The strata:ckpt_tree_* metrics: (name, kind, help, [(the labels or None, the value), ...]), one group a name - HELP
    and TYPE are written once."""
    groups = [("strata:ckpt_tree_on", "gauge", "1 while the engine keeps its conversation cache as the checkpoint tree (--ckpt HOST:IMAGES:RING)",
               [(None, int(tree["on"]))])]
    if not tree["on"]:
        return groups
    singles = [
        ("log_format", "gauge", "The ckpt tree log format the engine writes (this reader knows formats up to %d)" % KNOWN_FORMAT,
         tree["log_format"] or 0),
        ("budget_bytes", "gauge", "The tree's budget in host RAM", tree["budget_mib"] * MIB),
        ("bytes", "gauge", "What the tree holds in host RAM", tree["bytes"]),
        ("vertices", "gauge", "Vertices of the tree, each with the K/V of the branch below it", tree["vertices"]),
        ("nodes", "gauge", "Vertices that still hold their running state", tree["nodes"]),
        ("mounts_kv_total", "counter", "Mounts that moved K/V back from the tree", tree["mounts_kv"]),
        ("kv_tokens_moved_total", "counter", "K/V moved back from the host tree at mounts, in tokens", tree["kv_tokens_moved"]),
        ("images_budget_bytes", "gauge", "The pool of images' budget in VRAM (--ckpt's IMAGES; 0: no images)",
         (tree["images_mib"] or 0) * MIB),
        ("ring_slots", "gauge", "The state ring's slots as the run has them (--ckpt's RING over the environment; 0: off)",
         tree["ring_slots"] or 0),
        ("mounts_image_total", "counter", "Mounts that took the K/V from an image of the pool, device to device", tree["mounts_image"]),
        ("image_tokens_total", "counter", "K/V mounts took from images of the pool, in tokens", tree["image_tokens"]),
        ("writeback_staged_total", "counter", "Captures whose branch the write-back took to the host tree in the background", tree["staged"]),
        ("writeback_failed_total", "counter", "Write-backs that failed (the tree's nodes and branches went with them)", tree["writeback_failed"]),
        ("capture_seconds_total", "counter", "The captures' whole time", tree["capture_ms"]["sum"] / 1e3),
        ("capture_seconds_max", "gauge", "The longest capture", tree["capture_ms"]["max"] / 1e3),
        ("arena_resident_bytes", "gauge", "The host arena's resident bytes (the tree's K/V segments come out of it; 0: the heap)",
         ((tree["arena"] or {}).get("resident_mib") or 0) * MIB),
        ("arena_live_bytes", "gauge", "The arena's bytes the tree's branches hold", ((tree["arena"] or {}).get("live_mib") or 0) * MIB),
        ("pool_live_bytes", "gauge", "What the pool's images hold in VRAM now (the engine's figures, every 32 captures; 0 before the first)",
         ((tree["pool_live"] or {}).get("mib") or 0) * MIB),
        ("captures_noop_total", "counter", "Captures at a position that already had its node", tree["captures_noop"]),
        ("slot_captures_total", "counter", "Generation ends taken from a batch slot's session", tree["slot_captures"]),
        ("captures_skipped_total", "counter", "Captures the budget or the RAM floor left no room for", tree["skipped"]),
        ("prunes_total", "counter", "Tails the budget let go", tree["prunes"]),
        ("pruned_nodes_total", "counter", "Nodes that went with the pruned tails", tree["pruned_nodes"]),
        ("nodes_cleared_total", "counter", "Plain ancestors cleared when a request arrived at a node", tree["cleared"]),
        ("tool_turns_total", "counter", "Requests that appended a tool result and kept no boundary at their mount", tree["tool_turns"]),
        ("mount_failures_total", "counter", "Nodes that could not be mounted (the prompt was read from token 0)", tree["mount_failures"]),
        ("verify_differs_total", "counter", "Mounts whose read-back differed from the tree (STRATA_CKPT_VERIFY)", tree["differs"]),
        ("unclaimed_lines_total", "counter", "ckpt tree lines no pattern of the reader knew", tree["unclaimed"]),
    ]
    groups += [("strata:ckpt_tree_" + n, kind, help_, [(None, v)]) for n, kind, help_, v in singles]
    groups.append(("strata:ckpt_tree_mounts_total", "counter", "Requests by where they attached",
                   [('kind="%s"' % k, v) for k, v in sorted(tree["mounts"].items())]))
    groups.append(("strata:ckpt_tree_captures_total", "counter", "Captures by point",
                   [('point="%s"' % k, v) for k, v in sorted(tree["captures"].items())]))
    groups.append(("strata:ckpt_tree_images_total", "counter", "The pool's images, by what became of them",
                   [('what="%s"' % k, v) for k, v in sorted(tree["pool"].items()) if k in ("made", "grown", "evicted", "covered", "gone", "refused", "failed", "declined")]))
    groups.append(("strata:ckpt_tree_capture_step_seconds_total", "counter", "The captures' time by step",
                   [('step="%s"' % k, tree["capture_ms"][k] / 1e3) for k in ("sync", "state", "kv", "image")]))
    arena = tree["arena"] or {}
    if arena.get("segments") is not None:
        groups.append(("strata:ckpt_tree_arena_segments_total", "counter", "The tree's K/V segments asked of the host arena",
                       [('of="%s"' % k, v) for k, v in (("it", arena["segment_hits"]), ("the heap", arena["segments"] - arena["segment_hits"]))]))
    return groups


def install(server) -> None:
    """Hang the tree on the serve layer's module (the one `import serve.server as server` gives): ConvCacheLog's result gets
    its "tree", Service.prometheus its strata:ckpt_tree_*, and one engine request's prompt and tokens pass SeamLog.  Once a
    module: a second call is nothing."""
    if getattr(server, "ckpt_tree_installed", False):
        return
    conv_log, service, engine = server.ConvCacheLog, server.Service, server.StrataEngine
    orig_init, orig_poll, orig_prometheus = conv_log.__init__, conv_log.poll, service.prometheus

    def init(self):
        orig_init(self)
        self.tree_log = TreeLog()

    def poll(self, path, start):
        st = dict(orig_poll(self, path, start))   # a copy: the original hands out the state it keeps
        st["tree"] = self.tree_log.poll(path, start)
        if st["tree"]["on"]:
            _map(st, st["tree"])
        return st

    def prometheus(self):
        tree = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))["tree"]
        text = orig_prometheus(self)
        for name, kind, help_, samples in _prometheus(tree):
            text += "# HELP %(name)s %(help)s\n# TYPE %(name)s %(kind)s\n" % {"name": name, "help": help_, "kind": kind}
            text += "".join("%s%s %s\n" % (name, "{%s}" % labels if labels else "", value) for labels, value in samples)
        return text

    conv_log.__init__, conv_log.poll, service.prometheus = init, poll, prometheus

    # the seam log (SeamLog): an engine request's prompt and the tokens it generated pass through StrataEngine.generate;
    # the tokenizer is the service's
    seam = SeamLog()
    service_init, engine_generate = service.__init__, engine.generate

    def init_service(self, *args, **kwargs):
        service_init(self, *args, **kwargs)
        seam.attach(getattr(self, "tok", None))

    def generate(self, ids, *args, **kwargs):
        inner = engine_generate(self, ids, *args, **kwargs)   # the engine's generator: nothing of it has run yet
        seam.begin(ids, os.path.basename(getattr(self, "log_path", "") or ""))
        try:
            for t in inner:
                seam.token(t)
                yield t
        except GeneratorExit:
            # The consumer stopped early.  The engine's own end of the request (STOP, the drain to its DONE) is the inner
            # generator's and runs when that is closed: close it here, not when this frame is torn down afterwards - what
            # it raises goes on to the consumer then, as it would without the seam log.  The serve layer counts on that:
            # `gen.close()` raising EngineSilent is a STOP the engine never acknowledged (#481).
            close = getattr(inner, "close", None)
            if close is not None:
                close()
            raise
        finally:
            seam.end((getattr(self, "last", None) or {}).get("finish"))   # after that close: `last` is this request's DONE

    service.__init__, engine.generate = init_service, generate
    server.ckpt_tree_seam = seam                      # the seam log itself (its records, for a look or a test)
    server.ckpt_tree_installed = True

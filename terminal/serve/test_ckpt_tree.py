"""The checkpoint tree (the engine's --ckpt) on the serve layer: the engine's lines, read (serve/ckpt_tree_metrics.py),
shown (/metrics, the Prometheus text) and drawn (the Monitor's card, serve/web/ckpt-tree.js).

The engine's own unit test of the serve side of the tree (engine/src/program/ckpt_tree_serve_test.cpp) writes the lines the
tree's actions log, and hands them out (STRATA_CKPT_SERVE_TEST_LINES=<file>: the startup line first).  A copy of what it
wrote is fixtures/ckpt_tree_serve.lines, and these tests read that: a line the parser does not know fails here, on the
engine's own words - so a line changed on one side is caught on the other.  To take a newer copy:
    STRATA_CKPT_SERVE_TEST_LINES=/path/to/serve/fixtures/ckpt_tree_serve.lines ./ckpt_tree_serve_test
(the engine's build has it as the ckpt_tree_serve_test target), then make the counts below what it says."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import ckpt_tree_metrics
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ConvCacheLog, MockEngine, Service, serve
from serve.server_parts.engines import conversation_cache_view

HERE = Path(__file__).parent
WEB = HERE / "web"
FIXTURE = HERE / "fixtures" / "ckpt_tree_serve.lines"
LINES = FIXTURE.read_text(encoding="utf-8")


def read_lines(text=None, start=0):
    """The parser's state after the fixture's lines (or `text`'s), read as the serve layer reads an engine's log."""
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "engine.log"
        log.write_text(LINES if text is None else text, encoding="utf-8")
        return ckpt_tree_metrics.TreeLog().poll(str(log), start)


class TheEnginesLines(unittest.TestCase):
    """serve/fixtures/ckpt_tree_serve.lines is the engine's: every line of it is one the parser knows, and what the
    parser counts is what the engine's test did."""

    def test_every_line_is_one_the_parser_knows(self):
        st = read_lines()
        self.assertEqual(st["unclaimed"], 0, st["last_unclaimed"])
        self.assertEqual((st["on"], st["log_format"], st["budget_mib"]), (True, ckpt_tree_metrics.KNOWN_FORMAT, 16384))
        self.assertEqual((st["tool_roles"], st["user_roles"]), ([13766], [846]))

    def test_what_the_parser_counts(self):
        st = read_lines()
        self.assertEqual(st["mounts"], {"session_end": 3, "node": 10, "nothing": 20})
        self.assertEqual(st["captures"], {"root": 20, "prompt_end": 23, "generation_end": 18, "stopped": 1})
        self.assertEqual((st["slot_captures"], st["captures_noop"]), (1, 1))
        self.assertEqual((st["mounts_kv"], st["kv_tokens_moved"]), (7, 462))
        self.assertEqual((st["skipped"], st["skipped_by"]), (4, {"budget": 2, "other": 2}))
        self.assertEqual((st["prunes"], st["pruned_nodes"], st["pruned_tokens"]), (2, 3, 236))
        self.assertEqual((st["cleared"], st["tool_turns"]), (14, 12))
        self.assertEqual((st["mount_failures"], st["verifies"], st["differs"], st["stopped_reads"]), (2, 1, 2, 1))
        self.assertEqual((st["vertices"], st["nodes"], st["bytes"]), (5, 4, 0))
        self.assertEqual((st["last_event"], st["last_tokens"]), ("captured", 66))
        self.assertEqual((st["last_op"]["kind"], st["last_op"]["pos"]), ("capture_host", 66))
        self.assertIn("leaves no room", st["last_skipped"])

    def test_the_engines_own_lines(self):
        """The lines generate.cpp writes itself (not the serve module's): the arena at the engine's start, and its figures."""
        own = ("strata serve: ckpt tree: the arena: 16384 MiB reserved on the card's NUMA node, no transparent huge pages\n"
               "strata serve: ckpt tree: the arena: 16000 MiB resident, 11000 MiB in the tree's branches, 700 of 702 segments out of it\n")
        st = read_lines(own)
        self.assertEqual(st["unclaimed"], 0, st["last_unclaimed"])
        self.assertEqual(st["arena"], {"resident_mib": 16000, "live_mib": 11000, "segments": 702, "segment_hits": 700})
        st = read_lines("strata serve: ckpt tree: the arena: 16384 MiB reserved on the card's NUMA node, no transparent huge pages\n")
        self.assertEqual(st["arena"], {"reserved_mib": 16384, "where": "on the card's NUMA node"})
        for where, said in ((" on the engine's own node (the card's was refused)", "on the engine's own node (the card's was refused)"),
                            (", the node not known", "the node not known")):
            st = read_lines("strata serve: ckpt tree: the arena: 16384 MiB reserved%s, no transparent huge pages\n" % where)
            self.assertEqual((st["unclaimed"], st["arena"]["where"]), (0, said))
        for off in ("off: the tree's segments come from the heap", "off (--ckpt-tree-arena none)"):
            st = read_lines("strata serve: ckpt tree: the arena: %s\n" % off)
            self.assertEqual((st["unclaimed"], st["arena"]), (0, {"off": True}))

    def test_a_capture_s_steps(self):
        """A capture's line says what its time was made of.  A line of a format before 4 (the whole time alone) is read
        all the same."""
        st = read_lines("strata serve: ckpt tree: captured the generation end at 70 (K/V of the branch, the state) in 15.5 ms: "
                        "sync 1.5, state 0.6, K/V 12.3; tree: 3 vertices, 3 nodes, 0 MiB\n"
                        "strata serve: ckpt tree: captured the root at 30 (K/V of the branch, the state) in 9.0 ms: sync 0.5, "
                        "state 0.5, K/V 8.0; tree: 1 vertices, 1 nodes, 0 MiB\n"
                        "strata serve: ckpt tree: captured the generation end at 70 (no new K/V (it was there)) in 0.1 ms; "
                        "tree: 3 vertices, 3 nodes, 0 MiB\n")
        self.assertEqual(st["unclaimed"], 0, st["last_unclaimed"])
        c = st["capture_ms"]
        self.assertEqual((c["sum"], c["max"]), (24.6, 15.5))
        self.assertEqual((c["sync"], c["state"], c["kv"]), (2.0, 1.1, 20.3))
        self.assertEqual((st["captures_noop"], st["capture_ms_last"]), (1, 0.1))

    def test_a_single_branch_mount_is_read(self):
        """A mount whose K/V came through one branch reads `from 1 branch` (singular), two or more `from N branches`;
        both must be claimed — a pattern that reads only the plural silently drops the singular mount's K/V counters
        and its timing."""
        st = read_lines("strata serve: ckpt tree: mounted the node at 6687 in 43.2 ms: the K/V of [5468, 6687) "
                        "(the cells agreed to 5470) from 1 branch of the host tree where the cells did not hold it, "
                        "the state with it\n")
        self.assertEqual(st["unclaimed"], 0, st["last_unclaimed"])
        self.assertEqual((st["mounts_kv"], st["kv_tokens_moved"]), (1, 1219))
        self.assertEqual(st["mount_ms_last"], 43.2)

    def test_the_shape_is_carried(self):
        st = read_lines()
        shape = st["structure"]
        self.assertEqual((shape["rate"], shape["tip"], len(shape["nodes"])), (4500.0, 4, 5))
        self.assertEqual(shape["others"], [])                           # the fixture's last dump: no slot holds a conversation
        by_id = {n["id"]: n for n in shape["nodes"]}
        for n in shape["nodes"]:   # a vertex's tokens: its position less its parent's (the tree's own root: 0)
            parent = by_id.get(n["par"])
            self.assertEqual(n["tokens"], n["pos"] - (parent["pos"] if parent else 0))
            self.assertIsInstance(n["idle"], float)
            self.assertEqual(set(n), {"id", "par", "point", "pos", "state", "bytes", "tokens", "idle", "tag"})
            self.assertEqual(n["tag"], 0)                               # no ring in the engine's test: no tag

    def test_the_v2_dump_carries_the_ring_s_tags(self):
        """format 6: a record's 8th field is the state ring's tag the vertex's state holds.  (An engine of format 6
        before 2026-12-14 ended the line with the pool's mirrors, `img n ...`; such a line's records read all the same.)"""
        head = "strata serve: ckpt tree: structure v2 now 1797061922.280 rate 4500.000 "
        rec = " 0 -1 0 30 1 744 0.0 5 1 0 1 46 1 520 0.0 0 2 1 2 70 1 648 0.0 7"
        st = read_lines(head + "tip 2 n 3" + rec + "\n")
        self.assertEqual(st["unclaimed"], 0, st["last_unclaimed"])
        self.assertEqual([(n["id"], n["tag"]) for n in st["structure"]["nodes"]], [(0, 5), (1, 0), (2, 7)])
        st = read_lines(head + "tip 2 n 0\n")                             # an empty tree: the header alone
        self.assertEqual(st["structure"]["nodes"], [])
        st = read_lines(head + "tip 2 n 3" + rec + " img 2 2 700 -1 900\n")   # the pool's line of an older engine
        self.assertEqual([(n["id"], n["tag"]) for n in st["structure"]["nodes"]], [(0, 5), (1, 0), (2, 7)])

    def test_the_slots_tips_ride_along(self):
        """--batch: the structure dump carries the slots' tips between `tip` and `n` (the engine's others_, never
        pruned through); a line without the field — a single session — reads as an empty list."""
        head = "strata serve: ckpt tree: structure v1 now 1796793135.564 rate 4500.000 "
        rec = " 0 -1 0 30 1 744 0.0 1 0 1 46 1 520 0.0 2 1 2 70 1 648 0.0"
        st = read_lines(head + "tip 2 others 0,5 n 3" + rec + "\n")
        self.assertEqual(st["unclaimed"], 0, st["last_unclaimed"])
        self.assertEqual((st["structure"]["tip"], st["structure"]["others"]), (2, [0, 5]))
        st = read_lines(head + "tip 2 n 3" + rec + "\n")
        self.assertEqual((st["unclaimed"], st["structure"]["others"]), (0, []))
        rec2 = " 0 -1 0 30 1 744 0.0 5 1 0 1 46 1 520 0.0 0 2 1 2 70 1 648 0.0 7"
        st = read_lines("strata serve: ckpt tree: structure v2 now 1797061922.280 rate 4500.000 tip 2 others 0,5 n 3" +
                        rec2 + "\n")                               # v2 says the same, with the tags
        self.assertEqual((st["structure"]["tip"], st["structure"]["others"]), (2, [0, 5]))

    def test_what_is_new_is_read_once_and_another_start_begins_again(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            lines = LINES.splitlines(keepends=True)
            log.write_text("".join(lines[:100]), encoding="utf-8")
            tree = ckpt_tree_metrics.TreeLog()
            first = tree.poll(str(log), 0)
            self.assertEqual(first["unclaimed"], 0)
            self.assertGreater(first["captures"]["root"], 0)
            self.assertEqual(tree.poll(str(log), 0), first)                 # nothing new: nothing counted twice
            with log.open("a", encoding="utf-8") as f:
                f.write("".join(lines[100:100 + 40]))                       # (cut inside a line: the rest waits for its end)
            half = tree.poll(str(log), 0)
            self.assertEqual(half["unclaimed"], 0)
            with log.open("a", encoding="utf-8") as f:
                f.write("".join(lines[100 + 40:]))
            whole = tree.poll(str(log), 0)
            self.assertEqual({k: v for k, v in whole.items() if k != "last_at"},
                             {k: v for k, v in read_lines().items() if k != "last_at"})
            again = tree.poll(str(log), whole["structure"]["at"])           # another run of the engine: its tree starts empty
            self.assertEqual((again["on"], again["captures"]["root"]), (True, 20))
            self.assertEqual(tree.poll("", 0), again)                       # no log: the state stays

    def test_a_line_the_parser_does_not_know_is_counted(self):
        st = read_lines(LINES + "strata serve: ckpt tree: the thing a newer engine does (7 things)\n"
                        "strata serve: ckpt tree (slot 1): and another, from a slot\n")
        self.assertEqual((st["unclaimed"], st["last_unclaimed"]), (2, "and another, from a slot"))
        self.assertEqual(st["captures"]["root"], 20)                        # the lines around them are read all the same

    def test_a_startup_line_of_the_pool_s_days_still_starts_a_run(self):
        """An engine of format 6 before 2026-12-14 said `images N MiB` in its startup line; a log of it is read."""
        st = read_lines("strata serve: ckpt tree: on, tree 16384 MiB, images 4480 MiB, state ring 6 slots (--ckpt 16384:4480:6); "
                        "log format 6; a tool result is a round of tool or user turns with a tool turn in it (the tokenizer's ids 13766 and 846); "
                        "the chain of checkpoints and the parked conversations are off\n")
        self.assertEqual((st["on"], st["budget_mib"], st["ring_slots"], st["spec"], st["unclaimed"]), (True, 16384, 6, "16384:4480:6", 0))
        st = read_lines(LINES)                                             # (and the fixture's: no images said)
        self.assertEqual((st["ring_slots"], st["spec"]), (6, "16384:6"))

    def test_an_engine_with_a_newer_format_is_said_so_once(self):
        newer = LINES.replace("log format %d" % ckpt_tree_metrics.KNOWN_FORMAT, "log format 9")   # (the fixture has two startup lines)
        self.assertNotEqual(newer, LINES)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):                               # the note goes to the server's output
            st = read_lines(newer)
        self.assertEqual((st["on"], st["log_format"], st["budget_mib"]), (True, 9, 16384))
        self.assertEqual(out.getvalue().count("log format 9"), 1)
        self.assertIn("this reader knows %d" % ckpt_tree_metrics.KNOWN_FORMAT, out.getvalue())


class TheSeamLog(unittest.TestCase):
    """SeamLog: a request that leaves the reply it follows inside that reply is written down - positions and counts."""

    class Tok:
        """A tokenizer's two faces: what a token is as text, and the one token a control string is."""
        def token_bytes(self, i):
            return ("t%d|" % i).encode()

        def encode(self, s, parse_special=True):
            return [len(s)]

    @staticmethod
    def request(seam, ids, generated, finish="stop"):
        seam.begin(ids, "engine.log")
        for t in generated:
            seam.token(t)
        seam.end(finish)

    def test_a_seam_is_a_line_without_the_conversation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "seam.log"
            seam = ckpt_tree_metrics.SeamLog(str(path))
            seam.attach(self.Tok())
            self.request(seam, list(range(1, 11)), [11, 12, 13])            # prompt of ten, a reply of three
            self.request(seam, list(range(1, 11)) + [11, 12, 5, 6], [7, 8])   # the history took the reply's first two, then wrote on
            self.request(seam, list(range(1, 11)) + [11, 12, 13, 20], [21])   # a request that goes on from the reply: no seam
            self.assertFalse(seam.off)
            text = path.read_text(encoding="utf-8")
        self.assertEqual(len(text.splitlines()), 1)
        self.assertRegex(text, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d seam engine\.log: a request of 14 tokens leaves the reply it follows "
                                r"\(prompt 10, 3 generated, finish stop\) at its 2nd generated token: the texts agree for 1 bytes past it "
                                r"\(64-token windows, 4 vs 6 bytes\); in the reasoning; 2 tokens follow\n$")   # `t` of t13| and t5|

    def test_the_permissions_of_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "seam.log"
            seam = ckpt_tree_metrics.SeamLog(str(path))
            seam.attach(self.Tok())
            self.request(seam, [1, 2, 3], [4, 5, 6])
            self.request(seam, [1, 2, 3, 4, 9], [5])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_a_failed_diagnosis_turns_itself_off(self):
        class Broken(self.Tok):
            def token_bytes(self, i):
                raise ValueError("no such token")

        with tempfile.TemporaryDirectory() as d:
            seam = ckpt_tree_metrics.SeamLog(str(Path(d) / "seam.log"))
            seam.attach(Broken())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.request(seam, [1, 2, 3], [4, 5, 6])
                self.request(seam, [1, 2, 3, 4, 9], [5])                  # a seam: the broken tokenizer fails on it
                self.assertTrue(seam.off)
                self.request(seam, [1, 2, 3, 4, 9], [5])                  # off: the request is not touched
            self.assertIn("the seam log is off after ValueError", out.getvalue())

    def test_where_the_log_is(self):
        with mock.patch.dict(os.environ, {"STRATA_CKPT_SEAM_LOG": "/elsewhere/seam.log"}):
            self.assertEqual(ckpt_tree_metrics.seam_path(), "/elsewhere/seam.log")
        env = {k: v for k, v in os.environ.items() if k != "STRATA_CKPT_SEAM_LOG"}
        env["XDG_STATE_HOME"] = "/state"
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(ckpt_tree_metrics.seam_path(), os.path.join("/state", "strata", "ckpt-seam.log"))


class TheEngineGenerator(unittest.TestCase):
    """StrataEngine.generate, with the seam log hung on it, is the engine's generator to its consumer.  A consumer that
    stops early closes it: the engine is stopped (STOP, the drain to its DONE), and what the engine's own end of the
    request raises goes on to the consumer - EngineSilent when the engine never acknowledges the STOP (#481; the serve
    layer ends the request as an error by it).  The request's prompt and tokens reach the seam log, and its record is
    taken once the engine has said how the request ended."""

    @staticmethod
    def bare(silence=0.3):
        """An engine without a process, as serve/test_server.py's SilentEngine.bare makes one."""
        import queue
        from serve.server import StrataEngine
        engine = StrataEngine.__new__(StrataEngine)
        engine.proc = mock.Mock()
        engine.proc.stdin = io.StringIO()
        engine.proc.poll.return_value = None
        engine.lines, engine.can_stop, engine.max_context = queue.Queue(), True, 4096
        engine.silence_s, engine.log_path = silence, None
        return engine

    def setUp(self):
        from serve import server
        self.seam = server.ckpt_tree_seam
        self.kept = (self.seam.tok, list(self.seam.recent), self.seam.off, self.seam.cur, self.seam.path)
        self.seam.tok, self.seam.cur, self.seam.off = TheSeamLog.Tok(), None, False
        self.seam.recent.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.seam.path = os.path.join(self.tmp.name, "seam.log")

    def tearDown(self):
        self.tmp.cleanup()
        self.seam.tok, recent, self.seam.off, self.seam.cur, self.seam.path = self.kept
        self.seam.recent.clear()
        self.seam.recent.extend(recent)

    def test_a_stop_the_engine_never_acknowledges_is_raised_to_the_consumer(self):
        import threading
        from serve.server import EngineSilent
        engine = self.bare()
        engine.lines.put("T 5")
        gen = engine.generate([1], 10, {}, threading.Event())
        self.assertEqual(next(gen), 5)
        with self.assertRaises(EngineSilent):
            gen.close()                                   # the consumer stopped: STOP, then the drain - nothing answers it
        self.assertIn("STOP", engine.proc.stdin.getvalue())
        engine.proc.kill.assert_called_once()
        self.assertFalse(engine.alive())                  # the next request restarts it

    def test_the_prompt_the_tokens_and_the_finish_reach_the_seam_log(self):
        import threading
        engine = self.bare()
        for line in ("T 5", "T 6", "DONE 2 3 1.0 1.0 stop"):   # the tokens, and the DONE the drain after a STOP reads
            engine.lines.put(line)
        gen = engine.generate([1, 2, 3], 10, {}, threading.Event())
        self.assertEqual([next(gen), next(gen)], [5, 6])
        self.assertEqual(list(self.seam.recent), [])      # not over yet: no record
        gen.close()                                       # the consumer stopped at the second token
        self.assertIn("STOP", engine.proc.stdin.getvalue())
        rec = self.seam.recent[-1]
        self.assertEqual((len(rec["prompt"]) >> 2, (len(rec["seq"]) - len(rec["prompt"])) >> 2, rec["finish"]), (3, 2, "stop"))
        # the next request leaves that reply inside it: one line, with the finish the engine gave
        engine2 = self.bare()
        for line in ("T 7", "DONE 1 5 1.0 1.0 stop"):
            engine2.lines.put(line)
        gen2 = engine2.generate([1, 2, 3, 5, 9], 10, {}, threading.Event())
        self.assertEqual(next(gen2), 7)
        gen2.close()
        text = Path(self.seam.path).read_text(encoding="utf-8")
        self.assertEqual(len(text.splitlines()), 1)
        self.assertRegex(text, r"seam : a request of 5 tokens leaves the reply it follows \(prompt 3, 2 generated, finish stop\) "
                                r"at its 1st generated token: the texts agree for 1 bytes past it")   # `t` of t6| and t9|

    def test_a_request_the_dead_engine_never_got_leaves_no_record(self):
        import threading
        from serve.server import EngineDied
        engine = self.bare()
        engine.ended = True
        gen = engine.generate([1, 2, 3], 10, {}, threading.Event())
        with self.assertRaises(EngineDied):
            next(gen)
        self.assertEqual(list(self.seam.recent), [])
        self.assertIsNone(self.seam.cur)                  # the next request does not continue this one's


class OnTheServeLayer(unittest.TestCase):
    """The fork's serve/server.py hangs the tree on itself (ckpt_tree_metrics.install): /metrics' conversation_cache has
    the tree, the card's and the metrics' own fields carry its counts, and the Prometheus text ends with its metrics."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        engine.info = {"conversation_cache_mib": 16384, "conversation_cache_slots": 4}
        engine.log_path, engine.log_start = str(FIXTURE), 0
        cls.svc = Service(engine, tok, ChatTemplate(HERE / "chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            self.assertEqual(r.status, 200)
            return r.read()

    def test_metrics_has_the_tree_and_the_card_s_fields_its_counts(self):
        cc = json.loads(self.get("/metrics"))["conversation_cache"]
        tree = cc["tree"]
        self.assertEqual((tree["on"], tree["unclaimed"], cc["enabled"], cc["budget_mib"]), (True, 0, True, 16384))
        self.assertEqual(cc["parks"], sum(tree["captures"].values()) - tree["captures_noop"])
        self.assertEqual((cc["restores"], cc["evictions"]), (tree["mounts"]["node"], tree["pruned_nodes"]))
        self.assertEqual((cc["refused_total"], cc["last_refused"]), (tree["skipped"], tree["skipped_last"]))
        self.assertEqual((cc["last_event"], cc["last_tokens"]), ("parked", tree["last_tokens"]))
        self.assertEqual(tree["structure"]["tip"], 4)

    def test_prometheus_ends_with_the_trees_metrics(self):
        text = self.get("/metrics/prometheus").decode("utf-8")
        self.assertIn("# TYPE strata:ckpt_tree_on gauge\nstrata:ckpt_tree_on 1\n", text)
        self.assertIn("strata:ckpt_tree_log_format %d\n" % ckpt_tree_metrics.KNOWN_FORMAT, text)
        self.assertIn('strata:ckpt_tree_captures_total{point="root"} 20\n', text)
        self.assertIn('strata:ckpt_tree_mounts_total{kind="node"} 10\n', text)
        self.assertIn("strata:ckpt_tree_slot_captures_total 1\n", text)
        self.assertIn("strata:ckpt_tree_ring_slots 6\n", text)
        self.assertNotIn("ckpt_tree_images", text)                              # the pool went: nothing of it is exported
        self.assertIn("strata:ckpt_tree_budget_bytes 17179869184\n", text)
        self.assertIn("--ckpt HOST:RING", text)

    def test_the_tree_off_the_page_is_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            tok = ByteTokenizer()
            engine = MockEngine(tok, "Hello.", max_context=4096)
            engine.info = {"conversation_cache_mib": 8192, "conversation_cache_slots": 4}
            engine.log_path, engine.log_start = str(Path(d) / "engine.log"), 0
            Path(engine.log_path).write_text("strata serve: conversation cache: parked 4000 tokens; parked=1 bytes=104857600\n",
                                             encoding="utf-8")
            svc = Service(engine, tok, ChatTemplate(HERE / "chat_template.jinja"))
            httpd = serve(svc, port=0)
            try:
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                    cc = json.loads(r.read())["conversation_cache"]
                self.assertEqual((cc["tree"]["on"], cc["parked"], cc["parks"], cc["last_event"]), (False, 1, 1, "parked"))
                self.assertNotIn("ignored", cc["tree"])
                with urllib.request.urlopen(base + "/metrics/prometheus", timeout=10) as r:
                    text = r.read().decode("utf-8")
            finally:
                httpd.shutdown()
                httpd.server_close()
        self.assertIn("strata:ckpt_tree_on 0\n", text)
        self.assertNotIn("strata:ckpt_tree_budget_bytes", text)
        self.assertIn("strata:conversation_cache_parks_total 1\n", text)

    def test_the_card_is_served(self):
        self.assertEqual(self.get("/web/ckpt-tree.js"), (WEB / "ckpt-tree.js").read_bytes())


class InstalledOnce(unittest.TestCase):
    def test_a_second_install_changes_nothing(self):
        import serve.server as server
        self.assertTrue(server.ckpt_tree_installed)
        poll, prometheus, generate = server.ConvCacheLog.poll, server.Service.prometheus, server.StrataEngine.generate
        ckpt_tree_metrics.install(server)
        self.assertIs(server.ConvCacheLog.poll, poll)
        self.assertIs(server.Service.prometheus, prometheus)
        self.assertIs(server.StrataEngine.generate, generate)
        self.assertIsInstance(ConvCacheLog().tree_log, ckpt_tree_metrics.TreeLog)


class ThePageHooks(unittest.TestCase):
    def test_the_page_loads_the_card_before_the_app_and_the_app_hands_over(self):
        html = (WEB / "index.html").read_text(encoding="utf-8")
        app = (WEB / "app.js").read_text(encoding="utf-8")
        card = (WEB / "ckpt-tree.js").read_text(encoding="utf-8")
        self.assertRegex(html, r'<script src="web/ckpt-tree\.js"></script>\n<script src="web/app\.js"></script>')
        self.assertIn("function renderConvCache(c, reqs) {", app)
        self.assertEqual(app.count("renderConvCache(m.conversation_cache, m.requests);"), 1)
        self.assertEqual(app.count("if (c.tree && c.tree.on) { renderTreeCache(c, c.tree, reqs); return; }"), 1)
        self.assertIn("function renderTreeCache(c, t, reqs) {", card)
        self.assertNotIn("function renderTreeCache", app)                   # the card is its own file, not a block in the app
        self.assertTrue(card.startswith("//"))                                # (a comment says what it is before "use strict")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class TheCardInNode(unittest.TestCase):
    def test_the_card_on_the_engines_lines(self):
        # the serve layer's view of the tree for the card: what /metrics' conversation_cache is for an engine whose log is
        # the fixture's, with three requests - a cold one between two that reused part of their prompt
        hist = [{"reused": 900, "prompt_tokens": 1000}, {"reused": 0, "prompt_tokens": 1000}, {"reused": 1000, "prompt_tokens": 1000}]
        totals = {"reused": 6200000, "prompt_tokens": 9800000}
        parked = ConvCacheLog().poll(str(FIXTURE), 0)
        view = conversation_cache_view({"conversation_cache_mib": 16384, "conversation_cache_slots": 4}, hist, totals, parked)
        self.assertTrue(view["tree"]["on"])
        with tempfile.TemporaryDirectory() as d:
            state = Path(d) / "state.json"
            state.write_text(json.dumps({"view": view, "requests": [
                {"time": 1, "prompt_tokens": 1000, "reused": 900}, {"time": 2, "prompt_tokens": 1000, "reused": 0},
                {"time": 3, "prompt_tokens": 1000, "reused": 1000}]}), encoding="utf-8")
            r = subprocess.run([shutil.which("node"), str(HERE / "test_web_ckpt_tree.js"), str(WEB), str(state)],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout.strip().splitlines()[-1], r"^test_web_ckpt_tree: \d+ checks, 0 failures$")


if __name__ == "__main__":
    unittest.main()

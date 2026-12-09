#!/usr/bin/env python3
"""The checkpoint tree's regression (docs/CKPT_TREE.md): scenarios of real traffic against an instance of the fork's engine
started by engine/tests/ckpt_tree/instance.sh, each request's lines in the engine log checked for what the tree did.

What two runs may be held to (the known property of the engine, "the same history"): only two paths whose history of
chunks is the same can be asked to be bit for bit the same - who computed the few cells of K/V below the mount is part of
that history.  So a cold read is not the reference here; the former answer to the same prompt is, and only where the two
come from the same place:
  * a resend and the first answer: the first answer read the tail in the same chunks as the resend does (both stop four
    tokens before the prompt's end and read the last four), and the K/V below the mount is the very one the tree holds
    (it was taken from that run);
  * a resend and a resend again: two mounts of one node, from the same place: they must be the same, token for token.
The cells kept from the request before change where a run comes from quietly: the K/V below the mount stays in the device,
and whoever computed it last is whose it is.

The template the instance really uses (the Qwen4-compatible one of the tokenizer pack, not the Unsloth-style
serve/chat_template.jinja of the terminal):
  * the system block = `<|im_start|>system\\nReasoning effort is set to <effort>.` [+ the tools] `<|im_end|>\\n`; the
    client's system message is the system turn after it;
  * the generation head = `<|im_start|>assistant\\n<think>` (thinking off: `</think>` follows) -> the prompt's length less
    four is a turn boundary;
  * an assistant turn of the history = `<|im_start|>assistant\\<think>` + reasoning|trim + `</think>` + content|trim +
    tool_calls + `<|im_end|>\\n`: an answer that ended with content is written back as the exact continuation of the
    turn's generation;
  * the serve layer: an assistant message with no content does not carry its reasoning_content into the template - an
    answer cut off by max_tokens inside its reasoning cannot mount the resident sequence's end, only a node before it;
  * a tool result is a turn of its own, `<|im_start|>tool\\n...\\n<|im_end|>\\n` (the role token 13766); there is no
    <tool_response> token.

The scenarios: S1 a cold read, three captures -> S2 a follow-up from the user -> S3 another conversation, and back -> S4
mounts from the prompt's end and from a generation's end -> S5 a message edited, the last turn's generation dropped -> S6
cancels (in the decode, keeping or dropping the half of the output, a regenerate) -> S7 a cancel in the prefill and a
move back of tens of thousands of tokens -> S8 a tool result turn -> S9 new conversations sharing the root -> S10 the two
chains of xhigh and low.

Two configurations (make_configs.py), one run each (regress_all.sh): the regular one (the drafter on, as a deployment has
it) with --verify, and the exact one (plain decode, the shape of every window fixed) with --strict --verify, where the
strict comparison of two runs from the same place is judged.

usage: tree_regress.py [--only s1,s3] [--max-tokens 160] [--long-tokens 2000] [--port 18435] [--elog PATH] [--model NAME]
                       [--strict] [--verify]
The instance's engine log is --elog (or $CKPT_TREE_ELOG: instance.sh prints it); the model is asked of /v1/models unless
--model says."""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tree_regress_shared as S  # noqa: E402


class T(object):
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))
        print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  -- " + str(detail)) if detail else ""), flush=True)
        return bool(ok)

    def info(self, name, detail=""):
        print("  [INFO] %s%s" % (name, ("  -- " + str(detail)) if detail else ""), flush=True)

    def summary(self):
        bad = [r for r in self.rows if not r[1]]
        print("\n==== %d checks, %d failures ====" % (len(self.rows), len(bad)), flush=True)
        for name, _, detail in bad:
            print("  FAIL %s -- %s" % (name, detail))
        return len(bad) == 0


def at(lines, kind):
    """The position of a capture (the root / the prompt end / the generation end / a stopped request); None when there is none."""
    return S.num(S.first(lines, "captured " + kind + " at"), r" at (\d+)")


def asked_model():
    """What the instance names its model (/v1/models)."""
    try:
        with urllib.request.urlopen(S.BASE + "/v1/models", timeout=10) as r:
            data = json.load(r).get("data") or []
        if data:
            return data[0].get("id") or ""
    except Exception:  # noqa: BLE001 - the caller falls back
        pass
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="only these scenarios, comma separated (s1,s3)")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--long-tokens", type=int, default=2000, help="the cap for an answer that ends by itself (in the reasoning mode: hundreds to thousands of tokens)")
    ap.add_argument("--port", type=int, default=18435)
    ap.add_argument("--elog", default=os.environ.get("CKPT_TREE_ELOG", ""), help="the instance's engine log")
    ap.add_argument("--model", default=os.environ.get("CKPT_TREE_MODEL", ""), help="the model's name in a request (default: what /v1/models says)")
    ap.add_argument("--strict", action="store_true",
                    help="the strict comparison of two runs from the same place is judged.  Only means something in the exact "
                         "configuration (plain decode, the windows' shape fixed: the xtest config): with the MTP drafter the "
                         "verifier's result depends on how its window is made up, and that depends on the process's history, so "
                         "two runs from the same place need not be the same - there it is written down only")
    ap.add_argument("--verify", action="store_true",
                    help="the instance runs with STRATA_CKPT_TREE_VERIFY=1: every mount must be followed by its read-back "
                         "(a verified line), a DIFFERS line is a FAIL")
    a = ap.parse_args()
    S.BASE = "http://127.0.0.1:%d" % a.port
    S.MODEL = a.model or asked_model() or "qwen4-35b-a3b"
    if not a.elog:
        ap.error("--elog: the instance's engine log (or CKPT_TREE_ELOG)")
    only = set(x.strip() for x in a.only.split(",") if x.strip())
    mt, mt_long = a.max_tokens, a.long_tokens
    log = S.Log(a.elog)
    t = T()
    g = {}
    print("instance %s, model %s, engine log %s" % (S.BASE, S.MODEL, a.elog), flush=True)

    def want(name):
        return not only or name in only

    def ask(name, messages, **kw):
        """One request; its summary and its tree lines are printed.  -> (the Reply, whether it was cancelled)"""
        log.take()
        t0 = time.time()
        d, cancelled = S.chat(messages, **kw)
        waited = log.wait_sealed(30.0) if cancelled else None
        lines, seals, other = log.take()
        rep = S.Reply(d, lines)
        tail = "" if not cancelled else ("  (cancelled)" + ("; the engine sealed it %.1f s later" % waited if waited is not None else "; no sealing line came"))
        print("\n>> %s: %s%s  [%.1fs]" % (name, rep.brief(), tail, time.time() - t0), flush=True)
        S.show(lines)
        for l in other:
            print("     # " + l[:220])
        if a.verify:
            # STRATA_CKPT_TREE_VERIFY=1: after a mount the engine reads the state and the K/V it wrote into the device
            # back and compares them with the tree's, byte for byte (a verified line); a difference is a DIFFERS line
            # and the process ends.  Whether a restore is exact is judged by that, not by the text (the known property)
            mounted, verified = len(S.find(lines, "mounted the node at")), len(S.find(lines, "verified the node at"))
            differs = S.find(lines, "DIFFERS from the tree")
            t.check("%s: every mount was read back: the running state and the K/V in the device equal the tree's, byte for byte" % name,
                    not differs and mounted == verified, "mounted=%d verified=%d %s" % (mounted, verified, differs[:1]))
        return rep, cancelled

    def same(name, rep, ref):
        d = S.first_diff(rep.text(), ref.text())
        if a.strict or d < 0:
            return t.check(name, d < 0, "the first difference is at character %s (lengths %d vs %d)" % (d, len(ref.text()), len(rep.text())))
        t.info(name + " (written down only in the regular configuration)",
               "different from character %d (lengths %d vs %d: the verifier's window was made up differently)" % (d, len(ref.text()), len(rep.text())))
        return d < 0

    def both(rep):
        return S.mount(rep.tree), S.mounted(rep.tree)

    # ---- S1 a cold read: the root, the prompt's end, the generation's end --------------------------------
    if want("s1"):
        u1 = S.user("用三句话说明：为什么键值缓存会随上下文长度线性增长？")
        hist_X = [{"role": "system", "content": S.SYS}, u1]
        rep1, _ = ask("S1 a cold read", hist_X, tools=S.TOOLS)
        m, _ = both(rep1)
        n1 = rep1.usage.get("prompt_tokens") or 0
        out1 = rep1.usage.get("completion_tokens") or 0
        root, tail, gen = at(rep1.tree, "the root"), at(rep1.tree, "the prompt end"), at(rep1.tree, "the generation end")
        t.check("S1 read from token 0", bool(m) and m["kind"] == "nothing" and m["reused"] == 0, str(m))
        t.check("S1 the root is taken: the system block's end, not before the 2048", root is not None and int(root) >= 2048, "root=%s" % (root,))
        t.check("S1 the prompt's end is taken (the prompt's length less four)", tail is not None and int(tail) == n1 - 4, "tail=%s prompt=%s" % (tail, n1))
        t.check("S1 the generation's end is taken (the prompt and the tokens generated; the last sampled token has no K/V yet and is not counted)",
                gen is not None and int(gen) == n1 + out1 - 1, "gen=%s prompt+out-1=%s" % (gen, n1 + out1 - 1))
        t.check("S1 no capture was skipped", not S.find(rep1.tree, r"is skipped"), str(S.find(rep1.tree, r"is skipped")[:1]))
        g.update(hist_X=hist_X, root=root, X=rep1)

    # ---- S2 a follow-up from the user: continued from the resident sequence, the turn before's prompt-end node cleared ----
    if want("s2") and "hist_X" in g:
        u2 = S.user("再把上面三点各举一个数字例子。")
        hist_Y = g["hist_X"] + [g["X"].as_message(), u2]
        rep2, _ = ask("S2 a follow-up from the user", hist_Y, tools=S.TOOLS)
        m, _ = both(rep2)
        gen_x = at(g["X"].tree, "the generation end")
        # The reply written back into the history is token for token what was generated: the prompt has the resident
        # sequence as its prefix and continues at its end (nothing moved).  The serve layer sets the whitespace at the
        # reasoning/content boundary as the template has it; where that whitespace differs from the generated one, the node
        # of the generation's end that matches the prompt token for token is mounted (the K/V comes back from the tree)
        t.check("S2 continues at the last turn's generation end: the resident sequence's end when the reply written back is what was generated (nothing moved)",
                bool(m) and m["kind"] in ("session", "node") and m["reused"] == int(gen_x), str(m))
        if m and m["kind"] == "node":
            t.info("S2 where it mounted", "the node of the generation end (the whitespace at the reasoning/content boundary of the last turn's generation differed from the template's, and the template's came back when it was written)")
        t.check("S2 the turn before's prompt-end node is cleared (plain, not where the request mounted)", bool(m) and m["cleared"] == 1, str(m))
        # (what its becoming a boundary comes to on the machine = the next request mounts from it (the check above), and this
        # arrival cleared that one plain node of the prompt's end and no other (cleared == 1))
        g.update(hist_Y=hist_Y, Y=rep2, tail_Y=at(rep2.tree, "the prompt end"))

    # ---- S3 another conversation B, and back to A ------------------------------------------------------------------
    if want("s3") and "hist_Y" in g:
        msgs_B = [{"role": "system", "content": S.SYS}, S.user("你好，请用一句话介绍你自己，不要展开。")]
        repB, _ = ask("S3a over to the new conversation B (only the system block shared with A)", msgs_B, tools=S.TOOLS)
        m, mi = both(repB)
        t.check("S3a the root is mounted", bool(m) and m["kind"] == "node" and m["reused"] == int(g["root"]), str(m))
        t.check("S3a only the state goes over: the common prefix covers the mount, no K/V is moved", bool(mi) and mi["kv_from"] is None, str(mi))
        t.check("S3a mounted at the root: no node above it to clear", bool(m) and m["cleared"] == 0, str(m))
        t.check("S3a 2048 or more reused", repB.reused() >= 2048, "cache_n=%s" % repB.reused())
        g["msgs_B"] = msgs_B
        repb, _ = ask("S3b back to A: S2's prompt sent again", g["hist_Y"], tools=S.TOOLS)
        m, mi = both(repb)
        t.check("S3b the node of the last turn's prompt end is mounted (the prompt's length less four)",
                bool(m) and m["kind"] == "node" and m["reused"] == int(g["tail_Y"]), str(m))
        t.check("S3b the K/V beyond the common prefix comes back from the host tree (from the page of the agreement to the mount)",
                bool(mi) and mi["kv_from"] is not None and mi["kv_from"] % 4 == 0 and mi["kv_from"] <= m["agree"] < mi["kv_to"] == m["reused"],
                str(mi))
        # The first answer against the resend: S3a's request, mounted at the root, read the three cells [2199, 2202) itself
        # (a small chunk: measured the same as S1's cold read); that is not promised by construction (a big chunk, as in
        # the prefill, is not the same), so it is written down, not judged
        t.info("S3b against S2 (the first answer)", "the same" if S.first_diff(repb.text(), g["Y"].text()) < 0 else
               "different from character %d (the K/V cells kept came from another read)" % S.first_diff(repb.text(), g["Y"].text()))
        ask("S3c over to B", msgs_B, tools=S.TOOLS)
        repb2, _ = ask("S3d back to A again: the same prompt sent again", g["hist_Y"], tools=S.TOOLS)
        m, _ = both(repb2)
        t.check("S3d the same node of the prompt's end is mounted", bool(m) and m["kind"] == "node" and m["reused"] == int(g["tail_Y"]), str(m))
        same("S3d the output is the same as S3b's, token for token (two mounts of one node: the same place, they must be bit for bit the same)",
             repb2, repb)

    # ---- S4 mounts from the prompt's end and from a generation's end ------------------------------------------------
    if want("s4") and "hist_Y" in g:
        u3 = S.user("用一句话说明：键值缓存里缓存的到底是什么？")
        hist_Z = g["hist_Y"] + [g["Y"].as_message(), u3]
        repZ, _ = ask("S4a a third turn", hist_Z, tools=S.TOOLS, max_tokens=mt_long)
        # In the plain-decode configuration the answer to this ends with a tool call (no content); the serve layer writes
        # that back as the generation's sequence too
        t.check("S4a the answer ends by itself (with content or with a tool call: the serve layer writes both back as the sequence generated)",
                repZ.finish in ("stop", "tool_calls"), repZ.brief())
        z_tail = at(repZ.tree, "the prompt end")
        ask("S4b over to B", g["msgs_B"], tools=S.TOOLS)
        repZ2, _ = ask("S4c back to A: the third turn's prompt sent again", hist_Z, tools=S.TOOLS, max_tokens=mt_long)
        m, mi = both(repZ2)
        t.check("S4c the third turn's prompt-end node is mounted", bool(m) and m["kind"] == "node" and m["reused"] == int(z_tail), str(m))
        t.check("S4c the K/V was moved back", bool(mi) and mi["kv_from"] is not None, str(mi))
        same("S4c the output is the same as S4a's, token for token", repZ2, repZ)
        z_gen = at(repZ2.tree, "the generation end")
        # The turn goes on from the answer the engine holds: the last one given to this prompt (S4c's - a client that
        # generates a turn again keeps the new answer).  With a drafter the two answers differ, and the first answer's
        # node is gone by then: it was cleared under the prompt's end when S4c arrived (docs/CKPT_TREE.md, 4)
        u4 = S.user("再补一句：它为什么能被复用？")
        hist_W = hist_Z + [repZ2.as_message(), u4]
        repW, _ = ask("S4d a fourth turn", hist_W, tools=S.TOOLS, max_tokens=mt_long)
        m, _ = both(repW)
        # As S2: the reply written back as generated -> the resident sequence's end; the whitespace at the reasoning/content
        # boundary set by the template -> the prompt branches from the last turn's generation there, and the node mounted is
        # the generation end of the sequence that matches the prompt token for token (not before the third turn's
        # generation end), the K/V comes back from the tree
        t.check("S4d mounted no earlier than the third turn's generation end (the resident sequence's end, or the node of a generation end that matches the prompt token for token)",
                bool(m) and m["kind"] in ("session", "node") and m["reused"] >= int(z_gen), str(m))
        t.info("S4d where it mounted", "the resident sequence's end (nothing moved)" if m and m["kind"] == "session" else
               "the node of a generation end at %s: the common prefix with the resident sequence goes to %s (the whitespace at the reasoning/content boundary of the generation differed from the template's, and the template's came back when it was written)" % (
                   m and m["reused"], m and m["agree"]))
        ask("S4e over to B", g["msgs_B"], tools=S.TOOLS)
        repW2, _ = ask("S4f back to A: the fourth turn's prompt sent again", hist_W, tools=S.TOOLS, max_tokens=mt_long)
        m, mi = both(repW2)
        # The fourth turn's prompt lengthened the third's path (through its generation end) and left a prompt-end node of
        # its own: the deepest node that matches is that one (mounting the last turn's generation end is what a resend of an
        # edited message does, S5a)
        t.check("S4f the fourth turn's own prompt-end node is mounted (on the same path, after the third turn's generation end)",
                bool(m) and m["kind"] == "node" and m["reused"] == repW.usage.get("prompt_tokens") - 4 and m["reused"] > int(z_gen),
                "mounted=%s third turn's generation end=%s" % (m and m["reused"], z_gen))
        t.check("S4f the K/V was moved back", bool(mi) and mi["kv_from"] is not None, str(mi))
        same("S4f the output is the same as S4d's, token for token", repW2, repW)
        g.update(hist_Z=hist_Z, Z=repZ2, z_gen=z_gen)

    # ---- S5 a message edited: the last one -> the last generation end (a boundary); an earlier one -> the root ------------
    if want("s5") and "hist_Z" in g:
        msgs = g["hist_Z"] + [g["Z"].as_message(), S.user("换个说法：注意力和缓存是什么关系？")]
        repE, _ = ask("S5a the last user message edited", msgs, tools=S.TOOLS, max_tokens=mt_long)
        m, mi = both(repE)
        t.check("S5a the last turn's generation end is mounted (the boundary the edit sits at)", bool(m) and m["kind"] == "node" and m["reused"] == int(g["z_gen"]),
                str(m))
        t.check("S5a only the state goes over, the new message is read", bool(mi) and mi["kv_from"] is None, str(mi))
        u1e = S.user("用三句话说明：为什么混合专家模型的显存需求不随激活参数线性增长？")
        msgs2 = [{"role": "system", "content": S.SYS}, u1e, g["X"].as_message(), S.user("把刚才的例子换成数据库的例子。")]
        repE2, _ = ask("S5b the first user message edited", msgs2, tools=S.TOOLS)
        m, mi = both(repE2)
        t.check("S5b the root is mounted (everything after the first message changed)", bool(m) and m["kind"] == "node" and m["reused"] == int(g["root"]), str(m))
        t.check("S5b only the state goes over", bool(mi) and mi["kv_from"] is None, str(mi))

        # ---- "the next turn drops the last turn's generation": a new message sent without the last answer (S6f is the
        # variant of it with a cancel).  The last turn's (S5b's) answer is dropped and the prompt turns at its prompt-end
        # node towards a new user turn: that node is mounted.  What is appended starts with <|im_start|>, the resident
        # sequence's common prefix covers the mount: only the state goes over, the new message is read.  A prompt-end node
        # never becomes a boundary; the boundary is this turn's own generation end
        msgs3 = msgs2 + [S.user("再举一个生活中的例子。")]
        repD, _ = ask("S5c the next turn drops the last turn's generation and appends a message", msgs3, tools=S.TOOLS, max_tokens=mt_long)
        m, mi = both(repD)
        t.check("S5c the last turn's (S5b's) prompt-end node is mounted (the prompt's length less four)",
                bool(m) and m["kind"] == "node" and m["reused"] == int(at(repE2.tree, "the prompt end")), str(m))
        t.check("S5c only the state goes over, the new message is read", bool(mi) and mi["kv_from"] is None, str(mi))
        # (a prompt end never is a boundary: what that comes to = the next turn mounts that node (the check above), not a
        # deeper generation end)
        t.check("S5c there is an answer", len(repD.content) + len(repD.reasoning) > 0, repD.brief())

    # ---- S6 cancels (a conversation without tools; a cancel in the decode = a capture at the generation's end) -----------
    if want("s6"):
        QS = {"role": "system", "content": S.SYS}
        msgs_a = [QS, S.user("用三句话说明：为什么混合专家模型的推理速度比同样参数量的稠密模型快？")]
        repa, _ = ask("S6a a whole turn", msgs_a, max_tokens=mt_long)
        a_tail = at(repa.tree, "the prompt end")
        t.check("S6a the system block without the tools (1986 tokens) is shorter than the 2048: no root, the prompt's end and the generation's end only",
                not S.find(repa.tree, "captured the root") and a_tail is not None and at(repa.tree, "the generation end") is not None, "")
        repa0, _ = ask("S6b regenerate at once: the last answer dropped, the same prompt sent again", msgs_a, max_tokens=mt_long)
        m, mi = both(repa0)
        t.check("S6b the last turn's prompt-end node is mounted, every cell kept from before (only the state goes over)",
                bool(m) and m["kind"] == "node" and m["reused"] == int(a_tail) and m["agree"] >= int(a_tail) and bool(mi) and mi["kv_from"] is None,
                "%s / %s" % (m, mi))
        same("S6b the output is the same as S6a's, token for token (the last turn regenerated)", repa0, repa)
        # a cancel in the decode: after the content began
        qb = S.user("写一篇 600 字的短文，介绍推测解码的原理与代价。")
        msgs_b = [QS, qb]
        repb, cancelled = ask("S6c cancelled in the decode (after the content began)", msgs_b, max_tokens=4000,
                              cancel_when=lambda c, r: len(c) >= 40 and not c[-1].isspace())
        m = S.mount(repb.tree)
        gb = at(repb.tree, "the generation end")
        t.check("S6c it was cancelled, with content by then", cancelled and len(repb.content) >= 40, "content=%d characters" % len(repb.content))
        t.check("S6c a cancel in the decode = a capture at the generation's end: the node at the last whole token (past the prompt)",
                bool(m) and gb is not None and int(gb) > m["n"], "n=%s gen=%s" % (m and m["n"], gb))
        part = {"role": "assistant", "content": repb.content, "reasoning_content": repb.reasoning}
        msgs_c = msgs_b + [part, S.user("把上面的文章压缩成三句话。")]
        repc, _ = ask("S6d the half of the output kept after the cancel, then a new message", msgs_c, max_tokens=mt_long)
        m, mi_d = both(repc)
        # The half text token for token what the engine kept -> the resident sequence's end (the node at the stop, nothing
        # moved).  When the client went away tokens were in flight and its text is shorter than the engine's: the node of
        # this turn's prompt end is mounted, only the state goes over, and the half is read.  Both are as designed.
        tail_b = at(repb.tree, "the prompt end")
        t.check("S6d the half of the output kept: only the state goes over (no K/V moved), mounted no earlier than this turn's prompt-end node",
                bool(m) and m["kind"] in ("session", "node") and m["reused"] >= int(tail_b) and bool(mi_d) and mi_d["kv_from"] is None,
                "%s / %s" % (m, mi_d))
        t.info("S6d where it mounted", "the resident sequence's end (the node at the stop, nothing moved)" if m and m["kind"] == "session" else
               "this turn's prompt-end node at %s: the common prefix goes to %s, the sequence the engine kept to %s (the tokens in flight when the client went away never reached it)" % (
                   m and m["reused"], m and m["agree"], gb))
        # a cancel in the decode: in the reasoning
        qc = S.user("写一篇 600 字的短文，介绍混合专家模型的负载均衡。")
        msgs_d = [QS, qc]
        repd, cancelled = ask("S6e cancelled in the decode (in the reasoning, no content yet)", msgs_d, max_tokens=900,
                              cancel_when=lambda c, r: len(r) >= 400 and not c)
        m = S.mount(repd.tree)
        gd, d_tail = at(repd.tree, "the generation end"), at(repd.tree, "the prompt end")
        t.check("S6e it was cancelled in the reasoning (no content)", cancelled and len(repd.reasoning) >= 400 and not repd.content, repd.brief())
        t.check("S6e a cancel in the reasoning is a capture at the generation's end too", bool(m) and gd is not None and int(gd) > m["n"], "n=%s gen=%s" % (m and m["n"], gd))
        msgs_f = [QS, qc, S.user("不要写文章了，用一句话说明：混合专家模型为什么省显存？")]
        repf, _ = ask("S6f the half of the output dropped after the cancel, then a new message", msgs_f, max_tokens=mt_long)
        m, mi = both(repf)
        t.check("S6f this turn's prompt-end node is mounted", bool(m) and m["kind"] == "node" and m["reused"] == int(d_tail), str(m))
        t.check("S6f only the state goes over: four tokens and the new message are read", bool(mi) and mi["kv_from"] is None, str(mi))
        repa2, _ = ask("S6g S6a regenerated after a few turns (the common prefix is the system block only, the K/V comes back from the tree)", msgs_a, max_tokens=mt_long)
        m, mi = both(repa2)
        t.check("S6g S6a's prompt-end node is mounted, and the K/V after the system block moved back",
                bool(m) and m["kind"] == "node" and m["reused"] == int(a_tail) and bool(mi) and mi["kv_from"] is not None, "%s / %s" % (m, mi))
        t.info("S6g against S6a (the first answer)", "the same" if S.first_diff(repa2.text(), repa.text()) < 0 else
               "different from character %d (the system block's K/V comes from another cold read)" % S.first_diff(repa2.text(), repa.text()))
        ask("S6h over to the conversation of S6f", msgs_f, max_tokens=mt_long)
        repa3, _ = ask("S6i S6a regenerated again", msgs_a, max_tokens=mt_long)
        m, _ = both(repa3)
        t.check("S6i S6a's prompt-end node is mounted again", bool(m) and m["kind"] == "node" and m["reused"] == int(a_tail), str(m))
        same("S6i the output is the same as S6g's, token for token (two mounts of one node)", repa3, repa2)

    # ---- S7 a cancel in the prefill, and a move back of tens of thousands of tokens ---------------------------------
    if want("s7"):
        if "msgs_B" not in g:
            g["msgs_B"] = [{"role": "system", "content": S.SYS}, S.user("你好，请用一句话介绍你自己，不要展开。")]
            ask("S7 getting ready: over to the conversation B", g["msgs_B"], tools=S.TOOLS)
        long_text = "".join("第%07d段：注意力机制把查询、键、值三组投影拆开，用缩放点积衡量相关性，再对值向量加权求和；"
                            "键值缓存保存的是每个历史位置的键与值，所以它的体积与上下文长度成正比，与批次大小无关。\n" % i
                            for i in range(900))
        msgs_L = [{"role": "system", "content": S.SYS},
                  S.user("下面是一份资料，请读完再回答：\n" + long_text + "\n问题：这份资料反复强调的是哪两个量成正比？")]
        repL, cancelled = ask("S7a cancelled in the prefill (half way through the read)", msgs_L, max_tokens=60, tools=S.TOOLS, cancel_after=1.0)
        m = S.mount(repL.tree)
        leave = S.num(S.first(repL.tree, "the stopped read leaves the cells"), r"first (\d+) tokens")
        ab = at(repL.tree, "a stopped request")
        t.check("S7a it was cancelled in the prefill", cancelled and bool(m) and (leave is not None or ab is not None) and
                int(leave or ab) < m["n"], "n=%s leave=%s abort=%s" % (m and m["n"], leave, ab))
        t.check("S7a the cancel was caught: not exact -> the cells read are kept, nothing captured; exact -> a capture at the stop (one of the two)",
                (leave is not None) != (ab is not None), "leave=%s abort=%s" % (leave, ab))
        repL2, _ = ask("S7b the same prompt sent again", msgs_L, max_tokens=60, tools=S.TOOLS)
        m2, mi2 = both(repL2)
        t.check("S7b the retry went through and answered", (len(repL2.content) + len(repL2.reasoning) > 0) and repL2.finish in ("stop", "length"), repL2.brief())
        if leave is not None:
            t.check("S7b after a cancel that was not exact there is no node at the stop to mount: back to the root, and read",
                    bool(m2) and m2["kind"] == "node" and m2["reused"] < int(leave) and m2["agree"] == int(leave) and bool(mi2) and
                    mi2["kv_from"] is None, "%s / %s" % (m2, mi2))
        elif ab is not None:
            t.check("S7b after a cancel that was exact the node at the stop is mounted", bool(m2) and m2["kind"] == "node" and m2["reused"] == int(ab), str(m2))
        l_tail = at(repL2.tree, "the prompt end")
        ask("S7c over to B", g["msgs_B"], tools=S.TOOLS)
        repL3, _ = ask("S7d back: the long prompt sent again (the prompt-end node mounted, tens of thousands of tokens of K/V moved back from the host)", msgs_L, max_tokens=60, tools=S.TOOLS)
        m3, mi3 = both(repL3)
        t.check("S7d the prompt-end node is mounted", bool(m3) and m3["kind"] == "node" and m3["reused"] == int(l_tail), str(m3))
        t.check("S7d more than fifty thousand tokens of K/V moved back", bool(mi3) and mi3["kv_from"] is not None and mi3["kv_to"] - mi3["kv_from"] > 50000, str(mi3))
        t.info("S7d how long the move of tens of thousands of tokens took", "%s ms (the cold read of that stretch: the previous request's `read in` line)" % (mi3 and mi3["ms"]))
        ask("S7e over to B", g["msgs_B"], tools=S.TOOLS)
        repL4, _ = ask("S7f back: the long prompt sent again", msgs_L, max_tokens=60, tools=S.TOOLS)
        same("S7f the output is the same as S7d's, token for token (two mounts of one node)", repL4, repL3)

    # ---- S8 a tool result turn: no boundary where it mounts; the user message after the tool loop clears the plain node -----
    # (with tool_choice=required the serve layer splits a client request into two engine requests: the first gives the first
    #  call, the second goes on to make it give the next; one call is all that is wanted here, so the default, auto)
    if want("s8"):
        hist_T = [{"role": "system", "content": S.SYS}, S.user("请用 calculator 工具算一下 17 乘 23。")]
        repT, _ = ask("S8a a tool call is asked for", hist_T, tools=S.TOOLS, max_tokens=600)
        t.check("S8a the model made a tool call (one call, one engine request)",
                bool(repT.tool_calls) and repT.finish == "tool_calls" and len(S.find(repT.tree, r" tokens mounts ")) == 1,
                "tool_calls=%d finish=%s" % (len(repT.tool_calls), repT.finish))
        hist_T = hist_T + [repT.as_message()] + repT.tool_replies(["17 乘 23 等于 391。"])
        repTR, _ = ask("S8b the tool result sent back", hist_T, tools=S.TOOLS, max_tokens=mt_long)
        m = S.mount(repTR.tree)
        t.check("S8b a tool result turn: what is appended is taken for the tool result (a <|im_start|>tool turn), no boundary where it mounts",
                bool(m) and m["kind"] in ("session", "node") and m["tool_turn"], str(m))
        t.info("S8b where it mounted", "the resident sequence's end (the text of the tool call written back as generated, nothing moved)" if m and m["kind"] == "session" else
               "a node before it at %s (the tool call's text written back does not quite match the sequence generated: the common prefix ends there)" % (m and m["reused"]))
        hist_T = hist_T + [repTR.as_message(), S.user("谢谢，把结果用一句话复述一遍。")]
        rep3, _ = ask("S8c a user message after the tool loop", hist_T, tools=S.TOOLS, max_tokens=mt_long)
        m = S.mount(rep3.tree)
        t.check("S8c the user turn cleared the plain node (the generation end of the tool call's turn - S8b kept no boundary for it, which is what shows it became one)",
                bool(m) and m["cleared"] >= 1 and not m["tool_turn"], str(m))

    # ---- S9 new conversations share the root ------------------------------------------------------------------------
    if want("s9") and "root" in g:
        for k in range(2):
            msgs = [{"role": "system", "content": S.SYS}, S.user("只回答一个词：%d 加 %d 等于多少？" % (k + 2, k + 5))]
            rep, _ = ask("S9 a new conversation #%d (with the tools)" % (k + 1), msgs, tools=S.TOOLS)
            m, mi = both(rep)
            t.check("S9 #%d the new conversation mounts the root: only the state goes over, the system block is skipped" % (k + 1),
                    bool(m) and m["kind"] == "node" and m["reused"] == int(g["root"]) and bool(mi) and mi["kv_from"] is None,
                    "%s / %s" % (m, mi))
            t.check("S9 #%d 2048 or more reused" % (k + 1), rep.reused() >= 2048, "cache_n=%s" % rep.reused())

    # ---- S10 the two chains of xhigh and low: they branch inside the system block, a root of each ----------------
    if want("s10") and "root" in g and "msgs_B" in g:
        msgs_lo = [{"role": "system", "content": S.SYS}, S.user("只回答一个词：3 加 4 等于多少？")]
        rep_lo, _ = ask("S10a the first request of the low chain", msgs_lo, tools=S.TOOLS, effort="low")
        m = S.mount(rep_lo.tree)
        lo_root = at(rep_lo.tree, "the root")
        t.check("S10a low branches from high at the start of the system block: high's root does not fit, it is read cold and takes a root of its own",
                bool(m) and m["kind"] == "nothing" and m["agree"] < 16 and lo_root is not None, str(m))
        rep_hi, _ = ask("S10b over to high (the conversation B)", g["msgs_B"], tools=S.TOOLS)
        m, mi_hi = both(rep_hi)
        t.check("S10b high mounts a node of the high chain (the common prefix is nine tokens: the K/V of the whole path comes back from cell 8)",
                bool(m) and m["kind"] == "node" and m["reused"] >= int(g["root"]) and bool(mi_hi) and mi_hi["kv_from"] == 8, "%s / %s" % (m, mi_hi))
        rep_lo2, _ = ask("S10c over to low again: the low prompt sent again", msgs_lo, tools=S.TOOLS, effort="low")
        m, mi = both(rep_lo2)
        t.check("S10c low mounts a node of the low chain again: the common prefix is nine tokens, the K/V of the whole path comes back from cell 8",
                bool(m) and m["kind"] == "node" and m["reused"] >= int(lo_root) and bool(mi) and mi["kv_from"] == 8, "%s / %s" % (m, mi))

    sys.exit(0 if t.summary() else 1)


if __name__ == "__main__":
    main()

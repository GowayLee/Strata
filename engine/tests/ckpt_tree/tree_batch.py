#!/usr/bin/env python3
"""The checkpoint tree with --batch (docs/CKPT_TREE.md, 16): two conversations whose requests overlap, so that one of them
goes on in a slot, then more turns of both - the tree has to keep both, take the generation end of a request that ended in
a slot from the slot's session, and mount again when that conversation comes back to the main session.

Start the instance on a config with the tree and --batch 2 (make_configs.py: batch / xbatch), then:
    tree_batch.py --elog <the instance's engine log> [--port 18435] [--verify] [--rounds 3]
What is judged:
  * no ERR line in the engine log;
  * with --verify: every mount has its read-back (the state and the K/V in the device equal the tree's);
  * every answer is whole (a finish reason, and text or a tool call);
  * a follow-up goes on from its own conversation's last turn: not before that turn's prompt's end;
  * a generation end was taken from a slot (`ckpt tree (slot N): captured the generation end`) - when no request went to a
    slot (the two requests did not overlap long enough), that is written down and the slots are not judged;
  * /metrics' conversation_cache.tree knows every line the engine wrote, and the tree holds both conversations.
With a small budget (make_configs.py: sbatch, 400 MiB, --small-budget) the same run makes the captures wait for room: every
context's tip is in use - an idle slot still holds its conversation in the device - so the pruning has no tail to take and
the tree stays where it is.  What is judged then: every skip is the budget's (not a failure) and the tree stays within it.
Two runs are not compared token for token here: the shape of a batch's windows is part of a run's history (12.4)."""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tree_regress_shared as S  # noqa: E402
from tree_regress import T, asked_model  # noqa: E402

QUESTIONS = [
    ("用三句话说明：为什么键值缓存会随上下文长度线性增长？", "用三句话说明：为什么混合专家模型的推理速度比同样参数量的稠密模型快？"),
    ("再把上面三点各举一个数字例子。", "再把上面的说明扩写成五句话。"),
    ("用一句话总结：键值缓存里缓存的到底是什么？", "用一句话总结：混合专家模型省显存的原因是什么？"),
    ("最后用一句话说明：它为什么能被复用？", "最后用一句话说明：它的速度代价在哪里？"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elog", default=os.environ.get("CKPT_TREE_ELOG", ""))
    ap.add_argument("--port", type=int, default=18435)
    ap.add_argument("--model", default=os.environ.get("CKPT_TREE_MODEL", ""))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--small-budget", action="store_true", help="a 400 MiB config: the captures may wait for room")
    ap.add_argument("--rounds", type=int, default=3, help="how many turns each conversation has (at most %d)" % len(QUESTIONS))
    a = ap.parse_args()
    S.BASE = "http://127.0.0.1:%d" % a.port
    S.MODEL = a.model or asked_model() or "qwen4-35b-a3b"
    if not a.elog:
        ap.error("--elog: the instance's engine log (or CKPT_TREE_ELOG)")
    rounds = min(a.rounds, len(QUESTIONS))
    log = S.Log(a.elog)
    log.take()
    t = T()
    hist = [[], []]
    last = [None, None]       # each conversation's last reply
    prev = [{}, {}]           # and its usage (the prompt's and the output's tokens)
    out = [None, None]

    def one(k):
        out[k] = S.chat(hist[k], max_tokens=1200)

    for r in range(rounds):
        for k in range(2):
            if not hist[k]:
                hist[k].extend([{"role": "system", "content": S.SYS}, S.user(QUESTIONS[r][k])])
            else:
                hist[k].extend([last[k].as_message(), S.user(QUESTIONS[r][k])])
        threads = [threading.Thread(target=one, args=(k,)) for k in range(2)]
        t0 = time.time()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        print("\n>> round %d: two requests at once  [%.1fs]" % (r + 1, time.time() - t0), flush=True)
        for k in range(2):
            rep = S.Reply(out[k][0], [])
            t.check("round %d, conversation %s: the answer is whole" % (r + 1, "AB"[k]),
                    rep.finish in ("stop", "tool_calls", "length") and len(rep.content) + len(rep.reasoning) + len(rep.tool_calls) > 0,
                    rep.brief())
            if r > 0:
                pn, po = prev[k].get("prompt_tokens") or 0, prev[k].get("completion_tokens") or 0
                if a.small_budget:
                    # 400 MiB: the newest turns' captures are skipped for want of room, so a conversation whose slot was
                    # overwritten goes on from the deepest node the tree still has - not from its last turn.  What must
                    # hold is that it is not a cold read: the mount covers at least the shared system prefix.
                    t.check("round %d, conversation %s: it is not a cold read (a small budget)" % (r + 1, "AB"[k]),
                            rep.reused() >= 1995, "reused=%s, the last prompt's end %s" % (rep.reused(), pn - 4))
                else:
                    t.check("round %d, conversation %s: it goes on from its own last turn (not before that turn's prompt's end)" % (r + 1, "AB"[k]),
                            rep.reused() >= pn - 4, "reused=%s, the last prompt's end %s, its generation's end %s" % (rep.reused(), pn - 4, pn + po - 1))
                t.info("round %d, conversation %s: where it went on" % (r + 1, "AB"[k]),
                       "at the generation's end" if rep.reused() >= pn + po - 1 else "before the generation's end (reused=%s)" % rep.reused())
            prev[k], last[k] = rep.usage, rep
    lines, seals, other = log.take()
    S.show(lines, keep=lambda l: "mounts " in l or "(slot" in l or "is skipped" in l)
    errs = [l for l in other if l.startswith("ERR")]
    t.check("no ERR line in the engine log", not errs, str(errs[:2]))
    arrivals = [m for m in (S.P_MOUNT.search(l) for l in lines) if m]
    # a request arrives more than once when it goes to a slot: in the main session, in the slot that takes it (its prompt
    # and the first token), and in the main session again when the slot gives it back before the answer is done - so at
    # least one arrival a request
    t.check("every request has its arrival line (%d requests)" % (2 * rounds), len(arrivals) >= 2 * rounds, "%d arrivals" % len(arrivals))
    if a.verify:
        mounted, verified = len(S.find(lines, "mounted the node at")), len(S.find(lines, "verified the node at"))
        differs = S.find(lines, "DIFFERS from the tree")
        t.check("every mount was read back", not differs and mounted == verified, "mounted=%d verified=%d %s" % (mounted, verified, differs[:1]))
    slot_captures = len(S.find(lines, r"ckpt tree \(slot \d+\): captured the generation end"))
    if slot_captures:
        t.check("a generation end was taken from a slot's session", slot_captures >= 1, "%d slot captures" % slot_captures)
    else:
        t.info("no request went to a slot", "the two requests did not overlap long enough: the slots are not judged")
    with urllib.request.urlopen(S.BASE + "/metrics", timeout=10) as resp:
        tree = json.loads(resp.read())["conversation_cache"]["tree"]
    skipped = S.find(lines, r"is skipped: the budget")
    if a.small_budget:   # 400 MiB with two slots: the skips are the budget's doing, and the tree must stay in it
        t.info("the captures that wanted room and did not get it", "%d skips; the first: %s" % (len(skipped), skipped[0][:150] if skipped else "-"))
        t.check("every skip is the budget's, not a failure", len(skipped) == len(S.find(lines, r"is skipped")), str(S.find(lines, r"is skipped")[:1]))
        t.check("the tree stays within its budget", tree["bytes"] <= 400 * 2 ** 20, "%d MiB of 400" % (tree["bytes"] >> 20))
    else:
        t.check("no capture was skipped for want of room", not skipped, str(S.find(lines, r"is skipped")[:1]))
    t.check("the reader knows every line the engine wrote", tree["on"] and tree["unclaimed"] == 0, str(tree["last_unclaimed"]))
    t.check("the tree holds both conversations", tree["vertices"] >= 2 * rounds and tree["slot_captures"] == slot_captures,
            "%d vertices, %d states, %d slot captures, %d MiB" % (tree["vertices"], tree["nodes"], tree["slot_captures"], tree["bytes"] >> 20))
    sys.exit(0 if t.summary() else 1)


if __name__ == "__main__":
    main()

"""What the checkpoint tree's regression needs in common (engine/tests/ckpt_tree): the system prompt, chat requests (with a
cancel), the engine log read on from where it was, and the lines parsed.  Runs on the system Python of a Linux box: 3.8 will do."""
import json
import os
import re
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:18435"          # the instance (instance.sh); the driver sets it from --port
MODEL = ""                               # what the instance's /v1/models names; the driver asks for it

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "查询指定城市当天的天气。",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "城市名"}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "计算一个算术表达式。",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "算式"}}, "required": ["expression"]}}},
]

# A system prompt long enough to matter: rules in Chinese, background in English.  With the tools 2199 tokens by the Qwen4
# tokenizer (past --prompt-cache-root's 2048), without them 1986 (not past it: no root is taken, and the first user turn's
# <|im_start|> is where one would go - measured, 2026-12-07).
_RULES = [
    "回答要准确、简洁，先给结论再给理由。", "涉及数字计算时要逐步验算，不要跳步。", "引用资料时注明出处，不确定就说不确定。",
    "用户用中文提问就用中文回答，用英文提问就用英文回答。", "不要编造不存在的工具、函数或接口。", "代码要给可运行的完整片段，并说明依赖。",
    "解释概念时先给直觉，再给严格定义，最后举一个例子。", "比较方案时列出各自的适用场景与代价。", "遇到含糊的需求先列出你的假设。",
    "长任务分步骤推进，每一步说明做了什么。", "安全相关问题给出防御性建议。", "性能问题先定位瓶颈再谈优化。",
    "并发问题要说明共享状态与同步方式。", "分布式问题要说明故障模型。", "数值计算要注意精度与溢出。", "给公式时解释每个符号的含义。",
    "总结时控制在五条以内。", "拒绝请求时说明理由并给出可行的替代方案。",
    "翻译时保留原文的语气与格式。", "写文档时先写读者对象与目标。", "评审代码时按严重程度排序问题。", "测试用例要覆盖边界条件。",
    "日志要带上下文，便于定位。", "配置项要有默认值与说明。", "错误信息要说清发生了什么、怎么恢复。", "接口设计要考虑向后兼容。",
    "数据结构选择要说明时间与空间开销。", "缓存要说明失效策略。", "队列要说明背压与溢出策略。", "重试要说明幂等性。",
    "超时要区分连接超时与读写超时。", "编码要显式声明字符集。", "时间要带时区。",
    "金额用最小货币单位的整数表示。", "密钥不能写进日志。", "权限校验要在服务端做。",
    "输入校验要白名单优先。", "输出编码要防注入。", "文件路径要防目录穿越。", "上传要限制大小与类型。",
    "下载要校验完整性。", "批处理要可重入。", "定时任务要防重叠执行。",
]
_BACKGROUND = [
    "A language model serves requests in two phases. During prefill the whole prompt is pushed through the network at once, "
    "which is a compute bound problem: large matrix products saturate the accelerator, and the cost grows roughly linearly with "
    "the number of prompt tokens. During decode exactly one token is produced per step, which is a memory bound problem: every "
    "weight that the layer needs must be read from the device memory before anything can be computed, and the arithmetic units "
    "sit idle most of the time.",
    "Quantization reduces the number of bytes that have to be read per weight. Four bit weights need a quarter of the space of "
    "sixteen bit weights, so a decode step reads a quarter of the data, and on a card with limited memory bandwidth this is the "
    "single largest win available. The price is accuracy: each weight is rounded to one of sixteen levels, and although carefully "
    "chosen scales keep the error small, some tasks notice it, especially arithmetic and long chains of precise reasoning.",
    "Mixture of experts models make the weight problem worse and better at the same time. The total parameter count is large, "
    "but each token only activates a few of the experts in every layer, so the bytes read per token stay modest. The difficulty "
    "moves to placement: the experts that a conversation uses often should live on the device, and the rest stay in host memory "
    "and travel over the bus when they are needed. A good placement policy watches which experts are hot and swaps the cold "
    "ones out, but every swap costs bus time that could have carried tokens.",
    "The key value cache is the other thing that grows with a conversation. Attention needs the keys and values of every earlier "
    "position, so a long conversation occupies memory proportional to its length. Eight bit caches halve the footprint of "
    "sixteen bit caches, and sparsity methods read only a subset of the positions, but none of them removes the fundamental "
    "fact that a conversation of a million tokens needs a cache of a million positions.",
    "Speculative decoding attacks the idle arithmetic units of the decode phase. A small drafter proposes several tokens, the "
    "large model verifies them all in one forward pass, and the longest correct prefix is kept. When the drafts are good the "
    "large model produces several tokens for the price of one step; when they are poor the verification work is wasted and the "
    "step is slower than plain decoding. The acceptance rate therefore decides everything, and it depends on how predictable "
    "the text is: code and boilerplate accept well, careful reasoning accepts less well.",
    "Prefix caching reuses the work of earlier requests. Conversations from one client usually begin with the same system "
    "prompt and tool definitions, and each turn of a conversation repeats the whole history before adding a few tokens. If the "
    "engine keeps the state that produced those tokens, the next request can start from where the previous one stopped and read "
    "only what is new. The first token then arrives in milliseconds instead of seconds, which is the difference between a "
    "tool that feels instant and one that feels stuck.",
    "A cache of this kind is a tree in disguise. Each conversation is a path, each turn adds a segment, and an edited or "
    "regenerated message starts a new branch from the point of the edit. Keeping whole snapshots per conversation is simple "
    "but wastes memory on the shared parts; keeping the segments in a tree shares them naturally, at the cost of a more "
    "delicate bookkeeping: a segment is only useful while the running state that belongs to its end is also kept, and that "
    "state is large, so it must be dropped selectively.",
    "Attention itself is the operation that makes a language model look at its own output. Each position produces a query, "
    "and every earlier position produces a key and a value. The query is compared with all the keys, the comparisons are "
    "turned into weights that sum to one, and the output is the weighted sum of the values. The cost of comparing one query "
    "with a million keys is a million multiplications, which is small next to the cost of reading the weights, but reading a "
    "million keys and values from memory is not, so long contexts are limited by the cache bandwidth rather than by the "
    "arithmetic.",
    "Sparse attention keeps that cost under control by reading only the positions that matter. A cheap scorer looks at a "
    "compressed summary of each block of positions, the most promising blocks are chosen, and only their keys and values are "
    "read in full. The summary is learned together with the rest of the model, so the scorer and the attention agree on what "
    "matters, and the quality loss compared with full attention is small in practice while the bandwidth saved is large.",
    "A related idea works across requests rather than across positions. If two requests share a long beginning, the keys and "
    "values of that beginning are identical for both, and the running state of every layer after reading it is identical too. "
    "Saving that state once and restoring it for the second request skips the whole computation. The saved state is large: "
    "the recurrent parts of the network hold a fixed size summary per layer, and the keys and values grow with the length, so "
    "the engine has to choose carefully which positions are worth saving and how many of them to keep.",
    "The choice is easier when the conversation has structure. A turn of a conversation ends at a predictable place, and the "
    "next request almost always continues from the end of the previous turn or from an earlier turn boundary when the user "
    "edits something. Saving the state at turn boundaries therefore covers nearly every continuation, and saving it in the "
    "middle of a turn covers almost none. The last few tokens of a prompt are also special: they are read again by every "
    "request that continues the conversation, so a state saved four tokens before the end of a prompt saves reading almost "
    "the whole prompt again.",
    "When several conversations share the tree, memory becomes the constraint. Each saved state costs tens of megabytes and "
    "each saved segment of keys and values costs a few kilobytes per token, so a budget of a few gigabytes holds a handful of "
    "long conversations. The engine evicts the segments that would be the cheapest to read again: short segments, segments "
    "that have not been used for a long time, and segments whose conversation has already moved on. A segment that is still "
    "the beginning of the current conversation is never evicted, because the next request would need it immediately.",
    "The engineering around all of this is mostly about avoiding surprises. A request that is cancelled in the middle of "
    "reading a long prompt leaves the engine in an in-between state: some layers have seen more tokens than others, and the "
    "saved checkpoints do not line up with any position that the engine can resume from. A careful implementation either "
    "finishes the current block of work before stopping or throws away everything since the last clean checkpoint, and it "
    "tells the client what happened so that the client can retry.",
]
SYS = ("你是一个严谨的技术助手，务必遵守以下工作准则：\n" +
       "\n".join("%d. %s" % (i + 1, r) for i, r in enumerate(_RULES)) +
       "\n以上准则按顺序优先级从高到低执行，冲突时以序号小者为准。\n\n以下是你的工作背景资料，回答时可以引用：\n\n" +
       "\n\n".join(_BACKGROUND))

# The engine's lines (engine/include/strata/program/ckpt_tree_serve.hpp, `strata serve: ckpt tree: ...`)
P_MOUNT = re.compile(r"a request of (\d+) tokens mounts (the session's end|a node|nothing: read from token 0) "
                     r"\(reused (\d+); the cells agree to (\d+)\); (\d+) nodes? cleared(.*); tree: (\d+) vertices, (\d+) nodes, "
                     r"(\d+) MiB")
P_ROOT = re.compile(r"captured the root at (\d+)")
P_TAIL = re.compile(r"captured the prompt end at (\d+)")
P_GEN = re.compile(r"captured the generation end at (\d+)")
P_ABORT = re.compile(r"captured a stopped request at (\d+)")
P_SKIP = re.compile(r"the capture at (\d+) is skipped: (.*)$")
P_MOUNTED_KV = re.compile(r"mounted the node at (\d+) in ([\d.]+) ms: the K/V of \[(\d+), (\d+)\) \(the cells agreed to (\d+)\) "
                          r"from (\d+) branch")
P_MOUNTED_STATE = re.compile(r"mounted the node at (\d+) in ([\d.]+) ms: the state with it \(the cells agreed to (\d+)")
P_CANNOT = re.compile(r"the node at (\d+) cannot be mounted \((.*)\)")
P_LEAVES = re.compile(r"the stopped read leaves the cells of this prompt's first (\d+) tokens")
P_PRUNED = re.compile(r"for the capture at (\d+) the budget lets a tail go: from the leaf at (\d+) up to (\d+), (\d+) tokens of "
                      r"K/V, (\d+) nodes?, idle ([\d.]+) s, (\d+) MiB")
P_TOOL_TURN = "a tool-result turn, no boundary is kept here"


class Log(object):
    """The engine's log, read on from where this was made.  `take()` hands over what is new: the ckpt tree lines (not the
    shape dumps, see `_read`), how many end-of-request lines the core wrote (every request ends with a
    `strata serve: prompt N tokens = ... reused + ...` line, after all the tree's lines), and a few other lines to do with a
    cancel.  A cancelled request is sealed only after the client went away: `wait_sealed()` waits for that line."""

    def __init__(self, path):
        self.path = path
        self.pos = os.path.getsize(path) if os.path.exists(path) else 0
        self.tree, self.other, self.sealed = [], [], 0
        self.seal_lines, self.last_seals = [], []   # the sealing lines themselves (with the draft statistics): those gathered / those the last take() gave

    def _read(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", errors="replace") as f:
            f.seek(self.pos)
            for line in f:
                if "ckpt tree" in line and "structure v1" not in line:
                    # a shape dump (docs/CKPT_TREE.md, the shape for the web card) is a line to look at, not an event of
                    # the tree: the harness' tree[-1] takes the closing `tree: ... vertices` line, which a dump does not
                    # have, and with it in, stats() would come out None
                    self.tree.append(line.strip())
                elif line.startswith("strata serve: prompt ") and " reused + " in line:
                    self.sealed += 1
                    self.seal_lines.append(line.strip())
                elif "strata prefill: stopped" in line or "cancelled request keeps" in line or "after non-finite" in line:
                    self.other.append(line.strip())
            self.pos = f.tell()

    def take(self):
        """-> (the ckpt tree lines, the sealing lines since the last take, the other lines)."""
        self._read()
        out = (self.tree, self.sealed, self.other)
        self.last_seals = self.seal_lines   # those this take() hands over (read after take())
        self.tree, self.sealed, self.other = [], 0, []
        self.seal_lines = []
        return out

    def wait_sealed(self, timeout=30.0):
        """Wait for the engine to seal the current request (at least one sealing line; it stays for the next take()).
        -> the seconds it took, None on a timeout."""
        t0 = time.time()
        while True:
            self._read()
            if self.sealed > 0:
                return time.time() - t0
            if time.time() - t0 >= timeout:
                return None
            time.sleep(0.05)


class Reply(object):
    def __init__(self, d, tree_lines):
        ch = (d.get("choices") or [{}])[-1] if isinstance(d, dict) else {}
        msg = ch.get("message") or {}
        self.content = msg.get("content") or ""
        self.reasoning = msg.get("reasoning_content") or ""
        self.tool_calls = msg.get("tool_calls") or []
        self.finish = ch.get("finish_reason")
        self.usage = (d.get("usage") or {}) if isinstance(d, dict) else {}
        self.timings = (d.get("timings") or {}) if isinstance(d, dict) else {}
        self.tree = tree_lines

    def text(self):
        """All of the reply: the content, the reasoning, the tool calls.  The serve layer makes a call's id up, so two
        requests never share one: it is left out of the comparison."""
        calls = [{"function": c.get("function"), "type": c.get("type")} for c in self.tool_calls]
        return self.content + "\n<<reasoning>>" + self.reasoning + "\n<<tool_calls>>" + \
            json.dumps(calls, ensure_ascii=False, sort_keys=True)

    def as_message(self):
        """The reply as the assistant message of the history that follows.  (The serve layer: an assistant message with
        no content does not carry its reasoning_content into the template.)"""
        m = {"role": "assistant", "content": self.content}
        if self.reasoning:
            m["reasoning_content"] = self.reasoning
        if self.tool_calls:
            m["tool_calls"] = self._calls()
        return m

    def _calls(self):
        calls = []
        for k, c in enumerate(self.tool_calls):
            f = dict(c.get("function") or c)
            if isinstance(f.get("arguments"), str):   # the template wants a dict
                try:
                    f["arguments"] = json.loads(f["arguments"] or "{}")
                except ValueError:
                    f["arguments"] = {}
            calls.append({"id": c.get("id") or ("call_%d" % k), "type": "function", "function": f})
        return calls

    def tool_replies(self, texts):
        """One tool result a tool call (role=tool with its tool_call_id: the template writes each as a turn of its own,
        `<|im_start|>tool`)."""
        return [{"role": "tool", "tool_call_id": c["id"], "content": texts[k % len(texts)]}
                for k, c in enumerate(self._calls())]

    def reused(self):
        return self.timings.get("cache_n") or 0

    def brief(self):
        return "prompt=%s reused=%s out=%s finish=%s len(content)=%d len(reasoning)=%d" % (
            self.usage.get("prompt_tokens"), self.timings.get("cache_n"), self.usage.get("completion_tokens"),
            self.finish, len(self.content), len(self.reasoning))


def _body(messages, max_tokens, tools, temperature, effort, tool_choice, stream, extra=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if tools:
        body["tools"] = tools
    if tool_choice:
        body["tool_choice"] = tool_choice
    if effort:
        body["reasoning_effort"] = effort
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    body.update(extra or {})
    return body


def chat(messages, max_tokens=160, tools=None, temperature=0, effort=None, tool_choice=None,
         cancel_after=None, cancel_when=None, timeout=900, extra=None):
    """One /v1/chat/completions.  -> (the reply as a dict with the accumulated text, whether the client cancelled).

    Without cancel_*: not streamed.  When `cancel_after` seconds have passed, or `cancel_when(content, reasoning)` holds:
    the connection is closed (= the client cancelled).  `extra`: top-level keys of the body ({"strata_checkpoint": False}
    is the engine's ckpt=0, which the serve layer's server.py reads)."""
    data = json.dumps(_body(messages, max_tokens, tools, temperature, effort, tool_choice,
                            cancel_after is not None or cancel_when is not None, extra)).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    if cancel_after is None and cancel_when is None:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r), False
    req.add_header("Accept", "text/event-stream")
    resp = urllib.request.urlopen(req, timeout=timeout)
    acc = {"content": "", "reasoning": "", "finish": None, "usage": {}, "timings": {}}
    state = {"cancel": None}
    timer = None

    def cut(why):
        if state["cancel"] is None:
            state["cancel"] = why
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

    if cancel_after is not None:
        timer = threading.Timer(cancel_after, cut, args=["%.1fs elapsed" % cancel_after])
        timer.daemon = True
        timer.start()
    try:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            try:
                ev = json.loads(line[6:])
            except ValueError:
                continue
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                acc["content"] += delta.get("content") or ""
                acc["reasoning"] += delta.get("reasoning_content") or ""
                if ch.get("finish_reason"):
                    acc["finish"] = ch["finish_reason"]
            if ev.get("usage"):
                acc["usage"] = ev["usage"]
            if ev.get("timings"):
                acc["timings"] = ev["timings"]
            if cancel_when is not None and cancel_when(acc["content"], acc["reasoning"]):
                cut("the condition held")
                break
    except Exception as exc:  # noqa: BLE001 - a connection closed by ourselves is what we asked for
        if state["cancel"] is None:
            state["cancel"] = "exception: %r" % (exc,)
    finally:
        if timer is not None:
            timer.cancel()
    if state["cancel"] is None:
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass
    out = {"choices": [{"message": {"role": "assistant", "content": acc["content"],
                                    "reasoning_content": acc["reasoning"]}, "finish_reason": acc["finish"]}],
           "usage": acc["usage"], "timings": acc["timings"], "cancelled": state["cancel"]}
    return out, state["cancel"] is not None


def user(t):
    return {"role": "user", "content": t}


def find(lines, pat):
    rx = re.compile(pat)
    return [l for l in lines if rx.search(l)]


def num(line, pat):
    """The first group of the first match in `line`; None when there is none."""
    if not line:
        return None
    m = re.search(pat, line)
    return m.group(1) if m else None


def first(lines, pat):
    """The first line matching; the empty string when none does."""
    f = find(lines, pat)
    return f[0] if f else ""


def mount(lines):
    """This request's arrival line -> dict(kind, n, reused, agree, cleared, tool_turn)."""
    f = find(lines, P_MOUNT)
    if not f:
        return None
    m = P_MOUNT.search(f[0])
    return {"kind": {"the session's end": "session", "a node": "node"}.get(m.group(2), "nothing"), "n": int(m.group(1)),
            "reused": int(m.group(3)), "agree": int(m.group(4)), "cleared": int(m.group(5)), "tool_turn": P_TOOL_TURN in m.group(6),
            "line": f[0]}


def mounted(lines):
    """The mounted line -> dict(at, ms, kv_from, kv_to, agree, branches); with only the state moved, kv_* are None.  None
    when there is no mounted line."""
    f = find(lines, r"mounted the node at")
    if not f:
        return None
    m = P_MOUNTED_KV.search(f[0])
    if m:
        return {"at": int(m.group(1)), "ms": float(m.group(2)), "kv_from": int(m.group(3)), "kv_to": int(m.group(4)),
                "agree": int(m.group(5)), "branches": int(m.group(6))}
    m = P_MOUNTED_STATE.search(f[0])
    if m:
        return {"at": int(m.group(1)), "ms": float(m.group(2)), "kv_from": None, "kv_to": None,
                "agree": int(m.group(3)), "branches": 0}
    return {"at": -1, "ms": 0.0, "kv_from": None, "kv_to": None, "agree": -1, "branches": 0}


def first_diff(a, b):
    """Where two texts first differ (-1: the same)."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def show(lines, keep=None):
    """A request's tree lines, indented, without their prefix."""
    for l in lines:
        if keep is not None and not keep(l):
            continue
        sys.stdout.write("     | " + l.replace("strata serve: ckpt tree: ", "")[:260] + "\n")
    sys.stdout.flush()

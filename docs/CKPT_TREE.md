# The checkpoint tree (`--ckpt`)

> **2026-12-12, knob consolidation.** The three flags this document names (`--ckpt-tree-mib`, `--ckpt-tree-images`,
> `--ckpt-tree-arena`) are now one: `--ckpt HOST[:IMAGES[:RING]]` — the tree's RAM budget in MiB, the pool of images'
> VRAM budget and the state ring's slots.  The arena is the tree's own and always on with it; the role words and the
> read rate are compiled in; the read-back's switch is `STRATA_CKPT_VERIFY`; the deployment's one knob is
> `QWEN4_CKPT=HOST:IMAGES:RING`.  The startup line is log format 5.  This document keeps the old flag names in its
> text (the shapes they describe are unchanged); read them per this note.  The full mapping is the design document's
> §20 (《ckpt-tree-v2设计文档.md》, in Chinese).

The checkpoint tree is this fork's conversation cache for `--serve`: host memory that keeps, at the places a conversation
may come back to, the running state of the model and the K/V of everything read before, so that a request continues from
the deepest place whose tokens are its own instead of reading its prompt again.  It takes the place of the upstream
conversation cache (the chain of checkpoints in a conversation and the parked conversations, #596 / #3493): with
the tree on (`--ckpt HOST`) the engine does not read `--prompt-cache` or `--conversation-cache-mib`, and without it
everything is as upstream has it.

```
strata --serve ... --ckpt 16384:4480:6      (was: --ckpt-tree-mib 16384 --ckpt-tree-images 4480 --ckpt-tree-arena populated)
```

(the state ring's slots are the flag's third field; the environment's `STRATA_CKPT_ASYNC` / `STRATA_CKPT_VRAM_SLOTS`
rule only when the third field is absent - §17, the staging area)

Sections: [1](#1-background-and-goals) [2](#2-the-data-model) [3](#3-captures) [4](#4-the-life-of-a-state) [5](#5-a-request)
[6](#6-the-restore) [7](#7-eviction) [8](#8-pictures) [9](#9-what-a-scenario-costs) [12.3](#123-the-templates-tokens)
[12.4](#124-what-two-runs-may-be-held-to) [12.5](#125-implementation-choices) [12.6](#126-observability) [13](#13-decisions)
[14](#14-limits) [15](#15-the-regression) [16](#16-the-tree-as-a-mechanism-of-its-own)
[17](#17-the-staging-area)

Code: `engine/include/strata/core/ckpt_tree.hpp` (the tree: host-only, it knows nothing of the engine),
`engine/include/strata/program/ckpt_tree_serve.hpp` (what the serve loop does with it at a request's points),
`engine/src/program/generate.cpp` (the flag, the host object, the calls; the staging area's wiring, §17),
`engine/include/strata/core/conversation_snapshot.hpp` (the images and the write-back).  Unit tests: `ckpt_tree_test` (the tree),
`ckpt_tree_serve_test` (the serve side on a fake host).  On a real engine: `engine/tests/ckpt_tree/` (§15).

## 0. In one page

The tree is in host memory, outside the engine.  Its coordinates are token positions.  Three things happen.

- **Captures** (§3).  Where the engine passes a capture point - the end of the system prompt, four tokens before the end
  of a prompt, the end of a generation, where a request was stopped - the running state is written to a state of the tree
  and the K/V since the capture before goes to the host as a branch.
- **What is kept** (§4, §5).  Only the root, a generation's end and a prompt's end can be a boundary (where a user
  message hangs).  When a request arrives the tree clears in two directions - up the chain of parents from the node it
  mounts through, and the plain nodes right below that node - and, when the request goes on from a generation's end or
  a prompt's end with something that is not a tool result, makes that node a boundary.  Every other state is for the
  moment: it goes when the next request arrives; a stop is one of those.
- **Eviction** (§7).  Over its budget in bytes the tree cuts the ends of paths, the one first whose idle time divided by
  what it costs to read again is largest.  A boundary is where a cut stops on its way up, so a long chain is given back
  boundary by boundary.

What it changes against the upstream cache: the states on the active path are as many as the user messages, not as many
as the agent turns; at the moment of a switch everything of the path left is already on the host, nothing is moved; and
the restore of a branch moves the difference between the request and what the device holds, not a whole conversation.

## 1. Background and goals

The load this was written for (2026-12): an agent that works in one conversation of 200-300K tokens with fewer than ten
user messages and many turns that append tool results; branches come from an edited message, a cancel, and a side request
(a memory extraction) that runs beside the main conversation and branches from it at the ninth token (another reasoning
effort in the first line of the system prompt).

| Goal | Where |
|---|---|
| The states do not pile up with the agent's turns | kept in advance, kept or dropped by what the next request does (§4) |
| A small subtree off the trunk does not take the big tree's share | a budget in bytes and a pruning that knows the cost (§7) |
| A branch inside the conversation moves the state only | the common prefix with the resident sequence (§6) |
| A conversation with pictures can be reused | a state knows the pictures' keys (§8) |
| Nothing is moved at the moment of a switch | every capture puts its stretch of K/V on the host (§3) |

Three principles, the owner's: a turn does not decide whether it is kept (the next request's behaviour does); what a
client does after a cancel is not guessed (the stop is a capture point, the next request mounts by the general rule); and
it is a tree (paths share the K/V of their ancestors, a branch is the shape of the tree).

## 2. The data model

```
 ●━━━━━━━━━━━━━━○━━━━━━━━━━━━━━○━━━━━━━━━━━━━━━━○──────► new tokens
 root       last turn's        this turn's         this turn's
            generation end     prompt end          generation end
```
A main path going forward.  ● a boundary, ○ plain.  The stretches between the dots are branches.

- **A branch** holds the K/V of a stretch of tokens, in pages.  A page hangs on the branch it was captured with; sibling
  branches refer to their ancestors' pages.
- **A state** (`CkptVertex` with `has_state`) holds three things: a position, the running state of the model there (the
  core's `ConversationCheckpoint`: the state and the convolution history of the GDN layers, the indexer tails of the QSA
  layers, the PLE normalisation history - about 63 MiB on Qwen4-35B-A3B), and the keys of the pictures below it (§8).
- **A boundary** is a state a user message can mount at.  Three kinds of state can be one: the root (it is one when it
  is captured), a generation's end and a prompt's end (the next request decides, §4).  A prompt's end used to live one
  request only, for a resend that drops or regenerates the reply; since 2026-12-11 it becomes a boundary when the
  request goes on from it with something that is not a tool result, so that a second edit of the same message mounts
  it again (the production case of 88418 -> 88413).  A stop is never a boundary: it serves a resend of a reply cut
  short, it lives one request, and "the mount outlives the clearing by one request" (§4) covers it.
- **The resident sequence** is the history in the device's memory.  The tree notes which path of it that is and how far
  along - the *resident path*.
- **A context** (§16) is where a request's captures go and which session they are read from: the main session's request
  has one, and so has every batch slot.  A context's *tip* is its last capture; the next capture hangs under it.

The K/V of a branch is the pages of every attention layer (the draft layers with them) and the indexer's pooled rows, in
the layout the core's own functions compute; nothing in the tree is written by hand.

## 3. Captures

Where the engine passes a capture point, a state is written and the K/V since the capture before is put on the host as a
branch.

| Capture point | When | Where | Starts as |
|---|---|---|---|
| the root | a request is read from token 0 | the start of the first turn whose role is not system | a boundary |
| the prompt's end | a prompt is read to four tokens before its end | the prompt's length less four | plain |
| the generation's end | a generation is over | where it ended | plain |
| a stop | a request is stopped | in the decode: the last whole token; in the prefill: the last chunk boundary that was completed | plain |

- **The root** lets a new conversation of the same client skip the system prompt; one system prompt, one root.  A system
  prompt shorter than `--prompt-cache-root` (2048) gets none: reading it again is cheaper than another state.
- **The prompt's end** keeps four tokens to read again: a request that is sent again unchanged gets its logits when it
  reaches the last token.  It serves the request that drops the last turn's generation (§9); it is the fallback that
  lives one request.
- **The generation's end** is where a continuation mounts, and the last place before the user message that ends a tool
  loop.  The assistant turn written back into the history is the generated tokens token for token in most requests (91 %
  of a day's real traffic); where the model made a word as a split the tokenizer would not have chosen, the history's text
  comes back as other tokens and the request falls back to the prompt's end and reads that turn again.
- **A stop** is taken where it can be; where it cannot, the capture before remains the place to resume from.

Every capture puts the K/V that is new since the one before on the host, so the host's K/V is complete up to the resident
sequence's last capture.  When the next request takes the engine over, the path left is already on the host: that is why
nothing is moved at a switch.

What a capture costs: one state (about 63 MiB, 10-157 ms to copy out, the median of a run 15-42 ms) and the stretch of K/V.
With c ms a capture and p the chance that the next turn drops this generation, it pays where p × s ÷ 4.9 ms > c (s the
tokens that would have to be read again, at 4900 tokens a second).

## 4. The life of a state

A state is a boundary or it is not, and that changes only when a request arrives.

```python
on_root(pos):           State(pos, boundary=True)
on_prompt_end(pos):     State(pos - 4, boundary=False)
on_generation_end(pos): State(pos, boundary=False)
on_stop(pos):           State(pos, boundary=False)

def on_request(tokens):
    n = mount_point(tokens)                 # §5 step 1; None when there is no state there
    for a in parent_chain(n):               # up: from n's parent along the path to the root
        if not a.boundary: delete(a.state)
    if n.point is not root:                 # down: the plain segment right below n, as far as a boundary
        delete_plain_segment_below(n)
    if continues_after(n, tokens) and not last_round_is_a_tool_result(tokens) and n.point in (generation_end, prompt_end):
        n.boundary = True                   # a user message goes on from its mount: it is a boundary now
```

1. **Clear, both ways.**  *Up*: from the mount's parent along the path to the root, every plain state goes.  *Down*: the
   plain states right below the mount - its plain child, that child's plain child, and so on, stopping above a boundary
   (neither it nor anything under it is touched); nothing is cleared below a root.  Up is the road this turn has walked
   (the turn before's mount, a prompt's end).  Down is what the turn before left and this request did not come back
   through: a generation's captures hang below its mount, prompt's end then generation's end; the request mounts the
   generation's end, or - when the reply written back is not the generated tokens - the prompt's end, with the generation's
   end *below* it.  A walk up the parents alone never reaches it.
2. **Become a boundary.**  The mount becomes one when all three hold: the request goes on after it; the last round of the
   request is not a tool result (a round is the last generation head, and before it the run of `tool` and `user` turns;
   a `user` turn counts because a client writes its reminders as a user turn after the tool results, §12.3); and the mount
   is a generation's end or a prompt's end.  The prompt's end is the one added on 2026-12-11: a user's message behind a
   write-back seam mounts it, and the edit of that message has to mount it again - before that, the second edit read the
   whole context from the root (88,413 tokens in, 76,025 tokens read, 15.6 s in production).

What follows:

- **What is kept is plain to see.**  States stay long only on the two kinds of boundaries, and on the current request's
  mount and its new captures (the front).  Inside an agent loop every generation's end, every prompt's end and every stop
  is cleared when the next request arrives, whether it lies above or below the mount; its K/V stays for the pruning.
- **Leaving a path and coming back are the same two steps.**  The states of the path left stay as they are; the request
  that comes back clears as ever.
- **The mount outlives the clearing by one request.**  The clearing starts at the parent.  If this request is stopped in
  the middle of its prefill the mount is still the place to resume from.
- **No state at the mount position:** both steps skip that position.

A boundary is not a protection from eviction: it is where a cut stops on its way up (§7.3).  There is no cap on their
number; the budget is the only bound.

## 5. A request

1. **Find the mount.**  When the request has the resident sequence as its prefix, the mount is the resident sequence's
   end.  Otherwise the tree's deepest state whose tokens are a prefix of the request and whose pictures below are the
   request's, one for one (§8).  When there is none, the request is read from token 0.
2. **Clear and make a boundary** (§4).
3. **Restore** (§6) when the mount is before the resident sequence's end, or not on the resident path.
4. **Read and capture.**  The engine reads what is appended, capturing where it passes a capture point.

The arrival is one line of the log: `a request of N tokens mounts the session's end | a node | nothing: read from token 0
(reused R; the cells agree to C); K nodes cleared[; a tool-result turn, no boundary is kept here]; tree: ...` (§12.6).

## 6. The restore

With the mount at p, the resident sequence L long and the request's common prefix with it c tokens: inside the common
prefix every token is at its place and its K/V in the device is right; only the difference is put back.

| | K/V | state |
|---|---|---|
| c ≥ p and the mount is on the resident path | stays where it is | the whole of it goes back into the engine |
| c < p | [⌊c ÷ 4⌋ × 4, p) from the host tree | the whole of it goes back |

The copy starts at the page of c: a page is `[page][kv_head][page_size][head_dim]`, the smallest stretch that can be
copied whole, and the cells of c's page before c belong to the same batch of tokens.  c is the smaller of the tokens'
common prefix and what the device really holds (after a prefill that was stopped it holds less than it read).  The branch
is the root path of the node: a later branch's pages cover the ones of the branch before where they overlap.  The draft
layers' K/V is saved and restored by the same functions as the main layers'; the core completes the draft ring after it.

A mount that cannot be made is said and the request is read from token 0 (`the node at P cannot be mounted (...)`); a
failed copy ends the request (`mounting the node at P: the K/V transfer failed`).

## 7. Eviction

**The budget** is in bytes, states and K/V together.  Over it, the ends of paths are cut: a cut starts at a leaf and goes
up to the nearest boundary or fork, and gives back that stretch.  What is above a fork belongs to other paths and stays.
A small subtree off the trunk can only lose what is its own, which is as small as its share of the bytes.

**The order** is by the score idle time ÷ the cost to build it again (the stretch's tokens at the compiled-in 4500 a
second), the largest first.  The resident path's idle time is 0, so it is always last.

| candidate | cut | to build again | idle | score |
|---|---|---|---|---|
| the main path (in use) | 200K | 44 s | 0 | 0 |
| a small subtree an edit left (used 10 min ago) | 5K | 1.1 s | 600 s | 545 |
| another conversation (used 30 min ago) | 10K | 2.2 s | 1800 s | 818 |

**Boundaries and the order of things** (§7.3): a boundary is where a cut stops going up, not a layer of its own - whether
a state is one does not enter the score.  Once a chain's end is cut, the boundary below it is the leaf, a candidate one
stretch longer, ranked by its score; only when the boundary is cut does the stretch above it become a candidate.  So a
long chain is given back from the leaf to the root, boundary by boundary.

A capture that does not fit is skipped after the pruning (`the capture at P is skipped: the budget or the RAM floor leaves
no room for it (...)`); a request never fails for it.  Before every capture the host's free RAM is sampled: under
`--conversation-cache-min-free-mib` (2560) the tree is pruned first, and the capture is skipped when that is not enough.
The tips of the other contexts (the batch slots', §16) are never pruned through while the slot holds its conversation.

## 8. Pictures

A picture is a placeholder token in the sequence; its embeddings come from the picture reader, and its K/V lies with the
text's.  So the tree's branches hold it like any other.  A state knows a key per picture below it (where it starts, and a
hash of its grid and of the embeddings' rows - the core's `ConversationImageKey`); a state is a candidate only when the
request's keys below the mount are the same, one for one, and the agreement is cut before a picture that changed (#2228).
A position inside a picture is never a mount.

A vertex's identity carries the pictures too (2026-12-08): two pictures of one size with the same text are the same tokens,
so a vertex is opened only for the same pictures (`ckpt_img_sig`); a request with another picture opens its own.

## 9. What a scenario costs

| scenario | mounts | cost |
|---|---|---|
| a tool result inside the loop | the resident sequence's end; with a write-back that does not match, the turn before's prompt's end | nothing; with the mismatch, that turn's generation and the tool result are read again.  The generation's end passed by is cleared at this arrival |
| a user message after the loop | the same | the same |
| an edited message, this one or an earlier one | the deepest boundary | the state only; the answer's text and the new message are read.  The plain segment below the boundary is cleared |
| the last turn regenerated | the turn's prompt's end (for the moment) | the state only; four tokens are read.  The reply stays below as a plain node and is cleared; going back to it reads that turn from the prompt's end |
| the half of the output kept after a stop, then a message | the stop (for the moment) | the state only; the message is read |
| the half dropped after a stop, then a message | the turn's prompt's end | the state only; four tokens and the message are read; the stop below it is cleared |
| the next turn drops the generation | the turn's prompt's end | the state only; what is new is read; the generation's end is cleared |
| over to another path, and back | the deepest matching state of each | each switch puts back a path's K/V beyond the common prefix (§6) |
| a new conversation | the root | the state only; the system prompt is skipped |

**The write-back mismatch** is what colours this table.  Of 168 continuations of one chain in a day of real traffic, 153
(91 %) went on from the generation's end as they were and 15 left inside the generation - at a word or punctuation the
model split as the tokenizer would not have.  None left at the reasoning/content boundary.  Such a request falls back to
the turn before's prompt's end and reads that turn again (about 0.27 ms a token).  Two more write-backs do not reach the
generation's end either: a client that does not send the reasoning back, and a generation whose content is trimmed at its
start.  Both only read more.

A decode stopped goes the way a generation that ended does: the session stops on the tokens it gave out.  When the client
went away with tokens in flight its text is shorter than the engine's, and the next request mounts this turn's prompt's end.

## 12.3 The template's tokens

| token | id (Qwen4) | used for | set by |
|---|---|---|---|
| `<\|im_start\|>` | 248045 | finding the start of a turn | `--turn-token` |
| the role word of a system turn | 8678 (`system`), 33259 (`developer`) | the root: the first turn that is neither | compiled in (was `STRATA_CKPT_TREE_SYSTEM_ROLES`) |
| the role word of a tool result | 13766 (`tool`) | §4: a last round with a `tool` turn in it is a tool result | compiled in (was `STRATA_CKPT_TREE_TOOL_ROLES`) |
| the role word of a user turn | 846 (`user`) | §4: the last round is `tool` and `user` turns, as far as a turn of another role | compiled in (was `STRATA_CKPT_TREE_USER_ROLES`) |

These are properties of the tokenizer's vocabulary, not constants of the engine: with another model they are to be checked
again, and the engine's startup line prints the two that decide a tool result.  The last round is found from the end: the
last `<|im_start|>` of the prompt is the generation head; the run of `tool` and `user` turns before it is the last round; a
`tool` turn in it makes it a tool result.  A special token cannot be written into the text of a message (the template
encodes it with special tokens off), so a turn's start is exactly its boundary and the answer does not depend on how deep
the mount is.  A wrong id is silent: the tree does not look at a request's tools, and nothing else tells a tool result -
the turn is taken for a user message, the mount becomes a boundary, and the states inside the agent loop stay in the tree
until the budget takes them.

## 12.4 What two runs may be held to

1. **Whether a restore is exact is judged by the read-back.**  With `STRATA_CKPT_VERIFY=1` every mount is followed by
   the engine's reading the state and the K/V it wrote into the device back and comparing them with the tree's, byte for
   byte (`verified the node at P in T ms ...`; a difference is `DIFFERS` and the process ends).  It reads the device's own
   copy: neither a product of the restore's path nor the request's text.
2. **The greedy output depends on where the K/V cells came from.**  One token at one position, computed in a chunk of
   another shape, gives K/V that differ in the low bits; a request that keeps such cells now and then turns a token after
   100-160 characters.  Two runs are held to be the same only when their history of chunks is the same - a cold read and a
   continuation are not.
3. **With a drafter the greedy output depends on how the verifier's window was made up** too, and that depends on the
   process's history: two runs of one state and one K/V can differ by a few tokens.  A strict comparison token for token is
   made in plain decode only (§15).

## 12.5 Implementation choices

| | as implemented | why |
|---|---|---|
| the switch | `--ckpt HOST` (a first field above 0); under it `--prompt-cache` and `--conversation-cache-mib` are set to 0, given or not | the chain cannot hold a checkpoint, the parked layer has no budget, nothing sizes either from the free RAM (§16) |
| the upstream cache's code | stays as it is; it runs with 0 | a peer, not a removal: a removal would be a thousand lines of conflicts at every merge |
| the tree | a vertex is a position, the K/V stretch to its parent, and (maybe) a state; clearing a state frees the state alone | the K/V of a cleared state stays on its branch (§4); every root path is complete |
| a K/V stretch | the pages [⌊parent ÷ 4⌋, ⌈pos ÷ 4⌉), the pooled rows [⌊parent ÷ 4⌋, ⌊pos ÷ 4⌋); the cells after pos in the last page are zero on the host | the page is the smallest stretch that copies whole; the spare row of pos is rebuilt from the state's `dead` |
| where the restore starts | the page of c | the pooled row of c's block was computed with the old branch's cells |
| the drafter | the draft layers are saved and restored with the main layers; the ring is completed after | the core's drafter keeps the host copy as the authority |
| the resident sequence | the tree notes the tokens the device holds, how many of them are exact, and whether the state is exact | after a prefill that was stopped the device holds less than it read |
| the root's position | from token 1, the first turn whose role is neither system nor developer, when it is not before `--prompt-cache-root` | the upstream `root_at` takes the first turn boundary after 2048, whatever the role |
| a stopped request | a STOP in the decode goes the way an ended generation does; a prefill stopped exactly is captured where it stopped, else the cells read are kept and nothing is captured | the core's `serve_stop_bound` |
| RAM | the free RAM is sampled before a capture: pruned first, skipped when still short | the core's admission (`conversation_memory_admit`) |
| with the rest of the engine | `--batch`: §16; `--kv-grow`: allowed; a layer split, more than one GPU, and `--batch` with the MTP drafter without `--batch-mtp`: refused at the start | §14 |
| a session file | RESTORE's conversation is taken into the tree as a plain state under the deepest state that starts it; SAVE writes no checkpoint (the chain is empty) | the session files are to be designed again (§16) |
| `ckpt=0` (`strata_checkpoint: false`) | the root is captured, the prompt's end and the generation's end are not; the core marks the resident sequence not to be continued after it, and the next request mounts a state of the tree | the client's request |
| a capture's plan | a state does not carry the core's `PromptPlan` | every mount is at a capture point; what is before it comes from the tree, what is after is read by the request's own chunks |

## 12.6 Observability

**Log lines.**  The tree writes `strata serve: ckpt tree: ...` to stderr - the log - and a batch slot's captures say
`ckpt tree (slot N):`.  The startup line says the budgets and the format of the lines: `strata serve: ckpt tree: on, tree N
MiB, images N MiB, state ring N slots (--ckpt HOST[:IMAGES[:RING]]); log format 5; a tool result is a round of tool or user
turns with a tool turn in it (the tokenizer's ids ... and ...); the chain of checkpoints and the parked conversations are
off`.  Most lines end with `tree: V vertices, N nodes, B MiB`.

| line | |
|---|---|
| `a request of N tokens mounts ... (reused R; the cells agree to C); K nodes cleared[; a tool-result turn, ...]; tree: ...` | §5 |
| `mounted the node at P in T ms: the K/V of [F, P) (the cells agreed to C) from B branches of the host tree where the cells did not hold it, the state with it` | a mount that moved K/V |
| `mounted the node at P in T ms: the state with it (the cells agreed to C: no K/V was moved)` | a mount of the state only |
| `the node at P cannot be mounted (...)`, `mounting the node at P: the K/V transfer failed: ...` | a mount that did not go |
| `verified the node at P in T ms: the running state[ and the K/V it moved (X cells, Y pooled rows, B branches)] equals the tree's`, `the mount of the node at P DIFFERS from the tree: ...` | the read-back (`STRATA_CKPT_VERIFY=1`) |
| `captured the root \| the prompt end \| the generation end \| a stopped request at P (K/V of the branch \| no new K/V[, the state][ (it was there)]) in T ms: sync .., state .., K/V ..; tree: ...` | a capture |
| `the capture at P is skipped: ...` | no room, or a copy that failed |
| `for the capture at P the budget lets a tail go: from the leaf at L up to U, C tokens of K/V, N nodes, idle I s, B MiB` | the pruning |
| `the stopped read leaves the cells of this prompt's first N tokens` | a prefill stopped between chunks |
| `the arena: N MiB reserved[ on the card's NUMA node \| on the engine's own node (the card's was refused) \| , the node not known], no transparent huge pages` | the tree's arena at the start (§17) |
| `an image of the pool is made for the path up to P (M MiB of room)`, `the image of the path up to P is grown (M MiB of room)`, `the pool lets an image go: the path up to P (M MiB), for a larger one` (before 12-13: `..., the least recently used`), `the pool lets an image go: the path up to P (M MiB): the image made for the path up to P' holds all of it` (covered), `an image of the pool goes with its path: up to P (M MiB)`, `no image with room for C cells (M MiB): the pool's B MiB are taken` \| `... : the pool keeps its larger images: S MiB of smaller ones would not make room[ (the card has N MiB more to give)]` \| `... : <the card's reason>` | the images (§17) |
| `mounted the node at P in T ms: the K/V of [F, P) (the cells agreed to C) from an image of the pool, the state with it` | a mount out of an image |
| `... in T ms: sync .., state .., K/V .., image I; the branch's K/V is written back in the background; tree: ...` | a capture the write-back took (the `image` step, format 4) |
| `the write-back declines the branch of the capture at P (...): it is copied out as before` | a capture the write-back would not take - the branch went to the host tree on the request's path |
| `the arena: X MiB resident, Y MiB in the tree's branches, A of B segments out of it; the write-back: N branches, M MiB copied in S s, F flushes waited W ms in all[; the pool: K images, M of N MiB on the card]` | the figures, every 32 captures |
| `a branch's write-back failed: the tree's nodes and branches go too` | a write that failed |
| `structure v1 now <epoch> rate <r> tip <id> [others <id>,<id>,...] n <k> <k records of `id par point pos flags bytes idle`>` | the shape, after every change of the tree (the card).  `others` (format 3) is there only when a batch slot holds a conversation: the slots' tips, in the same numbering — the card lights their paths as live too, the engine never prunes through them |

**The serve layer** (`terminal/serve/ckpt_tree_metrics.py`) reads them into `/metrics`' `conversation_cache.tree`, fills the
card's and the `strata:conversation_cache_*` fields with the tree's counts while the tree is on, ends the Prometheus text
with `strata:ckpt_tree_*`, and keeps the seam log (a request that leaves the reply it follows inside that reply: positions
and counts, never a text; `STRATA_CKPT_SEAM_LOG` names the file, else `<XDG_STATE_HOME>/strata/ckpt-seam.log`).  The fork's
`serve/server.py` hangs it on itself; `install(server)` does it for a serve layer installed from upstream.

The seam log sees a request through the engine's generator (`StrataEngine.generate`), wrapped so that the wrapper is not
there for the consumer: a close stops the engine (STOP, the drain to its DONE) and what the engine's own end of the request
raises goes on to the consumer as before - a STOP the engine never acknowledged is an `EngineSilent` the serve layer ends
the request by (#481).  The request's record is taken after that end, so its finish is the engine's.

The lines have a number, `log format N` (the engine's `kLogFormat`): the reader knows formats up to its `KNOWN_FORMAT`, and
counts a line it does not know (`unclaimed`) instead of failing.  The engine's unit test of the serve side writes the lines
of a fake host (`ckpt_tree_serve_test`, `STRATA_CKPT_SERVE_TEST_LINES=<file>`), and `terminal/serve/test_ckpt_tree.py`
reads a copy of them: a line changed on one side fails the other.

**The card** is `terminal/serve/web/ckpt-tree.js`: the shape (a vertical SVG: a state is a circle with its capture point's
letter R / P / G / S, a vertex whose state was cleared folds into the edge below it, the order the leaves go in when the
budget tightens is shown under them, the live paths are green — with --batch the slots' tips are live paths too, the
dump's `others` — and the pulse marks each chain's deepest tip (a tip another tip grew past stays green, still: the
main session overtook the slot's held tip) beside the numbers (the reuse of the
prompts, the memory against the budget, the captures by point, the mounts by kind, the housekeeping).  `app.js` hands over
to it when the tree is on and takes the card back when it is off.

## 13. Decisions

- Four capture points, all at a turn's boundary (a fifth at the end of the reasoning was tried on 2026-12-07 and removed
  the day after: the mismatches are not there, and it cost more than it saved).
- Only the root and a generation's end are boundaries; the states of a loop are cleared by the next request's arrival, up
  the chain of parents and down below the mount.
- A tool result is the last round of the prompt (`tool` and `user` turns), not the last turn.
- Eviction by the score alone; no cap on boundaries, no tier.
- The tree is host-only and knows nothing of the engine; the serve loop reaches it through a module of its own.
- The engine has no tokenizer: a write-back that does not match the generated tokens is diagnosed in the serve layer.
- The staging area (§17): the memory policy and the tree's arena first (no VRAM), then the state ring, then the images
  on the card with the write-back through them - not a staging buffer of its own.

## 14. Limits

- **Two ids decide a tool result** (§12.3), and a wrong one is silent: the engine's startup line prints them.
- **The read-back** costs 55 ms to 1.6 s a mount (1.6 s for a path of 344K cells): a diagnostic, not for a deployment.
- **The images** (§17) are the main session's alone - the flag's second field with `--batch` is refused - for the int8 K/V
  layout; the MTP drafter's layout is covered by the unit test, not by a run on an engine.  A path under 16,384 cells has
  none.  Two conversations longer than half the pool do not both have one.
- **A request's own `pin`** (`strata_prefix`, `pin=N` in the engine) does nothing under the tree: the request goes on, and
  its shared prefix is read again for every question.
- **A layer split and more than one GPU** move the session between stages: refused with the tree.
- **`--batch` with the MTP drafter without `--batch-mtp`**: a slot has no draft K/V of its own under it, a state captured
  from the slot has no draft layers, and a mount with the MTP drafter wants every layer's cells on the whole path.
- **SSD spill, persistence and the session files** are not designed for the tree yet.
- **BYIELD** (a long read giving way to another request) is off under the tree: it was keyed on `--prompt-cache > 0`.
- **The root's threshold and the RAM floor** are the upstream's two flags (`--prompt-cache-root`,
  `--conversation-cache-min-free-mib`).

## 15. The regression

`engine/tests/ckpt_tree/`:

```
python3 make_configs.py --base <a run config> --out DIR --exe <the engine build under test> --gpu 0 --port 18435
bash regress_all.sh DIR                    # the two runs, in tmux: each restarts an instance on its own config and drives it
```

`make_configs.py` derives the configs from one base config (a deployment's): `test` (the tree, the drafter as the base has
it, the read-back on), `xtest` (plain decode: no drafter, `--spec 2 --suffix-draft 0 --lookup-max-t 0 --lookup-chain 0`,
`STRATA_DETERMINISTIC=1`), `core` / `xcore` (the tree off: the upstream cache on the same binary), `cold` (`--prompt-cache
0`), `small` (400 MiB), `batch` / `xbatch` (`--batch 2`), `sbatch` (`--batch 2`, 400 MiB: the captures wait for room),
`kvgrow` / `xkvgrow` (`--kv-grow`).  `instance.sh` starts, stops and watches one; `tree_regress.py` drives the scenarios
S1-S10 (§9) and checks the lines; `tree_batch.py` drives two overlapping conversations against a `--batch` config;
`shape.py` sums up a log's last shape.  The scenarios assume the Qwen4 template and its token counts (§12.3).

Two runs: the regular one judges what the tree does at every arrival and that every mount was read back; the exact one, in
plain decode, also judges that two runs from the same place are the same token for token (§12.4).

Facts of the engine the checks rest on (each measured):

1. With the MTP drafter the greedy output is not bit for bit reproducible: the window's make-up follows the process's
   history.  A comparison token for token is judged in plain decode only.
2. K/V cells that come from another cold read (another shape of chunk) turn the greedy output that follows from its first
   characters.
3. The serve layer notices a client that went away only when a write to it fails, and the writes follow the engine's lines
   of output: during a prefill a cancel lands at the end of a chunk.
4. The upstream root checkpoint takes the first turn boundary not before 2048, whatever the role; the tree's root is the
   first turn that is not a system's.
5. `ckpt=0` skips the prompt's end and the generation's end (the root is taken), and the core marks the resident sequence
   not to be continued after it.
6. The template does not always write a reply back as the tokens generated (the whitespace at the end of the reasoning is
   trimmed); a reply with reasoning and no content is not carried into the history at all unless `max_tokens` is enough.
7. A `<tool_response>` written by a user inside the text is not what decides a tool result (the roles do, §12.3).
8. A `pin` in the body of a request is dropped under the tree.

Timings are compared inside one run only: the same quantity can differ three times between two runs.

## 16. The tree as a mechanism of its own

Until 2026-12-09 the tree was a tenant of the upstream conversation cache: switched on by `STRATA_CKPT_TREE=1`, given its
budget by `--conversation-cache-mib`, read by a parser that lived beside the launcher, drawn by a card patched into an
installed `app.js`, and regressed by scripts that knew one server's directories.  It now stands beside the upstream cache
as a peer:

- **The flag** (§12.5): `--ckpt-tree-mib N`.  `STRATA_CKPT_TREE` in the environment is refused (exit code 2): who sets it
  believes the tree is on.  The five host-side variables stay (`STRATA_CKPT_TREE_VERIFY`, `_TOOL_ROLES`, `_USER_ROLES`,
  `_SYSTEM_ROLES`, `_READ_RATE`).  (As of the 12-12 consolidation the flag is `--ckpt`, only `STRATA_CKPT_VERIFY` is left,
  and the old verify name is refused too when the tree is on - §20.)
- **The module**: what the serve loop does with the tree at a request's points is `ckpt_tree_serve.hpp` - the arrival, the
  capture, the mount with its read-back, the clearing (#879) - and a pure function that decides where a request starts.
  Everything that touches the device or the loop's pools goes through the caller's host object, so the unit test runs the
  decisions on a fake.
- **`--batch`, the first stage.**  The tree is the slots' memory, and a request is still admitted through the main session;
  the upstream slots stay the cache they are.  Every slot has a context (§2), and the tip of a context is never pruned
  through while the slot holds its conversation.  When a request ends in a slot its generation's end is taken from the
  slot's session, at a point where no window of the slot is in flight.  A request of that conversation may then start in
  the main session while the slot is deeper than any state: the serve loop copies the slot's sessions back, and this
  request's captures hang under the slot's tip.  A slot that no longer holds its chat (given up, evicted, overwritten) is
  forgotten, and its path may be pruned again.
- **`--kv-grow`** is allowed: the elastic K/V maps this request's cells before the mount, and shrinks after it.
- **A small budget with slots** (400 MiB, `engine/tests/ckpt_tree/`'s `sbatch`): every context's tip is in use - an idle
  slot still holds its conversation in the device - so the pruning has no tail to take and the tree fills up; later
  captures wait for room, and a conversation whose slot was overwritten goes on from the deepest node the tree still has.
  Protection first is intended: once a slot is overwritten, the tree's copy is the only one.  The deployment's 16384 MiB
  does not come near this.
- **What is not done**: the second stage of `--batch` (a slot mounts directly, without the two copies of a whole
  conversation at every admission), persistence, the SSD spill, the session files.  (The K/V segments come through the
  segment pool since 2026-12-12: the arena, §17.)

## 17. The staging area

What a switch and a capture moved across PCIe was slow for a reason in host memory, not in the GPU: every capture wrote
fresh pages (their first touch inside the DMA, 1.5 GB/s), and pages the kernel's NUMA scanner had marked were read back
at 2.4 GB/s - one fault every 4 KiB.  The staging area is four parts that take those bytes off that road.  All four are on
in the deployment since 2026-12-12.

```
strata --serve ... --ckpt 16384:4480:6
```

**The memory policy.**  Upstream's `keep_scanner_off()` (`platform/numa_balancing.hpp`: the process takes an explicit
policy, `MPOL_LOCAL` - the same placement as the default, but the scanner leaves an explicit policy alone) was called by
the HIP build only (on AMD a marked page costs the driver its queues, #4866 / #4867).  This fork calls it on Linux too, at
the start of `main()`, when the kernel balances NUMA and nobody chose a policy; `STRATA_NUMA_BALANCING=keep` has the
process keep the default.  The line it prints is `strata: numa: ...`.

**The arena.**  The tree's K/V segments come out of an arena of the tree's own budget instead of the heap.  It is
upstream's `SegmentPool` with a reservation of this fork's around its
OS layer (`TreeArenaOs` in `generate.cpp`): `MADV_NOHUGEPAGE`, and `mbind(MPOL_PREFERRED)` to the NUMA node of the card,
so a capture writes pages that are warm and on the node the card reads from.  Upstream's filler makes the arena resident
while the engine is idle, up to the budget less what the branches hold; the segments a capture takes out of it count
against the tree's budget as before.  Since the consolidation the arena has no switch: it is always on with the tree -
`STRATA_PARK_SEGPOOL_MIB=0` no longer turns it off either (that was the pre-consolidation binary's way, as was the
`--ckpt-tree-arena none` flag, now refused as unknown).  The startup says `strata serve: ckpt tree: the arena: 16384 MiB
reserved on the card's NUMA node, no transparent huge pages`.

**The state ring.**  Upstream's, by its own variables: `STRATA_CKPT_ASYNC=1 STRATA_CKPT_VRAM_SLOTS=N` (the deployment's N
is 6).  A capture's GDN state (63.5 MiB) goes device to device into a staging slot and to the host on a thread of its own
through a 4 MiB pinned piece; the last N states stay in VRAM slots, and a mount that finds its node's state in one of them
copies it device to device.  About 445 MiB of VRAM, the slots taken the first time they are used and only while more than
1.5 GiB stays free.

**The images.**  The flag's second field (MiB; 0 or absent = off) is the budget of a pool on the card.  An image is the leading cells
of one path of the tree in device memory (`ConversationKvMirror`, `conversation_snapshot.hpp`: per QSA layer the five
parts k, v, k_scale, v_scale and the pooled rows, page-major - page q is at the same offset in the session's pool and in
the image, so a range of pages is one device-to-device copy per part).  Its bytes are the cells times 11,841; its room for
a path is the cells rounded up to 8192 and one quantum more, so a path grows into its image by turns.  A path under
16,384 cells gets no image.

- *At an arrival*, the request's node is looked up (`image_for`): an image whose tip is still in the tree - known by what
  it is, its position, its path's hash and its pictures' signature, since a pruned vertex's address is reused - and lies
  on the path of, is a hit.  The mount copies `[the common prefix, resume)` out of it (device to device, 280-570 GB/s)
  and asks the host tree for nothing; when the node is below the image's tip the copy stops at the node, so a fork inside
  an image mounts from it too.  The hit is bound to the request (its tip becomes the node).  A miss on a path of 16,384
  cells or more makes an image and fills it with what the session then holds.
- *At a capture* (the main context's alone), the branch goes device to device into the path's image first, and the path
  outgrowing its image has a bigger one made from the session.  No image (none fits, said in a line): the capture takes
  the host tree as before.
- *The pool*: the sum of the images' bytes is kept within the budget.  The images whose tip the tree let go of go first
  (that is taking dead room back, whatever their size).  Then the pool's rule (2026-12-13): a new image takes the place
  only of images **strictly smaller** than itself, the smallest first, and lets go as few as make room; an image already
  in the pool is never let go for one of its own size (two paths of a size would trade the pool back and forth, and
  neither would ever be found) nor for a smaller one.  When the smaller ones all together would not make room, none goes:
  the new image is done without (a line says so) and the path takes the host tree.  A growth's old image is of no account
  either way (neither room the pool has, nor one that may go).  Two further pieces sit in the same rule (2026-12-13, §23):
  - *Covered images*: an image already in the pool whose tip lies on the path the new image is made for (e.g. a path's
    earlier image left behind after a refused growth) is held whole by the new one.  Once the rule says the new image is
    made, covered images are first in line to give room regardless of size, and any that remained after allocation are
    retired (logged as `holds all of it`, counted in `covered`); while the rule says none goes, they stay as any other.
  - *The card's room*: the host tells the pool (`Pool::room`) how much VRAM the card can still give by the same floor as
    `Pool::alloc` (1.5 GiB for the engine's work plus what the state ring has not taken yet; negative when already short
    of that floor).  The shortfall is the budget's or the card's, whichever is more: when even the smaller images
    together cannot clear it, none is evicted and the card is not asked (refusal line adds `(the card has N MiB more to
    give)` when the card is the tighter bound); when they can, strictly smaller images give room for the card too.
  No clock, no history: the rule reads the pool's sizes, the path, and the card's live room alone.

**The write-back.**  The image is the staging: a capture's branch is not read device to host on the request's path any
more.  `ConversationKvWriter::stage` allocates the host range and leaves it unfilled; the writer's thread fills it from
the image through two pinned 4 MiB pieces, sleeping 1 ms on a piece while the engine decodes.  A host branch is not whole
until `drain` returned, and nothing reads or frees one before that: a mount flushes before it reads the host tree, and
the tree's prunings and its clearing call back through `CkptTree::set_before_kv_free` to wait first; an image is not
dropped nor re-tipped under a write either.  A write that failed empties the tree (as #879 does), and says so.  The
branch's cells stay valid in the image until then, which is why nothing may overwrite them.

**What it measured** (one A100-PCIE-40GB, two conversations of 74.6K and 59.8K tokens taking turns, the same binary
with the area off and on):

| | off | on |
|---|---|---|
| a switch's mount (the K/V back into the main session), n=10 | p50 147.7 ms, max 289 (5.3 GB/s) | p50 2.5 ms, max 3.8 (315 GB/s) |
| a capture on a request's path | 16.1 ms (the state's 15.5) | 1.0-1.4 ms |
| the capture after a cold read (a branch of 74.6K tokens) | 623 ms | 42 ms |
| the prompt's read in a switch's request (23 new tokens) | 217-405 ms | 94-95 ms |

A path as long as the context: 344,604 tokens, an image of 4070 MiB in one allocation, and its mount after another
conversation took the session 7.2 ms (566 GB/s).  The deployment's budget of 4480 MiB holds one such image; two
conversations of 200-316K tokens do not both fit, and the one without an image mounts from the host tree at about
4.3 GB/s.

**Switches.**  `--ckpt HOST:0` - the flag's second field 0 or absent - has no images, and with them no write-back: a
capture is as before; the arena and the ring stay.  `--ckpt HOST::0` turns the ring off; with no third field the
environment's `STRATA_CKPT_VRAM_SLOTS` rule holds.  The tree without images and without the ring is the tree as it was on
2026-12-11, except for the memory policy, which is the binary's (`STRATA_NUMA_BALANCING=keep` for the old behaviour).
The pre-consolidation names (`--ckpt-tree-mib`, `--ckpt-tree-images`, `--ckpt-tree-arena`) are refused as unknown flags.
Images with `--batch` are refused (exit code 2): the images mirror the main session alone.  With the images on, the pool's
lines are part of `log format 5` (§12.6).

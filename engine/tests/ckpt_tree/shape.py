#!/usr/bin/env python3
"""The shape of the tree from an engine log's last `structure v1` line (docs/CKPT_TREE.md, 12.6): the states by capture
point, and what is left on the path from the root to the tip.  Reads the tree's structure and arrival lines only, never
a conversation's text.

usage: python3 shape.py <engine.log>"""
import collections
import re
import sys

POINT = {0: "R", 1: "P", 2: "G", 3: "S"}

path = sys.argv[1] if len(sys.argv) > 1 else ""
if not path:
    sys.exit(__doc__)
struct, arrivals = [], []
for line in open(path, errors="replace"):
    if "ckpt tree: structure v1 now" in line:
        struct.append(line)
    elif "ckpt tree: a request of" in line:
        arrivals.append(line)
if not struct:
    print("no structure line")
    sys.exit(0)
m = re.search(r"structure v1 now ([\d.]+) rate ([\d.]+) tip (-?\d+) n (\d+)(?: (.*))?$", struct[-1].strip())
at, tip, n, rest = m.group(1), int(m.group(3)), int(m.group(4)), (m.group(5) or "").split()
v = {}
for i in range(n):
    a = rest[7 * i:7 * i + 7]
    v[int(a[0])] = dict(par=int(a[1]), point=int(a[2]), pos=int(a[3]), has=bool(int(a[4]) & 1), idle=float(a[6]))
states = {k for k, x in v.items() if x["has"]}
by = collections.Counter(POINT[x["point"]] for k, x in v.items() if x["has"])
# from the deepest state up to the root (the tip may be a vertex being captured, without its state yet)
chain, c = [], max(states, key=lambda k: v[k]["pos"]) if states else -1
while c in v:
    if v[c]["has"]:
        chain.append(c)
    c = v[c]["par"]
    if c < 0:
        break
chain.reverse()
on_path = " ".join(POINT[v[k]["point"]] + "@" + str(v[k]["pos"]) for k in chain)
off = sorted((x["pos"], POINT[x["point"]]) for k, x in v.items() if x["has"] and k not in set(chain))
tool = sum(1 for l in arrivals if "tool-result turn" in l)
print("structure at=%s vertices=%d states=%d by_point=%s" % (at, n, len(states), dict(sorted(by.items()))))
print("on the path root -> tip, %d states: %s" % (len(chain), on_path))
print("off the path, %d states: %s" % (len(off), " ".join(p + "@" + str(q) for q, p in off[:12]) + (" ..." if len(off) > 12 else "")))
print("%d arrivals, %d of them a tool result turn" % (len(arrivals), tool))

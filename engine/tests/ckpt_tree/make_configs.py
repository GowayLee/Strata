#!/usr/bin/env python3
"""The run configs of the checkpoint tree's tests, all derived from one base config (a deployment's, or any the terminal's
`strata launch` wrote): the model, the pack and the engine flags come from it, and only what the tests vary is changed
here.  Running this again writes the same files.

The engine's flag is --ckpt HOST[:IMAGES[:RING]] (0, or absent: the tree is off, and the conversation cache is the
upstream one).
A config with the tree carries that flag and neither --prompt-cache nor --conversation-cache-mib: the tree does not read
them.  A config without it keeps what the base has.

Written (<prefix>-<name>.json, the engine log beside it as <prefix>-<name>.engine.log):
  test      the tree on, STRATA_CKPT_VERIFY=1 (after every mount the state and the K/V in the device are read back
            and compared with the tree's, byte for byte) - the regular regression (tree_regress.py --verify)
  xtest     the same in plain decode: no drafter (drafting off), `--spec 2 --suffix-draft 0 --lookup-max-t 0
            --lookup-chain 0`, STRATA_DETERMINISTIC=1 - the shape of every window is fixed, so two runs from the same
            place can be held to be the same token for token (tree_regress.py --strict --verify)
  core      the tree off: the upstream conversation cache on the same binary, to set against the tree
  xcore     the same in plain decode
  cold      --prompt-cache 0: every prompt read from token 0, a reference
  small     the tree with 400 MiB: the pruning and "no room for this capture" are forced out
  batch     the tree with --batch 2 (STRATA_CKPT_VERIFY=1)
  xbatch    the same in plain decode
  sbatch    --batch 2 with 400 MiB: the pruning runs while the slots hold their conversations
  kvgrow    the tree with --kv-grow (STRATA_CKPT_VERIFY=1)
  xkvgrow   the same in plain decode
The drafter the base config names is kept as it is outside plain decode (a deployment's drafts: what the regular run is
about).

Why plain decode is a configuration of its own: with a drafter the verifier's result depends on how its window is made
up, the window is the batch's shape, and that depends on the process's history (the draft policy picks a window by what
it measured, the drafter's input follows the history) - so two runs of one state and one K/V can differ by a few tokens
(the engine's --deterministic note).  In plain decode the window's shape is fixed.

usage: make_configs.py --base FILE --out DIR [--prefix ckpt-tree] [--exe FILE] [--cwd DIR] [--gpu N] [--port 18435]
                       [--budget-mib N] [--batch 2] [--set KEY=VALUE ...]
--exe: the engine binary to test (a build of its own: instance.sh tells the instance by it).  --cwd: where the serve
layer's packages are (an installed package's folder, or the fork's terminal/).  --budget-mib: the tree's budget (default:
the base's --conversation-cache-mib or --ckpt-tree-mib, else 16384).  --set: a variable the instance's serve layer is to
run with, as the deployment's launcher exports it (an installed package's STRATA_DATA_DIR, XDG_DATA_HOME, STRATA_HOME
and XDG_STATE_HOME: unset, the package takes the user's home); they are written to DIR/instance.env, which instance.sh
reads at every start."""
import argparse
import copy
import json
import os

PLAIN = ["--spec", "2", "--suffix-draft", "0", "--lookup-max-t", "0", "--lookup-chain", "0"]
TREE, PARK, CHAIN = "--ckpt", "--conversation-cache-mib", "--prompt-cache"
ARG_KEYS = ("args", "args_written", "args_derived")   # the terminal writes the engine's flags down three times


def flag_value(args, flag):
    """The value `flag` is given in `args`, None when it is not there (or has no value)."""
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def set_flag(args, flag, value):
    """`--flag value` replaced (or appended)."""
    out = list(args)
    if flag in out:
        out[out.index(flag) + 1] = str(value)
    else:
        out += [flag, str(value)]
    return out


def drop_flag(args, flag):
    """`--flag value` taken out (nothing done when it is not there)."""
    out, i = list(args), 0
    while flag in out[i:]:
        k = out.index(flag, i)
        del out[k:k + 2]
        i = k
    return out


def drop_flags_starting(args, *starts):
    """Every `--flag value` whose flag starts with one of `starts` taken out."""
    out, i = [], 0
    while i < len(args):
        if args[i].startswith("-") and any(args[i].startswith(s) for s in starts):
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def edit(c, fn):
    c = copy.deepcopy(c)
    for key in ARG_KEYS:
        if key in c:
            c[key] = fn(c[key])
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the run config the tests' are derived from")
    ap.add_argument("--out", required=True, help="where the configs are written")
    ap.add_argument("--prefix", default="ckpt-tree")
    ap.add_argument("--exe", default=None, help="the engine binary under test")
    ap.add_argument("--cwd", default=None, help="the folder the serve layer's packages are in")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--port", type=int, default=18435)
    ap.add_argument("--budget-mib", type=int, default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="exported for the instance's serve layer")
    a = ap.parse_args()
    with open(a.base) as f:
        base = json.load(f)
    tree_value = (flag_value(base.get("args") or [], TREE) or "").split(":")[0]   # the spec's HOST (the tree's budget)
    budget = a.budget_mib or int(flag_value(base.get("args") or [], PARK) or tree_value or 16384)
    base["exe"] = a.exe or base["exe"]
    base["cwd"] = a.cwd or base["cwd"]
    if a.gpu is not None:
        base["gpu"] = a.gpu
        base["gpus_asked"] = True
    base["port"] = a.port
    base["host"] = "127.0.0.1"
    base["open_browser"] = False
    base = edit(base, lambda args: drop_flag(args, TREE))   # the base's own cache is the upstream one's here (park() says so)
    base["env"] = {k: v for k, v in (base.get("env") or {}).items() if not k.startswith("STRATA_CKPT")}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "instance.env"), "w") as f:
        for kv in a.set:
            f.write(kv + "\n")

    def write(name, c):
        c = copy.deepcopy(c)
        c["log"] = os.path.join(os.path.abspath(a.out), "%s-%s.engine.log" % (a.prefix, name))
        c["display_name"] = "Qwen4-35B-A3B %s" % name
        with open(os.path.join(a.out, "%s-%s.json" % (a.prefix, name)), "w") as f:
            json.dump(c, f, ensure_ascii=False, indent=1)
        print("wrote %s-%s.json" % (a.prefix, name))

    def tree(c, mib=None, spec=None):
        """The tree on (`--ckpt`; the upstream cache's flags are not read and not written).  `spec`: the whole flag
        (HOST:IMAGES:RING), for the configs that ask for images or a state ring."""
        c = edit(c, lambda args: set_flag(drop_flag(drop_flag(args, PARK), CHAIN), TREE, mib or budget))
        if spec is not None:
            c = edit(c, lambda args: set_flag(args, TREE, spec))
        c["env"] = dict(c.get("env") or {}, STRATA_CKPT_VERIFY="1")
        return c

    def park(c):
        """The tree off: the upstream conversation cache, with the tree's budget."""
        c = edit(c, lambda args: set_flag(drop_flag(args, TREE), PARK, budget))
        return c

    def exact(c):
        """Plain decode: no drafter, no suffix or lookup drafts, the window's shape fixed."""
        c = edit(c, lambda args: args + PLAIN)
        c["drafting"], c["qwen4_mtp_mode"] = "off", "off"
        c["user_args"] = drop_flags_starting(c.get("user_args") or [], "--draft", "--mtp", "--spec")   # (--draft-conf and the like)
        c["env"] = dict(c.get("env") or {}, STRATA_DETERMINISTIC="1")
        return c

    test = tree(base)
    write("test", test)
    write("xtest", exact(test))
    core = park(base)
    write("core", core)
    write("xcore", exact(core))
    write("cold", edit(core, lambda args: set_flag(args, CHAIN, 0)))
    write("small", tree(base, 400))
    write("ring", tree(base, spec="%d:0:6" % budget))          # the state ring through the flag, no images
    write("stage", tree(base, spec="%d:4480:6" % budget))      # the production's whole shape: images and the ring
    write("batch", edit(test, lambda args: set_flag(args, "--batch", a.batch)))
    write("xbatch", exact(edit(test, lambda args: set_flag(args, "--batch", a.batch))))
    write("sbatch", tree(edit(base, lambda args: set_flag(args, "--batch", a.batch)), 400))
    write("kvgrow", edit(test, lambda args: args + ["--kv-grow"]))
    write("xkvgrow", exact(edit(test, lambda args: args + ["--kv-grow"])))
    print("budget %d MiB, exe %s, gpu %s, port %d" % (budget, base["exe"], base.get("gpu"), a.port))


if __name__ == "__main__":
    main()

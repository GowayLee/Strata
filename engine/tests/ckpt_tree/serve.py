#!/usr/bin/env python3
"""Start the serve layer for a run config, with the checkpoint tree's reader on it (engine/tests/ckpt_tree).

`import serve.server` wants the terminal's packages on the path, and they are where the config's `cwd` says (an installed
package's folder with its own python/, or the fork's terminal/ with what requirements.txt asks for): this changes there
first.  The fork's serve/server.py hangs the tree's reader (serve/ckpt_tree_metrics.py) on itself when it is imported; a
package installed from upstream does not have the file, so the reader is loaded from the checkout (CKPT_TREE_METRICS, else
the fork's terminal/serve/ckpt_tree_metrics.py) and hung on the module the same way.

usage: serve.py --config FILE [--port N]        (the config: what `strata launch` writes - cwd, port, host, args, env, ...)
Run it with the interpreter of the folder in `cwd` (an installed package: `cd <cwd> && ./python/bin/python3.12 serve.py ...`)."""
import argparse
import importlib.util
import json
import os
import sys

# The tree's budget is its own flag's; nothing is sized from the free RAM.  (An upstream package's serve layer would add
# --conversation-cache-mib from the PC's RAM and say so: a flag the engine does not read under the tree.)
os.environ.setdefault("STRATA_NO_AUTO_CONVERSATION_CACHE", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    config = os.path.abspath(a.config)
    with open(config) as f:
        cfg = json.load(f)
    os.chdir(cfg["cwd"])
    sys.path.insert(0, os.getcwd())
    import serve.server as server  # noqa: E402

    if not getattr(server, "ckpt_tree_installed", False):   # an upstream package: the fork's reader, from the checkout
        path = os.environ.get("CKPT_TREE_METRICS") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "terminal", "serve", "ckpt_tree_metrics.py")
        spec = importlib.util.spec_from_file_location("serve.ckpt_tree_metrics", path)
        reader = importlib.util.module_from_spec(spec)
        sys.modules["serve.ckpt_tree_metrics"] = reader
        spec.loader.exec_module(reader)
        reader.install(server)
    sys.exit(server.main(["--engine", "strata", "--config", config, "--host", str(cfg.get("host") or "127.0.0.1"),
                          "--port", str(a.port or cfg.get("port") or 18434)]))


if __name__ == "__main__":
    main()

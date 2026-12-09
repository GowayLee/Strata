# The checkpoint tree on a real engine

What the unit tests (`ckpt_tree_test`, `ckpt_tree_serve_test`) cannot show: the tree on a model, with a drafter, a tokenizer
and clients that go away.  The design is [docs/CKPT_TREE.md](../../../docs/CKPT_TREE.md); the scenarios are its §9.

```
python3 make_configs.py --base <a run config> --out DIR --exe <the engine build under test> --gpu 0 --port 18435 \
        --set STRATA_DATA_DIR=<the deployment's> --set XDG_DATA_HOME=<...> --set STRATA_HOME=<...> --set XDG_STATE_HOME=<...>
bash regress_all.sh DIR                # in tmux: both runs, each on an instance of its own
bash instance.sh start DIR/ckpt-tree-kvgrow.json && bash instance.sh wait DIR/ckpt-tree-kvgrow.json   # one config of the rest
python3 tree_regress.py --elog DIR/ckpt-tree-kvgrow.engine.log --verify --only s1,s3,s6
bash instance.sh stop DIR/ckpt-tree-kvgrow.json
bash instance.sh start DIR/ckpt-tree-batch.json && bash instance.sh wait DIR/ckpt-tree-batch.json   # --batch 2
python3 tree_batch.py --elog DIR/ckpt-tree-batch.engine.log --verify
bash instance.sh stop DIR/ckpt-tree-batch.json
bash instance.sh start DIR/ckpt-tree-sbatch.json && bash instance.sh wait DIR/ckpt-tree-sbatch.json   # --batch 2, 400 MiB
python3 tree_batch.py --elog DIR/ckpt-tree-sbatch.engine.log --verify --small-budget
bash instance.sh stop DIR/ckpt-tree-sbatch.json
python3 shape.py DIR/ckpt-tree-test.engine.log
```

- **`make_configs.py`** derives the run configs from one base config (a deployment's - the model, the pack, the flags come
  from it): `test` / `xtest` (the tree, with the read-back after every mount; `x`: plain decode), `core` / `xcore` (the tree
  off: the upstream cache on the same binary), `cold`, `small` (400 MiB), `batch` / `xbatch` (`--batch 2`), `kvgrow` /
  `xkvgrow` (`--kv-grow`).  `--set` writes the variables the instance's serve layer runs with to `DIR/instance.env`.
- **`instance.sh`** starts one in tmux (`serve.py` beside it runs the serve layer from the config's `cwd`, with the fork's
  reader hung on it), and stops, waits for, watches it.  It tells the instance by its engine binary: give the configs a
  build of their own, never the binary a deployment runs.  One card at a time.
- **`tree_regress.py`** drives the scenarios and checks the engine's lines; `--verify` judges the read-back of every mount,
  `--strict` (the exact configuration only) that two runs from the same place are the same token for token.  `kvgrow` and
  `xkvgrow` take the same scenarios (with `--strict --verify` on `xkvgrow`).
- **`regress_all.sh`** runs the two: the regular (`test`, `--verify`) and the exact (`xtest`, `--strict --verify`); their
  outputs and the engine logs are kept in the config directory.
- **`tree_batch.py`** drives two conversations whose requests overlap against a `--batch` config: a generation end taken
  from a slot's session, each conversation going on from its own last turn when it comes back to the main session, every
  mount read back (`--verify`), and `/metrics` knowing every line.  With `--small-budget` (the `sbatch` config, 400 MiB)
  the captures may wait for room - every context's tip is in use, an idle slot still holds its conversation - so the skips
  must be the budget's and the tree must stay within it.
- **`shape.py`** sums up the last shape line of an engine log.

With a drafter the two answers to one prompt need not be the same (docs/CKPT_TREE.md, 12.4): a turn goes on from the answer
the engine holds, the last one - the scenarios are written that way.

The scenarios assume the Qwen4 template and its token counts (docs/CKPT_TREE.md, 12.3): another model needs the system
prompt and the thresholds looked at again.

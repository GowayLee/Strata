#!/bin/bash
# regress_all.sh - the checkpoint tree's two regression runs (tree_regress.py) against an instance of the engine under test.
# Each run restarts the instance on its own config (the tree starts empty), drives it, and keeps the engine's log:
#   regular   <PREFIX>-test.json    the drafter as the base config has it      --verify            -> regress.out
#              what the tree does at every arrival, and every mount read back (STRATA_CKPT_TREE_VERIFY=1); two runs from
#              the same place are written down, not judged
#   exact     <PREFIX>-xtest.json   plain decode, every window's shape fixed   --strict --verify   -> regress-exact.out
#              the same, and two runs from the same place must be the same token for token
# usage: regress_all.sh CONFIG_DIR [PREFIX] [only]      (PREFIX: make_configs.py' prefix, ckpt-tree; "only": the regular run alone)
# The outputs are CONFIG_DIR/regress.out, regress-exact.out, regress-test.engine.log, regress-xtest.engine.log and
# regress-all.out (its last line is ALL_EXITED).  Run it in tmux: a run is minutes.  One card at a time: the instance is
# the only thing this starts, and instance.sh stops it.
set -u
D=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?usage: regress_all.sh CONFIG_DIR [PREFIX] [only]}
P=${2:-ckpt-tree}
MODE=${3:-}
L=$OUT
: > "$OUT/regress-all.out"
run() {   # $1 = the config's name (test / xtest), $2 = the output's name (regress / regress-exact); the rest: the driver's flags
  local name=$1 out=$L/$2.out live=$L/$P-$1.engine.log; shift 2
  rm -f "$out"
  bash "$D/instance.sh" restart "$L/$P-$name.json" >> "$out" 2>&1 || { echo "[!] the restart failed" >> "$out"; echo "$name: the restart failed" >> "$OUT/regress-all.out"; return 1; }
  python3 "$D/tree_regress.py" --elog "$live" "$@" >> "$out" 2>&1
  local rc=$?
  cp "$live" "$L/regress-$name.engine.log"   # kept: a later restart overwrites the live one
  echo "$name: rc=$rc, $(grep -c '\[FAIL\]' "$out") FAIL, $(grep -c '\[INFO\]' "$out") INFO ($out)" >> "$OUT/regress-all.out"
  bash "$D/instance.sh" stop "$L/$P-$name.json" >/dev/null 2>&1
}
run test regress --verify
[ "$MODE" = only ] || run xtest regress-exact --strict --verify
echo ALL_EXITED >> "$OUT/regress-all.out"

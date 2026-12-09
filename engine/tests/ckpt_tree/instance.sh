#!/bin/bash
# instance.sh - an instance of the engine with the checkpoint tree, started from a run config make_configs.py wrote
# (engine/tests/ckpt_tree, docs/CKPT_TREE.md), to run tree_regress.py against.
#
# The instance is told apart from everything else on the machine by its engine binary: stopping, waiting and looking touch
# the processes matching "<the config's exe> --serve" and no others.  So the configs must name a build of their own
# (make_configs.py --exe), never the binary a deployment runs: the two would be one pattern.
#
# usage: instance.sh start CFG [KEY=VALUE ...]   start it (in tmux); KEY=VALUE are exported for the serve layer and the engine
#        instance.sh stop CFG                   stop it
#        (also exported, before those: the KEY=VALUE lines of the config folder's instance.env - make_configs.py --set)
#        instance.sh restart CFG [KEY=VALUE ...]
#        instance.sh wait CFG [seconds]         until /health answers (900 by default)
#        instance.sh status CFG                 health, the process, the device's memory, the last tree lines
#        instance.sh tree CFG [N]               the engine log's ckpt tree lines (the last 60)
# CFG is the run config.  The serve layer (serve.py beside this) runs from the config's cwd with that folder's python/ when
# it has one (an installed package), else with python3.  Its output is <CFG without .json>.log; the engine's is the
# config's "log" (<CFG without .json>.engine.log).  The session is in tmux (CKPT_TREE_TMUX, else ckpt-tree-<the config's
# name>): a dropped ssh does not end it.
set -u
D=$(cd "$(dirname "$0")" && pwd)
cmd=${1:-}; CFG=${2:-}
case "$cmd" in
  start|stop|restart|wait|status|tree) ;;
  *) sed -n '2,17p' "$0"; exit 2 ;;
esac
[ -f "$CFG" ] || { echo "no config: $CFG"; exit 2; }
CFG=$(realpath "$CFG")
base=$(basename "$CFG" .json)
dir=$(dirname "$CFG")
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], "") or "")' "$CFG" "$1"; }
EXE=$(field exe)
CWD=$(field cwd)
PORT=$(field port); PORT=${PORT:-18435}
ELOG=$(field log); [ -n "$ELOG" ] || ELOG=$dir/$base.engine.log
LOG=$dir/$base.log
PY=$CWD/python/bin/python3.12; [ -x "$PY" ] || PY=python3
TM=${CKPT_TREE_TMUX:-ckpt-tree-$base}
PAT="$EXE --serve"
health() { curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$PORT/health"; }
case "$cmd" in
  start)
    if pgrep -u "$USER" -f -- "$PAT" >/dev/null; then echo "[!] an engine with this binary is running already ($PAT)"; exit 1; fi
    envs=""
    if [ -f "$dir/instance.env" ]; then   # what make_configs.py --set wrote: the deployment's variables for the serve layer
      while IFS= read -r kv; do case "$kv" in ""|\#*) ;; *) envs="$envs export $kv;" ;; esac; done < "$dir/instance.env"
    fi
    shift 2
    for kv in "$@"; do envs="$envs export $kv;"; done
    echo "the device's memory:"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
    rm -f "$LOG" "$ELOG"
    tmux new-session -d -s "$TM" "${envs} cd '$CWD' && '$PY' '$D/serve.py' --config '$CFG' 2>&1 | tee '$LOG'; echo LAUNCH_EXITED"
    echo "started the tmux session $TM (port $PORT, config $CFG): $LOG / $ELOG"
    ;;
  stop)
    tmux kill-session -t "$TM" 2>/dev/null
    pkill -u "$USER" -f -- "$PAT" 2>/dev/null
    for i in $(seq 1 40); do pgrep -u "$USER" -f -- "$PAT" >/dev/null || break; sleep 1; done
    if pgrep -u "$USER" -f -- "$PAT" >/dev/null; then echo "[!] not gone after 40 s: SIGKILL"; pkill -9 -u "$USER" -f -- "$PAT"; sleep 2; fi
    echo "the device's memory:"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
    ;;
  restart)
    shift 2
    "$0" stop "$CFG"; sleep 2; "$0" start "$CFG" "$@"; exec "$0" wait "$CFG"
    ;;
  wait)
    t=${3:-900} t0=$(date +%s)
    while :; do
      if [ "$(health)" = 200 ]; then echo "ready: :$PORT answers /health ($(( $(date +%s) - t0 )) s)"; exit 0; fi
      if ! tmux has-session -t "$TM" 2>/dev/null; then echo "[!] the serve layer is gone:"; tail -15 "$LOG"; exit 1; fi
      if [ $(( $(date +%s) - t0 )) -gt "$t" ]; then echo "[!] timed out"; tail -15 "$LOG"; exit 1; fi
      sleep 3
    done
    ;;
  status)
    echo "health=$(health) port=$PORT config=$CFG"
    pgrep -u "$USER" -af -- "$PAT" | cut -c1-160
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
    echo "--- the serve layer's last lines"; tail -5 "$LOG" 2>/dev/null | cut -c1-300
    echo "--- the last ckpt tree lines"; grep "ckpt tree" "$ELOG" 2>/dev/null | tail -25 | cut -c1-330
    ;;
  tree)
    grep "ckpt tree" "$ELOG" 2>/dev/null | tail -"${3:-60}" | cut -c1-400
    ;;
esac

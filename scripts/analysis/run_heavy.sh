#!/usr/bin/env bash
# run_heavy.sh: run one heavy real-data job under a global slot, a thread cap and a memory cap.
#
# Usage: scripts/analysis/run_heavy.sh [--detach] [--name NAME] <command> [args...]
#
#   foreground   waits for one of 3 global slots, exports OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=4,
#                MPLBACKEND=Agg and PYTHONUNBUFFERED=1, runs the command as a child under
#                `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0` and returns its
#                exit code. It prints nothing of its own on stdout.
#   --detach     prints one line `pid=<pid> log=<log> pidfile=<pidfile>` and returns at once. The
#                background job waits for its slot itself. Log: $STATE/logs/<NAME>-<stamp>.log
#                (first line `[run_heavy] slot=<i> start=<iso> cmd=<...>`, last line
#                `[run_heavy] exit=<code> end=<iso>` plus ` signal=<SIG>` if a signal stopped it).
#                Pid file: $STATE/pids/<NAME>-<stamp>.pid. Wait with
#                `timeout 540 tail --pid <pid> -f /dev/null`.
#
# TERM, INT and HUP (to the printed pid, or Ctrl-C on a foreground run) are forwarded to the
# command's whole process group; the wrapper waits until the command has really exited and
# exits with the command's own code (143 / 130 / 129 when the signal killed it), which frees
# the slot. A detached job has its own session (setsid) and is NOT started with nohup: nohup
# would make HUP impossible to trap.
#
# Knobs:
#   RUN_HEAVY_DIR         state dir, default ${XDG_RUNTIME_DIR:-/tmp}/run_heavy
#                         (slot0.lock..slot2.lock, logs/, pids/)
#   RUN_HEAVY_WAIT        seconds to wait for a slot, unlimited by default; on timeout exit 75
#                         with `no free slot` on stderr
#   RUN_HEAVY_NO_SYSTEMD  1 forces the prlimit --as=12 GiB fallback (also used when the
#                         systemd-run probe fails; a notice goes to stderr)
set -euo pipefail

DETACH=0
NAME=job
INNER=0
STAMP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --detach) DETACH=1; shift ;;
    --name) NAME="$2"; shift 2 ;;
    --_inner) INNER=1; NAME="$2"; STAMP="$3"; shift 3 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "usage: run_heavy.sh [--detach] [--name NAME] <command> [args...]" >&2; exit 2; }

STATE="${RUN_HEAVY_DIR:-${XDG_RUNTIME_DIR:-/tmp}/run_heavy}"
mkdir -p "$STATE/logs" "$STATE/pids"

if [ "$DETACH" = 1 ]; then
  STAMP="$(date +%Y%m%d-%H%M%S)"
  LOG="$STATE/logs/$NAME-$STAMP.log"
  PIDFILE="$STATE/pids/$NAME-$STAMP.pid"
  rm -f "$PIDFILE"
  set -m   # without job control a `&` job ignores INT
  setsid bash "$0" --_inner "$NAME" "$STAMP" -- "$@" >"$LOG" 2>&1 </dev/null &
  for _ in $(seq 1 50); do
    [ -s "$PIDFILE" ] && break
    sleep 0.1
  done
  [ -s "$PIDFILE" ] || { echo "run_heavy: detached job did not start" >&2; exit 1; }
  echo "pid=$(cat "$PIDFILE") log=$LOG pidfile=$PIDFILE"
  exit 0
fi

if [ "$INNER" = 1 ]; then
  echo "$$" > "$STATE/pids/$NAME-$STAMP.pid"
fi

SIGNAME=""
child=""
fwd() {
  SIGNAME="$1"
  if [ -n "$child" ]; then
    kill -s "$1" -- "-$child" 2>/dev/null || true
  fi
}
trap 'fwd TERM' TERM
trap 'fwd INT' INT
trap 'fwd HUP' HUP

finish_exit_line() {  # $1 = exit code
  if [ "$INNER" = 1 ]; then
    local sfx=""
    [ -n "$SIGNAME" ] && sfx=" signal=$SIGNAME"
    echo "[run_heavy] exit=$1 end=$(date -Is)$sfx"
  fi
}
sigcode() { case "$SIGNAME" in TERM) echo 143 ;; INT) echo 130 ;; HUP) echo 129 ;; *) echo 1 ;; esac; }

# ---- slot ----
WAIT="${RUN_HEAVY_WAIT:-}"
waited=0
SLOT=""
fd=""
while [ -z "$SLOT" ]; do
  for i in 0 1 2; do
    exec {fd}>>"$STATE/slot$i.lock"
    if flock -n "$fd"; then SLOT=$i; break; fi
    exec {fd}>&-
  done
  [ -n "$SLOT" ] && break
  if [ -n "$SIGNAME" ]; then finish_exit_line "$(sigcode)"; exit "$(sigcode)"; fi
  if [ -n "$WAIT" ] && [ "$waited" -ge "$WAIT" ]; then
    echo "run_heavy: no free slot" >&2
    exit 75
  fi
  if [ -n "$WAIT" ] && [ "$((WAIT - waited))" -lt 2 ]; then
    sleep "$((WAIT - waited))"; waited="$WAIT"
  else
    sleep 2; waited=$((waited + 2))
  fi
done
if [ -n "$SIGNAME" ]; then finish_exit_line "$(sigcode)"; exit "$(sigcode)"; fi

# ---- environment and memory cap ----
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
SD=(systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0)
if [ "${RUN_HEAVY_NO_SYSTEMD:-0}" != 1 ] && "${SD[@]}" true >/dev/null 2>&1; then
  RUNNER=("${SD[@]}")
else
  echo "[run_heavy] systemd-run unavailable; prlimit --as fallback" >&2
  RUNNER=(prlimit --as=12884901888)
fi

if [ "$INNER" = 1 ]; then
  echo "[run_heavy] slot=$SLOT start=$(date -Is) cmd=$*"
fi

# ---- run as a child in its own process group ----
set -m
"${RUNNER[@]}" "$@" &
child=$!
if [ -n "$SIGNAME" ]; then kill -s "$SIGNAME" -- "-$child" 2>/dev/null || true; fi
set +e
rc=0
while true; do
  wait "$child"; rc=$?
  if ! kill -0 "$child" 2>/dev/null; then
    if [ "$rc" -ge 128 ] && [ -n "$SIGNAME" ]; then   # interrupted just as it exited: take the real status
      wait "$child" 2>/dev/null; r2=$?
      [ "$r2" -ne 127 ] && rc=$r2
    fi
    break
  fi
done
set -e
finish_exit_line "$rc"
exit "$rc"

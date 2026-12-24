#!/usr/bin/env bash
# RT2 launcher for the shared experiment machine (one GPU program of ours at a time; never compete with another account).
#   bash scripts/rt2_launch.sh <mode> [extra args for scripts/rt2.py]
#   cputests | status | report | select_freeze        no GPU job is started
#   smoke        timings and bitwise checks on RT2_AT only; before the freeze
#   freeze       writes manifest.json + seed_audit.json: commit them before the next modes
#   all          every unfinished stage in order, stops before select_freeze; resumable
#   boundary|score1|short|rescore|controls|long|full|bcurve|cdirect|cstop|cfeas|final     one stage
#   test         one-time evaluation on RT2_TEST (needs the committed selection_frozen.json); never retried
#   ledger-reset --folder test|cg --item NAME --reason TEXT --confirm-started-unix X --user-authorized      no GPU job
#   bg <mode>    start <mode> in a detached tmux session rt2_<mode> (reattach: tmux attach -t rt2_<mode>)
# Resumable modes (all and the training / scoring stages) run unattended: while another account uses the GPU they look again
# every 5 minutes, for as long as it takes; after exit 75 (18 h soft cap, or yielding) they relaunch; after any other non-zero
# exit they retry at most 4 times, 60 s apart.  smoke, freeze and test are never waited for or retried.
# To stop an unattended run, stop this launcher (tmux kill-session -t rt2_<mode>), not only the python process.
# Test hooks: RT2_BUSY_WAIT / RT2_RETRY_WAIT / RT2_RESUME_WAIT (seconds).
# This script never commits or pushes.  PYTHON=/path/to/python picks the interpreter (default .venv/bin/python, else python3).
set -u
cd "$(dirname "$0")/.." || exit 3
mode="${1:-}"; shift || true
PY="${PYTHON:-}"
if [ -z "$PY" ]; then if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi; fi
mkdir -p .scratch/rt2/tmp
export TMPDIR="$PWD/.scratch/rt2/tmp" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cpu_tests() {
  CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 nice -n 10 "$PY" -m pytest tests/direction2/test_rt2.py -q -rfE -p no:cacheprovider --basetemp=.scratch/rt2/pytest
}
case "$mode" in
  status|report|select_freeze|ledger-reset) exec "$PY" scripts/rt2.py "$mode" "$@" ;;
  cputests) cpu_tests; exit $? ;;
  bg)
    sub="${1:-}"; shift || true
    [ -n "$sub" ] || { echo "usage: $0 bg <mode> [args]"; exit 2; }
    command -v tmux >/dev/null || { echo 'tmux not found'; exit 3; }
    tmux new-session -d -s "rt2_$sub" "cd '$PWD' && bash scripts/rt2_launch.sh $sub $*; echo \"rt2 $sub finished rc=\$?\"; sleep 60"
    echo "started tmux session rt2_$sub (tmux attach -t rt2_$sub); log: runlogs/rt2_${sub}.log under the output directory"
    exit 0 ;;
  smoke|freeze|all|boundary|score1|short|rescore|controls|long|full|bcurve|cdirect|cstop|cfeas|final|test) ;;
  *) echo "usage: $0 cputests|status|report|select_freeze|ledger-reset|smoke|freeze|all|<stage>|test|bg <mode>"; exit 2 ;;
esac
exec 9>.scratch/rt2-launch.lock
flock -n 9 || { echo 'Another RT2 launcher is running'; exit 3; }
# busy = a GPU program of ANOTHER account (or one whose owner cannot be read)
busy() {
  local pid
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    [ "$(stat -c %u "/proc/$pid" 2>/dev/null)" = "$(id -u)" ] || return 0
  done
  return 1
}
# own_busy = a GPU program of THIS account is running (one heavy job at a time)
own_busy() {
  local pid
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    [ "$(stat -c %u "/proc/$pid" 2>/dev/null)" = "$(id -u)" ] && return 0
  done
  return 1
}
resumable=1; case "$mode" in smoke|freeze|test) resumable=0 ;; esac
case " $* " in *" --dry "*) logdir=.scratch/rt2/runlogs ;; *) logdir=results/direction2_rt2/runlogs ;; esac
mkdir -p "$logdir"
log="$logdir/rt2_${mode}.log"
note() { echo "$(date -Is) RT2 $mode: $*" | tee -a "$log"; }
wait_free() { while busy; do note "GPU in use by another account; looking again in ${RT2_BUSY_WAIT:-300} s"; sleep "${RT2_BUSY_WAIT:-300}"; done; }
if [ "$resumable" = 1 ]; then wait_free; elif busy; then echo 'GPU occupied by another program; refusing to interfere'; exit 3; fi
if own_busy && [ "${RT2_ACCEPT_OWN_GPU_RISK:-}" != 1 ]; then echo 'a GPU program of this account is running; refusing (one heavy job at a time)'; exit 3; fi
avail=$(df --output=avail -B1 . 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -z "$avail" ] || [ "$avail" -lt 10737418240 ]; then echo "less than 10 GiB free for the project directory (${avail:-unknown} bytes)"; exit 3; fi
cpu_tests || { echo 'CPU tests failed (see the FAILED lines above); nothing was started'; exit 4; }
retries=0
while :; do
  [ "$resumable" = 1 ] && wait_free
  timeout --signal=TERM --kill-after=60s 19h "$PY" scripts/rt2.py "$mode" "$@" 2>&1 | tee -a "$log"
  rc=${PIPESTATUS[0]}
  [ "$resumable" = 1 ] && [ "$rc" -ne 0 ] || break
  if [ "$rc" -eq 75 ]; then
    note "exit 75 (time cap or foreign GPU program); resuming"
    sleep "${RT2_RESUME_WAIT:-30}"; continue
  fi
  retries=$((retries+1))
  if [ "$retries" -gt 4 ]; then note "exit $rc again after 4 retries; stopping"; break; fi
  note "exit $rc; retry $retries of 4 in ${RT2_RETRY_WAIT:-60} s"
  sleep "${RT2_RETRY_WAIT:-60}"
done
exit "$rc"

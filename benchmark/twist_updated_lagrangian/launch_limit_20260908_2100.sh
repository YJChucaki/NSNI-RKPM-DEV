#!/usr/bin/env bash
# One-shot launcher for the 2026-09-08 21:00 numerical rotation-limit run.
# Guard checks for a REAL running find_twist_limits python process. This file's
# own argv is "bash .../launch_limit_*.sh", so it never matches itself.
set -u
REPO=/home/enine/Documents/Python/NSNI-RKPM-DEV
LOG="$REPO/benchmark/twist_updated_lagrangian/result/find_twist_limits_20260908_2100.log"
cd "$REPO" || exit 1
if pgrep -f 'find_twist_limits\.py' > /dev/null 2>&1; then
    echo "ALREADY RUNNING - skip launch ($(date '+%F %T'))"
    exit 0
fi
setsid nohup ./venv/bin/python \
    benchmark/twist_updated_lagrangian/main/find_twist_limits.py \
    > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "LAUNCHED pid=$PID log=$LOG ($(date '+%F %T'))"

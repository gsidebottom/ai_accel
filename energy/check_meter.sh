#!/bin/bash
# Check of the component estimates (IOReport) against the measured system power (telemetry, one line a minute):
# idle, a GPU load, idle, a CPU load of 10 busy loops, idle.  About 11 minutes.  Output: the watch lines with
# "# phase" marks; summarize with check_meter.py.
cd "$(dirname "$0")"
PY="$HOME/.venvs/mlx-lowp/bin/python -I -u"
echo "# check_meter $(date) $(sysctl -n hw.model)"
./build/ioenergy watch 1 &
W=$!
phase() { echo "# phase $1 $(date +%H:%M:%S)"; }
phase idle1;  sleep 150
phase gpu;    $PY gpu_load.py 200
phase idle2;  sleep 45
phase cpu
pids=""
for i in 1 2 3 4 5 6 7 8 9 10; do yes > /dev/null & pids="$pids $!"; done
sleep 200
kill $pids
phase idle3;  sleep 70
phase end
kill $W
echo "# CHECK_METER_DONE"

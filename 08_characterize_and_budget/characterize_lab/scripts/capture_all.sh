#!/usr/bin/env bash
# Reproduce every board capture in the answer key, then the tables, statistics
# and host profile (about 10 minutes; fp32 at 84 MHz alone is about 2).
#   scripts/capture_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for o in "microbench" "microbench clock=84" "int8" "int8 noise=tick" "int8 noise=burst" \
         "int8 noise=dma" "int8 noise=dma ccm=on" "int8 clock=84" "fp32" "fp32 clock=84"; do
    echo "=== $o"
    scripts/run.sh $o | grep -e "Board matches" -e "min/med" -e "Cold start" -e "ERROR" || true
done
cd python
python3 profile_table.py ../results/fp32.txt --cycles-per-mac 11 --csv ../results/fp32_ops.csv > ../results/fp32_table.txt
python3 profile_table.py ../results/int8.txt --cycles-per-mac 3.5 --csv ../results/int8_ops.csv > ../results/int8_table.txt
python3 latency_stats.py ../results/int8.txt ../results/int8-noise_tick.txt ../results/int8-noise_burst.txt \
    ../results/int8-noise_dma.txt ../results/int8-noise_dma-ccm.txt --deadline-ms 12.5 | tee ../results/latency_summary.txt
if [ -x "$HOME/executorch/executorch-build/host-devtools/executor_runner" ]; then
    python3 profile_host.py 2>&1 | grep -v -e Warning -e warn -e cpuinfo -e Symbol | tee ../results/host_profile.txt
fi

#!/usr/bin/env bash
# Build one configuration, flash it, and capture the board's UART report.
#
# Usage (from anywhere, ExecuTorch venv active):
#   scripts/run.sh int8                      # Model M int8, quiet, 168 MHz
#   scripts/run.sh fp32
#   scripts/run.sh int8 noise=burst          # noise=none|tick|burst|dma
#   scripts/run.sh int8 noise=dma ccm=on     # arena in CCM RAM
#   scripts/run.sh int8 clock=84             # clock=168|84
#   scripts/run.sh int8 runs=1000            # number of timed runs
#   scripts/run.sh microbench [clock=84]     # op-class micro-benchmark
#   UART=/dev/ttyUSB1 scripts/run.sh int8
#
# The report is printed and saved to results/<name>.txt, where <name> is the
# build plus any non-default options, e.g. results/int8-noise_burst.txt.
set -euo pipefail

build="${1:-}"
case "$build" in
    fp32|int8|microbench) ;;
    *) echo "usage: $0 {fp32|int8|microbench} [clock=84] [noise=tick|burst|dma] [ccm=on] [runs=N]" >&2
       exit 2 ;;
esac
shift

clock=168; noise=none; ccm=OFF; runs=""; name="$build"
for opt in "$@"; do
    case "$opt" in
        clock=168|clock=84) clock="${opt#clock=}" ;;
        noise=none|noise=tick|noise=burst|noise=dma) noise="${opt#noise=}" ;;
        ccm=on) ccm=ON ;;
        ccm=off) ccm=OFF ;;
        runs=[0-9]*) runs="${opt#runs=}" ;;
        *) echo "unknown option: $opt" >&2; exit 2 ;;
    esac
done
[ "$clock" != 168 ] && name="$name-${clock}mhz"
[ "$noise" != none ] && name="$name-noise_$noise"
[ "$ccm" = ON ] && name="$name-ccm"
[ -n "$runs" ] && name="$name-runs$runs"

proj="$(cd "$(dirname "$0")/.." && pwd)"
# Linux: /dev/ttyUSB0. macOS names USB-serial adapters /dev/cu.usbserial-*
# (FTDI, CH340), /dev/cu.SLAB_USBtoUART* (CP210x) or /dev/cu.wchusbserial*;
# use the first one found. Use cu.*, not tty.*: tty.* blocks waiting for DCD.
if [ -z "${UART:-}" ] && [ "$(uname)" = Darwin ]; then
    UART="$(ls /dev/cu.usbserial* /dev/cu.SLAB_USBtoUART* /dev/cu.wchusbserial* 2>/dev/null | head -1 || true)"
fi
uart="${UART:-/dev/ttyUSB0}"
[ -e "$uart" ] || { echo "no UART adapter at $uart (set UART=...)" >&2; exit 1; }
mkdir -p "$proj/results"
out="$proj/results/$name.txt"
cd "$proj"

python3 -c "import torch, executorch" 2>/dev/null || {
    echo "can't import torch/executorch: activate the ExecuTorch venv first" >&2
    echo "  source ~/executorch/et-env/bin/activate" >&2
    exit 1; }

# Export the model. Show only its progress lines, but all of it on failure.
export_model() {
    local log; log="$(mktemp)"
    if ! python3 python/export_model.py --precision "$1" > "$log" 2>&1; then
        cat "$log" >&2; rm -f "$log"
        echo "export_model.py --precision $1 failed (output above)" >&2
        exit 1
    fi
    grep '^\[' "$log" | grep -v wrote || true
    rm -f "$log"
}
if [ "$build" != microbench ]; then
    export_model "$build"
    elf=firmware
else
    [ -f generated/model_pte.h ] || export_model int8 > /dev/null
    elf=microbench
fi
cmake --preset stm32 -DCLOCK_MHZ="$clock" -DNOISE="$noise" -DARENA_IN_CCM="$ccm" -DN_RUNS="$runs" -DEXTRA_DEFINES= > /dev/null
blog="$(mktemp)"
cmake --build --preset stm32 --target "$elf.elf" > "$blog" 2>&1 \
    || { cat "$blog" >&2; rm -f "$blog"; echo "firmware build failed (output above)" >&2; exit 1; }
grep -A1 'text' "$blog" | tail -1 || true
rm -f "$blog"

# Listen before flashing: the firmware runs once, right after the reset
# that ends programming, and prints everything in one go.
tmp="$(mktemp)"
trap 'kill "$catpid" 2>/dev/null || true; rm -f "$tmp"' EXIT
# stty on stdin rather than stty -F/-f: GNU and BSD stty agree on that, and
# macOS resets the port settings when the last open file on it closes, so
# they must be applied on the same open file cat then reads.
( stty 115200 cs8 -cstopb -parenb raw -echo; exec cat ) < "$uart" > "$tmp" &
catpid=$!

openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "transport select hla_swd" \
    -c "program build/stm32/$elf.bin 0x08000000 verify reset exit" > /dev/null 2>&1 \
    || { echo "openocd failed -- is the board connected?" >&2; exit 1; }

for _ in $(seq 300); do
    grep -q -e "--- Done ---" -e "ERROR" "$tmp" && break
    sleep 1
done
sleep 0.5
tr -d '\r' < "$tmp" | sed -n '/^--- /,$p' > "$out"
# The latency samples are long; show everything but them.
grep -v "^[0-9]*,[0-9]*$" "$out"
echo "(saved $out)"
grep -q -e "--- Done ---" "$out" || { echo "(no '--- Done ---' within 300 s)" >&2; exit 1; }

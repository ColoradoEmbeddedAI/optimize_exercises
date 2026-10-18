#!/usr/bin/env bash
# Build one configuration, flash it, and capture the board's UART report.
#
# Usage (from anywhere, ExecuTorch venv active):
#   scripts/run.sh int8                        # Model M, int8, model's kernels only
#   scripts/run.sh fp32 kernels=all            # register every portable kernel
#   scripts/run.sh fp32 kernels=list ops=aten::convolution.out,aten::relu.out
#   scripts/run.sh int8 variant=attn           # variant=M|mean|reluadd|attn|wide
#   scripts/run.sh int8 linfix=off             # without the int8 linear-layer fix
#   scripts/run.sh fp32 cmlib=off              # leave out the Cortex-M op library + CMSIS-NN
#   scripts/run.sh fp32 gc=off opt=-O2         # link/compile levers
#   scripts/run.sh fp32 kernels=all --build-only   # just build and report sizes
#   UART=/dev/ttyUSB1 scripts/run.sh int8
#
# The report goes to results/<name>.txt (build plus non-default options);
# with --build-only, the ELF is copied to results/<name>.elf instead.
set -euo pipefail

precision="${1:-}"
case "$precision" in
    fp32|int8) ;;
    *) echo "usage: $0 {fp32|int8} [variant=..] [kernels=model|all|list ops=..] [linfix=off] [cmlib=off] [gc=off] [opt=-O2] [runs=N] [--build-only]" >&2
       exit 2 ;;
esac
shift

variant=M; kernels=model; ops=""; linfix=ON; cmlib=ON; gc=ON; opt=-Os; runs=20; build_only=0
for o in "$@"; do
    case "$o" in
        variant=*) variant="${o#variant=}" ;;
        kernels=model|kernels=all|kernels=list) kernels="${o#kernels=}" ;;
        ops=*) ops="${o#ops=}" ;;
        linfix=off) linfix=OFF ;;
        cmlib=off) cmlib=OFF ;;
        gc=off) gc=OFF ;;
        opt=*) opt="${o#opt=}" ;;
        runs=[0-9]*) runs="${o#runs=}" ;;
        --build-only) build_only=1 ;;
        *) echo "unknown option: $o" >&2; exit 2 ;;
    esac
done
name="$precision"
[ "$variant" != M ] && name="$variant-$name"
[ "$kernels" != model ] && name="$name-kernels_$kernels"
[ "$linfix" = OFF ] && name="$name-nolinfix"
[ "$cmlib" = OFF ] && name="$name-nocmlib"
[ "$gc" = OFF ] && name="$name-nogc"
[ "$opt" != -Os ] && name="$name-${opt#-}"

proj="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$proj/results"
cd "$proj"

python3 -c "import torch, executorch" 2>/dev/null || {
    echo "can't import torch/executorch: activate the ExecuTorch venv first" >&2
    echo "  source ~/executorch/et-env/bin/activate" >&2
    exit 1; }
# Export the model. Show only its progress lines, but all of it on failure.
elog="$(mktemp)"
if ! python3 python/export_model.py --precision "$precision" --variant "$variant" > "$elog" 2>&1; then
    cat "$elog" >&2; rm -f "$elog"
    echo "export_model.py failed (output above)" >&2
    exit 1
fi
grep '^\[' "$elog" | grep -v wrote || true
rm -f "$elog"
cmake --preset stm32 -DKERNELS="$kernels" -DKERNEL_OPS="$ops" -DLINEAR_FIX="$linfix" -DCORTEX_M_LIB="$cmlib" \
    -DGC_SECTIONS="$gc" -DOPT_LEVEL="$opt" -DN_RUNS="$runs" -DEXTRA_DEFINES= > /dev/null
if ! cmake --build --preset stm32 --target firmware.elf > build/stm32/last_build.log 2>&1; then
    grep -E "error|overflow|region" build/stm32/last_build.log | head -20
    echo "(build failed; full log in build/stm32/last_build.log)" >&2
    exit 1
fi
arm-none-eabi-size build/stm32/firmware.elf
if [ "$build_only" = 1 ]; then
    cp build/stm32/firmware.elf "results/$name.elf"
    cp build/stm32/firmware.map "results/$name.map"
    echo "(saved results/$name.elf and .map)"
    exit 0
fi

# Linux: /dev/ttyUSB0. macOS names USB-serial adapters /dev/cu.usbserial-*
# (FTDI, CH340), /dev/cu.SLAB_USBtoUART* (CP210x) or /dev/cu.wchusbserial*;
# use the first one found. Use cu.*, not tty.*: tty.* blocks waiting for DCD.
if [ -z "${UART:-}" ] && [ "$(uname)" = Darwin ]; then
    UART="$(ls /dev/cu.usbserial* /dev/cu.SLAB_USBtoUART* /dev/cu.wchusbserial* 2>/dev/null | head -1 || true)"
fi
uart="${UART:-/dev/ttyUSB0}"
[ -e "$uart" ] || { echo "no UART adapter at $uart (set UART=...)" >&2; exit 1; }
out="results/$name.txt"
tmp="$(mktemp)"
trap 'kill "$catpid" 2>/dev/null || true; rm -f "$tmp"' EXIT
# stty on stdin rather than stty -F/-f: GNU and BSD stty agree on that, and
# macOS resets the port settings when the last open file on it closes, so
# they must be applied on the same open file cat then reads.
( stty 115200 cs8 -cstopb -parenb raw -echo; exec cat ) < "$uart" > "$tmp" &
catpid=$!
openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "transport select hla_swd" \
    -c "program build/stm32/firmware.bin 0x08000000 verify reset exit" > /dev/null 2>&1 \
    || { echo "openocd failed -- is the board connected?" >&2; exit 1; }
for _ in $(seq 120); do
    grep -q -e "--- Done ---" -e "ERROR" "$tmp" && break
    sleep 1
done
sleep 0.5
tr -d '\r' < "$tmp" | sed -n '/^--- /,$p' > "$out"
grep -v "^[0-9]*,[0-9]*$" "$out"
echo "(saved $out)"

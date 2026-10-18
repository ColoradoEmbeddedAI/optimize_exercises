#!/usr/bin/env bash
# Reproduce every board capture and size build in the answer key.
# Board runs flash the board one after another (about 8 minutes in all).
#   scripts/capture_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
log=results/capture_log.txt          # sizes and link errors, for scripts/check_numbers.py
: > "$log"
run() {
    echo "=== $*" | tee -a "$log"
    out="$(scripts/run.sh "$@" 2>&1 | grep -e "Board matches" -e "ERROR" -e "at instruction" -e "min/med" \
        -e "firmware.elf" -e "saved" -e "overflowed" || true)"
    echo "$out" | tee -a "$log"
    # text + data = Flash, as the answer key quotes it (only if this build linked)
    echo "$out" | awk '/firmware.elf$/ {print "flash (text+data):", $1 + $2}' | tee -a "$log"
}

# Board: Model M, and what goes wrong without the fixes or with other spellings
run int8
run fp32
run int8 linfix=off
run int8 variant=mean
run int8 variant=reluadd
run int8 variant=attn
run int8 variant=wide
run int8 opt=-O2
# A kernel the model needs, left out of the registration
run fp32 cmlib=off kernels=list ops=aten::_softmax.out,aten::add.out,aten::addmm.out,aten::convolution.out,aten::mean.out,aten::mul.out,aten::permute_copy.out,aten::relu.out

# Size builds (no flashing)
for o in "fp32" "int8" "fp32 cmlib=off" "fp32 gc=off" "int8 opt=-O2" "int8 variant=wide" \
         "fp32 kernels=all" "int8 kernels=all"; do
    run $o --build-only
done

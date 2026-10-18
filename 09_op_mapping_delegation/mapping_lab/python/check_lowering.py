"""
check_lowering.py -- is the int8 graph the laptop exports the graph we meant?

    python3 python/check_lowering.py                    # Model M
    python3 python/check_lowering.py --variant reluadd

Runs three versions of one variant on 1,000 test images and compares them:

  fp32      the PyTorch model
  int8 ref  the quantized model after convert_pt2e: PyTorch, with explicit
            quantize/dequantize steps. This is the int8 model we MEANT.
  lowered   the graph after the Cortex-M passes, run on the laptop: each
            cortex_m:: op through its Python reference implementation, each
            leftover aten:: op through PyTorch. This is the graph the .pte
            holds, run on the laptop.

If "lowered" disagrees with "int8 ref", the lowering changed the function:
the .pte is wrong before it ever reaches the board. If they agree but the
board disagrees (firmware's "Board matches host" line), the problem is on
the board: a C kernel, or something the Python references don't model,
such as how each tensor is laid out in memory.
"""

import argparse

import torch

from data import calibration_set, load_tensors
from model import VARIANTS, load_variant
from quantize import CL, lower, ptq, strip_unused_constants

N = 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", choices=list(VARIANTS), default="M")
    args = ap.parse_args()

    model = load_variant(args.variant)
    _, _, (x, y) = load_tensors()
    x, y = x[:N], y[:N]
    converted = ptq(model, calibration_set(200))
    epm = lower(converted)
    strip_unused_constants(epm)
    lowered = epm.exported_program().module()

    with torch.no_grad():
        p_fp32 = model(x).argmax(1)
        x_cl = x.contiguous(memory_format=CL)
        p_ref = converted(x_cl).argmax(1)
        # the lowered graph was exported for batch 1
        p_low = torch.cat([lowered(x_cl[i:i + 1]) for i in range(N)]).argmax(1)

    acc = lambda p: (p == y).float().mean().item() * 100
    agree = lambda a, b: int((a == b).sum())
    print(f"Variant {args.variant}, {N} test images")
    print(f"  accuracy   fp32 {acc(p_fp32):5.1f}%   int8 ref {acc(p_ref):5.1f}%   lowered {acc(p_low):5.1f}%")
    print(f"  agreement  int8 ref vs fp32 {agree(p_ref, p_fp32)}/{N},  lowered vs int8 ref {agree(p_low, p_ref)}/{N}")
    if agree(p_low, p_ref) < 0.98 * N:
        print("  -> the lowering changed the function: fix this before going to the board")
    else:
        print("  -> the lowered graph does what the int8 model meant; compare the board next")


if __name__ == "__main__":
    main()

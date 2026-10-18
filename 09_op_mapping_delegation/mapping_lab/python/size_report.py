"""
size_report.py -- where the Flash and SRAM go, from the linker map file.

    python3 python/size_report.py results/fp32.map
    python3 python/size_report.py results/fp32.map results/int8.map     # side by side
    python3 python/size_report.py build/stm32/firmware.map --symbols 15

Adds up every input section the linker placed, grouped by where it came
from (which library, or which kind of data in this lab's own code):

    ExecuTorch runtime     libexecutorch_core.a, libexecutorch.a
    loader + flatcc        the .pte data loader and FlatBuffer reader
    portable kernels       libportable_kernels.a + kernels_util + the generated registration
    Cortex-M op library    libcortex_m_ops_lib.a, libcortex_m_kernels.a, the two *_fix.cpp
    CMSIS-NN               libcmsis-nn.a
    C/C++ libraries        newlib (libc, libm), libgcc, libstdc++
    model (.pte)           the model_pte[] array
    test images            the embedded check images and pixel lookup table
    application            everything else in this lab's sources

Flash = .isr_vector + .text + .rodata + .ARM.exidx + the .data initializers;
SRAM = .data + .bss (main SRAM) and .ccmram (CCM). The stack is not in
these numbers.

--symbols N also lists the N largest symbols of the first map file.
"""

import argparse
import os
import re
import subprocess
from collections import defaultdict

GROUPS = [
    ("ExecuTorch runtime", ("libexecutorch_core.a", "libexecutorch.a")),
    ("loader + flatcc", ("libextension_data_loader.a", "libflatccrt.a")),
    ("portable kernels", ("libportable_kernels.a", "libkernels_util_all_deps.a", "RegisterCodegen")),
    ("Cortex-M op library", ("libcortex_m_ops_lib.a", "libcortex_m_kernels.a", "cortex_m_avgpool_fix",
                             "cortex_m_linear_fix")),
    ("CMSIS-NN", ("libcmsis-nn.a",)),
    ("C/C++ libraries", ("libc_nano.a", "libc.a", "libm.a", "libgcc.a", "libstdc++", "libg_nano.a",
                         "libnosys.a", "libsupc++")),
]
ORDER = [g for g, _ in GROUPS] + ["model (.pte)", "test images", "application"]

FLASH_OUT = {".isr_vector", ".text", ".rodata", ".ARM.exidx", ".ARM.extab", ".init_array",
             ".fini_array", ".preinit_array"}
RAM_OUT = {".data", ".bss"}
CCM_OUT = {".ccmram"}


def group_of(source, section):
    base = os.path.basename(source)
    for g, keys in GROUPS:
        if any(k in source for k in keys):
            return g
    if "model_pte" in section:
        return "model (.pte)"
    if "test_images" in section or "pixel_lut" in section:
        return "test images"
    return "application"


def parse_map(path):
    """Returns {(output section, group): bytes}. The map lists merged string
    sections (.rodata.str*) at their size before the linker merged them, so
    only those strings are scaled down, so each output section adds up to
    its real size from its header line (a correction under 1%)."""
    sizes = defaultdict(int)
    strs = defaultdict(int)
    real = {}
    with open(path) as f:
        lines = f.read().split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("Linker script and memory map"))
    out_sec = None
    pending = None
    for line in lines[start:]:
        m = re.match(r"^(\.[\w.]+)\s", line) or re.match(r"^(\.[\w.]+)$", line)
        if m:
            out_sec = m.group(1)
            h = re.match(r"^\.[\w.]+\s+0x[0-9a-f]+\s+0x([0-9a-f]+)", line)
            if h:
                real[out_sec] = int(h.group(1), 16)
            pending = None
            continue
        if out_sec is None:
            continue
        m = re.match(r"^ (\.[^\s]+|COMMON)\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(.+)$", line)
        if m:
            sec, size, src = m.group(1), int(m.group(3), 16), m.group(4)
            pending = None
        else:
            m1 = re.match(r"^ (\.[^\s]+|COMMON)$", line)
            if m1:
                pending = m1.group(1)
                continue
            m2 = re.match(r"^\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S.*)$", line)
            if not (m2 and pending):
                continue
            sec, size, src = pending, int(m2.group(2), 16), m2.group(3)
            pending = None
        if size == 0:
            continue
        key = (out_sec, group_of(src, sec))
        sizes[key] += size
        if ".str" in sec:
            strs[key] += size
    listed, listed_str = defaultdict(int), defaultdict(int)
    for (out, g), n in sizes.items():
        listed[out] += n
        listed_str[out] += strs[(out, g)]
    for key in list(sizes):
        out = key[0]
        excess = listed[out] - real.get(out, listed[out])
        if excess > 0 and listed_str[out]:
            sizes[key] -= round(excess * strs[key] / listed_str[out])
    return sizes


def totals(sizes):
    flash, sram, ccm = defaultdict(int), defaultdict(int), defaultdict(int)
    for (out, g), n in sizes.items():
        if out in FLASH_OUT:
            flash[g] += n
        elif out in RAM_OUT:
            sram[g] += n
            if out == ".data":
                flash[g] += n            # initial values are stored in Flash
        elif out in CCM_OUT:
            ccm[g] += n
    return flash, sram, ccm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("maps", nargs="+")
    ap.add_argument("--symbols", type=int, default=0)
    args = ap.parse_args()

    tabs = [totals(parse_map(p)) for p in args.maps]
    names = [os.path.basename(p).replace(".map", "") for p in args.maps]
    for title, idx, cap in (("Flash (bytes)", 0, 1024 * 1024), ("SRAM, main (bytes)", 1, 128 * 1024),
                            ("CCM RAM (bytes)", 2, 64 * 1024)):
        print(f"{title:<24}" + "".join(f"{n:>16}" for n in names))
        for g in ORDER:
            vals = [t[idx].get(g, 0) for t in tabs]
            if any(vals):
                print(f"  {g:<22}" + "".join(f"{v:>16,}" for v in vals))
        tot = [sum(t[idx].values()) for t in tabs]
        print(f"  {'total':<22}" + "".join(f"{v:>16,}" for v in tot)
              + f"   of {cap // 1024} KB")
        print()

    if args.symbols:
        elf = args.maps[0].replace(".map", ".elf")
        out = subprocess.run(["arm-none-eabi-nm", "--size-sort", "-S", "-C", "--reverse-sort", elf],
                             capture_output=True, text=True).stdout.splitlines()
        print(f"Largest {args.symbols} symbols in {os.path.basename(elf)}:")
        for line in out[:args.symbols]:
            parts = line.split(None, 3)
            if len(parts) == 4:
                print(f"  {int(parts[1], 16):>8,}  {parts[2]}  {parts[3][:90]}")


if __name__ == "__main__":
    main()

"""
profile_table.py -- turn the board's per-op profile into something to reason with.

    python3 python/profile_table.py results/int8.txt
    python3 python/profile_table.py results/fp32.txt --cycles-per-mac 11
    python3 python/profile_table.py results/fp32.txt --csv results/fp32_ops.csv

Joins the "op <k> <cycles> <name>" lines that firmware.elf prints with
pte/<build>.ops.json (written by export_model.py: each instruction's output
shape, output elements and MACs), and prints:

  1. one row per instruction: op class, MACs, output elements, cycles,
     share of the total, cycles per MAC, cycles per output element;
  2. totals by op class;
  3. the ops ranked by share, with the running total (where to optimize
     first, and where to stop);
  4. the longest single instruction: the longest the CPU is ever stuck in
     one kernel call.

--cycles-per-mac N adds a predicted-cycles column for the MAC ops
(MACs x N) and the miss factor, measured / predicted.
--csv writes rows usable by the lecture's partition cost model.
"""

import argparse
import json
import os
import re

from model import LAB_DIR

CLASSES = [
    ("MAC-heavy", ("conv", "linear", "addmm", "bmm", "batch_matmul")),
    ("transcendental", ("sigmoid", "softmax", "tanh", "exp")),
    ("data movement", ("permute", "transpose", "unsqueeze", "clone", "view", "copy")),
    ("q/dq conversion", ("quantize_per_tensor", "dequantize_per_tensor")),
    ("elementwise/pool", ("relu", "add", "mul", "mean", "avg_pool", "max_pool")),
]


def op_class(name):
    short = name.split("::")[-1]
    for cls, keys in CLASSES:
        if any(k in short for k in keys):
            return cls
    return "other"


def short_name(name):
    return name.replace("cortex_m::", "cm::").replace("quantized_", "q_")


def load_profile(path):
    rows, build = [], None
    with open(path) as f:
        for line in f:
            m = re.match(r"Build\s+:\s+([\w-]+)", line)
            if m:
                build = m.group(1)
            m = re.match(r"op\s+(\d+)\s+(\d+)\s+(\S+)", line)
            if m:
                rows.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    return build, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("capture")
    ap.add_argument("--cycles-per-mac", type=float)
    ap.add_argument("--csv")
    args = ap.parse_args()

    build, prof = load_profile(args.capture)
    meta = json.load(open(os.path.join(LAB_DIR, "pte", f"{build}.ops.json")))["instructions"]
    assert len(meta) == len(prof), "capture and pte/<build>.ops.json disagree; re-export?"
    total = sum(c for _, c, _ in prof)
    rows = []
    for (k, cyc, name), m in zip(prof, meta):
        assert m["op"] == name, (k, m["op"], name)
        rows.append({"k": k, "name": name, "cls": op_class(name), "macs": m["macs"],
                     "elems": m["out_elems"], "cycles": cyc, "share": cyc / total * 100})

    cpm = args.cycles_per_mac
    print(f"Per-op profile of build {build}: {len(rows)} instructions, {total:,} cycles "
          f"= {total / 168e3:.2f} ms at 168 MHz (sum of the per-op medians)")
    hdr = f"{'#':>2}  {'op':<28}{'class':<17}{'MACs':>8}{'elems':>8}{'cycles':>12}{'share':>7}{'cyc/MAC':>9}{'cyc/elem':>9}"
    if cpm:
        hdr += f"{'predicted':>11}{'miss':>7}"
    print(hdr)
    for r in rows:
        line = (f"{r['k']:>2}  {short_name(r['name']):<28}{r['cls']:<17}{r['macs']:>8,}{r['elems']:>8,}"
                f"{r['cycles']:>12,}{r['share']:>6.1f}%"
                f"{(r['cycles'] / r['macs'] if r['macs'] else 0):>9.1f}"
                f"{r['cycles'] / max(r['elems'], 1):>9.1f}")
        if cpm and r["macs"]:
            pred = r["macs"] * cpm
            line += f"{pred:>11,.0f}{r['cycles'] / pred:>6.1f}x"
        print(line.replace("     0.0", "       -"))

    print("\nBy op class:")
    by = {}
    for r in rows:
        b = by.setdefault(r["cls"], [0, 0, 0])
        b[0] += 1
        b[1] += r["cycles"]
        b[2] += r["macs"]
    for cls, (n, cyc, macs) in sorted(by.items(), key=lambda kv: -kv[1][1]):
        print(f"  {cls:<17}{n:>3} ops {cyc:>11,} cycles {cyc / total * 100:>6.1f}%   {macs:>8,} MACs")

    print("\nRanked by share (running total):")
    run = 0.0
    for r in sorted(rows, key=lambda r: -r["cycles"]):
        run += r["share"]
        print(f"  {r['share']:>5.1f}%  {run:>5.1f}%  #{r['k']:<2} {short_name(r['name'])}")
        if run > 99.0:
            break

    longest = max(rows, key=lambda r: r["cycles"])
    print(f"\nLongest single instruction: #{longest['k']} {longest['name']}, {longest['cycles']:,} cycles "
          f"= {longest['cycles'] / 168:.0f} us at 168 MHz")
    small = [r for r in rows if r["elems"] <= 64]
    if small:
        print(f"Ops on <= 64 output elements: {len(small)}, {sum(r['cycles'] for r in small):,} cycles total, "
              f"{min(r['cycles'] for r in small):,} to {max(r['cycles'] for r in small):,} each")

    if args.csv:
        with open(args.csv, "w") as f:
            f.write("name,cpu_cycles,class\n")
            for r in rows:
                f.write(f"{r['k']}_{short_name(r['name'])},{r['cycles']},{r['cls']}\n")
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()

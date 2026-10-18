"""
partition_cost_model.py -- what does delegating part of a graph buy, once the
boundaries are counted?

    python3 python/partition_cost_model.py results/fp32_ops.csv --speedup 8 --handoff-cycles 5000
    python3 python/partition_cost_model.py results/fp32_ops.csv --speedup 8 --handoff-cycles 5000 \\
        --unsupported sigmoid,softmax
    python3 python/partition_cost_model.py results/fp32_ops.csv --speedup 8 --handoff-cycles 5000 --all

Input: the per-op CSV that python/profile_table.py --csv writes from a board
capture (name,cpu_cycles,class), in execution order. Those cycle counts are
measured. The accelerator is hypothetical: --speedup and --handoff-cycles
are assumptions you choose, and the point is how the answer moves with them.

The model (state these assumptions):
  - an op the backend supports runs at cpu_cycles / speedup;
  - an op it doesn't support runs on the CPU at full cost (a fallback);
  - every maximal run of consecutive supported ops is ONE delegated
    segment, and each segment pays --handoff-cycles on entry and on exit
    (moving data and control between the CPU runtime and the backend). A
    flat cost per crossing; in reality it depends on tensor size and on
    who owns which buffer.

Which ops are supported: every op in the --classes op classes (default:
MAC-heavy, elementwise/pool, data movement), except names matching
--unsupported (comma-separated substrings). --all supports every op (one
segment: the best case).

Adapted from the l9_partition_cost_model.py in the lecture's starting
package, which used an illustrative example; this one prices a real profile.
"""

import argparse
import csv

DEFAULT_CLASSES = {"MAC-heavy", "elementwise/pool", "data movement"}


def load(path):
    with open(path) as f:
        return [(r["name"], float(r["cpu_cycles"]), r["class"]) for r in csv.DictReader(f)]


def evaluate(ops, flags, speedup, handoff):
    base = sum(c for _, c, _ in ops)
    work = sum(c / speedup if f else c for (_, c, _), f in zip(ops, flags))
    segments = sum(1 for i, f in enumerate(flags) if f and (i == 0 or not flags[i - 1]))
    total = work + 2 * segments * handoff
    return base, work, segments, total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--speedup", type=float, required=True)
    ap.add_argument("--handoff-cycles", type=float, required=True)
    ap.add_argument("--classes", default=",".join(sorted(DEFAULT_CLASSES)),
                    help="comma-separated op classes the backend accepts")
    ap.add_argument("--unsupported", default="", help="comma-separated op-name substrings")
    ap.add_argument("--all", action="store_true", help="every op delegated: one segment")
    ap.add_argument("--quiet", action="store_true", help="summary only")
    args = ap.parse_args()

    ops = load(args.csv)
    bad = [s for s in args.unsupported.split(",") if s]
    classes = set(args.classes.split(","))
    flags = [args.all or (cls in classes and not any(b in name for b in bad))
             for name, _, cls in ops]
    base, work, segs, total = evaluate(ops, flags, args.speedup, args.handoff_cycles)

    if not args.quiet:
        print(f"{'op':<30}{'cycles':>10}  where")
        for (name, cyc, _), f in zip(ops, flags):
            print(f"{name:<30}{cyc:>10,.0f}  {'backend' if f else 'CPU (fallback)'}")
        print()
    fallback = sum(c for (_, c, _), f in zip(ops, flags) if not f)
    print(f"all on the CPU            : {base:>12,.0f} cycles")
    print(f"CPU fallbacks             : {fallback:>12,.0f} cycles ({fallback / base:.1%} of the original)")
    print(f"delegated segments        : {segs:>12}   -> {2 * segs} crossings x {args.handoff_cycles:,.0f}")
    print(f"with handoffs             : {total:>12,.0f} cycles  -> {base / total:.2f}x faster")
    print(f"if handoffs were free     : {work:>12,.0f} cycles  -> {base / work:.2f}x faster")
    print(f"backend speedup per op    : {args.speedup:.2f}x  (the ceiling: everything delegated, free handoffs)")


if __name__ == "__main__":
    main()

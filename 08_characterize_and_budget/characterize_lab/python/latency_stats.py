"""
latency_stats.py -- latency as a distribution, from the board's captures.

    python3 python/latency_stats.py results/int8.txt
    python3 python/latency_stats.py results/int8.txt results/int8-noise_tick.txt \\
        results/int8-noise_burst.txt results/int8-noise_dma.txt --deadline-ms 13
    python3 python/latency_stats.py results/int8-noise_burst.txt --histogram

Reads the "run,cycles" lines firmware.elf prints (and the "# phase=..."
line above each block, for the phase and clock), and reports, per phase: min, median,
mean, p95, p99, max, the spread, and how many runs missed an optional
deadline, all in one table. A build with a noise source has two phases,
<capture>:quiet and <capture>:noise, measured by the same binary.

Percentiles use linear interpolation between sorted samples. With fewer
than 100 runs p99 is just the max or close to it, so it isn't printed.
The max is the largest of THESE runs under THESE conditions: an observed
maximum, not a worst-case bound.

Adapted from the l8_latency_stats.py in the lecture's starting package.
"""

import argparse
import math
import os
import re


def load_phases(path):
    """Returns {phase: (cycles list, clock_hz, noise_events)}. A capture has
    a "quiet" phase, and a "noise" phase if the build had a noise source."""
    phases, cur = {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            m = re.search(r"phase=(\w+) clock_hz=(\d+).*noise_events=(\d+)", line)
            if m:
                cur = [], int(m.group(2)), int(m.group(3))
                phases[m.group(1)] = cur
            elif cur is not None and re.fullmatch(r"\d+,\d+", line):
                cur[0].append(int(line.split(",")[1]))
    return phases


def load_capture(path, phase=None):
    """Returns (cycles list, clock_hz, noise_events) for one phase: the
    noise phase if there is one, else the quiet phase."""
    phases = load_phases(path)
    if not phases:
        return [], None, None
    return phases[phase] if phase else phases.get("noise", phases["quiet"])


def percentile(sorted_vals, p):
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarize(cycles, clock_hz, deadline_ms=None):
    us = sorted(c * 1e6 / clock_hz for c in cycles)
    n = len(us)
    s = {
        "n": n, "min": us[0], "median": percentile(us, 50), "mean": sum(us) / n,
        "p95": percentile(us, 95), "p99": percentile(us, 99) if n >= 100 else None,
        "max": us[-1], "sorted": us,
    }
    s["spread_pct"] = (s["max"] - s["min"]) / s["median"] * 100
    if deadline_ms is not None:
        s["misses"] = sum(1 for v in us if v > deadline_ms * 1000)
    return s


def histogram(us, bins=12, width=40):
    lo, hi = us[0], us[-1]
    if hi - lo < 0.01:
        return [f"  all {len(us)} runs within 0.01 us of {lo:.2f} us"]
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in us:
        counts[min(int((v - lo) / step), bins - 1)] += 1
    peak = max(counts)
    return [f"  {lo + i * step:10.2f} - {lo + (i + 1) * step:10.2f} us | "
            f"{'#' * max(1 if c else 0, round(width * c / peak))} {c}"
            for i, c in enumerate(counts)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--deadline-ms", type=float)
    ap.add_argument("--histogram", action="store_true", help="print a text histogram per file")
    args = ap.parse_args()

    rows = []
    for path in args.files:
        phases = load_phases(path)
        if not phases:
            print(f"{path}: no latency samples found")
            continue
        name = os.path.basename(path).replace(".txt", "")
        for phase, (cycles, clock_hz, events) in phases.items():
            label = name if len(phases) == 1 else f"{name}:{phase}"
            rows.append((label, clock_hz, events, summarize(cycles, clock_hz, args.deadline_ms)))

    ms = lambda v: "-" if v is None else f"{v / 1000:.3f}"
    hdr = f"{'capture':<26}{'N':>5}{'min':>9}{'median':>9}{'mean':>9}{'p95':>9}{'p99':>9}{'max':>9}{'spread':>8}"
    if args.deadline_ms is not None:
        hdr += f"{'misses':>8}"
    print("latency in ms; spread = (max - min) / median")
    print(hdr)
    for name, clock_hz, events, s in rows:
        line = (f"{name:<26}{s['n']:>5}{ms(s['min']):>9}{ms(s['median']):>9}{ms(s['mean']):>9}"
                f"{ms(s['p95']):>9}{ms(s['p99']):>9}{ms(s['max']):>9}{s['spread_pct']:>7.2f}%")
        if args.deadline_ms is not None:
            line += f"{s['misses']:>8}"
        print(line)
    print("max = observed maximum over these runs and conditions, NOT a worst-case bound")
    for name, clock_hz, events, s in rows:
        if events:
            print(f"{name}: {events} noise events during the {s['n']} timed runs")
    if args.histogram:
        for name, clock_hz, events, s in rows:
            print(f"\n{name} ({s['n']} runs at {clock_hz / 1e6:.0f} MHz):")
            print("\n".join(histogram(s["sorted"])))


if __name__ == "__main__":
    main()

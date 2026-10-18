"""
energy_budget.py -- energy per inference, estimated from datasheet currents.

There is no power measurement in this setup. Every current is a number YOU
read from the STM32F407 datasheet's current-consumption tables (Run mode
from Flash with the ART accelerator on, and Sleep mode), for the
conditions stated there. This script contains no datasheet values.

    python3 python/energy_budget.py --volts 3.3 --period-ms 50 \\
        --a-capture results/int8.txt        --a-active-ma <I_run @168> --a-sleep-ma <I_sleep @168> \\
        --b-capture results/int8-84mhz.txt  --b-active-ma <I_run @84>  --b-sleep-ma <I_sleep @84>

Each operating point takes its clock and median cycles from a board capture
(--a-capture), or from --a-clock-mhz and --a-cycles. Cycles are NOT assumed
equal at both clocks: flash wait states change with the clock, so measure
at each one.

For one inference every --period-ms:
    t       = cycles / f                       time awake
    E_inf   = V * I_active * t                 energy while running
    E_slp   = V * I_sleep * (T - t)            energy while asleep
    I_avg   = (I_active * t + I_sleep * (T - t)) / T

Limits: datasheet currents are typical values at the stated conditions;
board-level losses (regulator, LEDs, the on-board ST-LINK) are not in
them. Use the result to rank options, not to predict battery life.

Adapted from the l8_energy_budget.py in the lecture's starting package.
"""

import argparse
import sys

from latency_stats import load_capture


def point(args, tag):
    cap = getattr(args, f"{tag}_capture")
    if cap:
        cycles, clock_hz, _ = load_capture(cap, "quiet")
        return clock_hz / 1e6, sorted(cycles)[len(cycles) // 2], cap      # the firmware's median
    mhz, cyc = getattr(args, f"{tag}_clock_mhz"), getattr(args, f"{tag}_cycles")
    if mhz is None or cyc is None:
        sys.exit(f"give --{tag}-capture, or --{tag}-clock-mhz and --{tag}-cycles")
    return mhz, cyc, "given"


def evaluate(label, mhz, cycles, i_act, i_slp, volts, period_ms):
    t_ms = cycles / (mhz * 1e3)
    r = {"label": label, "mhz": mhz, "cycles": cycles, "t_ms": t_ms, "ok": t_ms <= period_ms}
    if r["ok"]:
        q_act = i_act * t_ms                     # mA*ms = uC
        q_slp = i_slp * (period_ms - t_ms)
        r.update(duty=100 * t_ms / period_ms, e_inf=volts * q_act, e_slp=volts * q_slp,
                 e_per=volts * (q_act + q_slp), i_avg=(q_act + q_slp) / period_ms)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--volts", type=float, required=True)
    ap.add_argument("--period-ms", type=float, required=True, help="one inference every this long")
    for tag in ("a", "b"):
        ap.add_argument(f"--{tag}-label", default=None)
        ap.add_argument(f"--{tag}-capture")
        ap.add_argument(f"--{tag}-clock-mhz", type=float)
        ap.add_argument(f"--{tag}-cycles", type=float)
        ap.add_argument(f"--{tag}-active-ma", type=float, required=True, help="Run-mode current, datasheet")
        ap.add_argument(f"--{tag}-sleep-ma", type=float, required=True, help="Sleep-mode current, datasheet")
    args = ap.parse_args()

    res = []
    for tag in ("a", "b"):
        mhz, cyc, src = point(args, tag)
        label = getattr(args, f"{tag}_label") or f"{mhz:.0f} MHz"
        res.append(evaluate(label, mhz, cyc, getattr(args, f"{tag}_active_ma"),
                            getattr(args, f"{tag}_sleep_ma"), args.volts, args.period_ms))

    print(f"One inference every {args.period_ms:g} ms at {args.volts:g} V "
          "(ESTIMATE from datasheet currents, not a measurement)\n")
    print(f"{'':<26}" + "".join(f"{r['label']:>16}" for r in res))
    row = lambda name, key, fmt: print(f"{name:<26}" + "".join(
        f"{(fmt.format(r[key]) if key in r else '-'):>16}" for r in res))
    row("median cycles", "cycles", "{:,.0f}")
    row("time awake (ms)", "t_ms", "{:.3f}")
    row("duty cycle (%)", "duty", "{:.1f}")
    row("energy running (uJ)", "e_inf", "{:.1f}")
    row("energy asleep (uJ)", "e_slp", "{:.1f}")
    row("energy per period (uJ)", "e_per", "{:.1f}")
    row("average current (mA)", "i_avg", "{:.2f}")
    for r in res:
        if not r["ok"]:
            print(f"{r['label']}: inference ({r['t_ms']:.1f} ms) is longer than the period: infeasible")
    if all(r["ok"] for r in res):
        lo, hi = sorted(res, key=lambda r: r["e_per"])
        print(f"\nLower energy per period: {lo['label']}, "
              f"{(hi['e_per'] - lo['e_per']) / hi['e_per'] * 100:.1f}% less than {hi['label']}.")
        print("Ranks the options under the datasheet conditions entered; excludes board-level losses.")


if __name__ == "__main__":
    main()

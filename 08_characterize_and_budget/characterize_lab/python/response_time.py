"""
response_time.py -- response time of a low-priority task under fixed-priority
preemption, by the classic iteration.

    python3 python/response_time.py --c 12.5 --hp 0.05:1
    python3 python/response_time.py --c 12.5 --hp 0.2:1 --hp 1:20 --deadline 20

--c is the task's own execution time C; each --hp C_j:T_j is a
higher-priority periodic task (execution time : period), all in the same
unit (ms here). The response time R solves

    R = C + sum over higher-priority j of ceil(R / T_j) * C_j

starting from R = C and iterating until R stops changing (it diverges if
the higher-priority tasks use 100% of the CPU). Each step prints how many
times each higher-priority task can preempt within the current R.

Assumes: tasks released together (the worst case for this analysis),
no blocking on shared resources, and context-switch cost folded into C_j.
"""

import argparse
import math


def response_time(c, hp, deadline=None, max_iter=100):
    r = c
    steps = [(r, [])]
    for _ in range(max_iter):
        hits = [math.ceil(r / t) for _, t in hp]
        r_new = c + sum(n * cj for n, (cj, _) in zip(hits, hp))
        steps.append((r_new, hits))
        if abs(r_new - r) < 1e-12:
            return r_new, steps, True
        r = r_new
        if r > 1000 * c:            # utilization >= 100%: never converges
            return r, steps, False
    return r, steps, False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--c", type=float, required=True, help="execution time of the task")
    ap.add_argument("--hp", action="append", default=[], metavar="C:T",
                    help="higher-priority task, execution time:period (repeatable)")
    ap.add_argument("--deadline", type=float)
    args = ap.parse_args()
    hp = [tuple(float(v) for v in s.split(":")) for s in args.hp]

    u = args.c / args.deadline if args.deadline else None
    print(f"C = {args.c:g}; higher-priority tasks: " +
          ", ".join(f"C={cj:g} every T={t:g} (U={cj / t:.1%})" for cj, t in hp))
    r, steps, converged = response_time(args.c, hp, args.deadline)
    for i, (ri, hits) in enumerate(steps):
        detail = " + ".join(f"{n}x{cj:g}" for n, (cj, _) in zip(hits, hp)) if hits else "start at C"
        print(f"  R{i} = {ri:g}" + ("" if not hits else f"   ({args.c:g} + {detail})"))
    if converged:
        print(f"Response time R = {r:g}  ({r - args.c:g} more than C, {(r - args.c) / args.c:.1%})")
    else:
        print("Did not converge: the higher-priority tasks leave no time for this one")
    if args.deadline:
        print(f"Deadline {args.deadline:g}: {'met' if converged and r <= args.deadline else 'MISSED'}"
              + (f", slack {args.deadline - r:g}" if converged and r <= args.deadline else ""))


if __name__ == "__main__":
    main()

"""
profile_host.py -- ExecuTorch's own profiler (ETRecord + ETDump + Inspector),
run on the laptop.

    python3 python/profile_host.py              # fp32 Model M, 21 runs
    python3 python/profile_host.py --runs 51

Three pieces, as in ExecuTorch's Developer Tools:
  ETRecord   written at export time: the graph, so runtime events can be
             tied back to graph nodes and source modules
  ETDump     written at run time by a runtime built with event tracing on
             (EXECUTORCH_ENABLE_EVENT_TRACER): one timed event per op call
  Inspector  reads both and lists every event with its graph node

The pip-installed ExecuTorch runtime has event tracing compiled out, so the
run uses ExecuTorch's executor_runner from a host build with event tracing
on, built once on the laptop (README.md, "Host profiler"). It runs the same .pte with the same portable
kernels as the board's fp32 build, on a different processor. So the table
shows the structure of the work (which ops, in what order, with what
share); its times are laptop times, not MCU times. Compare it with the
board's per-op profile (python/profile_table.py results/fp32.txt).

The runner executes the model --runs times into one ETDump; the Inspector
reports each op's median over those runs.

Writes results/host_profile/{etrecord.bin,model.pte,input.bin,etdump.etdp,inspector.txt}.
"""

import argparse
import copy
import os
import subprocess

import torch
from executorch.devtools import Inspector, generate_etrecord
from executorch.exir import to_edge

from data import eval_set
from model import RESULTS_DIR, load_model

DEFAULT_RUNNER = os.path.expanduser("~/executorch/executorch-build/host-devtools/executor_runner")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=int, default=101)
    ap.add_argument("--runner", default=DEFAULT_RUNNER)
    args = ap.parse_args()
    if not os.path.exists(args.runner):
        raise SystemExit(f"no executor_runner at {args.runner}; see README.md, \"Host profiler\"")
    out = os.path.join(RESULTS_DIR, "host_profile")
    os.makedirs(out, exist_ok=True)
    etrecord, pte = os.path.join(out, "etrecord.bin"), os.path.join(out, "model.pte")
    inp, etdump = os.path.join(out, "input.bin"), os.path.join(out, "etdump.etdp")

    # 1. Export as export_model.py does for fp32. to_executorch() modifies
    #    the edge program in place, so the ETRecord gets a copy made before.
    model = load_model()
    x = eval_set()[3][:1].contiguous()
    edge = to_edge(torch.export.export(model, (x,)))
    edge_copy = copy.deepcopy(edge)
    prog = edge.to_executorch()
    generate_etrecord(etrecord, edge_copy, prog)
    with open(pte, "wb") as f:
        f.write(prog.buffer)
    x.numpy().tofile(inp)                       # raw float32, test image 0

    # 2. Run with event tracing: one block of events per execution.
    r = subprocess.run([args.runner, f"--model_path={pte}", f"--inputs={inp}",
                        f"--num_executions={args.runs}", f"--etdump_path={etdump}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stdout + r.stderr)

    # 3. Inspect.
    insp = Inspector(etdump_path=etdump, etrecord=etrecord)
    cols = ["event_block_name", "event_name", "p10 (ms)", "p50 (ms)", "p90 (ms)", "op_types"]
    with open(os.path.join(out, "inspector.txt"), "w") as f:
        f.write(insp.to_dataframe()[cols].to_string() + "\n")

    # Each op appears twice: native_call_<op> (the kernel alone) and the
    # OPERATOR_CALL around it (kernel + the runtime's dispatch).
    events = [ev for block in insp.event_blocks for ev in block.events
              if ev.perf_data is not None and not ev.name.startswith(("Method::", "Program::"))]
    rows = []
    for ev, nxt in zip(events, events[1:] + [None]):
        if ev.name.startswith("native_call_"):
            call = nxt.perf_data.p50 if nxt is not None and nxt.name == "OPERATOR_CALL" else ev.perf_data.p50
            rows.append((ev.name[len("native_call_"):], ev.perf_data.p50, call,
                         len(ev.perf_data.raw), ev.op_types))
    total = sum(r[2] for r in rows)
    print(f"Inspector, fp32 Model M on the laptop CPU: {len(rows)} op calls, "
          f"median of {rows[0][3] if rows else 0} runs each (times in us)")
    print(f"{'#':>2}  {'kernel':<22}{'kernel':>9}{'call':>9}{'share':>8}  graph node(s) from the ETRecord")
    for k, (name, kern, call, n, op_types) in enumerate(rows):
        print(f"{k:>2}  {name:<22}{kern * 1000:>9.2f}{call * 1000:>9.2f}{call / total * 100:>7.1f}%  "
              f"{', '.join(op_types or [])[:56]}")
    print(f"total {total * 1000:.1f} us per inference (laptop, event tracing on); "
          f"'call' = kernel + dispatch")
    print(f"Full Inspector table: {os.path.relpath(os.path.join(out, 'inspector.txt'))}")


if __name__ == "__main__":
    main()

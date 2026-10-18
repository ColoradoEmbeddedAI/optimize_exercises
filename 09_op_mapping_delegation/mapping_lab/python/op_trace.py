"""
op_trace.py -- follow Model M from PyTorch layers to the kernels the board runs.

    python3 python/op_trace.py                 # fp32
    python3 python/op_trace.py --precision int8

Prints, for one build:
  0. the exported PyTorch graph: what torch.export captured, op by op, with
     the module each op belongs to;
  1. the edge-dialect graph after decomposition (and, for int8, after the
     Cortex-M passes), one node per line, with the PyTorch-level op it came
     from and its output size;
  2. the program's instruction list (what Method::execute() walks), which
     differs from the graph: view ops become aliases in the memory plan
     and disappear, every other node becomes one kernel call;
  3. the operator table stored in the .pte: the names the runtime looks up
     in its kernel registry at load_method() time;
  4. the selective-build inputs that register exactly those kernels.
"""

import argparse
import os

import torch
from executorch.exir import to_edge

from export_model import export
from model import LAB_DIR, PTE_DIR, load_model
from quantize import instruction_names, lower, program_ops, ptq
from data import calibration_set


def origin(node):
    """The name of the torch.export node this edge node came from."""
    src = node.meta.get("from_node") or []
    while src:
        last = src[-1]
        parent = getattr(last, "from_node", None)
        if not parent:
            return getattr(last, "name", "")
        src = parent
    return ""


def module_name(node):
    stack = node.meta.get("nn_module_stack") or {}
    return list(stack.values())[-1][0] if stack else ""


def numel(node):
    v = node.meta.get("val")
    if isinstance(v, (tuple, list)):
        v = v[0]
    return v.numel() if hasattr(v, "numel") else 0


def edge_program(precision):
    model = load_model()
    if precision == "fp32":
        return to_edge(torch.export.export(model, (torch.zeros(1, 1, 32, 32),)))
    return lower(ptq(model, calibration_set(200)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    args = ap.parse_args()

    model = load_model()
    ep = torch.export.export(model, (torch.zeros(1, 1, 32, 32),))
    print("=== 0. torch.export graph: what PyTorch captured ===")
    for node in ep.graph.nodes:
        if node.op == "call_function":
            print(f"     {node.name:<24}{str(node.target):<34}{module_name(node)}")

    edge = edge_program(args.precision)
    print(f"\n=== 1. Edge graph ({args.precision}): node, module, output elements, from ===")
    n_nodes = 0
    for node in edge.exported_program().graph.nodes:
        if node.op != "call_function":
            continue
        n_nodes += 1
        target = str(node.target).replace("<EdgeOpOverload: ", "").split(">")[0]
        print(f"{n_nodes:>3}  {target:<44}{module_name(node):<10}{numel(node):>6}  {origin(node)}")

    prog, _, _ = export(args.precision)
    instr = instruction_names(prog)
    print(f"\n=== 2. Program instructions: {len(instr)} (graph had {n_nodes} nodes) ===")
    for k, name in enumerate(instr):
        print(f"{k:>3}  {name}")

    ops = program_ops(prog)
    print(f"\n=== 3. Operator table in the .pte: {len(ops)} distinct operators ===")
    for o in ops:
        print(f"     {o}")
    portable = [o for o in ops if not o.startswith("cortex_m::")]

    pte = os.path.relpath(os.path.join(PTE_DIR, f"{args.precision}.pte"), LAB_DIR)
    print("\n=== 4. Selective build: register only these kernels ===")
    print(f"Portable kernels the build needs: {len(portable)}")
    print(f"  from the model file:  -DEXECUTORCH_SELECT_OPS_MODEL={pte}")
    print(f'  as an explicit list:  -DEXECUTORCH_SELECT_OPS_LIST="{",".join(portable)}"')
    if len(portable) < len(ops):
        print(f"The other {len(ops) - len(portable)} (cortex_m::) are registered by the Cortex-M "
              "operator library, cortex_m_ops_lib.")
    print("This lab's firmware build does the model-file form itself (CMakeLists.txt, KERNELS=model).")


if __name__ == "__main__":
    main()

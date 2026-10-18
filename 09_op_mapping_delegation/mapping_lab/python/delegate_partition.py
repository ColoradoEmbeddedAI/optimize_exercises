"""
delegate_partition.py -- what delegation does to a graph, shown with the
XNNPACK backend on the laptop.

    python3 python/delegate_partition.py

XNNPACK is ExecuTorch's backend for phone and laptop CPUs; the STM32 can't
run it. It's used here only because it's installed and shows the pattern
every delegate follows: a partitioner tags the nodes its backend accepts,
each run of tagged nodes is compiled ahead of time into an opaque blob in
the .pte, and the graph keeps one executorch_call_delegate node per run.
Everything untagged stays an ordinary operator node.

Lowers fp32 Model M twice -- as written, and as a variant with one op
XNNPACK doesn't take in the middle -- and prints, for each: the top-level
graph (delegate calls and leftover nodes), the number of segments and
CPU<->backend crossings, the ops inside each blob, and the .pte size. Then
it runs all three .pte files (no delegate, delegated, delegated with a
split) on the laptop and checks they agree with PyTorch.

It doesn't time them. XNNPACK's speed on a laptop depends mostly on its
thread-pool setting (with the default of one thread per core, a model this
small spends its time synchronizing threads; with one thread it runs about
46x faster than the portable kernels), and none of that carries over to an
MCU or an NPU. The structure -- segments and crossings -- does.
"""

import torch
import torch.nn.functional as F
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.extension.pybindings.portable_lib import _load_for_executorch_from_buffer

from data import eval_set
from model import ModelM, load_model


class ModelMSplit(ModelM):
    """Model M with an op XNNPACK has no kernel for (cumsum) in the middle,
    applied as cumsum(g) - cumsum(shifted g) == g, so the function is
    unchanged. A stand-in for any op a backend doesn't support."""

    def logits(self, x):
        x = torch.relu(self.stem(x))
        x = torch.relu(self.down(x))
        x = x + self.res2(torch.relu(self.res1(x)))
        g = F.adaptive_avg_pool2d(x, 1).flatten(1)
        g = torch.sigmoid(self.gate_fc2(torch.relu(self.gate_fc1(g))))
        c = torch.cumsum(g, dim=1)
        g = c - F.pad(c[:, :-1], (1, 0))            # == g, through an unsupported op
        x = x * g.view(-1, 16, 1, 1)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


def op_name(target):
    """aten.convolution.default -> convolution, aten.add.Tensor -> add."""
    op = getattr(target, "_op", target)
    name = getattr(op, "__name__", str(op))
    return name.split(".")[0]


def describe(edge, title):
    gm = edge.exported_program().graph_module
    print(f"=== {title} ===")
    segs = 0
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        t = str(node.target)
        if "executorch_call_delegate" in t:
            segs += 1
            sub = getattr(gm, node.args[0].target)
            inner = [op_name(n.target) for n in sub.original_module.graph.nodes
                     if n.op == "call_function"]
            print(f"  [delegate segment {segs}] {len(inner)} ops: {', '.join(inner)}")
        elif "getitem" not in t:
            print(f"  [CPU op]               {op_name(node.target)}")
    print(f"  segments: {segs}, CPU<->backend crossings: {2 * segs}")
    return segs


def main():
    base = load_model()
    split = ModelMSplit()
    split.load_state_dict(base.state_dict())
    split.eval()
    x = eval_set()[3][:1].contiguous()
    with torch.no_grad():
        ref = base(x)

    plain = to_edge(torch.export.export(base, (x,))).to_executorch()
    results = [("no delegate (portable kernels)", plain.buffer)]
    for model, title in ((base, "Model M, XNNPACK partitioner"),
                         (split, "Model M + an unsupported op, XNNPACK partitioner")):
        edge = to_edge_transform_and_lower(torch.export.export(model, (x,)),
                                           partitioner=[XnnpackPartitioner()])
        describe(edge, title)
        prog = edge.to_executorch()
        print(f"  .pte: {len(prog.buffer):,} bytes (portable-only .pte: {len(plain.buffer):,})\n")
        results.append((title, prog.buffer))

    print("Each .pte run once on the laptop, compared with PyTorch:")
    for title, buf in results:
        y = _load_for_executorch_from_buffer(buf).forward((x,))[0]
        print(f"  {title:<50} max |error| vs PyTorch {(y - ref).abs().max().item():.1e}")


if __name__ == "__main__":
    main()

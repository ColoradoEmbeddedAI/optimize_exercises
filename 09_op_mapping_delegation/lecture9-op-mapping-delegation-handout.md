# How ExecuTorch Maps a Model onto Hardware — Handout
### Embedded AI — Op Mapping, Delegation, and Footprint
### Board: STM32F4DISCOVERY (STM32F407VG) — 168 MHz, 1 MB Flash, 128 KB SRAM (+64 KB CCM)

The characterization activity measured where Model M's time goes. This one looks at the machinery that decides which code runs each layer:

1. **Mapping:** how a PyTorch layer becomes a graph node, an instruction and a kernel call, found by **name**, and what happens when a kernel is missing.
2. **Operator library:** what ExecuTorch's Cortex-M backend replaced with CMSIS-NN kernels and what it **fused**, what each layer gained in time, and how to **check** that a mapping is right.
3. **Custom kernels:** why you'd write one, how it's built and integrated, and the lab's replacement for a broken kernel.
4. **Delegates:** what a partitioner does to a graph, and what its boundaries cost.

Two parts go beyond the lecture: the full **footprint** breakdown (Part H) and **predicting a wider model** (Part I).

The lecture presents the results of these experiments; this handout lets you run them yourself. **Work each problem out before you run the command.**

Companion project: [`mapping_lab/`](mapping_lab/). Its `README.md` has the full detail, including the build options and the known upstream issues.

## 0. Setup

The same as the characterization activity (`mapping_lab/README.md`, "Prerequisites and prep"): the ExecuTorch venv, the `cortex-m4-cmsis` tree, the UART adapter on PA2. Then:

```bash
source ~/executorch/et-env/bin/activate
cd mapping_lab
python3 python/data.py
scripts/run.sh int8           # about 30 s; prints the board's report
```

**`scripts/run.sh <fp32|int8> [options]`** exports, builds, flashes, and saves the report to `results/<name>.txt`. With `--build-only` it stops after building and saves `results/<name>.elf` and `.map`. Options used below: `variant=mean|reluadd|attn|wide`, `kernels=model|all|list` with `ops=...`, `cmlib=off` (leave out the Cortex-M library), `linfix=off` (leave out the lab's fix for the int8 linear kernel), `gc=off`, `opt=-O2`.

Model M (from the characterization activity), in five blocks: Stem, Downsample, Residual block, Squeeze-and-excitation (SE) gate, Classifier head. The monospace names are the layers in `python/model.py`. 6,338 parameters, 387,488 MACs.

![Model M, every operator in its own box, grouped into five blocks: Stem (conv 3×3 stride 2, 1→8, module stem; ReLU), Downsample (conv 3×3 stride 2, 8→16, down; ReLU), Residual block (conv 16→16 res1, ReLU, conv 16→16 res2, Add with the skip connection), Squeeze-and-excitation (SE) gate (global average pool, fully connected 16→8 gate_fc1, ReLU, fully connected 8→16 gate_fc2, sigmoid, per-channel multiply), Classifier head (global average pool, fully connected 16→10 head, softmax). 6,338 parameters, 387,488 MACs.](diagrams/model_m.svg)

## Part A — From PyTorch to instructions

**A1. Before running.** Model M's code uses `nn.Conv2d`, `torch.relu`, `+`, `F.adaptive_avg_pool2d`, `.flatten`, `nn.Linear`, `torch.sigmoid`, `.view`, `*`, and `torch.softmax`.
- Which of these do you expect `to_edge` to decompose into something else?
- Will the program have more instructions than the edge graph has nodes, fewer, or the same?
- How many distinct operators will the `.pte`'s operator table list?

```bash
python3 python/op_trace.py
```

**A2.** Fill in:

| PyTorch op | Edge node(s) | Instruction(s) in the `.pte` |
|---|---|---|
| `linear` (gate_fc1) | | |
| `adaptive_avg_pool2d` | | |
| `flatten` | | |
| `softmax` | | |

| Ops captured by `torch.export` | Edge nodes | Instructions | Distinct operators |
|---:|---:|---:|---:|
| | | | |

**A3.** Why does `flatten` produce no instruction? What does the memory planner do with it instead?

**A4.** The fp32 profile in the characterization activity had about 93,000 cycles of `permute_copy`. Using A2, explain where they came from and why they run on every inference.

## Part B — The registry: leave a kernel out

**B1. Before running.** The next build registers 8 of fp32 Model M's 9 operators; `aten::sigmoid.out` is missing. What happens: a compile error, a link error, wrong output, a failure at load time, or a failure during the inference?

```bash
scripts/run.sh fp32 cmlib=off kernels=list \
  ops=aten::_softmax.out,aten::add.out,aten::addmm.out,aten::convolution.out,aten::mean.out,aten::mul.out,aten::permute_copy.out,aten::relu.out
```

**B2.** What did the board print? Look up the error code in `~/executorch/executorch/runtime/core/error.h`.

**B3.** Why can't the linker catch this? (How do kernels get into the registry, and why is the kernel library linked with `--whole-archive`?)

**B4.** How should a product build choose which kernels to register, so this can't happen when the model is updated?

## Part C — The operator library: what the Cortex-M backend replaced

The Cortex-M backend has int8 kernels for: conv, depthwise conv, linear, add, mul, average pool, softmax, transpose, batch matmul, quantize, dequantize. Anything else falls back to a portable fp32 kernel.

**C1. Before running.** Write down the int8 program you expect: which of the fp32 instructions become `cortex_m::` kernels, which fall back, what appears around a fallback, and what happens to the ReLUs and the `permute_copy`s. How many portable kernels will the int8 firmware need to register?

```bash
python3 python/op_trace.py --precision int8
scripts/run.sh int8
scripts/run.sh fp32                                  # about 60 s
python3 python/profile_table.py results/int8.txt --csv results/int8_ops.csv
python3 python/profile_table.py results/fp32.txt --csv results/fp32_ops.csv
```

**C2.** Compare with your prediction. Which op fell back? How many extra kernel calls does the fallback cost, and how many cycles, compared with the op itself?

**C3.** The int8 program ends with dequantize, quantize, dequantize. Why is that wasteful?

**C4.** From the two profiles, fill in:

| Layer | fp32 cycles | int8 cycles | Faster or slower, by how much? |
|---|---:|---:|---|
| res1 conv (+ ReLU in fp32) | | | |
| residual add | | | |
| gate average | | | |
| sigmoid (+ its dequantize/quantize in int8) | | | |
| input quantize | — | | |

Why would an int8 add be slower than a float add?

**C5. Fusion.** The fp32 program has four `relu` instructions; the int8 program has none. Where did they go? The backend's fusion rule: an activation (ReLU, hardtanh, hardsigmoid, clamp) directly after a conv or linear layer whose output has no other user is merged into that layer's kernel. Check that each of Model M's four ReLUs meets the rule. What does each fusion save?

## Part D — Is the mapping right? Two checks

An operator library is a compiler pass, and a beta one can be wrong. Two checks:
- **Check 1, the lowering (laptop):** `python/check_lowering.py` runs the lowered int8 graph, each `cortex_m::` op through the backend's Python reference, and compares it with the quantized model (the int8 model we meant), on 1,000 test images.
- **Check 2, the kernels (board):** the firmware's `Board matches host` line compares the board's predictions with the laptop's, on 100 test images.

![Four ways the int8 mapping went wrong, and where each one shows up](diagrams/failures.svg)

Ways to write Model M in int8. The first three are the lecture's; the last two are optional.

| Variant | Written as |
|---|---|
| `M` | Model M as shipped |
| `reluadd` | the original ResNet residual block: a ReLU after the residual add |
| `M`, `linfix=off` | upstream's int8 linear kernel instead of the lab's replacement |
| `attn` (optional) | attention pooling: flatten to 64 tokens of 16 channels, softmax weights, batch matmul |
| `mean` (optional) | `x.mean(dim=(2, 3))` instead of `F.adaptive_avg_pool2d(x, 1)` (the same function) |

**D1. Before running.** For each variant, predict which check fails: check 1, check 2, both, or neither. Hints: the portable `relu` kernel knows nothing about zero points; the backend has no int8 `mean`, and the portable `mean` expects a contiguous (NCHW) input while int8 activations are channels-last; the Python reference ops work on logical tensors and never see memory layouts.

```bash
python3 python/check_lowering.py --variant M
python3 python/check_lowering.py --variant reluadd
scripts/run.sh int8 variant=reluadd
scripts/run.sh int8 linfix=off
# optional
python3 python/check_lowering.py --variant attn
scripts/run.sh int8 variant=attn
scripts/run.sh int8 variant=mean
```

**D2.** Fill in:

| Variant | Check 1: lowered vs int8 model (of 1,000) | Lowered accuracy | Check 2: board vs laptop (of 100) | Other output |
|---|---:|---:|---:|---|
| `M` | | | | |
| `reluadd` | | | | |
| `M`, `linfix=off` | — | — | | |
| `attn` (optional) | | | | |
| `mean` (optional) | — | — | | |

**D3.** For `reluadd`, find the warning the lowering printed. What does it tell you? Why does a portable ReLU running on int8 codes give wrong results? (Hint: what real value does int8 code 0 represent when the zero point isn't 0?) Why did Model M's own residual block, with no ReLU after the add, avoid the problem?

**D4.** `linfix=off` passes check 1 and fails check 2. Why is it the most dangerous of these failures?

**D5 (optional).** For `attn`, check 1 passes and check 2 fails. What kinds of bugs can only check 2 catch?

## Part E — Custom kernels

When no library gives you the kernel you need, you write it. Reasons, all of which appear in Model M or a variant: no kernel for the op or dtype (the sigmoid has no int8 kernel), a library kernel that's slow for your shapes (the stem), a pattern the library won't fuse (`reluadd`), and a library kernel that's wrong on your core (`linfix=off`).

Building one has three parts, connected by the operator's name:
1. **Python** (new operator only): declare the op so `torch.export` can put it in the graph and its name in the `.pte`.
2. **C++:** write the kernel, an out-variant function that writes into a preallocated output.
3. **Integrate:** register it under the op's name (new operator only), link it into the firmware, and verify it with both checks and the profile.

ExecuTorch's [Kernel Registration](https://docs.pytorch.org/executorch/1.2/kernel-library-custom-aten-kernel.html) page and its working example, [`examples/portable/custom_ops`](https://github.com/pytorch/executorch/tree/release/1.2/examples/portable/custom_ops), cover all three in detail.

**E1.** Read the comment at the top of `src/cortex_m_linear_fix.cpp`. In one sentence: what's wrong with the upstream kernel on a Cortex-M4, and why didn't upstream testing catch it?

**E2.** The fix replaces an existing kernel. Which of the three parts did it need? Find where `CMakeLists.txt` adds it to the firmware (`LINEAR_FIX`).

**E3.** The upstream kernel and the replacement define the same function. Why doesn't the link fail with a duplicate symbol? (Hint: when does the linker pull an object file out of a static library?)

**E4. Reading: the three parts for a new operator.** A fused add + ReLU, `my_ops::add_relu`, following ExecuTorch's custom-op example. (A sketch, not built in this lab.)

① Python: declare the op and its reference version, then use it in the model:
```python
import torch
from torch.library import Library, impl

lib = Library("my_ops", "DEF")
lib.define("add_relu(Tensor a, Tensor b) -> Tensor")
lib.define("add_relu.out(Tensor a, Tensor b, *, Tensor(a!) out) -> Tensor(a!)")

@impl(lib, "add_relu", "CompositeExplicitAutograd")
def add_relu(a, b):
    return torch.relu(a + b)

@impl(lib, "add_relu.out", "CompositeExplicitAutograd")
def add_relu_out(a, b, *, out):
    out.copy_(torch.relu(a + b))
    return out

# in the model's forward():
#   x = torch.ops.my_ops.add_relu(x, self.res2(torch.relu(self.res1(x))))
```

② C++: the kernel the board runs:
```cpp
#include <executorch/runtime/kernel/kernel_includes.h>

namespace custom {
namespace native {
using executorch::aten::Tensor;
using executorch::runtime::KernelRuntimeContext;

// my_ops::add_relu.out(Tensor a, Tensor b, *, Tensor(a!) out) -> Tensor(a!)
Tensor& add_relu_out(KernelRuntimeContext& ctx, const Tensor& a, const Tensor& b, Tensor& out) {
  ET_KERNEL_CHECK(ctx, a.numel() == b.numel() && a.numel() == out.numel(), InvalidArgument, out);
  const float* pa = a.const_data_ptr<float>();
  const float* pb = b.const_data_ptr<float>();
  float* po = out.mutable_data_ptr<float>();
  for (size_t i = 0; i < out.numel(); ++i) {
    float s = pa[i] + pb[i];
    po[i] = s > 0.0f ? s : 0.0f;   // add and ReLU in one pass
  }
  return out;
}
}  // namespace native
}  // namespace custom
```

③ Integrate: register it under its name, either with a YAML entry that the build's codegen turns into a registration (and that works with selective build):
```yaml
- func: my_ops::add_relu.out(Tensor a, Tensor b, *, Tensor(a!) out) -> Tensor(a!)
  kernels:
    - arg_meta: null
      kernel_name: custom::add_relu_out
```
or with one C++ line (no selective-build support): `EXECUTORCH_LIBRARY(my_ops, "add_relu.out", custom::native::add_relu_out);`. Then link the kernel library whole (`--whole-archive`) so the registration isn't dropped, and verify with both checks and the profile.

This sketch is fp32. Model M's `reluadd` problem is in int8: what would an int8 `add_relu` need beyond these three parts?

## Part F — Delegation (laptop)

```bash
python3 python/delegate_partition.py
```

XNNPACK is ExecuTorch's backend for phone and laptop CPUs (the STM32 can't run it); here it stands in for any delegate. It supports conv, ReLU, add, mean, linear, sigmoid, mul and softmax.

**F1. Before running.** How many delegated segments will Model M become? (Look at A2's edge graph.) How many if one unsupported op (`cumsum`) is added in the gate?

**F2.** Fill in:

| | Segments | Crossings | Ops left on the CPU | `.pte` bytes |
|---|---:|---:|---|---:|
| Model M | | | | |
| Model M + cumsum | | | | |

**F3.** Every compute op in Model M is on XNNPACK's support list. Why isn't Model M one segment? Which ops stay on the CPU, and what do they cost when there's no delegate? (Hint: look for `ViewCopyConfig` in `~/executorch/executorch/backends/xnnpack/partition/config/`.)

**F4.** Do all three `.pte` files give the same answer as PyTorch? Why don't we time them on the laptop? (Read the docstring of `python/delegate_partition.py`.)

**F5.** Compare the operator library (Part C) with the delegate: which one lets the board's per-op profile see every op? Why does that matter?

## Part G — Price a partition

A hypothetical accelerator runs the ops it supports 8× faster; each CPU↔accelerator crossing costs 5,000 cycles. Those are assumptions. The per-op cycles are int8 Model M's measured profile (`results/int8_ops.csv` from Part C).

**G1. Work it out by hand.** If it supports only the MAC-heavy ops, what share of the cycles stays on the CPU (use the "By op class" table of the int8 profile from Part C)? What's the speedup with free hand-offs? The MAC ops form 3 runs in the instruction list: what's the speedup with hand-offs?

```bash
python3 python/partition_cost_model.py results/int8_ops.csv --speedup 8 --handoff-cycles 5000 --classes MAC-heavy
python3 python/partition_cost_model.py results/int8_ops.csv --speedup 8 --handoff-cycles 5000 --classes MAC-heavy,elementwise/pool
python3 python/partition_cost_model.py results/int8_ops.csv --speedup 8 --handoff-cycles 5000 --all
python3 python/partition_cost_model.py results/int8_ops.csv --speedup 8 --handoff-cycles 50000 --classes MAC-heavy
python3 python/partition_cost_model.py results/fp32_ops.csv --speedup 8 --handoff-cycles 5000 --classes MAC-heavy
```

**G2.** Fill in:

| Supports | CPU keeps | Segments | Speedup, free hand-offs | Speedup, with hand-offs |
|---|---:|---:|---:|---:|
| MAC-heavy | | | | |
| + elementwise/pool | | | | |
| everything | | | | |
| MAC-heavy, 50,000-cycle hand-offs | | | | |
| fp32 profile, MAC-heavy | | | | |

**G3.** Why does the same accelerator look so much better on the fp32 profile than on the int8 one?

**G4.** In the int8 operator-library build, the sigmoid's dequantize and quantize are a measured boundary cost. How many cycles is that boundary, against the sigmoid itself?

## Part H — Footprint (beyond the lecture)

The lecture showed the summary: the kernels, not the runtime, dominate Flash. This part is the full breakdown, plus the compiler and linker levers.

```bash
scripts/run.sh fp32 --build-only
scripts/run.sh int8 --build-only
scripts/run.sh fp32 cmlib=off --build-only
scripts/run.sh fp32 gc=off --build-only
scripts/run.sh int8 opt=-O2 --build-only
scripts/run.sh fp32 kernels=all --build-only
python3 python/size_report.py results/fp32.map results/int8.map results/fp32-nocmlib.map results/fp32-nogc.map results/int8-O2.map
python3 python/size_report.py results/fp32.map --symbols 15
```

**H1. Before running.** Which firmware is bigger, fp32 or int8, and why (not only the `.pte`)? Does the fp32 firmware contain CMSIS-NN? Will registering all 205 portable kernels fit in 1 MB?

**H2.** Fill in (bytes of Flash):

| Component | fp32 | int8 | fp32, `cmlib=off` |
|---|---:|---:|---:|
| ExecuTorch runtime | | | |
| portable kernels | | | |
| Cortex-M op library + CMSIS-NN | | | |
| C/C++ libraries | | | |
| model (`.pte`) | | | |
| test images + application | | | |
| **total** | | | |

**H3.** Why does the fp32 build contain the Cortex-M library and CMSIS-NN at all? How much does leaving them out save?

**H4.** What happened with `kernels=all`? Find a second reason, in the README's notes, that it couldn't work even with enough Flash.

**H5.** Linker and compiler levers:

| Lever | Flash change | Latency change |
|---|---:|---:|
| `gc=off` | | — |
| `opt=-O2` (also run `scripts/run.sh int8 opt=-O2` for latency) | | |

Why does `--gc-sections` save so little here?

**H6.** From the SRAM part of the report and the firmware's output: the planned arena for int8 Model M is 5,120 bytes. What else uses RAM?

## Part I — Predict, then verify (beyond the lecture)

Model M **wide**: the same layers with 16/32 channels. 24,178 parameters, 1,512,256 MACs, 88.8% accurate. Model M's measured int8 cycles per MAC: stem 16.0, down 4.5, res convs 3.66. Model M int8: `.pte` 17,560 bytes, firmware Flash 220,694 bytes, arena 5,120 bytes.

**I1. Predict before running:**

| Quantity | Method | Prediction | Measured |
|---|---|---:|---:|
| `.pte` | parameters × 1 byte + Model M's non-weight bytes | | |
| Firmware Flash | Model M's + the `.pte` difference | | |
| Planned arena | which tensors double? | | |
| Latency | each conv: MACs × Model M's cycles/MAC; elementwise ops × 2; the rest unchanged | | |
| Meets 12.5 ms? | | | |

```bash
scripts/run.sh int8 variant=wide
scripts/run.sh int8 variant=wide --build-only
python3 python/profile_table.py results/wide-int8.txt
```

**I2.** For each miss, name the assumption that was wrong. Compute the wide model's cycles per MAC for each conv. What does that tell you about using one model's cycles/MAC to predict another's?

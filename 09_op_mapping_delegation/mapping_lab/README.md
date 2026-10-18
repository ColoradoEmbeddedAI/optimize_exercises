# mapping_lab — how ExecuTorch maps Model M onto the STM32F407, and what it costs

Companion project for [`../lecture9-op-mapping-delegation-handout.md`](../lecture9-op-mapping-delegation-handout.md). The lecture presents these experiments' results; the handout is for running them on your own.

Same model and firmware as the characterize lab (Model M, `src/main.cpp`: load, check against the laptop, per-op profile, latency), with the build options and tools to answer:

- **Mapping:** which PyTorch op became which graph node, which instruction, which kernel (`op_trace.py`)? What happens when a kernel is missing?
- **Operator library:** what did ExecuTorch's Cortex-M backend replace with CMSIS-NN kernels, what fell back, and what did each layer gain? When does the mapping go wrong, and how do you find out (`check_lowering.py`, the board's check)?
- **Delegate:** what does a partitioner do to the graph (XNNPACK on the laptop, `delegate_partition.py`), and what do the boundaries cost (`partition_cost_model.py` on the board's real profile)?
- **Footprint:** what's in the Flash, and which levers shrink it (`size_report.py`, selective build, linker and compiler options)?
- **Predict, then verify:** a wider Model M, predicted from Model M's measurements and then measured.

## Layout

```
mapping_lab/
├── README.md                 this file
├── python/
│   ├── model.py              Model M and its variants (mean, reluadd, attn, wide)
│   ├── data.py, quantize.py, export_model.py      as in the characterize lab; export_model.py takes --variant
│   ├── train_variants.py     fine-tunes the variants -> checkpoints/variant_*.pt (provided)
│   ├── op_trace.py           PyTorch ops -> edge nodes -> instructions -> operator table -> selective build
│   ├── check_lowering.py     laptop check: does the lowered int8 graph compute what the int8 model means?
│   ├── delegate_partition.py XNNPACK partitioner on the laptop: segments, crossings, outputs vs PyTorch
│   ├── partition_cost_model.py   price a partition from a board profile CSV
│   ├── profile_table.py      board profile -> table and CSV (from the characterize lab)
│   └── size_report.py        Flash and SRAM by component, from the linker map
├── src/                      firmware: main.cpp, board.c, noise.c, syscalls.c, the two kernel fixes
├── scripts/run.sh            export + build + flash + capture, one configuration (or --build-only)
├── scripts/check_numbers.py  teacher-only: checks the documents' numbers against results/ (+ .baseline)
├── scripts/capture_all.sh    every board run and size build in the answer key (~8 minutes)
├── cmake/fix_empty_registration.cmake
├── CMakeLists.txt / CMakePresets.json / arm-none-eabi.cmake / stm32f407.ld / startup_stm32f407.s / stm32f407.h
├── checkpoints/              model_m.pt, variant_{mean,reluadd,attn,wide}.pt (provided)
│
├── data/ pte/ generated/ results/ build/    (generated)
└── figures/                  teacher-only: generates ../diagrams/*.svg
```

## Prerequisites and prep

The same as the characterize lab (its README, "Prerequisites" and "Prep"). XNNPACK comes with the pip-installed ExecuTorch, so `delegate_partition.py` needs nothing extra.

```bash
source ~/executorch/et-env/bin/activate
cd mapping_lab
python3 python/data.py                     # if data/ is empty
scripts/run.sh int8                        # about 20 s: checks board, UART, toolchain
```

## Build options

`scripts/run.sh <fp32|int8> [options]` exports, configures, builds, flashes and captures `results/<name>.txt`; with `--build-only` it stops after the build and copies the ELF and map file to `results/<name>.elf` / `.map`.

| Option | CMake | Default | What it does |
|---|---|---|---|
| `variant=M\|mean\|reluadd\|attn\|wide` | — | `M` | which model to export (see "Variants") |
| `kernels=model\|all\|list` | `KERNELS` | `model` | which portable kernels to register: those in the `.pte`, all 205, or `ops=...` |
| `ops=aten::add.out,...` | `KERNEL_OPS` | | the list for `kernels=list` |
| `cmlib=off` | `CORTEX_M_LIB` | on | leave out the Cortex-M operator library and CMSIS-NN (fp32 models don't need them) |
| `linfix=off` | `LINEAR_FIX` | on | leave out `src/cortex_m_linear_fix.cpp` (see "Known upstream issues") |
| `gc=off` | `GC_SECTIONS` | on | link without `--gc-sections` |
| `opt=-O2` | `OPT_LEVEL` | `-Os` | optimization for what this project compiles: its sources, the kernel registration, and CMSIS-NN |

### Selective build, in this lab

ExecuTorch registers kernels through a generated C++ file. The lab runs ExecuTorch's own codegen at build time, the same tools ExecuTorch's `EXECUTORCH_SELECT_OPS_*` options use:

```
python -m codegen.tools.gen_oplist --model_file_path=generated/model.pte   # KERNELS=model  (= EXECUTORCH_SELECT_OPS_MODEL)
                                   --include_all_operators                 # KERNELS=all
                                   --root_ops=aten::add.out,...            # KERNELS=list   (= EXECUTORCH_SELECT_OPS_LIST)
python -m codegen.gen ... --functions-yaml-path=kernels/portable/functions.yaml
```

and compiles the result into the firmware against the prebuilt `libportable_kernels.a`. The Cortex-M operator library registers all of its own kernels (it's linked whole). `EXECUTORCH_DTYPE_SELECTIVE_BUILD`, which also specializes each kernel to the dtypes the model uses, needs the portable kernels recompiled from source and isn't part of this lab.

## Variants (`python/model.py`)

Each computes (almost) the same function as Model M, written differently. Each was fine-tuned from Model M's weights (`train_variants.py`).

| Variant | Written as | What the int8 lowering does with it |
|---|---|---|
| `M` | Model M | correct (with the linear fix) |
| `mean` | `x.mean(dim=(2, 3))` instead of `adaptive_avg_pool2d` | leaves a portable `aten::mean` that rejects channels-last input: execute fails, 0x12 |
| `reluadd` | ReLU after the residual add | can't fuse the ReLU; runs a portable ReLU on int8 codes: wrong already on the laptop |
| `attn` | attention pooling: flatten to 64 tokens, softmax weights, batch matmul | correct on the laptop, wrong on the board: a view of channels-last memory is recorded as contiguous, and the CMSIS-NN batch matmul reads it in the wrong order |
| `wide` | Model M with 16/32 channels | correct; the predict-then-verify model |

## Checking the numbers in the lecture documents

This is a teacher-only tool: `scripts/check_numbers.py` and its baseline live in `memory_exercises_private` (with the slides and answer key it checks), and the student repo's `.gitignore` excludes them. Any change to the firmware moves its cycle counts and sizes a little (the linker places code differently), so after editing anything, re-run `scripts/capture_all.sh` and then, in the development directory:

```bash
python3 scripts/check_numbers.py
```

or, in `memory_exercises_private`, pointing it at the lab in a checkout of the student repo, where `results/` was captured:

```bash
python3 scripts/check_numbers.py --lab ~/gitrepos/memory_exercises/09_op_mapping_delegation/mapping_lab
```

It checks every precise number in the slides, handout, answer key and this README against `results/`, at the precision shown (scaled to k or M where the text rounds). Numbers that can't appear in `results/` (differences, ratios, predictions, datasheet values) are listed in `scripts/check_numbers.baseline` once they've been checked by hand. The script prints anything that matches nothing and isn't in the baseline (stale or new numbers), and, whenever `results/` has changed, the accepted derived numbers too, since they can go stale as well. After fixing the documents, `--write-baseline` accepts the remaining derived numbers. Captures pasted into the answer key as code blocks aren't checked: re-paste them from `results/`.

## Known upstream issues (ExecuTorch release/1.2, Cortex-M backend, on a Cortex-M4)

Found while building these labs. The backend is marked beta and tested upstream on Cortex-M55 simulators.

1. `quantized_avg_pool2d` gives CMSIS-NN no scratch buffer, which the Cortex-M4 build needs (error 0x1). Fixed in `src/cortex_m_avgpool_fix.cpp` (from the quantization lab).
2. `quantized_linear` loses its bias on Cortex-M4: the lowering folds the bias into `kernel_sum` and passes none; CMSIS-NN's DSP build ignores `kernel_sum`. Fixed in `src/cortex_m_linear_fix.cpp`. `linfix=off` shows the effect (board 92/100 against the laptop instead of 99/100).
3. The activation-fusion pass can't fuse a ReLU into a quantized add; the leftover portable ReLU runs on int8 codes and ignores the zero point (variant `reluadd`). The pass logs a warning. Not fixed: Model M avoids the pattern.
4. A `flatten` of a channels-last activation is recorded as a contiguous 3-D tensor; `cortex_m::quantized_batch_matmul` and `cortex_m::transpose` then read it in the wrong order (variant `attn`). Not fixed: Model M avoids the pattern.
5. `x.mean(dim=...)` isn't converted to an int8 average pool (`DecomposeMeanPass` handles only `adaptive_avg_pool2d`), and the portable mean kernel rejects channels-last input (variant `mean`). Not fixed: Model M uses `adaptive_avg_pool2d`.

How 2–4 were found: `-DEXTRA_DEFINES=DEBUG_DUMP` makes the firmware print image 0's raw output and stop; exporting Model M truncated after each stage and comparing that output with the laptop's lowered graph narrows a mismatch to one op. `check_lowering.py` is the laptop half of that comparison.

## Other notes

- With `kernels=all`, the build doesn't link: 205 portable kernels overflow the 1 MB Flash by about 290 KB. Even with room, the prebuilt runtime's kernel registry holds 128 entries (`MAX_KERNEL_NUM=128` in the `cortex-m4-cmsis` tree).
- `gc=off` changes little because the prebuilt ExecuTorch libraries weren't compiled with `-ffunction-sections`: `--gc-sections` can only drop whole object files from them.
- `syscalls.c` is compiled with `-fno-tree-loop-distribute-patterns`: at `-O2`, GCC turns its byte-loop `memset` into a call to `memset`, which then recurses forever.
- The firmware prints "Mapping lab" in its banner; otherwise it's the characterize lab's `main.cpp`.
- `delegate_partition.py` doesn't time anything: XNNPACK's laptop speed depends mostly on its thread pool (Model M: 826 µs with the default 12 threads, the same as portable; 18 µs with one thread). It reports segments, crossings and correctness.

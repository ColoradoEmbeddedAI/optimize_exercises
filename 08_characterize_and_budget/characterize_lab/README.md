# characterize_lab — where does an inference's time go, and how much does it vary?

Companion project for [`../lecture8-characterize-and-budget-handout.md`](../lecture8-characterize-and-budget-handout.md), which walks through every step. In class these are the instructor's demos; the handout is for running them on your own.

It measures one small model, **Model M**, on the STM32F407 at three levels:

- **Op classes in isolation** (`microbench.elf`): cycles per element for a MAC loop, ReLU, add, sigmoid, softmax and a transpose, all on the same 4,096-element tensor, plus the fixed cost per call.
- **The real model, op by op** (`firmware.elf`): a per-op profile of Model M in fp32 (ExecuTorch portable kernels) and int8 (the Cortex-M backend's CMSIS-NN kernels), and the same profile from ExecuTorch's own profiler (ETRecord + ETDump + Inspector) on the laptop.
- **Latency as a distribution** (`firmware.elf`): 500 timed inferences, quiet and then with background activity running (a frequent light interrupt, a rare heavy one, or DMA traffic), and at 168 or 84 MHz.

```
Model M  (python/model.py; 6,338 parameters, 387,488 MACs; 84.0% on Fashion-MNIST)

1x32x32 ─ stem: conv 3x3 s2 1→8, ReLU ─ down: conv 3x3 s2 8→16, ReLU ─┬─ res1: conv 3x3, ReLU ─ res2: conv 3x3 ─(+)─┐
                                                                        └──────────────── skip ─────────────────────┘
        ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────┘
        └─ gate: avg over 8x8 → FC 16→8, ReLU → FC 8→16 → sigmoid → x · gate ─ head: avg over 8x8 → FC 16→10 → softmax
```

## Layout

```
characterize_lab/
├── README.md                this file
├── python/
│   ├── model.py             Model M; LAYERS: MACs, elements and parameters per layer
│   ├── data.py              Fashion-MNIST (from the pruning lab)
│   ├── train.py             trains Model M -> checkpoints/model_m.pt (provided)
│   ├── quantize.py          the PT2E -> CortexMQuantizer -> CMSIS-NN pipeline (from the quantization lab)
│   ├── export_model.py      one build -> pte/, generated/ (firmware headers), pte/<build>.ops.json
│   ├── profile_table.py     board per-op profile + ops.json -> cycles/MAC, cycles/element, shares
│   ├── latency_stats.py     latency samples -> min/median/p95/p99/max, deadline misses, histogram
│   ├── response_time.py     response time under fixed-priority preemption (the iteration)
│   ├── energy_budget.py     energy per inference from datasheet currents (no power meter)
│   └── profile_host.py      ETRecord + ETDump + Inspector on the laptop
├── src/
│   ├── main.cpp             firmware.elf: load, check, per-op profile, latency samples
│   ├── microbench.c         microbench.elf: op-class loops, no ExecuTorch
│   ├── board.c/.h           clock (168 or 84 MHz), UART, DWT cycle counter
│   ├── noise.c/.h           background activity for the latency demo
│   ├── cortex_m_avgpool_fix.cpp   replaces a buggy upstream kernel (from the quantization lab)
│   ├── cortex_m_linear_fix.cpp    replaces another (see "Known upstream issues")
│   └── syscalls.c           newlib stubs
├── scripts/run.sh           export + build + flash + capture UART, one configuration
├── scripts/check_numbers.py  teacher-only: checks the documents' numbers against results/ (+ .baseline)
├── scripts/capture_all.sh   every capture in the answer key, plus tables and stats (~10 minutes)
├── cmake/fix_empty_registration.cmake
├── CMakeLists.txt / CMakePresets.json / arm-none-eabi.cmake / stm32f407.ld / startup_stm32f407.s / stm32f407.h
├── checkpoints/model_m.pt   provided
│
├── data/ pte/ generated/ results/ build/    (generated)
└── figures/                 teacher-only: generates ../diagrams/*.svg
```

## Prerequisites

Everything the quantization lab needed (its README, "Prerequisites"): the ExecuTorch venv at `~/executorch/et-env`, the `~/executorch/executorch-build/cortex-m4-cmsis` tree with the Cortex-M backend, CMSIS-NN v7.0.0 at `~/executorch/CMSIS-NN`, `arm-none-eabi-gcc` 13.x, OpenOCD, CMake, Ninja, and a 3.3 V USB-UART adapter on PA2 (`/dev/ttyUSB0`; `/dev/cu.usbserial-*` on macOS).

This lab does **not** depend on that tree's `EXECUTORCH_SELECT_OPS_LIST`: the firmware build registers the portable kernels the model needs by itself (see "Selective build" below).

### Host profiler (instructor only, for `profile_host.py`)

Students don't need this: the handout includes the saved output (Part D). The pip-installed ExecuTorch runtime is built without event tracing, so it can't write an ETDump. To run the demo live, build ExecuTorch's `executor_runner` once with tracing on, in its own directory (about 10 minutes):

```bash
source ~/executorch/et-env/bin/activate
cd ~/executorch
B=executorch-build/host-devtools
cmake -S executorch -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DEXECUTORCH_BUILD_DEVTOOLS=ON -DEXECUTORCH_ENABLE_EVENT_TRACER=ON \
  -DEXECUTORCH_BUILD_XNNPACK=OFF -DEXECUTORCH_ENABLE_LOGGING=ON \
  -Dprotobuf_BUILD_TESTS=OFF -Dprotobuf_BUILD_EXAMPLES=OFF
cmake --build $B --target executor_runner -j8
# The build writes host (x86, or arm64 on Apple silicon) flatcc libraries into the ExecuTorch source tree,
# executorch/third-party/flatcc/{lib,bin}, where the Cortex-M trees keep their
# ARM libflatccrt.a. Put the ARM one back afterwards:
rm -f executorch/third-party/flatcc/lib/libflatccrt.a
cmake --build executorch-build/cortex-m4-cmsis --target flatccrt
```

(The labs link each tree's own copy in `third-party/flatcc_ep/`, so firmware builds aren't affected either way; this keeps a later rebuild of the Cortex-M tree correct.) Don't use ExecuTorch's `examples/devtools/build_example_runner.sh`: its first step is `./install_executorch.sh --clean`, which reinstalls the Python package in your venv.

## Prep

```bash
source ~/executorch/et-env/bin/activate
cd characterize_lab
python3 python/data.py                          # Fashion-MNIST (~30 MB), if data/ is empty
python3 python/export_model.py --precision int8
cmake --preset stm32 && cmake --build --preset stm32
scripts/run.sh int8                             # about 20 s; checks the board and the UART
```

## Exercise

Every board step is one `scripts/run.sh` call. It exports the build, configures, compiles, flashes, captures the UART report into `results/<name>.txt`, and prints it without the 500 sample lines.

| Step | Command | Time |
|---|---|---|
| Op-class micro-benchmark | `scripts/run.sh microbench` | 5 s |
| Model M, int8 | `scripts/run.sh int8` | 20 s |
| Model M, fp32 | `scripts/run.sh fp32` | 60 s |
| Latency with noise | `scripts/run.sh int8 noise=tick` (or `burst`, `dma`) | 30 s |
| DMA noise, arena in CCM | `scripts/run.sh int8 noise=dma ccm=on` | 30 s |
| Half the clock | `scripts/run.sh int8 clock=84`, `scripts/run.sh fp32 clock=84` | 30 s, 2 min |

Then on the laptop (from `python/`):

```bash
python3 profile_table.py ../results/int8.txt --cycles-per-mac 3.5
python3 profile_table.py ../results/fp32.txt --cycles-per-mac 11
python3 latency_stats.py ../results/int8.txt ../results/int8-noise_*.txt --deadline-ms 12.5
python3 latency_stats.py ../results/int8-noise_burst.txt --histogram
python3 response_time.py --c 11.94 --hp 1.001:50 --deadline 12.5
python3 profile_host.py
python3 energy_budget.py --volts 3.3 --period-ms 50 \
    --a-capture ../results/int8.txt       --a-active-ma 40   --a-sleep-ma 12 \
    --b-capture ../results/int8-84mhz.txt --b-active-ma 18.8 --b-sleep-ma 6.6     # Sleep; use 0.45 for Stop
```

The currents are from ST's datasheet DS8626 Rev 12, typical, 25 °C, 3.3 V, "all peripherals disabled" rows: Run mode with the ART accelerator on, Table 20 p. 87 (168 MHz 40 mA; 84 MHz interpolated between 60 and 90 MHz, 18.8 mA); Sleep, Table 22 p. 91 (12; 6.6 interpolated); Stop with the main regulator in Run mode and Flash in Stop, Table 23 p. 92 (0.45 mA). Answer key Part G lists the caveats.

`scripts/run.sh` options: `clock=168|84`, `noise=none|tick|burst|dma`, `ccm=on`, `runs=N`. By hand, the same thing is `python3 python/export_model.py --precision int8`, then `cmake --preset stm32 -DNOISE=burst` (etc.), `cmake --build --preset stm32 --target flash`, and a serial terminal at 115200 8N1 on the UART adapter.

## What the firmware reports

```
--- Characterize lab: STM32F407VG ---
Build, clock, flash wait states, noise source, where the arena is
.pte size, planned arena, method_pool used, instruction count
Load (program+method)  : cycles for Program::load + load_method
Board matches host     : predictions on 100 test images vs the laptop's
=== Per-op profile ===   one line per instruction: "op <k> <cycles> <name>", median of 5
=== Latency ===          cold start (the first execute after loading), then
                         "# phase=quiet ..." and 500 "run,cycles" lines;
                         with a noise source, a second block "# phase=noise ..."
```

The quiet and noisy phases come from **the same binary**. Two different builds of the same code can differ by thousands of cycles per inference just from where the linker placed the code in flash (the ART accelerator's cache lines see different alignments), so comparing a quiet build with a noisy build would mix that in.

## Checking the numbers in the lecture documents

This is a teacher-only tool: `scripts/check_numbers.py` and its baseline live in `memory_exercises_private` (with the slides and answer key it checks), and the student repo's `.gitignore` excludes them. Any change to the firmware moves its cycle counts and sizes a little (the linker places code differently), so after editing anything, re-run `scripts/capture_all.sh` and then, in the development directory:

```bash
python3 scripts/check_numbers.py
```

or, in `memory_exercises_private`, pointing it at the lab in a checkout of the student repo, where `results/` was captured:

```bash
python3 scripts/check_numbers.py --lab ~/gitrepos/memory_exercises/08_characterize_and_budget/characterize_lab
```

It checks every precise number in the slides, handout, answer key and this README against `results/`, at the precision shown (scaled to k or M where the text rounds). Numbers that can't appear in `results/` (differences, ratios, predictions, datasheet values) are listed in `scripts/check_numbers.baseline` once they've been checked by hand. The script prints anything that matches nothing and isn't in the baseline (stale or new numbers), and, whenever `results/` has changed, the accepted derived numbers too, since they can go stale as well. After fixing the documents, `--write-baseline` accepts the remaining derived numbers. Captures pasted into the answer key as code blocks aren't checked: re-paste them from `results/`.

## Noise sources (`src/noise.c`)

| `noise=` | What runs | Like |
|---|---|---|
| `tick` | TIM6 interrupt at 1 kHz, 5 µs of work each | an RTOS tick, a sensor-sample interrupt |
| `burst` | TIM6 interrupt at 20 Hz, 1,000 µs of work each | processing a full sensor buffer, a radio event |
| `dma` | DMA2 memory-to-memory, SRAM to SRAM, continuously | a peripheral streaming into SRAM |

ISR work is a spin on the cycle counter, so it costs the stated time at either clock. The report counts how many noise events happened during the timed runs.

## Selective build

The firmware links ExecuTorch's prebuilt `libportable_kernels.a` (every portable kernel, compiled) but registers only the ones the exported model uses. At build time, CMake runs ExecuTorch's codegen on `generated/model.pte` (`codegen.tools.gen_oplist --model_file_path`, the same thing as the build option `EXECUTORCH_SELECT_OPS_MODEL`) and compiles the one generated registration file into the firmware. The linker then keeps only the registered kernels. Exporting a different model regenerates it on the next build. The mapping lab goes further with this.

## Known upstream issues (ExecuTorch release/1.2, Cortex-M backend)

The backend is tested upstream on Cortex-M55 simulators. Two of its kernels are wrong on a Cortex-M4, and the lab replaces both:

- `quantized_avg_pool2d` passes CMSIS-NN no scratch buffer, which the Cortex-M4 build needs: error 0x1 at run time. Fixed in `src/cortex_m_avgpool_fix.cpp` (from the quantization lab).
- `quantized_linear` loses its bias. The lowering folds the bias into a precomputed `kernel_sum` vector and passes no bias; CMSIS-NN reads `kernel_sum` only on Helium cores (M55/M85), and on the M4 starts each sum from the (null) bias. No error is reported; every int8 linear layer just runs without its bias. Fixed in `src/cortex_m_linear_fix.cpp`, which passes `kernel_sum` as the bias and 0 as the input offset (the same arithmetic). The mapping lab demonstrates the difference.

Model M is also written so that the int8 lowering maps it correctly: its averages are `adaptive_avg_pool2d` (the same function written as `x.mean(...)` fails on the board), and its residual block has no ReLU after the add (with one, the lowering produces a wrong graph). The mapping lab shows both.

## Implementation notes

- Model M's checkpoint is provided; `python3 python/train.py` reproduces it (15 epochs, about 15 minutes on a laptop CPU).
- `Method::step()` and `reset_execution()` are marked experimental in ExecuTorch 1.2 (the build warns). The per-op profile depends on them.
- `-DEXTRA_DEFINES=DEBUG_DUMP` makes the firmware print image 0's raw output and stop. It's how the upstream issues above were tracked down, by comparing truncated models with the laptop.
- `OPT_LEVEL` (default `-Os`) applies to this project's sources, the kernel registration and CMSIS-NN; the ExecuTorch libraries are prebuilt at `-Os`. `syscalls.c` is compiled with `-fno-tree-loop-distribute-patterns`: at `-O2` GCC would turn its byte-loop `memset` into a call to `memset` itself.

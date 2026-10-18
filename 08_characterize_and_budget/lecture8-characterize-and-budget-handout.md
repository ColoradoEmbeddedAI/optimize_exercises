# Characterizing and Budgeting a Model's Execution — Handout
### Embedded AI — Characterize and Budget
### Board: STM32F4DISCOVERY (STM32F407VG) — 168 MHz, 1 MB Flash, 128 KB SRAM (+64 KB CCM)

Your model fits in memory. Will it meet a deadline, every time? This handout answers that for one small model on the STM32F407:

1. **Where does the time go?** Per operator class, and per layer, against a prediction.
2. **How do you profile it?** On the board, and with ExecuTorch's own profiler on a laptop.
3. **How much does it vary?** 500 inferences at a time, quiet and with background activity.
4. **Does it meet a real-time budget?** Response time under preemption, and a filled-in budget.
5. **What does it cost in energy?** Estimated from the datasheet; there's no power meter.

The instructor runs all of this live in lecture. This handout follows the same steps in the same order, so you can redo it on your own. **Work each problem out before you run the command.** The point is to compare your reasoning with the board.

Companion project: [`characterize_lab/`](characterize_lab/). Its `README.md` has the full detail.

## 0. Setup

- The ExecuTorch environment and the `cortex-m4-cmsis` ExecuTorch tree from the quantization activity ("Prerequisites" in `characterize_lab/README.md` lists everything). Check with:
  ```bash
  source ~/executorch/et-env/bin/activate
  ls ~/executorch/executorch-build/cortex-m4-cmsis/backends/cortex_m/libcortex_m_ops_lib.a
  ```
- The 3.3 V USB-UART adapter on PA2 (USART2 TX) and GND, as in earlier activities.
- Fashion-MNIST and a first build:
  ```bash
  cd characterize_lab
  python3 python/data.py
  python3 python/export_model.py --precision int8
  cmake --preset stm32 && cmake --build --preset stm32
  ```

All commands below run from `characterize_lab/` with the environment active.

### The tool

**`scripts/run.sh <build> [options]`** exports the build, compiles, flashes, and saves the board's UART report to `results/<name>.txt`. Builds: `int8`, `fp32`, `microbench`. Options: `noise=tick|burst|dma`, `ccm=on` (activation arena in CCM RAM), `clock=84`. The report contains:

| Section | What it is |
|---|---|
| header | build, clock, flash wait states, noise source, `.pte` size, planned arena, load time |
| `Board matches host` | predictions on 100 test images vs the laptop's: a correctness check |
| `=== Per-op profile ===` | one line per kernel call: `op <index> <cycles> <name>`, median of 5 inferences, measured with `Method::step()` and the DWT cycle counter |
| `=== Latency ===` | the first run after loading, then 500 `run,cycles` samples (quiet, then with noise if the build has a noise source) |

## Part A — Meet Model M, and count its work

![Model M, every operator in its own box, grouped into five blocks: Stem (conv 3×3 stride 2, 1→8, module stem; ReLU), Downsample (conv 3×3 stride 2, 8→16, down; ReLU), Residual block (conv 16→16 res1, ReLU, conv 16→16 res2, Add with the skip connection), Squeeze-and-excitation (SE) gate (global average pool, fully connected 16→8 gate_fc1, ReLU, fully connected 8→16 gate_fc2, sigmoid, per-channel multiply), Classifier head (global average pool, fully connected 16→10 head, softmax). 6,338 parameters, 387,488 MACs.](diagrams/model_m.svg)

| Block | Operators (module name in `python/model.py`) | Output |
|---|---|---|
| Stem | conv 3×3, stride 2, 1→8 (`stem`); ReLU | 8×16×16 |
| Downsample | conv 3×3, stride 2, 8→16 (`down`); ReLU | 16×8×8 |
| Residual block | conv 3×3, 16→16 (`res1`); ReLU; conv 3×3, 16→16 (`res2`); add the block's input (skip connection) | 16×8×8 |
| Squeeze-and-excitation (SE) gate | global average pool; fully connected 16→8 (`gate_fc1`); ReLU; fully connected 8→16 (`gate_fc2`); sigmoid; multiply each channel of the residual block's output by its gate value | 16×8×8 |
| Classifier head | global average pool; fully connected 16→10 (`head`); softmax | 10 probabilities |

6,338 parameters, trained on Fashion-MNIST (84.0% test accuracy; `checkpoints/model_m.pt` is provided). The SE gate computes one weight between 0 and 1 per channel from the channel averages, and scales each channel of the residual block's output by it.

**A1.** Fill in the MACs (conv: out_H × out_W × out_C × k × k × in_C).

| Layer | Output | MACs per output | MACs | Share |
|---|---|---:|---:|---:|
| stem 3×3 s2, 1→8 | 8×16×16 | | | |
| down 3×3 s2, 8→16 | 16×8×8 | | | |
| res1 3×3, 16→16 | 16×8×8 | | | |
| res2 3×3, 16→16 | 16×8×8 | | | |
| SE gate FCs (`gate_fc1`, `gate_fc2`) + `head` FC | — | — | 416 | |
| **total** | | | | 100% |

Check with `python3 python/model.py`.

**A2.** Which ops do no MACs at all? How many are there? If runtime were proportional to MACs, what would they cost?

## Part B — Cycles per element, by operator class

```bash
scripts/run.sh microbench
```

Six plain C loops (compiled at `-O2`, not ExecuTorch's kernels) on the same 4,096-element float tensor in SRAM: a MAC loop, ReLU, add, sigmoid (`1/(1+expf(-x))`), softmax over rows of 64, and a CHW → HWC transpose.

**B1. Before running.** For one element of each loop (see `src/microbench.c`), list the instructions and add up their cycles. Cortex-M4 timings: a load is 2 cycles, or 1 right after another load; a store is 1; a float add, negate, compare or move is 1; a float multiply-add (`vfma`) is 3; a float divide is 14. Going round the loop costs 3 cycles per element (compare + taken branch). The Cortex-M4F has no instruction for `exp`, so for sigmoid and softmax write your estimate as "N + `expf`" and guess `expf`. The MAC row is worked for you.

| Loop | Loads | Stores | Arithmetic | Estimate | Measured |
|---|---|---|---|---:|---:|
| MAC | 2 | 0 | 1 multiply-add | 2 + 1 + 3 + 3 = 9 | |
| ReLU | | | | | |
| Add | | | | | |
| Sigmoid | | | | | |
| Softmax | | | | | |
| Transpose | | | | | |

**B2.** Which loop is cheapest per element? Does it surprise you? On what kind of processor would it become the most expensive?

**B3.** Roughly how many cycles does one `expf` cost?

**B4.** Part 2 of the report times one ReLU call on tensors of 1 to 4,096 elements. What's the fixed cost per call? Now find the smallest ops in Part C's fp32 profile (8 to 16 elements). How much does a kernel call through ExecuTorch cost, and what is it paying for?

## Part C — The per-op profile, and the prediction

**C1. Predict, before running anything.** The Cortex-M performance activity measured 11 cycles/MAC for a float dot product with the hardware FPU, and 3.5 for int16 with SMLAD SIMD.

| Conv | MACs | Predicted fp32 cycles (× 11) | Predicted int8 cycles (× 3.5) | Measured fp32 | Measured int8 |
|---|---:|---:|---:|---:|---:|
| stem 1→8 | | | | | |
| down 8→16 | | | | | |
| res1 16→16 | | | | | |
| res2 16→16 | | | | | |
| **whole model** | 387,488 | ___ ms | ___ ms | ___ ms | ___ ms |

Which build do you expect to be closer to its prediction?

```bash
scripts/run.sh int8
scripts/run.sh fp32                        # about 60 s
python3 python/profile_table.py results/int8.txt --cycles-per-mac 3.5
python3 python/profile_table.py results/fp32.txt --cycles-per-mac 11
```

`profile_table.py` joins the board's per-op cycles with each instruction's MACs and output size, and prints cycles/MAC, cycles/element, each op's share, totals by op class, and the ops ranked by share.

**C2.** Fill in the measured columns. Compute the miss factor (measured ÷ predicted) for each conv in each build. Explain:
- why every fp32 conv misses by more than 10×;
- why the int8 res convs land almost on the prediction;
- why the int8 stem misses by more than the other int8 convs (look at its op name in the profile, and at its MACs per output from A1).

**C3.** The fp32 profile has three `aten::permute_copy` calls, but Model M has no transpose in its code. Where do they come from? What does each cost, per element, compared with the transpose loop in Part B?

**C4.** The int8 profile has no ReLUs at all. Where did they go?

**C5. Fixed overhead.** Assume every kernel call costs about 1,400 cycles of fixed overhead. What share of the total is that in fp32 (20 calls)? In int8 (19 calls)? In an int8 model with the same MACs but 200 calls?

**C6. Amdahl.** From the int8 "By op class" table:
- If a better kernel made every MAC-heavy op 2× faster, what would the new latency be?
- If every quantize/dequantize disappeared, what would it be?
- In fp32, what's the most you could gain by optimizing everything except the convolutions?

**C7.** Compare the int8 add with the fp32 add, cycle for cycle. Which is faster, and why might an int8 add need more work than a float add?

## Part D — The same profile from ExecuTorch's own profiler (laptop, instructor demo)

You don't need to run this part. It needs a separate host build of ExecuTorch with event tracing compiled in (the pip package has it compiled out), so the instructor ran it and the output is below. The script, `python/profile_host.py`, exports fp32 Model M with an **ETRecord** (the graph), runs it 101 times in ExecuTorch's `executor_runner`, which writes an **ETDump** (one timed event per op call), and opens both in the **Inspector**.

Inspector summary, fp32 Model M on the laptop (median of 101 runs; times in µs; "call" = kernel + the runtime's dispatch):

```
 #  kernel                   kernel     call   share  graph node(s) from the ETRecord
 0  convolution.out           45.42    45.62    5.7%  aten.convolution.default
 1  relu.out                   0.28     0.41    0.1%  aten.relu.default
 2  convolution.out          157.05   157.74   19.8%  aten.convolution.default
 3  relu.out                   0.16     0.31    0.0%  aten.relu.default
 4  convolution.out          289.98   290.12   36.4%  aten.convolution.default
 5  relu.out                   0.15     0.32    0.0%  aten.relu.default
 6  convolution.out          291.53   291.96   36.6%  aten.convolution.default
 7  add.out                    1.05     1.28    0.2%  aten.add.Tensor
 8  mean.out                   1.49     1.72    0.2%  aten.mean.dim
 9  permute_copy.out           0.50     0.70    0.1%  aten.permute_copy.default, aten.addmm.default
10  addmm.out                  0.23     0.43    0.1%  aten.permute_copy.default, aten.addmm.default
11  relu.out                   0.08     0.22    0.0%  aten.relu.default
12  permute_copy.out           0.51     0.65    0.1%  aten.permute_copy.default, aten.addmm.default
13  addmm.out                  0.18     0.33    0.0%  aten.permute_copy.default, aten.addmm.default
14  sigmoid.out                0.20     0.38    0.0%  aten.sigmoid.default
15  mul.out                    1.35     1.56    0.2%  aten.mul.Tensor
16  mean.out                   1.40     1.57    0.2%  aten.mean.dim
17  permute_copy.out           0.59     0.73    0.1%  aten.permute_copy.default, aten.addmm.default
18  addmm.out                  0.18     0.31    0.0%  aten.permute_copy.default, aten.addmm.default
19  _softmax.out               0.24     0.45    0.1%  aten._softmax.default
total 796.8 us per inference (laptop, event tracing on)
```

Percentiles for the convolutions, from the full Inspector table (ms):

```
 event                         p10       p50       p90
 native_call_convolution.out   0.045027  0.045425  0.058065    (stem)
 native_call_convolution.out   0.155200  0.157051  0.211362    (down)
 native_call_convolution.out   0.281780  0.289983  0.360836    (res1)
 native_call_convolution.out   0.281500  0.291527  0.367453    (res2)
```

**D1. Before looking at the output.** The laptop runs the same `.pte` with the same portable kernels as the board's fp32 build. Which of these do you expect to carry over to the board: total time, the ranking of ops, each op's share, the run-to-run variation?

**D2.** Fill in:

| | Laptop time | Laptop share | Board cycles (Part C) | Board share |
|---|---:|---:|---:|---:|
| stem conv | | | | |
| down conv | | | | |
| res1 conv | | | | |
| res2 conv | | | | |
| everything else | | | | |
| **total** | | | | |

**D3.** How large is the p10-to-p90 spread for the down conv on the laptop? How large is the spread of the board's fp32 inference (the `min/med/max` line in `results/fp32.txt`)?

**D4.** Each Inspector event lists the graph node(s) it came from. Why does that matter for deciding what to optimize? What does the board's profile give you instead?

## Part E — Latency is a distribution

**E1. The quiet baseline.** Before running: how much will 500 identical inferences differ, as a percentage? Will the first run after loading be slower?

```bash
python3 python/latency_stats.py results/int8.txt --histogram
grep -e "Cold start" -e "Load" results/int8.txt
```

| min | median | max | spread | first run | load time |
|---:|---:|---:|---:|---:|---:|
| | | | | | |

**E2. Three kinds of background activity.** Each noise build measures 500 quiet runs, then starts the noise source and measures 500 more, **in the same binary**. (Two different builds of the same code can differ by thousands of cycles just from where the linker placed the code.)

| `noise=` | What runs |
|---|---|
| `tick` | timer interrupt at 1 kHz, 5 µs of work each |
| `burst` | timer interrupt at 20 Hz, 1,000 µs of work each |
| `dma` | DMA memory-to-memory transfer, SRAM to SRAM, continuously |

**Work it out first** (C = 11.94 ms):

| Source | Interrupts per inference | Added time per hit inference | Fraction of inferences hit | Moves the median, the tail, or both? |
|---|---:|---:|---:|---|
| tick | | | | |
| burst | | | | |
| dma | — | | | |
| dma, arena in CCM | — | | | |

```bash
scripts/run.sh int8 noise=tick
scripts/run.sh int8 noise=burst
scripts/run.sh int8 noise=dma
scripts/run.sh int8 noise=dma ccm=on
python3 python/latency_stats.py results/int8.txt results/int8-noise_*.txt --deadline-ms 12.5
python3 python/latency_stats.py results/int8-noise_burst.txt --histogram
```

**E3.** Fill in, from the `:noise` rows against the matching `:quiet` rows:

| Source | Median change (ms) | Max change (ms) | Noise events | Runs past 12.5 ms |
|---|---:|---:|---:|---:|
| tick | | | | |
| burst | | | | |
| dma | | | | |
| dma, arena in CCM | | | | |

**E4.** From the tick result, how many cycles does one tick interrupt really cost? Why is it more than 5 µs × 168 MHz?

**E5.** How did your predicted burst fraction compare with the measurement? Why would looking only at the median hide the burst completely?

**E6.** Why does the DMA slow the inference when the arena is in main SRAM, and not when it's in CCM? (The data-movement activity measured the same effect on a synthetic workload.) Why is the quiet CCM run also faster?

## Part F — Real-time budget

The requirement: **one inference every 50 ms, result within 12.5 ms.**

Response time of a lower-priority task under fixed-priority preemption:

**R = C + Σ over higher-priority tasks j of ⌈R ÷ Tⱼ⌉ × Cⱼ**, starting at R = C and iterating until R stops changing.

**F1. By hand**, then check with `python3 python/response_time.py --c <C> --hp <Cj>:<Tj> --deadline 12.5`:

| Case | C | Higher-priority task | R₀, R₁, R₂, … | R | Deadline met? |
|---|---|---|---|---:|---|
| 1 | 11.938 | 0.05 ms every 1 ms | | | |
| 2 | 11.908 | the tick: your E4 cost, every 1 ms | | | |
| 3 | 11.938 | the burst: 1.001 ms every 50 ms | | | |
| 4 | 11.938 | 0.2 ms every 1 ms | | | |

**F2.** Compare case 2 with the measured noisy median from E3, and case 3 with the measured maximum. Why does one match the median and the other the maximum?

**F3.** Case 4's control task uses 20% of the CPU. By what percentage does it lengthen the inference's response time? What does utilization alone fail to tell you?

**F4. Superloop.** Without an RTOS, `execute()` blocks the loop for the whole inference. ExecuTorch's `Method::step()` runs one instruction at a time. If the loop calls `step()` once per pass, what's the longest it can be blocked, in int8 and in fp32? (Use the profiles from Part C.)

## Part G — Energy, estimated

There's no power meter in this setup. Energy is estimated: **E = V × I × t**, with I from the datasheet.

```bash
scripts/run.sh int8 clock=84
scripts/run.sh fp32 clock=84               # about 2 minutes
```

**G1. Before running.** Will the inference take exactly twice as long at 84 MHz? (At 168 MHz Flash needs 5 wait states; at 84 MHz, 2.)

| Build | Cycles at 168 MHz | Cycles at 84 MHz | Change | Time ratio |
|---|---:|---:|---:|---:|
| int8 | | | | |
| fp32 | | | | |

**G2.** Why does halving the clock save a larger share of cycles for int8 than for fp32?

**G3.** For the running part only, write E₈₄ ÷ E₁₆₈ in terms of I_run(84) ÷ I_run(168). Below what current ratio does running slower save energy? If a fraction *a* of the 168 MHz run current doesn't depend on the clock, I_run(84) = (1 + *a*) ÷ 2 × I_run(168). How small must *a* be?

**G4.** Open ST's STM32F405/407 datasheet, **DS8626 Rev 12** (March 2026), at the "Supply current characteristics" section (p. 86). Read the conditions listed there first. Then, from the typical (TA = 25 °C) columns of the **"all peripherals disabled"** rows, fill in:

| Current (mA) | 168 MHz | 90 MHz | 60 MHz | 84 MHz (interpolate) | Table, page |
|---|---:|---:|---:|---:|---|
| Run mode, code in Flash, ART accelerator on | | | | | Table 20, p. 87 |
| Sleep mode | | | | | Table 22, p. 91 |
| Stop mode, main regulator in Run mode, Flash in Stop | | — | — | | Table 23, p. 92 |

Is the Run current close to proportional to the clock? What does that mean for your G3 break-even?

**G5.** Estimate the energy per 50 ms period for four options: 168 or 84 MHz while running, Sleep or Stop between inferences.

```bash
python3 python/energy_budget.py --volts 3.3 --period-ms 50 \
    --a-label "168 MHz" --a-capture results/int8.txt       --a-active-ma <Run 168> --a-sleep-ma <Sleep or Stop 168> \
    --b-label "84 MHz"  --b-capture results/int8-84mhz.txt --b-active-ma <Run 84>  --b-sleep-ma <Sleep or Stop 84>
```

| Between inferences | 168 MHz (µJ) | 84 MHz (µJ) |
|---|---:|---:|
| Sleep | | |
| Stop | | |

Which choice matters more, the clock or the low-power state? List three reasons the 84 MHz numbers are uncertain (look at the conditions on p. 86, note 1 under the table on p. 82 about the regulator's voltage scale, and how you got the 84 MHz values), and two things the whole estimate leaves out.

## Part H — The latency budget worksheet

Fill it in for int8 Model M with today's measurements.

| Item | Value | Source |
|---|---|---|
| Deadline / period | 12.5 ms / 50 ms | requirement |
| Execution time C: median, p99, max (N runs, conditions) | | |
| Interference from other activity | | |
| Response time R | | |
| Margin applied, and why | | |
| Utilization | | |
| Energy per inference (estimate) | | |
| **Verdict** | | |
| Evidence missing | | |

**H1.** Under which conditions does Model M meet the requirement, and under which does it fail? Name two design changes that would make it meet the requirement with the burst interrupt present.

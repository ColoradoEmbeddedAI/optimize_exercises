Requires setup 1B, 1C, 1D (setup v2)

# optimize_exercises

In-class activities for the optimization lectures. Each folder holds a
handout and, for most lectures, a companion project with its own README.
The board (STM32F4 Discovery, STM32F407VG) is used for most measurements;
some projects also run in Renode.

| Folder | Topic |
|---|---|
| `01_memtypes` | Memory types: reading a `.map` file, measuring memory speed |
| `02_membudget` | Memory budgeting for neural nets |
| `03_cortexmperf` | Cortex-M performance: FPU and SIMD |
| `04_memmovement` | Data movement: DMA overlap and bus contention |
| `05_pruning` | Pruning |
| `06_quantization` | Quantization |
| `07_knowledgedistallation` | Knowledge distillation |
| `08_characterize_and_budget` | Characterizing and budgeting a model's execution |
| `09_op_mapping_delegation` | Op mapping, delegation and footprint |

Setup parts used: 1B (ARM toolchain and Renode), 1C (ExecuTorch) and 1D
(STM32F4 Discovery board). Some projects add steps of their own, such as an
ExecuTorch build with a project's op list or with CMSIS-NN; their READMEs
list them.

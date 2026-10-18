/*
 * main.cpp — Mapping lab firmware (the characterize lab's, unchanged but for
 * this banner): where does Model M's time go, and how much
 * does it vary?
 * Embedded AI course — Characterizing and Budgeting Execution on an MCU
 * Board: STM32F4DISCOVERY (STM32F407VG)
 *
 * Runs whichever build python/export_model.py last generated into
 * generated/model_pte.h (fp32 portable kernels, or int8 CMSIS-NN) and
 * reports, in order:
 *
 *   1. setup costs: Program::load + load_method, in cycles, and the
 *      memory the program needs (.pte, planned arena, method_pool);
 *   2. a check: predictions on N_CHECK embedded test images against the
 *      laptop's predictions for the same build;
 *   3. the first execute() after loading, timed on its own (cold start);
 *   4. a per-op profile: PROFILE_RUNS inferences run one instruction at a
 *      time with Method::step(), each instruction timed; the median per
 *      instruction is printed;
 *   5. latency samples: N_WARMUP untimed runs, then N_RUNS timed runs of
 *      method.execute(), printed afterwards as "run,cycles" lines for
 *      latency statistics (the characterize lab's latency_stats.py). A build
 *      with a noise source (src/noise.c) does this twice: quiet, then with
 *      the noise running. Interrupts stay enabled throughout.
 *
 * Build options (CMake cache variables, see CMakeLists.txt):
 *   CLOCK_MHZ     168 (default) or 84
 *   NOISE         none (default), tick, burst, dma
 *   ARENA_IN_CCM  OFF (default): planned arena in main SRAM; ON: in CCM
 *   N_RUNS        timed runs (default from the export: 500 int8, 30 fp32)
 *
 * Memory placement:
 *   planned_pool  main SRAM (or CCM)  the activation arena
 *   method_pool   CCM                 ExecuTorch's per-method bookkeeping
 *   temp_pool     CCM                 kernel scratch, reset after every kernel
 *   model_pte     Flash               read in place, never copied to RAM
 */

#include <cstdint>
#include <cstring>

#include "board.h"
#include "noise.h"

#include "executorch/runtime/executor/program.h"
#include "executorch/runtime/executor/method.h"
#include "executorch/runtime/core/exec_aten/exec_aten.h"
#include "executorch/runtime/core/portable_type/tensor_impl.h"
#include "executorch/runtime/core/hierarchical_allocator.h"
#include "executorch/runtime/platform/runtime.h"
#include "executorch/extension/data_loader/buffer_data_loader.h"

#include "model_pte.h"      /* generated: model_pte[], host_predictions[], instruction_names[] */
#include "test_images.h"    /* generated: test_images[][], pixel_lut[] */

using namespace executorch::runtime;
using namespace executorch::extension;
using namespace executorch::runtime::etensor;

#define N_WARMUP      5
#define PROFILE_RUNS  5
#ifndef N_RUNS
#define N_RUNS        DEFAULT_N_RUNS     /* from model_pte.h */
#endif

/* Stops with the error on the UART. ExecuTorch error codes are in
 * executorch/runtime/core/error.h: 0x14 = OperatorMissing,
 * 0x21 = MemoryAllocationFailed, 0x12 = InvalidArgument. */
static void fail(const char *what, uint32_t err) {
    uart_puts("ERROR: ");
    uart_puts(what);
    uart_puts(" failed, error ");
    uart_put_hex(err);
    uart_puts("\r\n");
    while (1);
}

/* ---- ExecuTorch memory -------------------------------------------------- */

#define PLANNED_POOL_BYTES  (24 * 1024)     /* fp32 needs 16 KiB, int8 about 5 KiB */
#ifdef ARENA_IN_CCM
__attribute__((section(".ccmram"), aligned(16)))
#else
__attribute__((aligned(16)))
#endif
static uint8_t planned_pool[PLANNED_POOL_BYTES];

__attribute__((section(".ccmram"), aligned(16)))
static uint8_t method_pool[16 * 1024];

/* Kernel scratch: CMSIS-NN's conv kernels unpack input patches here. */
__attribute__((section(".ccmram"), aligned(16)))
static uint8_t temp_pool[8 * 1024];

__attribute__((section(".ccmram"), aligned(16)))
static float input_data[32 * 32];

/* execute() failed: run the method again one instruction at a time to
 * find out which one fails, report it, and stop. */
static void fail_execute(Method &method, Error err) {
    uart_puts("ERROR: execute failed, error ");
    uart_put_hex((uint32_t)err);
    uart_puts("\r\n");
    (void)method.reset_execution();
    for (int k = 0; k < N_INSTRUCTIONS; k++) {
        Error e = method.step();
        if (e != Error::Ok) {
            uart_puts("  at instruction ");
            uart_put_uint((uint32_t)k);
            uart_puts(": ");
            uart_puts(instruction_names[k]);
            uart_puts(", error ");
            uart_put_hex((uint32_t)e);
            uart_puts("\r\n");
            break;
        }
    }
    while (1);
}

static uint32_t samples[N_RUNS];
static uint32_t profile[N_INSTRUCTIONS][PROFILE_RUNS];

static void sort_u32(uint32_t *a, int n) {
    for (int i = 1; i < n; i++) {
        uint32_t v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = v;
    }
}

static int argmax10(const float *p) {
    int best = 0;
    for (int i = 1; i < 10; i++)
        if (p[i] > p[best]) best = i;
    return best;
}

static void load_image(int i) {
    for (int k = 0; k < 32 * 32; k++) input_data[k] = pixel_lut[test_images[i][k]];
}

static void put_ms(uint32_t cyc) {
    /* cycles -> hundredths of a millisecond, rounded */
    uart_put_fixed((uint32_t)(((uint64_t)cyc * 100000ULL + CLOCK_HZ / 2) / CLOCK_HZ));
    uart_puts(" ms");
}

int main(void) {
    board_init();
    runtime_init();

    uart_puts("\r\n--- Mapping lab: STM32F407VG ---\r\n");
    uart_puts("Build                  : ");
    uart_puts(MODEL_BUILD);
    uart_puts(" (");
    uart_puts(MODEL_DESCRIPTION);
    uart_puts(")\r\n");
    report("Clock                  : ", CLOCK_MHZ, " MHz");
    report("Flash wait states      : ", FLASH_WAIT_STATES, "");
    uart_puts("Noise                  : ");
    uart_puts(noise_description());
    uart_puts("\r\n");
#ifdef ARENA_IN_CCM
    uart_puts("Planned arena in       : CCM RAM\r\n");
#else
    uart_puts("Planned arena in       : main SRAM\r\n");
#endif

    /* ---- Load (timed) ---- */
    uint32_t t_load = cycles();
    BufferDataLoader loader(model_pte, model_pte_len);
    Result<Program> program_result = Program::load(&loader, Program::Verification::Minimal);
    if (!program_result.ok()) fail("Program::load", (uint32_t)program_result.error());
    Program program = std::move(program_result.get());

    Result<MethodMeta> meta = program.method_meta("forward");
    if (!meta.ok()) fail("method_meta", (uint32_t)meta.error());
    uint32_t planned_bytes = 0;
    for (size_t i = 0; i < meta->num_memory_planned_buffers(); i++)
        planned_bytes += (uint32_t)meta->memory_planned_buffer_size(i).get();
    if (meta->num_memory_planned_buffers() != 1 || planned_bytes > sizeof(planned_pool))
        fail("planned arena fit", planned_bytes);

    MemoryAllocator method_allocator(sizeof(method_pool), method_pool);
    MemoryAllocator temp_allocator(sizeof(temp_pool), temp_pool);
    Span<uint8_t> planned_span(planned_pool, planned_bytes);
    HierarchicalAllocator planned_allocator({&planned_span, 1});
    MemoryManager memory_manager(&method_allocator, &planned_allocator, &temp_allocator);

    Result<Method> method_result = program.load_method("forward", &memory_manager);
    if (!method_result.ok()) fail("load_method", (uint32_t)method_result.error());
    Method method = std::move(method_result.get());
    t_load = cycles() - t_load;
    uint8_t *method_pool_end = (uint8_t *)method_allocator.allocate(1, 1);

    report(".pte size (Flash)      : ", model_pte_len, " bytes");
    report("Planned arena          : ", planned_bytes, " bytes");
    report("method_pool used (CCM) : ", (uint32_t)(method_pool_end - method_pool), " bytes");
    report("Instructions           : ", N_INSTRUCTIONS, "");
    uart_puts("Load (program+method)  : ");
    uart_put_uint(t_load);
    uart_puts(" cycles\r\n");

    /* Input tensor: 1x1x32x32 float. int8 builds were exported with a
     * channels-last example, so their recorded dim order is NHWC; with one
     * channel it's the same bytes. */
    Result<TensorInfo> in_meta = meta->input_tensor_meta(0);
    if (!in_meta.ok()) fail("input_tensor_meta", (uint32_t)in_meta.error());
    static TensorImpl::SizesType    sizes[4] = {1, 1, 32, 32};
    static TensorImpl::DimOrderType dim_order[4];
    static TensorImpl::StridesType  strides[4];
    for (int d = 0; d < 4; d++) dim_order[d] = in_meta->dim_order()[d];
    TensorImpl::StridesType stride = 1;
    for (int k = 3; k >= 0; k--) {
        strides[dim_order[k]] = stride;
        stride *= sizes[dim_order[k]];
    }
    TensorImpl input_impl(ScalarType::Float, 4, sizes, input_data, dim_order, strides);
    Tensor input_tensor(&input_impl);

    /* ---- Cold start: the very first execute() after load ---- */
    load_image(0);
    if (method.set_input(EValue(input_tensor), 0) != Error::Ok) fail("set_input", 0);
    uint32_t t_cold = cycles();
    Error err = method.execute();
    t_cold = cycles() - t_cold;
    if (err != Error::Ok) fail_execute(method, err);

#ifdef DEBUG_DUMP
    /* Debugging aid: the raw output of image 0 (in memory order), then stop. */
    {
        const Tensor out = method.get_output(0).toTensor();
        const float *o = out.const_data_ptr<float>();
        float sum = 0.0f;
        for (ssize_t i = 0; i < out.numel(); i++) sum += o[i] < 0 ? -o[i] : o[i];
        uart_puts("DUMP numel ");
        uart_put_uint((uint32_t)out.numel());
        uart_puts(" first8(x1000)");
        for (int i = 0; i < 8 && i < out.numel(); i++) {
            uart_putchar(' ');
            if (o[i] < 0) uart_putchar('-');
            uart_put_uint((uint32_t)((o[i] < 0 ? -o[i] : o[i]) * 1000.0f + 0.5f));
        }
        uart_puts(" sumabs(x1000) ");
        uart_put_uint((uint32_t)(sum * 1000.0f + 0.5f));
        uart_puts("\r\n--- Done ---\r\n");
        while (1);
    }
#endif

    /* ---- Check against the laptop ---- */
    int match_host = 0;
    for (int i = 0; i < N_CHECK; i++) {
        load_image(i);
        if (method.set_input(EValue(input_tensor), 0) != Error::Ok) fail("set_input", 0);
        if ((err = method.execute()) != Error::Ok) fail("execute", (uint32_t)err);
        int p = argmax10(method.get_output(0).toTensor().const_data_ptr<float>());
        match_host += (p == host_predictions[i]);
    }
    uart_puts("Board matches host     : ");
    uart_put_uint((uint32_t)match_host);
    uart_putchar('/');
    uart_put_uint(N_CHECK);
    uart_puts(" test images\r\n");

    /* From here on the input stays at image 0. */
    load_image(0);
    if (method.set_input(EValue(input_tensor), 0) != Error::Ok) fail("set_input", 0);

    /* ---- Per-op profile (quiet) ----
     * step() runs one instruction: a kernel call, or a move/free. It adds
     * a little bookkeeping per instruction, so the profile total is a bit
     * above an execute() of the same inference. */
    for (int r = 0; r < PROFILE_RUNS; r++) {
        for (int k = 0;; k++) {
            uint32_t t0 = cycles();
            err = method.step();
            uint32_t dt = cycles() - t0;
            if (err == Error::EndOfMethod) break;
            if (err != Error::Ok) fail("step", (uint32_t)err);
            if (k < N_INSTRUCTIONS) profile[k][r] = dt;
        }
        if (method.reset_execution() != Error::Ok) fail("reset_execution", 0);
    }
    uart_puts("\r\n=== Per-op profile: Method::step(), median of ");
    uart_put_uint(PROFILE_RUNS);
    uart_puts(" runs ===\r\n");
    uint32_t total = 0;
    for (int k = 0; k < N_INSTRUCTIONS; k++) {
        sort_u32(profile[k], PROFILE_RUNS);
        uint32_t med = profile[k][PROFILE_RUNS / 2];
        total += med;
        uart_puts("op ");
        uart_put_uint_w((uint32_t)k, 2);
        uart_puts(" ");
        uart_put_uint_w(med, 10);
        uart_puts("  ");
        uart_puts(instruction_names[k]);
        uart_puts("\r\n");
    }
    uart_puts("op total ");
    uart_put_uint_w(total, 10);
    uart_puts("\r\n");

    uart_puts("\r\n=== Latency: method.execute() ===\r\n");
    uart_puts("Cold start (1st run)   : ");
    uart_put_uint(t_cold);
    uart_puts(" cycles = ");
    put_ms(t_cold);
    uart_puts("\r\n");

    /* ---- Latency samples ----
     * Phase "quiet" first. A build with a noise source then starts it and
     * repeats the measurement as phase "noise": same binary, same code
     * layout, so the only difference between the two phases is the noise.
     * (Two different builds can differ by thousands of cycles just from
     * where the linker placed the code in flash.) */
    for (int phase = 0; phase < (NOISE == NOISE_NONE ? 1 : 2); phase++) {
        if (phase == 1) noise_start();
        for (int i = 0; i < N_WARMUP; i++) (void)method.execute();
        uint32_t events0 = noise_events();
        for (int i = 0; i < N_RUNS; i++) {
            uint32_t t0 = cycles();
            err = method.execute();
            samples[i] = cycles() - t0;
            if (err != Error::Ok) fail("execute", (uint32_t)err);
        }
        uint32_t events = noise_events() - events0;

        uart_puts(phase == 0 ? "# phase=quiet" : "# phase=noise");
        uart_puts(" clock_hz=");
        uart_put_uint(CLOCK_HZ);
        uart_puts(" warmup=");
        uart_put_uint(N_WARMUP);
        uart_puts(" runs=");
        uart_put_uint(N_RUNS);
        uart_puts(" noise_events=");
        uart_put_uint(events);
        uart_puts("\r\nrun,cycles\r\n");
        for (int i = 0; i < N_RUNS; i++) {
            uart_put_uint((uint32_t)i);
            uart_putchar(',');
            uart_put_uint(samples[i]);
            uart_puts("\r\n");
        }
        sort_u32(samples, N_RUNS);
        uart_puts(phase == 0 ? "Quiet" : "Noise");
        uart_puts(" cycles min/med/max : ");
        uart_put_uint(samples[0]);
        uart_puts(" / ");
        uart_put_uint(samples[N_RUNS / 2]);
        uart_puts(" / ");
        uart_put_uint(samples[N_RUNS - 1]);
        uart_puts(" (median ");
        put_ms(samples[N_RUNS / 2]);
        uart_puts(")\r\n");
    }
    uart_puts("\r\n--- Done ---\r\n");
    while (1);
}

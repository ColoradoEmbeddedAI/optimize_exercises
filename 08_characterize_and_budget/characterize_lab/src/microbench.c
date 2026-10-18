/*
 * microbench.c — cycles per element for each operator class.
 * Embedded AI course — Characterizing and Budgeting Execution on an MCU
 * Board: STM32F4DISCOVERY (STM32F407VG)
 *
 * Part 1: the same tensor (16 x 16 x 16 = 4096 float32 elements, in main
 * SRAM) through one simple loop per operator class:
 *
 *   MAC        acc += x[i] * w[i]                  MAC-heavy
 *   ReLU       y[i] = max(x[i], 0)                 elementwise
 *   Add        y[i] = x[i] + w[i]                  elementwise (two inputs)
 *   Sigmoid    y[i] = 1 / (1 + expf(-x[i]))        transcendental
 *   Softmax    64 rows of 64: max, expf, sum, /    transcendental
 *   Transpose  CHW -> HWC copy                     data movement
 *
 * Part 2: ReLU on tensors from 16 to 4096 elements, one call at a time,
 * to show the fixed cost every call pays.
 *
 * These are teaching loops, NOT ExecuTorch's kernels: each class of loop
 * is written the plain way, compiled at -O2. The point is the shape of the
 * differences between classes. The per-op profile of the real model
 * (firmware.elf) shows what the real kernels cost.
 *
 * Interrupts are off while timing; each benchmark runs once untimed first.
 */
#include <math.h>
#include <stdint.h>

#include "board.h"

#define C_DIM 16u
#define H_DIM 16u
#define W_DIM 16u
#define N_ELEM (C_DIM * H_DIM * W_DIM)      /* 4096 */
#define ROW_LEN 64u
#define N_ROWS (N_ELEM / ROW_LEN)
#define REPS 20u

static float x_buf[N_ELEM];
static float w_buf[N_ELEM];
static float y_buf[N_ELEM];
static volatile float sink;

/* Tells the compiler memory may have changed, so it can't hoist work out
 * of the repetition loop or delete stores nobody reads. Unlike volatile
 * arrays, it still lets the loop body be optimized normally. */
#define BARRIER() __asm volatile ("" ::: "memory")

static void k_mac(uint32_t n) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; i++) acc += x_buf[i] * w_buf[i];
    sink = acc;
}

static void k_relu(uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        float v = x_buf[i];
        y_buf[i] = v > 0.0f ? v : 0.0f;
    }
}

static void k_add(uint32_t n) {
    for (uint32_t i = 0; i < n; i++) y_buf[i] = x_buf[i] + w_buf[i];
}

static void k_sigmoid(uint32_t n) {
    for (uint32_t i = 0; i < n; i++) y_buf[i] = 1.0f / (1.0f + expf(-x_buf[i]));
}

static void k_softmax(uint32_t n) {
    for (uint32_t base = 0; base < n; base += ROW_LEN) {
        float m = x_buf[base];
        for (uint32_t j = 1; j < ROW_LEN; j++)
            if (x_buf[base + j] > m) m = x_buf[base + j];
        float sum = 0.0f;
        for (uint32_t j = 0; j < ROW_LEN; j++) {
            float e = expf(x_buf[base + j] - m);
            y_buf[base + j] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (uint32_t j = 0; j < ROW_LEN; j++) y_buf[base + j] *= inv;
    }
}

static void k_transpose(uint32_t n) {
    (void)n;
    for (uint32_t c = 0; c < C_DIM; c++)
        for (uint32_t h = 0; h < H_DIM; h++)
            for (uint32_t w = 0; w < W_DIM; w++)
                y_buf[(h * W_DIM + w) * C_DIM + c] = x_buf[(c * H_DIM + h) * W_DIM + w];
}

/* Runs k(n) `reps` times and returns cycles per call. The function call
 * goes through a pointer so it isn't inlined: every call pays the same
 * call-and-loop-setup cost, like a kernel dispatch. */
static uint32_t time_calls(void (*k)(uint32_t), uint32_t n, uint32_t reps) {
    k(n);                                   /* untimed warm-up */
    BARRIER();
    irq_disable();
    uint32_t t0 = cycles();
    for (uint32_t r = 0; r < reps; r++) {
        k(n);
        BARRIER();
    }
    uint32_t dt = cycles() - t0;
    irq_enable();
    return dt / reps;
}

static void row(const char *name, const char *cls, uint32_t per_call, uint32_t n) {
    uart_puts(name);
    uart_puts(cls);
    uart_put_uint_w(per_call, 9);
    uart_puts("   ");
    /* cycles per element, 2 decimals */
    uart_put_uint_w((per_call * 100U / n) / 100U, 4);
    uart_putchar('.');
    uint32_t frac = (per_call * 100U / n) % 100U;
    uart_putchar((char)('0' + frac / 10U));
    uart_putchar((char)('0' + frac % 10U));
    uart_puts("\r\n");
}

int main(void) {
    board_init();

    for (uint32_t i = 0; i < N_ELEM; i++) {
        /* varied values in [-2, 2], half of them negative */
        x_buf[i] = (float)((int32_t)(i % 17) - 8) * 0.25f;
        w_buf[i] = 0.5f + (float)(i % 5) * 0.1f;
    }

    uart_puts("\r\n--- Op-class micro-benchmark: STM32F407VG ---\r\n");
    report("Clock                  : ", CLOCK_MHZ, " MHz");
    report("Flash wait states      : ", FLASH_WAIT_STATES, "");

    uart_puts("\r\n=== Part 1: one call on 4096 float32 elements (16x16x16), mean of ");
    uart_put_uint(REPS);
    uart_puts(" calls ===\r\n");
    uart_puts("op          class              cycles   cycles/elem\r\n");
    row("MAC         ", "MAC-heavy      ", time_calls(k_mac, N_ELEM, REPS), N_ELEM);
    row("ReLU        ", "elementwise    ", time_calls(k_relu, N_ELEM, REPS), N_ELEM);
    row("Add         ", "elementwise    ", time_calls(k_add, N_ELEM, REPS), N_ELEM);
    row("Sigmoid     ", "transcendental ", time_calls(k_sigmoid, N_ELEM, REPS), N_ELEM);
    row("Softmax     ", "transcendental ", time_calls(k_softmax, N_ELEM, REPS), N_ELEM);
    row("Transpose   ", "data movement  ", time_calls(k_transpose, N_ELEM, REPS), N_ELEM);

    uart_puts("\r\n=== Part 2: ReLU, one call per tensor, by tensor size ===\r\n");
    uart_puts("elements             cycles/call  cycles/elem\r\n");
    static const uint32_t sizes[] = {1, 4, 16, 64, 256, 1024, 4096};
    for (unsigned s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        uint32_t n = sizes[s];
        uart_put_uint_w(n, 8);
        uart_puts("             ");
        row("", "", time_calls(k_relu, n, 4096U / n < 20U ? 20U : 4096U / n), n);
    }

    uart_puts("\r\n--- Done ---\r\n");
    while (1);
}

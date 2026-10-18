/*
 * board.h — clock, UART, and cycle counter for the characterize lab.
 * Shared by the inference firmware (main.cpp) and the op-class
 * micro-benchmark (microbench.c).
 *
 * CLOCK_MHZ selects the core clock at build time: 168 (default) or 84.
 * Both keep PCLK1 at 42 MHz, so the UART divisor and TIM6's 84 MHz input
 * clock are the same in both.
 */
#ifndef BOARD_H
#define BOARD_H

#include <stdint.h>
#include "stm32f407.h"

#ifndef CLOCK_MHZ
#define CLOCK_MHZ 168
#endif
#if CLOCK_MHZ != 168 && CLOCK_MHZ != 84
#error "CLOCK_MHZ must be 168 or 84"
#endif
#define CLOCK_HZ ((uint32_t)CLOCK_MHZ * 1000000UL)

/* Flash wait states for 2.7-3.6 V (RM0090 Table 10): one per 30 MHz. */
#if CLOCK_MHZ == 168
#define FLASH_WAIT_STATES 5
#else
#define FLASH_WAIT_STATES 2
#endif

#ifdef __cplusplus
extern "C" {
#endif

void board_init(void);          /* clock, UART (PA2, 115200 8N1), DWT */

static inline uint32_t cycles(void) { return DWT->CYCCNT; }

static inline void irq_disable(void) { __asm volatile ("cpsid i" ::: "memory"); }
static inline void irq_enable(void)  { __asm volatile ("cpsie i" ::: "memory"); }

void uart_putchar(char c);
void uart_puts(const char *s);
void uart_put_uint(uint32_t v);
void uart_put_uint_w(uint32_t v, int width);   /* right-aligned */
void uart_put_hex(uint32_t v);
void uart_put_fixed(uint32_t value_x100);      /* 12345 -> "123.45" */
void report(const char *label, uint32_t v, const char *unit);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_H */

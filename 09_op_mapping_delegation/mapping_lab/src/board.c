/*
 * board.c — clock, UART, and cycle counter. The 168 MHz path is the
 * course's usual clock tree (pruning and quantization labs); the 84 MHz
 * path is new, for the energy demo's "run slower" option.
 */
#include "board.h"

static void clock_init(void) {
    /* 1. Enable HSE (8 MHz crystal) and wait for it to be stable. */
    RCC->CR |= RCC_CR_HSEON;
    while (!(RCC->CR & RCC_CR_HSERDY));

    /* 2. Flash wait states for the target clock, plus the ART
     * Accelerator's prefetch and instruction/data caches. Set before
     * raising the clock. */
    FLASH->ACR = FLASH_ACR_LATENCY(FLASH_WAIT_STATES)
               | FLASH_ACR_PRFTEN | FLASH_ACR_ICEN | FLASH_ACR_DCEN;

    /* 3. Main PLL: HSE /8 = 1 MHz, x336 = 336 MHz VCO, then
     *    /2 -> 168 MHz (PLLP field 0) or /4 -> 84 MHz (PLLP field 1). */
    RCC->PLLCFGR = (8U)                                   /* PLLM */
                 | (336U << 6)                            /* PLLN */
                 | ((CLOCK_MHZ == 168 ? 0U : 1U) << 16)   /* PLLP */
                 | (7U << 24)                             /* PLLQ (unused) */
                 | RCC_PLLCFGR_PLLSRC_HSE;
    RCC->CR |= RCC_CR_PLLON;
    while (!(RCC->CR & RCC_CR_PLLRDY));

    /* 4. Bus prescalers keep PCLK1 at 42 MHz either way:
     *    168: APB1 /4 = 42, APB2 /2 = 84.   84: APB1 /2 = 42, APB2 /1 = 84. */
#if CLOCK_MHZ == 168
    RCC->CFGR = RCC_CFGR_PPRE1_DIV4 | RCC_CFGR_PPRE2_DIV2 | RCC_CFGR_SW_PLL;
#else
    RCC->CFGR = RCC_CFGR_PPRE1_DIV2 | RCC_CFGR_PPRE2_DIV1 | RCC_CFGR_SW_PLL;
#endif
    while ((RCC->CFGR & RCC_CFGR_SWS_MASK) != RCC_CFGR_SWS_PLL);
}

static void uart_init(void) {
    /* USART2 TX on PA2 (AF7), 115200 8N1 from PCLK1 = 42 MHz:
     * 42e6 / (16 * 115200) = 22.786 -> mantissa 22, fraction 13 -> 0x16D. */
    RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN;
    GPIOA->MODER  &= ~(0x3U << (2 * 2));
    GPIOA->MODER  |=  (GPIO_MODER_AF << (2 * 2));
    GPIOA->AFR[0] &= ~(0xFU << (2 * 4));
    GPIOA->AFR[0] |=  (7U << (2 * 4));
    RCC_APB1ENR |= RCC_APB1ENR_USART2EN;
    USART2->BRR = 0x16DU;
    USART2->CR1 = USART_CR1_UE | USART_CR1_TE;
}

static void dwt_init(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA;
    DWT->CYCCNT = 0;
    DWT->CTRL  |= DWT_CTRL_CYCCNTENA;
}

void board_init(void) {
    clock_init();
    uart_init();
    dwt_init();
}

void uart_putchar(char c) {
    while (!(USART2->SR & USART_SR_TXE));
    USART2->DR = (uint8_t)c;
}

void uart_puts(const char *s) {
    while (*s) uart_putchar(*s++);
    while (!(USART2->SR & USART_SR_TC));
}

void uart_put_uint(uint32_t v) {
    char tmp[10];
    int n = 0;
    if (v == 0) {
        uart_putchar('0');
        return;
    }
    while (v) {
        tmp[n++] = (char)('0' + (v % 10U));
        v /= 10U;
    }
    while (n) uart_putchar(tmp[--n]);
}

void uart_put_uint_w(uint32_t v, int width) {
    int digits = 1;
    for (uint32_t t = v; t >= 10U; t /= 10U) digits++;
    while (width-- > digits) uart_putchar(' ');
    uart_put_uint(v);
}

void uart_put_hex(uint32_t v) {
    uart_puts("0x");
    for (int i = 28; i >= 0; i -= 4) uart_putchar("0123456789abcdef"[(v >> i) & 0xFU]);
}

void uart_put_fixed(uint32_t value_x100) {
    uart_put_uint(value_x100 / 100U);
    uart_putchar('.');
    uart_putchar((char)('0' + (value_x100 / 10U) % 10U));
    uart_putchar((char)('0' + value_x100 % 10U));
}

void report(const char *label, uint32_t v, const char *unit) {
    uart_puts(label);
    uart_put_uint(v);
    uart_puts(unit);
    uart_puts("\r\n");
}

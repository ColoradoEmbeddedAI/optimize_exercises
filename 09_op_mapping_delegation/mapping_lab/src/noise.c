/*
 * noise.c — background system activity for the latency-distribution demo.
 *
 * Select one at build time with -DNOISE=<n> (CMake: -DNOISE=tick|burst|dma):
 *
 *   NOISE_NONE   nothing running but the inference (the quiet baseline)
 *   NOISE_TICK   a frequent, light interrupt: TIM6 at TICK_HZ, each ISR
 *                busy for TICK_WORK_US. Like a 1 kHz RTOS tick or a
 *                sensor-sample interrupt.
 *   NOISE_BURST  a rare, heavy interrupt: TIM6 at BURST_HZ, each ISR busy
 *                for BURST_WORK_US. Like processing a full sensor buffer
 *                or a radio stack event.
 *   NOISE_DMA    a DMA memory-to-memory transfer running continuously in
 *                main SRAM, restarted from its transfer-complete interrupt.
 *                It contends with the CPU for SRAM on the bus matrix (the
 *                data-movement lecture's bus contention).
 *
 * ISR "work" is a spin on the cycle counter, so it costs exactly the stated
 * time at either clock. noise_events() returns how many ISRs ran, so the
 * real interrupt rate can be checked against the requested one.
 */
#include "board.h"
#include "noise.h"

#define TICK_HZ        1000U
#define TICK_WORK_US   5U
#define BURST_HZ       20U
#define BURST_WORK_US  1000U

static volatile uint32_t events;

uint32_t noise_events(void) { return events; }

static void spin_us(uint32_t us) {
    uint32_t n = us * CLOCK_MHZ;
    uint32_t t0 = cycles();
    while (cycles() - t0 < n) { }
}

#if NOISE == NOISE_TICK || NOISE == NOISE_BURST

#if NOISE == NOISE_TICK
#define TIMER_HZ  TICK_HZ
#define WORK_US   TICK_WORK_US
#else
#define TIMER_HZ  BURST_HZ
#define WORK_US   BURST_WORK_US
#endif

void TIM6_DAC_IRQHandler(void) {
    TIM6->SR = 0;               /* clear UIF */
    spin_us(WORK_US);
    events++;
}

void noise_start(void) {
    /* TIM6 counts at 84 MHz / 8400 = 10 kHz; it overflows every
     * 10000 / TIMER_HZ ticks. */
    RCC_APB1ENR |= RCC_APB1ENR_TIM6EN;
    (void)RCC_APB1ENR;
    TIM6->PSC = 8400U - 1U;
    TIM6->ARR = 10000U / TIMER_HZ - 1U;
    TIM6->EGR = TIM_EGR_UG;     /* load PSC/ARR now */
    TIM6->SR = 0;
    TIM6->DIER = TIM_DIER_UIE;
    nvic_enable(TIM6_DAC_IRQn, 1);
    TIM6->CR1 = TIM_CR1_CEN;
}

const char *noise_description(void) {
#if NOISE == NOISE_TICK
    return "tick: TIM6 interrupt at 1000 Hz, 5 us of work each";
#else
    return "burst: TIM6 interrupt at 20 Hz, 1000 us of work each";
#endif
}

#elif NOISE == NOISE_DMA

/* One source word and one destination word in main SRAM, neither address
 * incrementing: each DMA beat is one SRAM read plus one SRAM write, the
 * most bus traffic per transfer with no buffers to size. 65535 beats per
 * transfer, so the restart interrupt is rare. */
static volatile uint32_t dma_src = 0xA5A5A5A5U;
static volatile uint32_t dma_dst;

static void dma_kick(void) {
    DMA_Stream_t *s = &DMA2->STREAM[0];
    DMA2->LIFCR = DMA_LIFCR_CFEIF0 | DMA_LIFCR_CDMEIF0 | DMA_LIFCR_CTEIF0
                | DMA_LIFCR_CHTIF0 | DMA_LIFCR_CTCIF0;
    s->NDTR = 65535U;
    s->CR |= DMA_SxCR_EN;
}

void DMA2_Stream0_IRQHandler(void) {
    if (DMA2->LISR & DMA_LISR_TCIF0) {
        events++;
        dma_kick();
    }
}

void noise_start(void) {
    RCC->AHB1ENR |= RCC_AHB1ENR_DMA2EN;
    (void)RCC->AHB1ENR;
    DMA_Stream_t *s = &DMA2->STREAM[0];
    s->CR = 0;
    while (s->CR & DMA_SxCR_EN) { }
    s->PAR  = (uint32_t)&dma_src;
    s->M0AR = (uint32_t)&dma_dst;
    s->FCR  = DMA_SxFCR_DMDIS | DMA_SxFCR_FTH_FULL;   /* M2M needs the FIFO */
    s->CR   = DMA_SxCR_DIR_M2M | DMA_SxCR_PSIZE_WORD | DMA_SxCR_MSIZE_WORD
            | DMA_SxCR_PL_HIGH | DMA_SxCR_TCIE;
    nvic_enable(DMA2_Stream0_IRQn, 1);
    dma_kick();
}

const char *noise_description(void) {
    return "dma: DMA2 memory-to-memory, SRAM to SRAM, running continuously";
}

#else

void noise_start(void) { }
const char *noise_description(void) { return "none"; }

#endif

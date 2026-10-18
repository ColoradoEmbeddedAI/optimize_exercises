/* noise.h — background activity for the latency demo; see noise.c. */
#ifndef NOISE_H
#define NOISE_H

#include <stdint.h>

#define NOISE_NONE   0
#define NOISE_TICK   1
#define NOISE_BURST  2
#define NOISE_DMA    3

#ifndef NOISE
#define NOISE NOISE_NONE
#endif

#ifdef __cplusplus
extern "C" {
#endif

void noise_start(void);
uint32_t noise_events(void);
const char *noise_description(void);

#ifdef __cplusplus
}
#endif

#endif /* NOISE_H */

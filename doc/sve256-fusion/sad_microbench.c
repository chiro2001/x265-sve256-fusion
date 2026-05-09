#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

extern int x265_pixel_sad_8x8_neon(const uint8_t* fenc, intptr_t fencStride,
                                     const uint8_t* fref, intptr_t refStride);
extern int x265_pixel_sad_16x8_x2_neon(const uint8_t* fenc, intptr_t fencStride,
                                        const uint8_t* fref0, const uint8_t* fref1,
                                        intptr_t refStride, int* results);

static uint32_t xorshift32(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return *state = x;
}

static inline double get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e9 + ts.tv_nsec;
}

#define STRIDE  1920
#define N_ITER  2000000

int main(void) {
    const int buf_height = 8, buf_width = 16;
    const size_t row_size = STRIDE, buf_bytes = row_size * buf_height;

    uint8_t* fenc_buf  = aligned_alloc(64, buf_bytes);
    uint8_t* fref0_buf = aligned_alloc(64, buf_bytes);
    uint8_t* fref1_buf = aligned_alloc(64, buf_bytes);

    uint32_t rng = 42;
    for (int y = 0; y < buf_height; y++)
        for (int x = 0; x < buf_width; x++) {
            fenc_buf[y*row_size+x]  = xorshift32(&rng) & 0xFF;
            fref0_buf[y*row_size+x] = xorshift32(&rng) & 0xFF;
            fref1_buf[y*row_size+x] = xorshift32(&rng) & 0xFF;
        }

    printf("=== SAD Dual-Block Microbenchmark ===\n");
    printf("2x 8x8 vs 1x 16x8  Stride=%d  Iterations=%d\n\n", STRIDE, N_ITER);

    /* warmup */
    volatile int w = 0;
    for (int i = 0; i < 100; i++) {
        w += x265_pixel_sad_8x8_neon(fenc_buf, row_size, fref0_buf, row_size);
        w += x265_pixel_sad_8x8_neon(fenc_buf+8, row_size, fref1_buf, row_size);
    }

    /* Method A: two 8x8 SADs */
    int sadA_left, sadA_right;
    double tA0 = get_time_ns();
    for (int i = 0; i < N_ITER; i++) {
        sadA_left  = x265_pixel_sad_8x8_neon(fenc_buf, row_size, fref0_buf, row_size);
        sadA_right = x265_pixel_sad_8x8_neon(fenc_buf+8, row_size, fref1_buf, row_size);
    }
    double tA1 = get_time_ns();

    /* Method B: one dual 16x8 SAD */
    int sadB[2], ret;
    double tB0 = get_time_ns();
    for (int i = 0; i < N_ITER; i++) {
        ret = x265_pixel_sad_16x8_x2_neon(fenc_buf, row_size,
                                           fref0_buf, fref1_buf, row_size, sadB);
    }
    double tB1 = get_time_ns();

    double nsA = (tA1-tA0) / (2.0*N_ITER);
    double nsB = (tB1-tB0) / (2.0*N_ITER);
    double spd = nsA / nsB;

    int ok = (sadA_left==sadB[0]) && (sadA_right==sadB[1]) && (ret==1);

    printf("  2x8x8 SAD:  %8.2f ns/8x8_block  (baseline)\n", nsA);
    printf("  1x16x8 SAD: %8.2f ns/8x8_block  (fused)\n", nsB);
    printf("  Speedup:    %5.2fx\n", spd);
    printf("  Match:      %s (L:%d vs %d, R:%d vs %d)\n",
           ok?"YES":"NO", sadA_left, sadB[0], sadA_right, sadB[1]);

    free(fenc_buf); free(fref0_buf); free(fref1_buf);
    return ok ? 0 : 1;
}

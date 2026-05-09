# Phase 3: Bottom-Up Fusion Feasibility Analysis

## Executive Summary

This report analyzes every 8×8 (and sub-8×8) SIMD kernel in x265 from the bottom-up perspective, assessing whether 2+ blocks can be logically fused for wider SVE256 vector utilization on aarch64. The analysis covers: individual kernel fusion feasibility, kernel-chain fusion (eliminating intermediate memory), and multi-block fusion strategies.

**Key result**: 25 kernel fusion candidates identified across 5 priority tiers. The highest-value and technically simplest candidates are dual-block SAD, dual-block SATD/SA8D, and fused residual→distortion chains.

---

## 1. Classification Framework

### Fusion Categories

| Category | Description | SVE256 Benefit |
|----------|-------------|---------------|
| **Type A: Multi-Block** | Process 2+ independent 8×8 blocks simultaneously using wider vectors | 2× SIMD width, 2× throughput |
| **Type B: Single-Block Wider** | Within one 8×8 block, process 2 rows at once using 256-bit registers | 2× SIMD width for row operations |
| **Type C: Kernel Chain** | Eliminate intermediate memory by fusing source→sink kernels | ~2× memory traffic reduction |
| **Type D: Mode Multi-Compute** | Compute multiple modes/predictions in parallel (intra mode search) | N× throughput for mode search |
| **Type E: VL-Adaptive Rewrite** | Rewrite existing NEON/128-bit code as native SVE VL-aware | Automatic scaling to SVE256/512 |

### Feasibility Ratings

| Rating | Meaning |
|--------|---------|
| ✅✅ TRIVIAL | Pure data-level parallelism, zero cross-lane deps |
| ✅ PRACTICAL | Independent blocks, minor restructuring needed |
| ⚠️ RESTRICTED | Can fuse but with limitations (e.g., same mode only) |
| ❌ NOT FEASIBLE | Algorithmic dependencies prevent useful fusion |

---

## 2. Per-Kernel Fusion Analysis

### 2.1 SAD Family (Motion Estimation — HOTTEST PATH)

#### 2.1a SAD 8×8 (sad-a.S: SAD_START_8 + SAD_8 macro)

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit loads (`ld1 {v0.8b}` = 8 bytes), 128-bit accumulator (`v16.8h`) |
| **SVE256 Waste** | 75% on loads, 50% on accumulator |
| **Cross-lane Deps** | NONE — each pixel diff is independent |
| **Fusion Category** | Type A (Multi-Block) |
| **Feasibility** | ✅✅ TRIVIAL |

**Dual-block approach**: Replace `ld1 {v0.8b}` (8 bytes) with `ld1 {v0.16b}` (16 bytes) — loads two adjacent 8-pixel rows from two 8×8 blocks. Use two accumulators (`v16.8h` for block A, `v17.8h` for block B). Separate final uaddlv reductions.

**SVE256 native approach**: `ld1b {z0.h}, p0/z, [x0]` with p0=true(16) loads 16 bytes, widening to 16 × uint16_t. `uabd z2.h, p0/m, z0.h, z1.h` computes 16 absolute differences. Use two separate z-register accumulators.

**Integration**: Called from `motionEstimate()` via `COST_MV` macro. Would need a fusion-aware caller that provides two adjacent blocks' data.

#### 2.1b SAD_x3/x4 8×8 (sad-a.S: SAD_X_START_8)

| Property | Value |
|----------|-------|
| **Current Width** | Same as SAD, but with 3 or 4 reference accumulators |
| **Cross-lane Deps** | NONE — each SAD independent |
| **Fusion Category** | Type A (Multi-Block) × Type D (Multi-Ref) combined |
| **Feasibility** | ✅✅ TRIVIAL |

**Key insight**: The existing `sad_x3`/`sad_x4` already proves multi-SAD computation works. Extending to dual-block is additive: 2 blocks × 3 refs = 6 SAD values computed simultaneously.

**SVE256 mapping**: With 16-wide pixels per row (2 blocks), and 3 refs, each row pair produces 48 accumulated values. With 32 z-registers and 256-bit vectors, this fits comfortably. Each ref gets 2 accumulators (one per block).

#### 2.1c SATD 4×4 and SATD 8×8 (pixel-prim.cpp: pixel_satd_8x8_neon)

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit (`int16x8_t` per row) |
| **Structure** | 8×8 SATD = 4 independent 4×4 Hadamard transforms |
| **Cross-lane Deps** | Within each 4×4: rows interact vertically, columns via transpose |
| **Fusion Category** | Type A (Multi-Block) |
| **Feasibility** | ✅ PRACTICAL |

**Dual-block approach**: The 8×8 SATD decomposes to 4 × 4×4 Hadamards. Each 4×4 sub-block is independent. Two 8×8 blocks = 8 × 4×4 Hadamards, all independent. Load 16 pixels per row (2 blocks), split into two `int16x8_t` vectors, call `hadamard_4x4_quad` for each half independently.

**SVE256 native approach**: The vertical Hadamard (sumsubq_s16) and horizontal Hadamard (transpose + sumsubq) operate on pairs/triples of vectors. With VL=256, the butterfly operations span 16 elements — but transpose mixes all lanes. Needs sub-128-bit grouping using predicated operations or separate 128-bit halves.

#### 2.1d SA8D 8×8 (pixel-prim.cpp: pixel_sa8d_8x8_neon)

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit (`int16x8_t` per row) |
| **Structure** | Full 8×8 Hadamard transform (all 8 rows/cols interact) |
| **Cross-lane Deps** | YES — hadamard_8_v crosses rows 0-3 with rows 4-7 |
| **Fusion Category** | Type A (Multi-Block) |
| **Feasibility** | ✅ PRACTICAL (explicit dual-call) |

**Critical finding**: The 8×8 Hadamard is NOT decomposable within a single block. Rows 0-3 and rows 4-7 are cross-butterflied. However, TWO INDEPENDENT 8×8 blocks have zero cross-dependency. The fusion is: load both blocks' data, separate into two `int16x8_t[8]` arrays, call existing `hadamard_8x8` twice.

**SVE256 native approach would need**: Custom transpose that operates within 128-bit halves of a 256-bit register, using `svtrn1`/`svtrn2` with masking. More complex but eliminates redundant loads.

#### 2.1e Sub-pel Interpolation (luma_hpp/vpp/hvpp)

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit (`uint8x8_t`) for hpp, 128-bit for intermediates |
| **SVE256 Waste** | 50%-75% |
| **Cross-lane Deps** | None for hpp; sliding window for vpp/hvpp |
| **Fusion Category** | Type A or Type C |
| **Feasibility** | ✅ PRACTICAL |

**hpp dual-block**: Horizontal filter is row-independent. Load 16 pixels per row (spanning 2 blocks), filter with duplicate coefficients → produce 2 `uint8x8_t` outputs. Trivially parallelizable.

**vpp dual-block**: Vertical filter uses 7-row sliding window per 8-column group. Process 16 columns at once (2 blocks side-by-side) with 11-line sliding window. Wider loads, same filter pattern. Feasible but requires rewriting the sliding window for wider columns.

**hvpp dual-block**: Combination of above. Feasible but most code to rewrite.

---

### 2.2 DCT / Transform Family

#### 2.2a dct4 (4×4 DCT)

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit loads, 128-bit arithmetic |
| **Structure** | 4-point butterfly on 4 rows, then 4 columns |
| **Cross-lane Deps** | Within 4×4 block: full butterfly across all 4 elements |
| **Fusion Category** | Type A (Multi-Block) |
| **Feasibility** | ✅✅ TRIVIAL |

**Why trivial**: Each 4-point DCT uses only 4 int16 values per row = 64 bits. SVE256 holds 16 int16 values = 4 full rows from 2 independent 4×4 blocks. With 256-bit vectors, the butterfly (add/sub) operates on 4 elements from each block independently.

**Implementation**: Interleave 2 blocks' data into VL-256 vectors. The 4-point butterfly uses the same coefficients (g_t4: 64, 83, 36) for both blocks — just broadcast them wider.

#### 2.2b dct8 (8×8 DCT) — SVE Bridge Version

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit via NEON-SVE bridge |
| **Structure** | Two-pass 8×8 DCT using `x265_sdotq_s16` for odd coefficients |
| **Cross-lane Deps** | Full 8×8 butterfly (EE, EO, O decomposition) |
| **Fusion Category** | Type A or Type E |
| **Feasibility** | ✅ PRACTICAL |

**Bridge limitation**: The current SVE `dct8_sve` uses NEON types via the bridge — the high part of SVE vectors is explicitly "don't care." The SVE2 `svdot` instruction is used but data stays in 128-bit NEON registers. **Zero SVE256 benefit.**

**Native SVE256 rewrite**: Replace `int16x8_t` with `svint16_t`, use `svcntw()` for VL detection. The `x265_sdotq_s16` calls become `svdot_s32` on 16-element vectors. The butterfly operates on 16-wide vectors instead of 8-wide. This doubles throughput for a single 8×8 block (2 rows processed per vector op) or handles 2 blocks at once.

**Dual-block approach**: The wrapper `dct8_sve(src, dst, stride)` could be extended to `dct8x2_sve(srcA, srcB, dstA, dstB, stride)` that processes both blocks' data interleaved.

#### 2.2c idct4 / idct8

| Property | Value |
|----------|-------|
| **Current Width** | Same as dct4/dct8 (NEON only, no SVE for idct) |
| **Fusion Category** | Type A, Type E |
| **Feasibility** | ✅ PRACTICAL |

**Status**: No SVE/SVE2 inverse DCT exists. A native SVE256 idct4/8 would be the first implementation, and multi-block fusion can be designed in from the start.

---

### 2.3 Intra Prediction Family

#### 2.3a DC Prediction 8×8

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit accumulation, 64-bit fill |
| **Operation** | Compute average of reference pixels, fill block with constant |
| **Fusion Category** | Type A or Type C + D |
| **Feasibility** | ✅✅ TRIVIAL |

**Dual-block**: Two adjacent 8×8 blocks each need their own DC value computed from their respective reference pixels. The computation is independent. Fill: 16 pixels per `svst1` (2 rows × 8 pixels, or 1 row of 2 blocks).

**Kernel chain fusion (Type C)**: In `estIntraPredQT()`, DC prediction writes to a buffer, then `sa8d()` reads it. Fuse: compute DC value, inline the diff computation against fenc, feed into SA8D Hadamard directly. Eliminates 64-byte pred buffer write+read.

#### 2.3b Planar Prediction 8×8

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit (`uint8x8_t` / d-registers) in assembly |
| **Operation** | Element-wise weighted sum of 4 reference values |
| **Fusion Category** | Type A — MOST FUSION-FRIENDLY |
| **Feasibility** | ✅✅ EXCELLENT |

**Why excellent**: Planar prediction is pure element-wise computation: `dst[y][x] = f(left[y], above[x], topRight, bottomLeft)`. No cross-pixel dependencies within a row. The assembly (intrapred.S) uses only d-registers (64 bits) and ~50 instructions for a full 8×8 block.

**SVE256 dual-block**: Load 16 reference pixels (8 from each block's `above[]` array), load `left[y]` for both blocks, broadcast `topRight` and `bottomLeft` for each block. Compute 16 output pixels per row as weighted sums. Each 256-bit vector holds one row from both blocks.

**Fused chain**: Planar pred → sa8d fusion eliminates 64-byte pred buffer. For each row: compute planar output → load fenc row → compute diff → feed into Hadamard.

#### 2.3c Angular Prediction 8×8

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit (`uint8x8_t`) |
| **Operation** | Reference-pixel interpolation with per-pixel offset |
| **Fusion Category** | Type A (limited), Type D |
| **Feasibility** | ⚠️ RESTRICTED |

**Limitation**: Angular prediction uses mode-specific reference projections. Each block at a different position has different reference arrays. Two blocks can only be fused if they use the **same angular mode** and their reference arrays are arranged contiguously.

**Mode-level fusion (Type D)**: The 35-mode search loop in `estIntraPredQT()` tests each mode sequentially. For certain mode pairs, both predictions could be computed from the same reference array in parallel. This is an unconventional approach — more of a research direction.

---

### 2.4 Pixel Utility & Residual Family

#### 2.4a sub_ps 8×8 (Residual Computation)

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit loads, 128-bit output (`int16x8_t` per row) |
| **Operation** | fenc[row] - pred[row] for 8 rows |
| **Fusion Category** | Type B, Type C |

**Type B (Single-block wider)**: Load 16 bytes per operation (2 rows of fenc and 2 rows of pred) → compute 2 rows of diff → fill 256-bit register. Reduces loop iterations from 8 to 4.

**Type C (Chain fusion)**:
- **sub_ps → dct**: Fuse residual computation into DCT's initial data load. Eliminates 128-byte residual buffer. The dct8 already copies src into a local `block[8*8]` via memcpy — replace memcpy with inline diff computation.
- **sub_ps → sse_ss**: Fuse residual diff directly into square-and-accumulate. Eliminates 128-byte residual buffer, simplest chain fusion.
- **sub_ps → satd/sa8d**: Fuse residual into Hadamard initial diff loading.

#### 2.4b add_ps 8×8 (Reconstruction)

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit loads for pred, 128-bit for residual |
| **Operation** | residual + pred → reconst |
| **Fusion Category** | Type B, Type C |
| **Feasibility** | ✅ PRACTICAL |

**Type C chain**: idct → add_ps fusion. After inverse DCT, the residual is in registers. Instead of storing and reloading, add pred immediately. But add_ps is typically called separately from idct in the encoder flow.

#### 2.4c pixelavg_pp 8×8 (Bidirectional Average)

| Property | Value |
|----------|-------|
| **Current Width** | 64-bit loads, 128-bit intermediate (`uint16x8_t`) |
| **Fusion Category** | Type A |
| **Feasibility** | ✅ PRACTICAL |

**Dual-block**: Load 16 pixels from each source, compute 16-element wide `vrhadd` on SVE2, narrow to 16 `uint8` output. Simple 2× widening.

#### 2.4d addAvg 8×8 (Weighted Bidirectional Average)

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit (`int16x8_t` inputs) |
| **Fusion Category** | Type A, Type C |
| **Feasibility** | ✅ PRACTICAL |

**Type C chain**: hps → addAvg fusion for bipred path. Two hps calls generate int16 buffers which are added and averaged. Fuse: compute hps row for ref0 and hps row for ref1 simultaneously, feed directly into addAvg. Eliminates 2 × 128 bytes of int16 buffers.

---

### 2.5 Quantization & Coefficient Processing

#### 2.5a quant / nquant

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit, CG=4×4 sub-blocks |
| **Fusion Category** | Type C (with DCT) |
| **Feasibility** | ⚠️ RESTRICTED |

**Challenge**: Quantizer processes coefficients in 4×4 coefficient groups (CGs) with zigzag scan order. The DCT output is in raster order. Fusing DCT → quant requires reordering or processing in CG order during DCT, which changes the algorithm significantly.

#### 2.5b scanPosLast

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit, SVE2 bitperm variant exists |
| **Fusion Category** | Type E |
| **Feasibility** | ✅ PRACTICAL (SVE2 bitperm rewrite) |

**Current status**: `scanPosLast_sve2_bitperm` exists in pixel-util-sve2-bitperm.S. This is fixed 128-bit. A VL-adaptive rewrite could process 2× 4×4 CGs simultaneously on SVE256.

---

### 2.6 SAO / Deblocking

#### 2.6a processSaoCU_E0-E3 / BO

| Property | Value |
|----------|-------|
| **Current Width** | 8-pixel steps (`uint8x8_t`) |
| **Fusion Category** | Type A |
| **Feasibility** | ✅ PRACTICAL |

**Dual-block**: SAO processes edges pixel-by-pixel. The classification (sign diff → edge type → offset) is element-wise. Process 16 pixels at once using SVE256 `uint8x16_t` loads. Same classification logic, wider vectors.

#### 2.6b saoCuStatsE0-E3

| Property | Value |
|----------|-------|
| **Current Width** | 16-pixel steps, SVE/SVE2 variants exist |
| **Fusion Category** | Type E |
| **Feasibility** | ✅ PRACTICAL (VL-adaptive rewrite) |

**Current status**: SVE variants use 16-pixel loops via the NEON-SVE bridge. A native SVE256 rewrite with VL-detection (`svcntb()`) would auto-scale.

#### 2.6c pelFilterLumaStrong_H/V

| Property | Value |
|----------|-------|
| **Current Width** | 8-pixel operations (`uint8x8_t`) |
| **Fusion Category** | Type A |
| **Feasibility** | ✅ PRACTICAL |

**Dual-block**: Process 2 adjacent 8-pixel edges simultaneously using 16-byte loads. The filter decision logic is pixel-by-pixel.

---

### 2.7 SSE/SSD (Distortion Metrics)

#### 2.7a sse_pp / sse_ss / ssd_s 8×8

| Property | Value |
|----------|-------|
| **Current Width** | 128-bit accumulation |
| **Fusion Category** | Type B, Type C |
| **Feasibility** | ✅✅ TRIVIAL |

**Type B**: Load 2 rows at once (16 bytes), compute 2 rows of differences, square and accumulate in 256-bit registers. Half the loop iterations.

**Type C**: sub_ps → sse_ss fusion — simplest chain fusion. Inline diff computation into square-and-accumulate, eliminating the 128-byte residual buffer.

---

## 3. Cross-Kernel Fusion Chains

### 3.1 Transform Pipeline (sub_ps → dct → quant)

```
┌─────────┐     ┌─────────┐     ┌─────────┐
│ sub_ps  │────▶│   dct   │────▶│  quant  │
│ (128B   │     │ (128B   │     │ (CG=4×4)│
│  residual)│    │  coef)  │     │         │
└─────────┘     └─────────┘     └─────────┘
```

| Link | Memory Saved | Feasibility | Priority |
|------|-------------|-------------|----------|
| sub_ps → dct | 128B int16 residual | ✅ PRACTICAL | P1 |
| dct → quant | 128B int16 coef | ⚠️ CG order mismatch | P3 |

### 3.2 Intra Mode Search Pipeline (intra_pred → sa8d)

```
┌────────────┐     ┌─────────┐
│ intra_pred │────▶│  sa8d   │  × 35 modes
│ (64B pred) │     │ (cost)  │
└────────────┘     └─────────┘
```

| Link | Memory Saved | Feasibility | Priority |
|------|-------------|-------------|----------|
| DC → sa8d | 64B pred | ✅✅ TRIVIAL | P1 |
| PLANAR → sa8d | 64B pred | ✅ PRACTICAL | P2 |
| ANGULAR → sa8d | 64B pred | ⚠️ Mode-dependent | P3 |

### 3.3 Motion Estimation Pipeline (hpp/vpp → satd)

```
┌──────────┐     ┌─────────┐
│ luma_hpp │────▶│  satd   │  (subpel refine)
│ (64B buf)│     │ (cost)  │
└──────────┘     └─────────┘
```

| Link | Memory Saved | Feasibility | Priority |
|------|-------------|-------------|----------|
| hpp → satd | 64B interp | ✅ PRACTICAL | P2 |
| vpp → satd | 64B interp | ⚠️ Sliding window | P3 |

### 3.4 Bipred Pipeline (hps × 2 → addAvg)

```
┌──────────┐
│ luma_hps │──┐
│ (ref0)   │  │     ┌─────────┐
└──────────┘  ├────▶│ addAvg  │
┌──────────┐  │     │ (pred)  │
│ luma_hps │──┘     └─────────┘
│ (ref1)   │
└──────────┘
```

| Link | Memory Saved | Feasibility | Priority |
|------|-------------|-------------|----------|
| hps×2 → addAvg | 2×128B int16 | ✅ PRACTICAL | P2 |

---

## 4. Complete Fusion Candidate Inventory

### Priority Matrix

| # | Candidate | Type | SVE256 Gain | Memory Saved | Effort | Risk |
|---|-----------|------|-------------|-------------|--------|------|
| 1 | SAD 8×8 dual-block | A | 2× throughput | 0 | Low | Low |
| 2 | sub_ps → sse_ss fuse | C+B | 2× SIMD | 128B | Low | Low |
| 3 | intra_pred_DC → sa8d fuse | C | — | 64B | Low | Low |
| 4 | sub_ps → dct fuse | C+B | 2× SIMD | 128B | Med | Low |
| 5 | intra_pred_PLANAR dual-block | A | 2× throughput | — | Med | Low |
| 6 | SATD 8×8 dual-block | A | 2× throughput | — | Med | Low |
| 7 | dct4 4×4 dual-block | A | 2× throughput | — | Med | Low |
| 8 | hpp → satd fuse | C+A | 2× SIMD | 64B | Med | Med |
| 9 | hps×2 → addAvg fuse | C+A | 2× SIMD | 256B | Med | Med |
| 10 | pixelavg_pp dual-block | A | 2× throughput | — | Med | Low |
| 11 | SA8D 8×8 dual-block | A | 2× throughput | — | Med | Low |
| 12 | dct8 native SVE256 rewrite | E+A | 2× throughput | — | High | Med |
| 13 | intra_pred_PLANAR → sa8d fuse | C | — | 64B | Med | Low |
| 14 | sse_ss dual-block | A | 2× throughput | — | Low | Low |
| 15 | processSaoCU dual-block | A | 2× throughput | — | Low | Low |
| 16 | SAO stats VL-adaptive | E | Auto-scale | — | Med | Low |
| 17 | vpp → satd fuse | C | — | 64B | High | Med |
| 18 | idct8 native SVE256 | E+A | 2× throughput | — | High | Med |
| 19 | addAvg → pixelavg_pp fuse | C | — | 128B | Med | Med |
| 20 | DCT → quant CG-order fuse | C | — | 128B | High | High |
| 21 | intra ang dual-mode compute | D | 2× mode throughput | — | High | High |
| 22 | sad_x3 dual-block | A | 2× throughput | — | Med | Low |
| 23 | sad_x4 dual-block | A | 2× throughput | — | Med | Low |
| 24 | pelFilterLumaStrong dual-edge | A | 2× throughput | — | Low | Low |
| 25 | hvpp → satd fuse | C | — | 64B | High | High |

---

## 5. Implementation Roadmap

### Wave 1: Quick Wins (Days 1-3)
Implement the simplest fusions that deliver immediate value:

1. **SAD 8×8 dual-block** (Candidate #1)
   - Modify `sad-a.S`: replace `ld1 {v0.8b}` with `ld1 {v0.16b}`, split accumulator
   - ~20 lines of assembly change
   
2. **sub_ps → sse_ss fusion** (Candidate #2)
   - New function `pixel_sse_diff_8x8_neon` in `pixel-prim.cpp`
   - ~30 lines of C++ intrinsics

3. **intra_pred_DC → sa8d fusion** (Candidate #3)
   - Modify `estIntraPredQT` to bypass pred buffer for DC mode
   - ~15 lines of C++ change

### Wave 2: Medium Complexity (Days 4-10)
Fusions that require moderate restructuring:

4. **sub_ps → dct fusion** (Candidate #4)
   - Modify `dct8_neon`/`dct8_sve` to accept separate fenc/pred pointers
   - Replace memcpy with inline diff computation

5. **intra_pred_PLANAR dual-block** (Candidate #5)
   - Write SVE256 native `intra_pred_planar8x2_sve256`
   - ~80 lines of SVE intrinsics

6. **SATD 8×8 dual-block** (Candidate #6)
   - Load 16-wide rows, split to two 8-element halves
   - Call existing `hadamard_4x4_quad` for each

### Wave 3: Pipeline Fusion (Days 11-20)
Chain fusions that eliminate intermediate memory traffic:

7. **hpp → satd fusion** (Candidate #8)
8. **hps×2 → addAvg fusion** (Candidate #9)
9. **SA8D 8×8 dual-block** (Candidate #11)

### Wave 4: Native SVE256 Rewrites (Days 20+)
Full native SVE implementations with VL-awareness:

10. **dct8 native SVE256** (Candidate #12)
11. **idct8 native SVE256** (Candidate #18)

---

## 6. SVE/SVE2 Instructions Critical for Fusion

| Category | Instruction | Purpose | Notes |
|----------|------------|---------|-------|
| Load | `svld1_u8`, `svld1_s16` | VL-aware contiguous load | Replace `vld1` |
| Load | `svld1b_u16` | Load bytes, widen to u16 | Efficient uint8→uint16 widening |
| Arithmetic | `svabd_u16` | Absolute difference | SAD computation (prefer over uabd+sep accum) |
| Arithmetic | `svadd_s16`, `svsub_s16` | Element-wise ops | Butterfly transforms |
| Dot Product | `svdot_s32` | i16×i16→i32 dot product | DCT coefficient multiply (SVE) |
| Dot Product | `svdot_s64` | i16×i16→i64 dot product | DCT coefficient accumulate (SVE2 only) |
| Dot Product | `svdot_lane` | Lane-indexed dot product | Row × coefficient (SVE2) |
| Accumulate | `svadalp_s32` | Pairwise add long | SSE accumulation |
| Narrow | `svrshrn_n_s16` | Rounding shift narrow | DCT i32→i16 |
| Permute | `svtrn1_s16`, `svtrn2_s16` | Transpose | Hadamard horizontal pass |
| Permute | `svzip1_s16`, `svzip2_s16` | Interleave | Combine block results |
| Permute | `svuzp1_s16`, `svuzp2_s16` | De-interleave | Separate block results |
| Predicate | `svwhilelt_b8` | Generate predicate | Loop tail handling |
| Predicate | `svcntb()`, `svcntw()` | VL query | VL-adaptive dispatch |

---

## 7. Key Constraints & Risks

### 7.1 The NEON-SVE Bridge Problem
The existing SVE code (dct-prim-sve.cpp, filter-prim-sve.cpp, etc.) uses the NEON-SVE bridge which keeps data in 128-bit NEON registers. This is **incompatible with SVE256 fusion**. Any new fusion code must use native SVE types (`svint16_t`, not `int16x8_t`).

### 7.2 Transpose Operations in Hadamard
The SATD/SA8D Hadamard transforms use `vtrn1`/`vtrn2`/`vzip` which interleave lanes. With dual-block data in 256-bit registers, these operations would MIX data from two independent blocks. Solutions:
- Use predicated sub-128-bit operations
- Use explicit extract/insert (`svget_neonq`/`svset_neonq` from bridge)
- Keep two blocks in separate 128-bit halves and use 128-bit operations

### 7.3 Register Pressure
SVE has 32 z-registers vs NEON's 32 q-registers. The SAD accumulation for multi-block multi-ref (e.g., 2 blocks × 4 refs = 8 accumulators) may stress register allocation. Needs careful scheduling.

### 7.4 CPU Detection
The target hardware must support SVE2 (for `svdot`, `svtrn`, etc.). Runtime CPU detection already exists via `rdvl` in assembly files. C++ intrinsics need `#if HAVE_SVE2` guards.

### 7.5 Verification Strategy
Each fusion must produce bit-exact results compared to the unfused path. This is critical for video quality. Test approach:
1. Unit test each fused kernel vs C reference
2. Compare encode output bitstream with `--no-asm` fallback
3. Verify PSNR/SSIM identical to unfused encoder

---

## 8. Conclusion

**25 fusion candidates identified** across 5 categories. The highest-value path starts with:

1. **SAD dual-block** — Hottest path, trivially parallel, <20 lines of code
2. **sub_ps → sse_ss** — Simplest chain fusion, 2× SVE256 benefit
3. **intra_pred_DC → sa8d** — Eliminates the 35-mode search bottleneck
4. **sub_ps → dct** — Critical transform pipeline fusion
5. **intra_pred_PLANAR dual-block** — Most fusion-friendly kernel

The SVE-native rewrite of `dct8` (replacing the NEON-SVE bridge) is the highest-impact long-term investment, enabling both multi-block processing and full SVE256 utilization in the transform path.

---

*Analysis based on static code review of x265 commit 8f11c33ac, aarch64 NEON/SVE/SVE2 source files.*

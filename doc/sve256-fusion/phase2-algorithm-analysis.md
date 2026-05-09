# Phase 2: x265 Top-Down Algorithm Analysis for SVE256 Kernel Fusion

## Executive Summary

This report traces the x265 encoding pipeline from CLI entry through the recursive quadtree partitioning down to individual 8×8 SIMD kernel invocations. The goal is to identify algorithmic-level opportunities to fuse small (8×8 and sub-8×8) kernels for better SVE256 vector utilization on aarch64.

**Key finding**: The encoding pipeline exhibits a deeply nested loop structure where 8×8 kernels are called within tight loops at multiple levels. The quadtree partitioning naturally creates groups of 4 adjacent 8×8 blocks (from a 16×16 parent), providing natural candidates for multi-block processing.

---

## 1. Overall Encoding Pipeline

```mermaid
graph TD
    A[CLI: main()] --> B[API: Encoder::encode()]
    B --> C{Lookahead / DPB}
    C --> D[FrameEncoder::startCompressFrame()]
    D --> E[FrameEncoder::threadMain()]
    E --> F[compressFrame()]
    F --> G[WeightPrediction / RateControl]
    F --> H[processRowEncoder() × N rows]
    H --> I[compressCTU() × N CTUs per row]
    I --> J{I-Slice?}
    J -->|Yes| K[compressIntraCU - recursive]
    J -->|No| L{rdLevel?}
    L -->|0-4| M[compressInterCU_rd0_4 - recursive]
    L -->|5-6| N[compressInterCU_rd5_6 - recursive]
    K --> O[★ 8x8 Kernel Calls ★]
    M --> O
    N --> O
    O --> P[encodeCTU / SAO]
    P --> Q[Next CTU]
    Q --> I
```

## 2. Frame Processing: Row-by-Row CTU Loop

The `compressFrame()` function at `frameencoder.cpp:442` processes CTUs row by row:

```mermaid
graph LR
    subgraph "compressFrame()"
        A[Setup][Ref pics, QP, entropy]
        B[Row Loop]
    end
    subgraph "processRowEncoder()"
        C[Load row context]
        D[CTU Loop: col = 0..numCols]
        E[★ compressCTU() ★]
        F[encodeCTU()]
        G[SAO params]
    end
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> D
```

**Key point**: Each `processRowEncoder()` call processes a horizontal row of CTUs sequentially. CTUs within a row are independent (except for MV prediction and deblocking dependencies).

## 3. CTU Partitioning: 64×64 to 8×8 Quadtree

```mermaid
graph TD
    CTU["CTU (64×64)<br/>depth=0, 1 CU"] --> S0{Split?}
    S0 -->|Yes| L1["4× 32×32<br/>depth=1"]
    L1 --> S1{Split?}
    S1 -->|Yes| L2["4× 16×16 each<br/>= 16 CUs, depth=2"]
    L2 --> S2{Split?}
    S2 -->|Yes| L3["4× 8×8 each<br/>= 64 CUs, depth=3<br/>★ LEAF (minCUSize=8) ★"]
    S0 -->|No| N0["1× 64×64 LEAF"]
    S1 -->|No| N1["1× 32×32 LEAF"]
    S2 -->|No| N2["1× 16×16 LEAF"]
```

The `calcCTUGeoms()` function (`cudata.cpp:2244`) generates 85 CUGeom entries: 1 + 4 + 16 + 64 = 85. Each `CUGeom` contains the partition index, child offset (for recursion), and flags (LEAF, SPLIT_MANDATORY, PRESENT).

**Critical for fusion**: When a 16×16 CU splits, it produces **4 adjacent 8×8 child CUs**. These 4 blocks are contiguous in memory and processed sequentially in the recursive loop. This is the most natural point to apply multi-block fusion (process 2 or 4 adjacent 8×8 blocks together).

## 4. compressCTU() - The Main CTU Analysis Function

```mermaid
graph TD
    A["compressCTU()<br/>analysis.cpp:138"] --> B{Slice Type?}
    B -->|I_SLICE| C["compressIntraCU()"]
    B -->|P/B, RD0-4| D["compressInterCU_rd0_4()"]
    B -->|P/B, RD5-6| E["compressInterCU_rd5_6()"]
    C --> F["checkIntra() → estIntraPredQT()"]
    D --> G["checkMerge2Nx2N()"]
    D --> H["checkInter_rd0_4()"]
    E --> I["checkMerge2Nx2N()"]
    E --> J["checkInter_rd5_6()"]
```

## 5. Intra Coding Path

### 5.1 compressIntraCU() - Recursive Quadtree

```mermaid
graph TD
    A["compressIntraCU()<br/>analysis.cpp:528"] --> B{is LEAF?}
    B -->|Try Leaf| C["checkIntra(SIZE_2Nx2N)"]
    B -->|Try Leaf, log2CUSize==3| D["★ checkIntra(SIZE_NxN)<br/>(8x8 → four 4x4 PUs)"]
    B -->|mightSplit| E["for subPartIdx = 0..3"]
    E --> F["RECURSE: compressIntraCU(child)"]
```

**8×8 special case**: When `log2CUSize == 3` (8×8 CU), it tests both:
1. `SIZE_2Nx2N` — single 8×8 PU (calls 8×8 intra_pred + sa8d kernels)
2. `SIZE_NxN` — four 4×4 PUs (calls 4×4 intra_pred + sa8d kernels × 4)

### 5.2 estIntraPredQT() - 35-Mode Intra Search (HOTTEST LOOP)

```mermaid
graph TD
    A["estIntraPredQT()<br/>search.cpp:1520"] --> B["sizeIdx = log2TrSize - 2<br/>(BLOCK_4x4=0, BLOCK_8x8=1)"]
    B --> C{"allangs available?"}
    C -->|Yes| D["transpose()"]
    D --> E["intra_pred_allangs() → 33 modes"]
    E --> F["for mode 2..34: sa8d()"]
    C -->|No| G["DC: intra_pred[DC]() + sa8d()"]
    G --> H["PLANAR: intra_pred[PLANAR]() + sa8d()"]
    H --> I["for mode 2..34"]
    I --> J["intra_pred[mode]() + sa8d()"]
```

**35-mode loop is the hottest intra code path**. For an 8×8 CU, this calls up to 35 × `intra_pred[mode]()` + 35 × `sa8d()`. Both are small 8×8 kernels with no SVE variants.

## 6. Inter Coding Path

### 6.1 compressInterCU_rd0_4() - Quadtree + Mode Decision

```mermaid
graph TD
    A["compressInterCU_rd0_4()<br/>analysis.cpp:1308"] --> B["Step 1: checkMerge2Nx2N()"]
    B --> C["Step 2: RECURSE<br/>for subPartIdx = 0..3"]
    C --> D["compressInterCU_rd0_4(child)"]
    D --> C
    B --> E["Step 3: Try Inter Modes"]
    E --> F["checkInter_rd0_4(SIZE_2Nx2N)"]
    E --> G["checkInter_rd0_4(SIZE_Nx2N)"]
    E --> H["checkInter_rd0_4(SIZE_2NxN)"]
    E --> I["checkIntraInInter()"]
    F --> J["predInterSearch() → motionEstimate()"]
    G --> J
    H --> J
```

### 6.2 predInterSearch() → motionEstimate() (HOTTEST INTER PATH)

```mermaid
graph TD
    A["predInterSearch()<br/>search.cpp:2219"] --> B["for each PU"]
    B --> C["setSourcePU()<br/>motion.cpp:219"]
    C --> D["Binds 8x8 primitives:<br/>sad, satd, sad_x3, sad_x4"]
    B --> E["for each list (L0, L1)"]
    E --> F["for each ref frame"]
    F --> G["for each MVP candidate"]
    G --> H["★ motionEstimate() ★<br/>motion.cpp:764"]
    H --> I["Integer search: COST_MV(sad())"]
    I --> J["Subpel refine: subpelCompare()"]
    J --> K["luma_hpp/vpp/hvpp() + satd()"]
```

**motionEstimate() is called millions of times per frame**. Each call invokes sad() dozens to hundreds of times (hex search pattern) for integer-pel, then satd() + interpolation filters for sub-pel refinement.

## 7. Kernel Invocation Summary

The table below shows exactly where each 8×8 kernel is called:

| Kernel | Caller | File:Line | Context |
|--------|--------|-----------|---------|
| `intra_pred[DC/PLANAR/2-34]` | `estIntraPredQT()` | search.cpp:1583,1593,1621 | Per-mode intra prediction |
| `intra_pred_allangs` | `estIntraPredQT()` | search.cpp:1603 | Batch all angular modes |
| `sa8d` | `estIntraPredQT()` | search.cpp:1585,1595,1608,1622 | Intra mode cost |
| `sa8d` | `checkInter_rd0_4()` | analysis.cpp:3536 | Inter residual cost |
| `sad` | `motionEstimate()` | motion.cpp:266 | Integer MV search |
| `sad_x3` | `motionEstimate()` | motion.cpp (macro) | Diamond search 3-point |
| `sad_x4` | `motionEstimate()` | motion.cpp (macro) | Hex search 4-point |
| `satd` | `subpelCompare()` | motion.cpp:1625 | Sub-pel MV cost |
| `luma_hpp` | `subpelCompare()` | motion.cpp:1634 | Horizontal sub-pel interpolation |
| `luma_vpp` | `subpelCompare()` | motion.cpp:1636 | Vertical sub-pel interpolation |
| `luma_hvpp` | `subpelCompare()` | motion.cpp:1638 | 2D sub-pel interpolation |
| `dct` | `residualTransformQuant()` | search.cpp:693 | Forward transform |
| `idct` | `residualTransformQuant()` | search.cpp | Inverse transform |
| `quant` | `residualTransformQuant()` | search.cpp | Quantization |
| `sub_ps` | `residualTransformQuant()` | search.cpp (via calcresidual) | Residual computation |
| `add_ps` | `residualTransformQuant()` | search.cpp | Reconstruction |
| `sse_pp` | `checkIntra()` | search.cpp:1289 | Distortion measurement |
| `pixelavg_pp` | bipred reconstruction | analysis.cpp | Bidirectional averaging |
| `addAvg` | bipred reconstruction | analysis.cpp | Weighted bidir average |

## 8. Loop Nest Structure (Call Frequency Analysis)

```
Level 1: Frames             ~N frames (10-300 typical)
  Level 2: Rows             ~M rows (1080/64 ≈ 17 for 1080p)
    Level 3: CTUs           ~K CTUs per row (1920/64 ≈ 30 for 1080p)
                                    Total: ~510 CTUs/frame
      Level 4: CU recursion  depth 0-3, examines up to 85 nodes
        Level 5: 8×8 CUs    up to 64 per CTU ≈ 32,640/frame
          Level 6: Modes    intra: 35 modes × 8×8 CUs
                            inter: N MVPs × M refs × motionEstimate()
          Level 7: Kernels  sad() called 10-100× per motionEstimate()
                            intra_pred + sa8d called per mode
```

**Approximate kernel calls per 1080p frame (very rough estimate):**
- `sad()`: millions (motion search)
- `sad_x3/sad_x4`: hundreds of thousands
- `satd()`: hundreds of thousands (subpel)
- `intra_pred[] + sa8d`: tens of thousands (intra mode search)
- `dct/idct`: thousands (encode path)
- `sub_ps/add_ps`: thousands (residual)

## 9. Natural Fusion Points in the Algorithm

### 9.1 Quadtree Sibling Block Fusion (MOST PROMISING)

When a 16×16 CU splits into four 8×8 child CUs, these four blocks are:
- **Adjacent in the picture** (top-left, top-right, bottom-left, bottom-right)
- **Processed sequentially** in the recursive loop
- **Independent** (each has its own mode decision)

**Fusion opportunity**: Instead of calling `intra_pred` then `sa8d` for each 8×8 block individually, process 2 (or 4) blocks simultaneously:
- For SVE256 (16×int16): process 2 blocks side by side = 16-wide rows
- For SVE512 (32×int16): process 4 blocks side by side = 32-wide rows

### 9.2 Motion Estimation SAD Batching

`sad_x3()` and `sad_x4()` already compute 3 or 4 SADs simultaneously (different reference positions, same source block). However:
- They use NEON assembly (sad-a.S) with 8-element vectors
- Each SAD accumulation is 8-wide
- The x3/x4 variants just loop over multiple references

**Fusion opportunity**: With SVE256, a single `sad()` call for an 8×8 block could process **two source rows at once** (16 elements = 256 bits), reducing the loop iteration count by half. Even better: process two independent 8×8 blocks' SADs simultaneously.

### 9.3 Intra Prediction + SA8D Fusion

In `estIntraPredQT()`, each mode calls `intra_pred[mode]()` which writes to a prediction buffer, then `sa8d()` which reads that buffer and computes the Hadamard cost.

**Fusion opportunity**: Eliminate the intermediate buffer write by fusing the prediction and cost computation. The SA8D uses a 2D 8×8 Hadamard transform — the fusion could compute the Hadamard on-the-fly as prediction pixels are generated.

### 9.4 Sub-pel Interpolation + SATD Fusion

In `subpelCompare()`, `luma_hpp/vpp/hvpp()` generates sub-pel interpolated pixels into a buffer, then `satd()` computes the cost from that buffer.

**Fusion opportunity**: Similar to intra, fuse the interpolation filter output directly into the SATD computation without intermediate storage.

### 9.5 Transform Chain Fusion (sub_ps → DCT → Quant)

The residual computation (`sub_ps`), DCT, and quantization form a natural pipeline for each TU:
- `sub_ps(fenc, pred) → residual[]`
- `dct(residual) → coef[]`
- `quant(coef) → quantCoeff[]`

**Fusion opportunity**: For 8×8 TUs, fuse all three operations to eliminate intermediate memory buffers. On SVE256, even processing 2 TUs simultaneously would better utilize the vector width.

## 10. Memory Layout and Data Locality

```
8×8 block in raster order (Y plane):
  Row 0: pixels [0..7]
  Row 1: pixels [8..15]
  ...
  Row 7: pixels [56..63]

Two adjacent 8×8 blocks (16×8 region):
  Row 0: [block0.pixels[0..7] | block1.pixels[0..7]] = 16 pixels
  Row 1: [block0.pixels[8..15] | block1.pixels[8..15]] = 16 pixels
  ...
  Row 7: ... = 16 pixels each row
```

When blocks are adjacent in the picture (same row, adjacent columns), their data is **contiguous in memory**. This means loading two adjacent 8×8 blocks as a single 16×8 region requires only a wider load — no gather/scatter needed. This is ideal for SVE with `svld1` (contiguous load) with predicate `ptrue p0.h, vl16`.

## 11. SVE256 Utilization Analysis

| Kernel | Current Width | SVE256 Capacity | Waste | Natural Fusion Width |
|--------|---------------|-----------------|-------|---------------------|
| sad 8×8 | 8×u16 = 128b | 16×u16 = 256b | 50% | 2 adjacent 8×8 blocks → 16×8 |
| satd 8×8 | 8×s16 = 128b | 16×s16 = 256b | 50% | 2 adjacent 8×8 blocks |
| sa8d 8×8 | 8×s16 = 128b | 16×s16 = 256b | 50% | 2 adjacent 8×8 blocks |
| dct8 | 8×s16 = 128b | 16×s16 = 256b | 50% | 2 adjacent 8×8 blocks |
| intra_pred 8×8 | 8×pix = 128b | 16×pix = 256b | 50% | 2× mode compute (multi-mode) |
| sub_ps 8×8 | 8×s16 = 128b | 16×s16 = 256b | 50% | 2 adjacent blocks |
| pixelavg_pp 8×8 | 8×pix = 128b | 16×pix = 256b | 50% | 2 adjacent blocks |
| SSE 8×8 | 8×u16 = 128b | 16×u16 = 256b | 50% | 2 adjacent blocks |

## 12. Implementation Strategy Recommendations

### Tier 1 (Highest Impact, Lowest Risk): Adjacent Block Fusion

Process 2 horizontally adjacent 8×8 blocks as a single 16×8 operation:
- Modify the caller at the quadtree split level to detect adjacent sibling blocks
- Write fused kernels that load 16 pixels per row
- Use SVE with `ptrue p0.h, vl16` for 256-bit paths
- Fall back to NEON (8-wide) for processors without SVE

### Tier 2: Pipeline Fusion (Intra Pred + SA8D)

Eliminate intermediate memory between prediction and cost computation:
- Rewrite sa8d to accept the prediction generator inline
- For each mode, generate prediction row → feed directly to Hadamard row accumulation
- Reduces memory bandwidth by ~2× for intra mode search

### Tier 3: Motion Estimation SAD Fusion

Process 2 rows at once for 8×8 SAD:
- Load 2 source rows + 2 reference rows into 256-bit registers
- Compute 2 row SADs simultaneously
- Reduces loop count from 8 to 4 iterations

---

*Report generated from static code analysis of x265 commit 8f11c33ac.*
*Hardware: aarch64 (no SVE capability) — SVE paths analyzed statically from source.*

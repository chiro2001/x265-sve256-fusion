# x265 SVE256 8x8 Kernel Fusion Optimization Project

## Project Overview
**Goal**: Identify and implement algorithmic-level fusion of small 8x8 (and sub-8x8) SIMD kernels in x265 to better utilize SVE256 vector width on aarch64 CPUs.

**Problem**: x265 has numerous 8x8 SIMD kernels that process only 8×16-bit = 128 bits per vector operation. On SVE256 hardware, 50% of the vector register width is wasted. This undermines the benefit of wider CPU SIMD capabilities.

## Requirements Summary
1. **Map hotspots**: Identify which 8x8 kernels dominate encoding time
2. **Algorithm analysis**: Top-down trace from encode loop to individual kernel calls
3. **Fusion feasibility**: Bottom-up analysis of which kernels can be fused at the algorithmic level
4. **Iterative experimentation**: Find the maximum number of logically fusible kernels

## Hotspot Operator Inventory

### PRIORITY A: Motion Estimation (Hottest Path)
These kernels are called millions of times per frame during motion search.

| Kernel | Block Sizes | Primitive Index | NEON | SVE | SVE2 | SVE256 Waste |
|--------|-------------|-----------------|------|-----|------|-------------|
| `sad` | 4x4, 4x8, 8x4, 8x8, 8x16, 16x8... | `pu[LUMA_8x8].sad` | asm(sad-a.S) | ❌ | ❌ | 50% |
| `sad_x3` | same as sad | `pu[LUMA_8x8].sad_x3` | asm(sad-a.S) | ❌ | ❌ | 50% |
| `sad_x4` | same as sad | `pu[LUMA_8x8].sad_x4` | asm(sad-a.S) | ❌ | ❌ | 50% |
| `satd` | 4x4, 4x8, 8x4, 8x8, 8x16, 16x4... | `pu[LUMA_8x8].satd` | pixel-prim.cpp | partial (4x4,8x4) | ❌ | 50% |
| `sa8d` | 8x8, 8x16 | `cu[BLOCK_8x8].sa8d` | pixel-prim.cpp | ❌ | ❌ | 50% |
| `luma_hpp` | 8x8, 8x4, 4x8, 4x4... | `pu[LUMA_8x8].luma_hpp` | filter-prim.cpp | HBD only | ❌ | 50% |
| `luma_vpp` | 8x8, 8x4, 4x8, 4x4... | `pu[LUMA_8x8].luma_vpp` | filter-prim.cpp | HBD only | ❌ | 50% |
| `luma_hvpp` | 8x8, 8x4, 4x8, 4x4... | `pu[LUMA_8x8].luma_hvpp` | filter-prim.cpp | HBD only | ❌ | 50% |

### PRIORITY B: Intra Prediction (2nd hottest)
| Kernel | Block Sizes | Primitive Index | NEON | SVE | SVE256 Waste |
|--------|-------------|-----------------|------|-----|-------------|
| `intra_pred[DC]` | 4x4, 8x8, 16x16, 32x32 | `cu[BLOCK_8x8].intra_pred[0]` | intrapred-prim.cpp | ❌ | 50% |
| `intra_pred[PLANAR]` | 4x4, 8x8, 16x16, 32x32 | `cu[BLOCK_8x8].intra_pred[1]` | intrapred-prim.cpp | ❌ | 50% |
| `intra_pred[2..34]` | 4x4, 8x8, 16x16, 32x32 | `cu[BLOCK_8x8].intra_pred[2..34]` | intrapred-prim.cpp | ❌ | 50% |
| `intra_pred_allangs` | 4x4, 8x8, 16x16, 32x32 | `cu[BLOCK_8x8].intra_pred_allangs` | intrapred-prim.cpp | ❌ | 50% |

### PRIORITY C: Transform & Quantization
| Kernel | Block Sizes | Primitive Index | NEON | SVE | SVE256 Waste |
|--------|-------------|-----------------|------|-----|-------------|
| `dct` | 4x4, 8x8, 16x16, 32x32 | `cu[BLOCK_8x8].dct` | dct-prim.cpp | `dct8_sve` | 50% on SVE |
| `idct` | 4x4, 8x8, 16x16, 32x32 | `cu[BLOCK_8x8].idct` | dct-prim.cpp | ❌ | 50% |
| `quant` | NxN (CG=4x4) | `primitives.quant` | quant.cpp | ❌ | N/A |
| `dequant_normal` | NxN | `primitives.dequant_normal` | assembly | ✅ sve2 | VL-adaptive OK |
| `scanPosLast` | CG=4x4 | `primitives.scanPosLast` | arm64-utils.cpp | ❌ (bitperm sve2) | 50% |

### PRIORITY D: Pixel Utility & Residual
| Kernel | Block Sizes | Primitive Index | NEON | SVE | SVE256 Waste |
|--------|-------------|-----------------|------|-----|-------------|
| `sub_ps` | 4x4, 8x8, 8x16, 16x16... | `cu[BLOCK_8x8].sub_ps` | pixel-prim.cpp + asm | `_8x16_sve` | 50% for 8-wide |
| `add_ps` | 4x4, 8x8, 8x16, 16x16... | `cu[BLOCK_8x8].add_ps` | pixel-prim.cpp | ❌ | 50% for 8-wide |
| `sse_pp` | 4x4, 8x8 | `cu[BLOCK_8x8].sse_pp` | ssd-a.S | ssd-a-sve.S | 50% |
| `sse_ss` | 4x4, 8x8 | `cu[BLOCK_8x8].sse_ss` | ssd-a.S | ssd-a-sve.S | 50% |
| `pixelavg_pp` | 4x4..64x64 | `pu[LUMA_8x8].pixelavg_pp` | pixel-prim.cpp | SVE2 >=32w only | 50% for 8x8 |
| `addAvg` | 4x4..64x64 | `pu[LUMA_8x8].addAvg` | pixel-prim.cpp | ❌ | 50% for 8x8 |
| `copy_pp` | all | `pu[LUMA_8x8].copy_pp` | pixel-prim.cpp | ❌ | 50% for 8w |
| `calcresidual` | all | `cu[BLOCK_8x8].calcresidual` | composite(sub_ps) | partial | 50% for 8w |

### PRIORITY E: Deblocking & SAO
| Kernel | Block Sizes | Primitive Index | NEON | SVE | SVE256 Waste |
|--------|-------------|-----------------|------|-----|-------------|
| `processSaoCU_E0-3` | any width >=8 | loopfilter-prim.cpp | ✅ | ❌ | 50% for 8w |
| `processSaoCU_B0` | any width >=8 | loopfilter-prim.cpp | ✅ | ❌ | 50% for 8w |
| `saoCuStatsE0-3` | any width >=16 | `primitives.saoCuStatsE0-3` | ✅ | ✅(sve/sve2) | 128-bit bridge |
| `pelFilterLumaStrong_H/V` | any | loopfilter-prim.cpp | ✅ | ❌ | 50% for 8w |

## Key Findings from Codebase Analysis

### SVE/SVE2 Architecture
1. **Two SVE coding styles exist**:
   - **C++ Bridge code** (pixel-prim-sve.cpp, dct-prim-sve.cpp, filter-prim-sve.cpp, sao-prim-sve.cpp): Uses `arm_neon_sve_bridge.h` — keeps data in 128-bit NEON types, borrows SVE2 instructions via `svset_neonq`/`svget_neonq`. High part of vector is "don't care."
   - **Assembly code** (pixel-util-sve2.S, mc-a-sve2.S, p2s-sve.S): Uses native SVE with `rdvl` runtime dispatch. Some functions are VL-adaptive, others fixed at 128-bit.

2. **Zero existing multi-block fusion**: No function processes multiple 8x8 blocks simultaneously.

3. **NEON→SVE migration path**: The `neon-sve-bridge.h` shows ARM's intended migration: replace NEON instructions with SVE equivalents one at a time while keeping the NEON register layout.

### Call Chain Summary
```
main() → Encoder::encode() → FrameEncoder::compressFrame()
  → processRowEncoder() → compressCTU()
    → compressIntraCU() [I-slice]
    → compressInterCU_rd0_4/rd5_6() [P/B-slice]
      → checkIntra() → estIntraPredQT() [35-mode intra search]
      → checkInter_rd0_4() → predInterSearch() → motionEstimate()
        → sad()/sad_x3()/sad_x4() [integer MV search]
        → subpelCompare() → hpp/vpp/hvpp + satd() [subpel refine]
```

### QuadTree Partitioning
64x64 CTU → 4×32x32 → 16×16x16 → 64×8x8 CU nodes (each can be leaf or intra NxN split to 4×4×4 PUs)

## Build Instructions
```bash
export LD_LIBRARY_PATH=/root/miniforge3/lib:$LD_LIBRARY_PATH
cd /root/projects/x265-algo/x265_git
cmake -S ./source -B ../build-x265-master \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DENABLE_ASSEMBLY=ON \
  -DHIGH_BIT_DEPTH=OFF \
  -DENABLE_CLI=ON \
  -DENABLE_TESTS=ON \
  -DENABLE_SHARED=OFF \
  -DENABLE_LIBNUMA=OFF \
  -DCMAKE_C_FLAGS="-O2 -g -march=armv8.6-a+i8mm+crc" \
  -DCMAKE_CXX_FLAGS="-O2 -g -march=armv8.6-a+i8mm+crc" \
  -DENABLE_NEON=ON \
  -DENABLE_NEON_DOTPROD=ON \
  -DENABLE_NEON_I8MM=ON \
  -DENABLE_SVE=ON \
  -DENABLE_SVE2=ON \
  -DENABLE_SVE2_BITPERM=ON \
  -GNinja \
  -DBUILD_SHARED_LIBS=OFF \
  -DSTATIC_LINK_CRT=ON \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++
```

## Run Command
```bash
./x265 --input test.yuv --input-res 1920x1080 --fps 60 \
  --preset medium --vbv-maxrate 2400 --vbv-bufsize 4800 \
  --no-open-gop --crf-min 12 --crf-max 50 --ref 1 \
  --aq-mode 2 --aq-strength 1.2 --rdoq-level 2 --qcomp 0.8 \
  --lookahead-threads 1 --rc-lookahead 20 --ipratio 1.0 \
  --wpp --bframes 3 --rc-lookahead 6 --crf 28 --keyint 60 \
  --scenecut 0 --frame-threads 1 --pools 1 -o /dev/null
```

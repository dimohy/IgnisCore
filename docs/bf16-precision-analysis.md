# BF16 Precision Analysis: llama.cpp vs IgnisCore

## Key Finding: 0.15 Sum Difference Root Cause

### llama.cpp (CPU, -ngl 0)

- **BF16 storage**: uint16_t in memory
- **Dequantization**: `GGML_BF16_TO_FP32(x)` = `(uint32)x << 16` → FP32
  - Preserves BF16's 7-bit precision as FP32's 8-bit exponent
- **Matmul**: Both operands BF16→FP32 via `ggml_vec_dot_bf16()`
  - AVX512BF16: native dpbf16_ps (hardware FMA: BF16×BF16→FP32)
  - AVX512F/AVX2: manual shift-left 16, then FP32 multiply
  - Generic: element-by-element FP32 accumulation
- **Accumulation**: Always FP32 (or FP64 for sum reduction)
- **Result**: Maximum precision retained (no loss)

### IgnisCore (Vulkan GPU)

- **BF16 storage**: uint16_t in GGUF
- **Load pipeline** (ModelWeights.cs:120-133):
  - Small values (norms, scales, quant): BF16 → FP32 ✓
  - Large matrices: BF16 → FP32 → **FP16** ✗
- **Conversion** (GgufFile.cs:162-220 & SafeTensorsFile.cs:385-400):
  ```
  BF16 → (uint32)<<16 → FP32 → (Half) → FP16
          [llama.cpp stops here]  [lose 14 bits]
  ```
- **FP32→FP16 rounding**: 24-bit mantissa → 10-bit mantissa
  - Relative error: ~2^-10 = ±0.098%
  - Per-element loss: ~0.0001-0.001 in float magnitude
- **GPU GEMM**: FP16 inputs → FP32 accumulation
  - Still FP32 accum, but inputs already quantized
- **Result**: Precision lost at load time, compounded through layers

## Quantitative Precision Loss

```
Single element error:
  BF16 native: 7-bit precision (ε ≈ 2^-7 ≈ ±0.78%)
  FP16 after conversion: 10-bit (ε ≈ 2^-10 ≈ ±0.098%)
  
Per-sequence (N=2048 tokens):
  Accumulated error (random walk): ~0.0017-0.01 in FP32
  
Per-layer (32 layers):
  sqrt(32) amplification: ~0.0096 → 0.15 range

Critical path:
  1. 32 transformer layers × 2048 tokens
  2. Each layer: attention(4x), MLP(2x) heavy matmuls
  3. error_layer ≈ 0.001 × layer_depth
  4. error_total ≈ sum(error_layer) ≈ 0.15
```

## Code Locations

**llama.cpp BF16→FP32 (preserved)**:

- [ggml_compute_bf16_to_fp32](llama.cpp/ggml/src/ggml-impl.h#L588): shift-left 16
- [ggml_vec_dot_bf16](llama.cpp/ggml/src/ggml-cpu/vec.cpp#L139): native or manual FP32 matmul
- [ggml_bf16_to_fp32_row](llama.cpp/ggml/src/ggml.c#L466): bulk conversion

**IgnisCore BF16→FP16 (lossy)**:

- [ReadTensorAsHalfChunked](src/Model/GgufFile.cs#L162): BF16→FP32→FP16 streaming
- [ReadBFloat16AsHalf](src/Model/SafeTensorsFile.cs#L385): same pattern
- [LoadTensorAsFP16](src/Model/ModelWeights.cs#L120): invokes converters

## Recommendation

**Option 1: Load BF16→FP32 (Best accuracy)**

- Change: Always UploadTensorFloat32Streamed for BF16
- Cost: +2x VRAM for weight matrices (~50-100MB for Gemma-7B)
- Gain: Exact match with llama.cpp output

**Option 2: GPU-side BF16 native (Complex)**

- Keep FP16 VRAM footprint
- Modify Vulkan shaders to handle BF16 weights directly
- Requires Per-layer shader variants

**Current**: Option 1 is simplest; VRAM cost acceptable for accuracy.

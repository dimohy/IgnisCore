# Q8_0 Decode Performance Optimization Checklist

## Current Status (2026-04-15)

| Metric | Value |
|---|---|
| **Decode Speed** | **73.96 tok/s** (13.5 ms/tok) |
| GPU Time | 11.84 ms/tok |
| CPU Overhead | 1.61 ms/tok |
| Dispatches/tok | 1000 |
| Barriers/tok | 760 |
| Prefill | 114.41 tok/s (TTFT 104.9ms) |
| Model VRAM | 7644 MB |
| Target | 90 tok/s |

**Hardware**: RTX 5070 Ti Laptop (12GB GDDR7, 256-bit, ~448 GB/s theoretical)  
**Model**: Gemma 4 E4B IT Q8_0 GGUF (42 layers, hidden=2560, interSize=10240)  
**Effective Bandwidth**: ~314 GB/s (70% of theoretical)  
**90 tok/s requires**: ~382 GB/s (85% of theoretical) or latency reduction of ~2.4ms/tok

---

## Active Fusions (Completed)

- [x] **RmsNorm + Q8_1 Quantization** — `rmsnorm_quantize_q8_1.comp` (256 threads, 8 warps)
  - Saves 84 dispatches + 84 barriers per token (42 layers × 2 ops)
  - Shader uses shared memory cross-warp reduction for sum-of-squares

- [x] **GeLUMul + Q8_1 Quantization** — `gelumul_quantize_q8_1.comp` (multi-WG, K/32 workgroups)
  - Saves 42 dispatches + 42 barriers per token (42 layers × 1 op)
  - Rewritten from single-WG (too slow) to 320 workgroups

---

## Remaining Optimizations

### Priority 1: Dispatch/Barrier Overhead Reduction

Current: 1000 dispatches, 760 barriers per decode token  
Target: Reduce by 200+ dispatches to save ~1-2ms

- [ ] **PostAttentionNorm + Q8_1 Quantization fusion** (O-projection input)
  - PostAttentionLayerNorm → QuantizeActivation → Q8_1 GEMV for O-proj
  - Saves 42 dispatches + 42 barriers (1 per layer)
  - Similar to existing RmsNorm+Q8_1 fusion pattern

- [ ] **PostFeedforwardNorm + Q8_1 Quantization fusion** (if applicable)
  - Check if post-feedforward norm feeds into a Q8_1 GEMV path

- [ ] **Per-layer input dispatch reduction**
  - Current: 5 dispatches + 4 barriers per layer for per-layer-input (SlicePerLayer, gate/up projection, GeLUMul, RmsNormResidual)
  - Investigate fusing SlicePerLayer into the first GEMV dispatch

- [ ] **Attention K/V projection fusion**
  - K and V projections are independent — can share activation quantization
  - Single QuantizeActivation + 2 GEMVs instead of separate quantize+GEMV per projection

### Priority 2: CPU-GPU Overlap

Current CPU overhead: 1.61 ms/tok (12% of total latency)

- [ ] **Double buffering / async command recording**
  - Record commands for token N+1 while GPU executes token N
  - Potential savings: ~1.5 ms/tok (hiding CPU overhead entirely)
  - Requires: separate command buffer pools, fence-based synchronization

- [ ] **Descriptor set pre-allocation**
  - Pre-allocate descriptor sets for common dispatch patterns
  - Reduces per-dispatch CPU cost

### Priority 3: Shader-Level Optimization

- [ ] **GEMV tile size exploration for Q8_0/Q8_1 DP4a**
  - Current: 32×4 WG (128 threads, 4 rows/WG)
  - Try: 32×2 WG (64 threads, higher occupancy) for small matrices (attention projections)
  - Try: 32×8 WG (256 threads) for large matrices (MLP 10240×2560)
  - Note: Previous 32×8 attempt showed no improvement; re-evaluate with Q8_0 model

- [ ] **RmsNorm+Q8_1 further optimization**
  - Try 512 threads (16 warps) for hidden=2560 → only 5 iterations in Phase 1
  - Benchmark: more threads vs less iterations tradeoff

- [ ] **Embedding lookup optimization**
  - `embedding_q8_0.comp` → check if already optimal for vocab=262144

### Priority 4: Algorithmic / Architecture

- [ ] **KV-shared layers (24-41) optimization**
  - 18 layers share KV cache — investigate if KV projection can be cached across layers
  - First occurrence computes K/V, subsequent layers reuse without re-computing

- [ ] **Speculative decoding**
  - Draft model generates multiple candidate tokens → main model verifies in batch
  - Converts multiple sequential decode steps into fewer batch operations
  - Higher throughput if batch GEMM is more bandwidth-efficient

- [ ] **Flash decoding for long sequences**
  - Current: fused attention decode shader
  - For long KV caches: split across workgroups for parallel reduction

---

## Proven Ineffective (Do Not Retry)

- ❌ **Inline DP4a** (gemm_q8_0_dp4a_mv.comp) — Re-reads float activation (4× larger than Q8_1) per GEMV row. 54.45 tok/s → slower than separate quantize+DP4a
- ❌ **GEMV shared memory activation cache** — Barrier overhead + reduced occupancy (11.5KB shared → fewer WGs/SM). 55.64 tok/s with FP16 model
- ❌ **GEMV 32×8 threads** — No improvement over 32×4 for this model size
- ❌ **Single-WG fused shaders** (32 threads only) — Causes massive GPU underutilization (1 SM out of ~64). Always use multi-WG or ≥256 threads

---

## Benchmark Command

```powershell
cd p:\MyWorks\IgnisCore
dotnet run --project src -c Release -- --model-dir models\gemma-4-e4b-it --gguf-type q8_0 --prompt "The quick brown fox" --max-tokens 80 --benchmark
```

**Note**: CLI flag is `--model-dir` (NOT `--model`). Previous benchmark used wrong flag and fell back to FP16 model.

---

## Theoretical Limits

| Speed | Bandwidth Required | Efficiency | Notes |
|---|---|---|---|
| 74 tok/s (current) | 314 GB/s | 70% | Sustained laptop clocks |
| 85 tok/s | 361 GB/s | 81% | Dispatch overhead eliminated |
| 90 tok/s | 382 GB/s | 85% | +CPU overlap |
| 106 tok/s | 450 GB/s | 100% | Theoretical max (zero overhead) |

Weight data per decode token: ~4.25 GB (Q8_0 format)

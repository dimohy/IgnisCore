using System.Reflection;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IgnisCore.Gpu;

/// <summary>
/// GPU 텐서 연산을 디스패치하는 래퍼. 각 연산마다 Compute Pipeline을 캐싱하고 재사용한다.
/// </summary>
public sealed unsafe class TensorOps : IDisposable
{
    private readonly VulkanContext _ctx;
    private readonly BufferManager _bufferManager;
    private readonly Dictionary<string, ComputePipeline> _pipelines = [];
    private bool _disposed;

    // Batch command recording state
    private CommandBuffer _batchCmd;
    private bool _batchActive;
    private bool _batchHasDispatches;
    private readonly List<CommandBuffer> _submittedCmds = [];
    private bool _requireNextBarrier;
    private Pipeline _lastBoundPipeline;
    private int _batchDispatchCount;
    private int _batchBarrierCount;

    // Descriptor set caching: reuse across decode tokens (buffers are static)
    private bool _dsCacheEnabled;

    // Sequential descriptor set replay for decode
    private readonly List<DescriptorSet> _dsReplayList = [];
    private readonly List<int> _dsReplayPipelineIds = [];
    private readonly List<ulong[]> _dsReplayBufferHandles = [];
    private bool _dsReplayRecording; // true = first pass, recording DS sequence
    private bool _dsReplayActive;    // true = subsequent passes, replaying

    // Profiling: CPU record vs GPU execute
    public double LastCpuRecordMs { get; private set; }
    public double LastGpuExecuteMs { get; private set; }
    public double LastCleanupMs { get; private set; }
    public int LastDispatchCount { get; private set; }
    public int LastBarrierCount { get; private set; }
    public int LastDsCacheHits { get; private set; }
    public int LastDsCacheMisses { get; private set; }

    public VulkanContext Context => _ctx;
    public BufferManager BufferManager => _bufferManager;

    /// <summary>
    /// Enable descriptor set caching for decode.
    /// When enabled, descriptor sets are reused across tokens (buffers are static in decode).
    /// </summary>
    public bool DescriptorCacheEnabled
    {
        get => _dsCacheEnabled;
        set
        {
            if (_dsCacheLocked && !value)
            {
                _dsCacheEnabled = false;
                return;
            }
            if (_dsCacheLocked && value)
            {
                // Locked off: ignore enable attempts.
                return;
            }
            _dsCacheEnabled = value;
        }
    }

    private bool _dsCacheLocked;

    /// <summary>
    /// Permanently disable the descriptor-set replay cache (safety fallback).
    /// Use when replay desyncs cause IndexOutOfRange during long decodes.
    /// </summary>
    public void DisableDescriptorCache()
    {
        _dsCacheLocked = true;
        _dsCacheEnabled = false;
        InvalidateDescriptorCache();
    }

    /// <summary>
    /// Invalidate the descriptor set cache (call when buffers change, e.g., prefill resize).
    /// Resets pools to free all cached descriptor sets, then clears the replay list.
    /// </summary>
    public void InvalidateDescriptorCache()
    {
        if (_dsReplayList.Count > 0)
        {
            foreach (var pipeline in _pipelines.Values)
                pipeline.ResetPool();
        }
        _dsReplayList.Clear();
        _dsReplayPipelineIds.Clear();
        _dsReplayBufferHandles.Clear();
        _dsReplayActive = false;
        _dsReplayRecording = false;

        ComputePipeline.ReplayActive = false;
        ComputePipeline.ReplayRecording = false;
        ComputePipeline.ReplayList = null;
        ComputePipeline.ReplayPipelineIds = null;
        ComputePipeline.ReplayBufferHandles = null;
        ComputePipeline.ReplayIdx = 0;
        ComputePipeline.ReplayDesynced = false;
    }

    public TensorOps(VulkanContext ctx, BufferManager bufferManager)
    {
        _ctx = ctx;
        _bufferManager = bufferManager;
    }

    /// <summary>
    /// GeLU (tanh 근사) — input → output (원소별)
    /// </summary>
    public void GeLU(Buffer input, Buffer output, uint count, ulong bufferSize)
    {
        var pipeline = GetOrCreatePipeline("gelu", 2);
        DispatchUnary(pipeline, input, output, count, bufferSize);
    }

    /// <summary>
    /// Fused GeLU + ElementwiseMul: out = gelu(gate) * up.
    /// Eliminates one dispatch + barrier vs separate GeLU + Mul.
    /// </summary>
    public void GeLUMul(Buffer gate, Buffer up, Buffer output, uint count,
        ulong gateSize, ulong upSize, ulong outSize)
    {
        var pipeline = GetOrCreatePipeline("gelu_mul", 3);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, gate, gateSize),
            (1, up, upSize),
            (2, output, outSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);
        DispatchCompute(pipeline, ds, &count, sizeof(uint), (count + 255) / 256, 1, 1);
    }

    /// <summary>
    /// SiLU (Swish) — input → output (원소별)
    /// </summary>
    public void SiLU(Buffer input, Buffer output, uint count, ulong bufferSize)
    {
        var pipeline = GetOrCreatePipeline("silu", 2);
        DispatchUnary(pipeline, input, output, count, bufferSize);
    }

    /// <summary>
    /// Residual Add — c = a + b (원소별)
    /// </summary>
    public void ResidualAdd(Buffer a, Buffer b, Buffer c, uint count, ulong bufferSize)
    {
        var pipeline = GetOrCreatePipeline("residual_add", 3);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, bufferSize),
            (1, b, bufferSize),
            (2, c, bufferSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);
        DispatchCompute(pipeline, ds, &count, sizeof(uint), (count + 255) / 256, 1, 1);
    }

    /// <summary>
    /// GEMM — C = A × B, A는 M×K, B는 K×N
    /// </summary>
    public void Gemm(Buffer a, Buffer b, Buffer c, uint M, uint N, uint K,
        ulong sizeA, ulong sizeB, ulong sizeC)
    {
        var pipeline = GetOrCreatePipeline("gemm", 3, pushConstantSize: 12); // 3 × uint
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, sizeA),
            (1, b, sizeB),
            (2, c, sizeC),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[3];
        pc[0] = M; pc[1] = N; pc[2] = K;
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 12, (N + 15) / 16, (M + 15) / 16, 1);
        }
    }

    /// <summary>
    /// RMSNorm — 각 행(벡터)별 RMS 정규화. rows개 벡터, 각 dim 차원.
    /// </summary>
    public void RmsNorm(Buffer input, Buffer weight, Buffer output, uint rows, uint dim, float eps,
        ulong inputSize, ulong weightSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("rmsnorm", 3, pushConstantSize: 8); // uint + float = 8
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, weight, weightSize),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        // Push constants: dim (uint) + eps (float)
        Span<byte> pc = stackalloc byte[8];
        MemoryMarshal.Write(pc, dim);
        MemoryMarshal.Write(pc[4..], eps);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 8, rows, 1, 1);
        }
    }

    // Fused RmsNorm + ResidualAdd + Scale: output = (residual + rms_norm(input, weight)) * scale
    public void RmsNormResidual(Buffer input, Buffer weight, Buffer residual, Buffer output,
        uint rows, uint dim, float eps,
        ulong inputSize, ulong weightSize, ulong residualSize, ulong outputSize,
        float scale = 1.0f)
    {
        var pipeline = GetOrCreatePipeline("rmsnorm_residual", 4, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, weight, weightSize),
            (2, residual, residualSize),
            (3, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[12];
        MemoryMarshal.Write(pc, dim);
        MemoryMarshal.Write(pc[4..], eps);
        MemoryMarshal.Write(pc[8..], scale);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 12, rows, 1, 1);
        }
    }

    /// <summary>
    /// Softmax — 각 행별 softmax. rows개 벡터, 각 dim 차원.
    /// </summary>
    public void Softmax(Buffer input, Buffer output, uint rows, uint dim,
        ulong inputSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("softmax", 2, pushConstantSize: 4);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        uint dimCopy = dim;
        DispatchCompute(pipeline, ds, &dimCopy, 4, rows, 1, 1);
    }

    /// <summary>
    /// Transpose between [S, H, D] and [H, S, D] layouts.
    /// direction=0: [S, H, D] -> [H, S, D] (before RoPE/attention)
    /// direction=1: [H, S, D] -> [S, H, D] (after attention, before o_proj)
    /// </summary>
    public void TransposeHeads(Buffer input, Buffer output, uint numHeads, uint seqLen, uint headDim,
        uint direction, ulong bufferSize)
    {
        var pipeline = GetOrCreatePipeline("transpose_heads", 2, pushConstantSize: 16);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, bufferSize),
            (1, output, bufferSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[4];
        pc[0] = numHeads; pc[1] = seqLen; pc[2] = headDim; pc[3] = direction;
        fixed (uint* pPC = pc)
        {
            uint total = numHeads * seqLen * headDim;
            DispatchCompute(pipeline, ds, pPC, 16, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// RoPE — Q 또는 K에 Rotary Position Embedding 적용.
    /// </summary>
    public void RoPE(Buffer input, Buffer output, uint numHeads, uint seqLen, uint headDim,
        uint ropeDim, float theta, uint posOffset, ulong bufferSize)
    {
        var pipeline = GetOrCreatePipeline("rope", 2, pushConstantSize: 24); // 5*uint + 1*float = 24
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, bufferSize),
            (1, output, bufferSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        // Push constants: num_heads, seq_len, head_dim, rope_dim (uint), theta (float), pos_offset (uint)
        Span<byte> pc = stackalloc byte[24];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], ropeDim);
        MemoryMarshal.Write(pc[16..], theta);
        MemoryMarshal.Write(pc[20..], posOffset);
        fixed (byte* pPC = pc)
        {
            uint totalPairs = numHeads * seqLen * (ropeDim / 2);
            DispatchCompute(pipeline, ds, pPC, 24, (totalPairs + 255) / 256, 1, 1);
        }
    }

    // Fused RMSNorm + RoPE for decode (seqLen=1): saves one dispatch + barrier
    public void RmsNormRoPE(Buffer input, Buffer weight, Buffer output,
        uint numHeads, uint headDim, float eps,
        uint ropeDim, float theta, uint posOffset,
        ulong inputSize, ulong weightSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("rmsnorm_rope", 3, pushConstantSize: 20);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, weight, weightSize),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[20];
        MemoryMarshal.Write(pc, headDim);
        MemoryMarshal.Write(pc[4..], eps);
        MemoryMarshal.Write(pc[8..], ropeDim);
        MemoryMarshal.Write(pc[12..], theta);
        MemoryMarshal.Write(pc[16..], posOffset);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 20, numHeads, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + Transpose [S*H, D] → [H, S, D] + optional RoPE.
    /// Replaces separate RmsNorm + TransposeInPlace (2 dispatches) + RoPE.
    /// Each WG handles one (head, position) pair. ropeDim=0 disables RoPE.
    /// </summary>
    public void NormTransposeRoPE(Buffer input, Buffer normWeight, Buffer output,
        uint numHeads, uint seqLen, uint headDim, float eps,
        uint ropeDim, float ropeTheta, uint posOffset,
        ulong inputSize, ulong normSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("norm_transpose_rope", 3, pushConstantSize: 28);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, normWeight, normSize),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[28];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], eps);
        MemoryMarshal.Write(pc[16..], ropeDim);
        MemoryMarshal.Write(pc[20..], ropeTheta);
        MemoryMarshal.Write(pc[24..], posOffset);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 28, numHeads * seqLen, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + Transpose + optional RoPE with dual output: FP32 for
    /// TurboQuant encode and FP16 for FP16-KV FlashAttention.
    /// </summary>
    public void NormTransposeRoPEDualF16(Buffer input, Buffer normWeight, Buffer output, Buffer outputFp16,
        uint numHeads, uint seqLen, uint headDim, float eps,
        uint ropeDim, float ropeTheta, uint posOffset,
        ulong inputSize, ulong normSize, ulong outputSize, ulong outputFp16Size)
    {
        var pipeline = GetOrCreatePipeline("norm_transpose_rope_dual_f16", 4, pushConstantSize: 28);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, normWeight, normSize),
            (2, output, outputSize),
            (3, outputFp16, outputFp16Size),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[28];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], eps);
        MemoryMarshal.Write(pc[16..], ropeDim);
        MemoryMarshal.Write(pc[20..], ropeTheta);
        MemoryMarshal.Write(pc[24..], posOffset);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 28, numHeads * seqLen, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + Transpose + RoPE with freq_factors (proportional RoPE).
    /// </summary>
    public void NormTransposeRoPEFF(Buffer input, Buffer normWeight, Buffer output, Buffer freqFactors,
        uint numHeads, uint seqLen, uint headDim, float eps,
        uint ropeDim, float ropeTheta, uint posOffset,
        ulong inputSize, ulong normSize, ulong outputSize, ulong ffSize)
    {
        var pipeline = GetOrCreatePipeline("norm_transpose_rope_ff", 4, pushConstantSize: 28);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, normWeight, normSize),
            (2, output, outputSize),
            (3, freqFactors, ffSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[28];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], eps);
        MemoryMarshal.Write(pc[16..], ropeDim);
        MemoryMarshal.Write(pc[20..], ropeTheta);
        MemoryMarshal.Write(pc[24..], posOffset);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 28, numHeads * seqLen, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + Transpose + proportional RoPE with dual output: FP32 for
    /// TurboQuant encode and FP16 for FP16-KV FlashAttention.
    /// </summary>
    public void NormTransposeRoPEFFDualF16(Buffer input, Buffer normWeight, Buffer output, Buffer freqFactors, Buffer outputFp16,
        uint numHeads, uint seqLen, uint headDim, float eps,
        uint ropeDim, float ropeTheta, uint posOffset,
        ulong inputSize, ulong normSize, ulong outputSize, ulong ffSize, ulong outputFp16Size)
    {
        var pipeline = GetOrCreatePipeline("norm_transpose_rope_ff_dual_f16", 5, pushConstantSize: 28);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, normWeight, normSize),
            (2, output, outputSize),
            (3, freqFactors, ffSize),
            (4, outputFp16, outputFp16Size),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[28];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], eps);
        MemoryMarshal.Write(pc[16..], ropeDim);
        MemoryMarshal.Write(pc[20..], ropeTheta);
        MemoryMarshal.Write(pc[24..], posOffset);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 28, numHeads * seqLen, 1, 1);
        }
    }

    // RoPE with freq_factors (proportional RoPE for GGUF models with rope_freqs.weight)
    public void RoPEFF(Buffer input, Buffer output, Buffer freqFactors,
        uint numHeads, uint seqLen, uint headDim,
        uint ropeDim, float theta, uint posOffset,
        ulong bufferSize, ulong ffSize)
    {
        var pipeline = GetOrCreatePipeline("rope_ff", 3, pushConstantSize: 24);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, bufferSize),
            (1, output, bufferSize),
            (2, freqFactors, ffSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[24];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], ropeDim);
        MemoryMarshal.Write(pc[16..], theta);
        MemoryMarshal.Write(pc[20..], posOffset);
        fixed (byte* pPC = pc)
        {
            uint totalPairs = numHeads * seqLen * (ropeDim / 2);
            DispatchCompute(pipeline, ds, pPC, 24, (totalPairs + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// Flash Attention for prefill: fused Score + Online Softmax + Value.
    /// Outputs in [qLen, numQHeads, headDim] (seq-first) — no reverse transpose needed.
    /// </summary>
    public void FlashAttentionPrefill(Buffer q, Buffer kCache, Buffer vCache, Buffer output,
        uint numQHeads, uint numKvHeads, uint qLen, uint kvLen, uint headDim,
        float scale, uint slidingWindow, uint posOffset, uint maxSeqLen,
        ulong qSize, ulong kCacheSize, ulong vCacheSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("flash_attn_prefill", 4, pushConstantSize: 36);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, q, qSize),
            (1, kCache, kCacheSize),
            (2, vCache, vCacheSize),
            (3, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[36];
        MemoryMarshal.Write(pc, numQHeads);
        MemoryMarshal.Write(pc[4..], numKvHeads);
        MemoryMarshal.Write(pc[8..], qLen);
        MemoryMarshal.Write(pc[12..], kvLen);
        MemoryMarshal.Write(pc[16..], headDim);
        MemoryMarshal.Write(pc[20..], scale);
        MemoryMarshal.Write(pc[24..], slidingWindow);
        MemoryMarshal.Write(pc[28..], posOffset);
        MemoryMarshal.Write(pc[32..], maxSeqLen);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 36, numQHeads * qLen, 1, 1);
        }
    }

    // Fused RMSNorm + RoPE with freq_factors for decode (seqLen=1)
    public void RmsNormRoPEFF(Buffer input, Buffer weight, Buffer output, Buffer freqFactors,
        uint numHeads, uint headDim, float eps,
        uint ropeDim, float theta, uint posOffset,
        ulong inputSize, ulong weightSize, ulong outputSize, ulong ffSize)
    {
        var pipeline = GetOrCreatePipeline("rmsnorm_rope_ff", 4, pushConstantSize: 20);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, weight, weightSize),
            (2, output, outputSize),
            (3, freqFactors, ffSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[20];
        MemoryMarshal.Write(pc, headDim);
        MemoryMarshal.Write(pc[4..], eps);
        MemoryMarshal.Write(pc[8..], ropeDim);
        MemoryMarshal.Write(pc[12..], theta);
        MemoryMarshal.Write(pc[16..], posOffset);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 20, numHeads, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + RoPE + KV Cache Write (decode seqLen=1 only).
    /// Eliminates separate kv_cache_copy dispatch + barrier.
    /// Input: [numHeads * headDim], Output: cache[numHeads, maxSeqLen, headDim] at posOffset.
    /// For V norm: set ropeDim=0 to skip RoPE.
    /// </summary>
    public void RmsNormRoPEKvCache(Buffer input, Buffer weight, Buffer cache,
        uint numHeads, uint headDim, float eps,
        uint ropeDim, float theta, uint posOffset, uint maxSeqLen,
        ulong inputSize, ulong weightSize, ulong cacheSize)
    {
        var pipeline = GetOrCreatePipeline("rmsnorm_rope_kv_cache", 3, pushConstantSize: 24);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, weight, weightSize),
            (2, cache, cacheSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[24];
        MemoryMarshal.Write(pc, headDim);
        MemoryMarshal.Write(pc[4..], eps);
        MemoryMarshal.Write(pc[8..], ropeDim);
        MemoryMarshal.Write(pc[12..], theta);
        MemoryMarshal.Write(pc[16..], posOffset);
        MemoryMarshal.Write(pc[20..], maxSeqLen);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 24, numHeads, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + RoPE (with freq_factors) + KV Cache Write (decode seqLen=1 only).
    /// </summary>
    public void RmsNormRoPEKvCacheFF(Buffer input, Buffer weight, Buffer cache, Buffer freqFactors,
        uint numHeads, uint headDim, float eps,
        uint ropeDim, float theta, uint posOffset, uint maxSeqLen,
        ulong inputSize, ulong weightSize, ulong cacheSize, ulong ffSize)
    {
        var pipeline = GetOrCreatePipeline("rmsnorm_rope_kv_cache_ff", 4, pushConstantSize: 24);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, weight, weightSize),
            (2, cache, cacheSize),
            (3, freqFactors, ffSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[24];
        MemoryMarshal.Write(pc, headDim);
        MemoryMarshal.Write(pc[4..], eps);
        MemoryMarshal.Write(pc[8..], ropeDim);
        MemoryMarshal.Write(pc[12..], theta);
        MemoryMarshal.Write(pc[16..], posOffset);
        MemoryMarshal.Write(pc[20..], maxSeqLen);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 24, numHeads, 1, 1);
        }
    }

    // ─── Phase 4: 추론 파이프라인용 연산 ───

    /// <summary>
    /// Embedding Lookup — 토큰 ID 배열 → 임베딩 벡터 배열.
    /// embeddingTable: [vocab_size, dim], tokenIds: [seq_len] (uint), output: [seq_len, dim]
    /// </summary>
    public void Embedding(Buffer embeddingTable, Buffer tokenIds, Buffer output,
        uint seqLen, uint dim, ulong tableSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("embedding", 3, pushConstantSize: 8);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, embeddingTable, tableSize),
            (1, tokenIds, seqLen * sizeof(uint)),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[8];
        MemoryMarshal.Write(pc, seqLen);
        MemoryMarshal.Write(pc[4..], dim);
        fixed (byte* pPC = pc)
        {
            uint total = seqLen * dim;
            DispatchCompute(pipeline, ds, pPC, 8, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// Embedding Lookup with FP16 table — token IDs → FP32 vectors.
    /// embeddingTableFP16: [vocab_size, dim] stored as packed FP16 (uint[])
    /// </summary>
    public void EmbeddingFP16(Buffer embeddingTableFP16, Buffer tokenIds, Buffer output,
        uint seqLen, uint dim, ulong tableSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("embedding_fp16", 3, pushConstantSize: 8);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, embeddingTableFP16, tableSize),
            (1, tokenIds, seqLen * sizeof(uint)),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[8];
        MemoryMarshal.Write(pc, seqLen);
        MemoryMarshal.Write(pc[4..], dim);
        fixed (byte* pPC = pc)
        {
            uint total = seqLen * dim;
            DispatchCompute(pipeline, ds, pPC, 8, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// Embedding Lookup with BF16 table — token IDs → FP32 vectors.
    /// GPU-side BF16→FP32 dequant via uintBitsToFloat(u &lt;&lt; 16).
    /// </summary>
    public void EmbeddingBF16(Buffer embeddingTableBF16, Buffer tokenIds, Buffer output,
        uint seqLen, uint dim, ulong tableSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("embedding_bf16", 3, pushConstantSize: 8);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, embeddingTableBF16, tableSize),
            (1, tokenIds, seqLen * sizeof(uint)),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[8];
        MemoryMarshal.Write(pc, seqLen);
        MemoryMarshal.Write(pc[4..], dim);
        fixed (byte* pPC = pc)
        {
            uint total = seqLen * dim;
            DispatchCompute(pipeline, ds, pPC, 8, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// Scale — output[i] = input[i] * scale. Gemma는 임베딩에 sqrt(hidden_size)를 곱한다.
    /// </summary>
    public void Scale(Buffer input, Buffer output, uint count, float scale, ulong bufferSize)
    {
        var pipeline = GetOrCreatePipeline("scale", 2, pushConstantSize: 8);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, bufferSize),
            (1, output, bufferSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[8];
        MemoryMarshal.Write(pc, count);
        MemoryMarshal.Write(pc[4..], scale);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 8, (count + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// GPU-side ArgMax — finds the index of the maximum value in a float buffer.
    /// Two-pass parallel reduction: (1) each WG reduces to partial max, (2) single WG reduces partials.
    /// scratchBuf must be at least ceil(count/1024)*8 bytes.
    /// After completion, scratchBuf[0] contains the uint argmax index.
    /// </summary>
    public void ArgMax(Buffer input, Buffer scratchBuf,
        uint count, ulong inputSize, ulong scratchSize)
    {
        var pipeline = GetOrCreatePipeline("argmax", 2, pushConstantSize: 8);
        uint numWG = (count + 1023) / 1024;

        // Pass 1: logits → partial max (val, idx pairs)
        {
            var ds = pipeline.AllocateDescriptorSet();
            ReadOnlySpan<(uint, Buffer, ulong)> bindings =
            [
                (0, input, inputSize),
                (1, scratchBuf, scratchSize),
            ];
            pipeline.UpdateDescriptorSet(ds, bindings);

            Span<byte> pc = stackalloc byte[8];
            MemoryMarshal.Write(pc, count);
            MemoryMarshal.Write(pc[4..], 0u); // pass = 0
            fixed (byte* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 8, numWG, 1, 1);
            }
        }

        // Barrier between pass 1 and pass 2
        InsertBarrier();

        // Pass 2: partial max → single result index (written to scratchBuf[0])
        {
            var ds = pipeline.AllocateDescriptorSet();
            ReadOnlySpan<(uint, Buffer, ulong)> bindings =
            [
                (0, scratchBuf, scratchSize), // binding 0 not read in pass2
                (1, scratchBuf, scratchSize),
            ];
            pipeline.UpdateDescriptorSet(ds, bindings);

            Span<byte> pc = stackalloc byte[8];
            MemoryMarshal.Write(pc, numWG);
            MemoryMarshal.Write(pc[4..], 1u); // pass = 1
            fixed (byte* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 8, 1, 1, 1);
            }
        }
    }

    /// <summary>
    /// Elementwise Multiply — c[i] = a[i] * b[i]. MLP의 gated activation에 사용.
    /// </summary>
    public void ElementwiseMul(Buffer a, Buffer b, Buffer c, uint count, ulong bufferSize)
    {
        var pipeline = GetOrCreatePipeline("mul", 3);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, bufferSize),
            (1, b, bufferSize),
            (2, c, bufferSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);
        DispatchCompute(pipeline, ds, &count, sizeof(uint), (count + 255) / 256, 1, 1);
    }

    /// <summary>
    /// Attention Score — Q × K^T / sqrt(d) with causal mask and optional sliding window.
    /// Q: [num_q_heads, q_len, head_dim], K: [num_kv_heads, kv_len, head_dim]
    /// scores: [num_q_heads, q_len, kv_len]
    /// </summary>
    public void AttentionScore(Buffer q, Buffer k, Buffer scores,
        uint numQHeads, uint numKvHeads, uint qLen, uint kvLen, uint headDim,
        uint slidingWindow, uint posOffset, uint maxSeqLen,
        ulong qSize, ulong kSize, ulong scoresSize,
        float scaling = 1.0f)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, q, qSize),
            (1, k, kSize),
            (2, scores, scoresSize),
        ];

        float invSqrtDim = scaling;

        Span<byte> pc = stackalloc byte[36];
        MemoryMarshal.Write(pc, numQHeads);
        MemoryMarshal.Write(pc[4..], numKvHeads);
        MemoryMarshal.Write(pc[8..], qLen);
        MemoryMarshal.Write(pc[12..], kvLen);
        MemoryMarshal.Write(pc[16..], headDim);
        MemoryMarshal.Write(pc[20..], invSqrtDim);
        MemoryMarshal.Write(pc[24..], slidingWindow);
        MemoryMarshal.Write(pc[28..], posOffset);
        MemoryMarshal.Write(pc[32..], maxSeqLen);

        if (qLen == 1)
        {
            // Decode specialization: 256 threads, Q in shared memory
            var pipeline = GetOrCreatePipeline("attention_score_mv", 3, pushConstantSize: 36);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (byte* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 36,
                    (kvLen + 255) / 256, numQHeads, 1);
            }
        }
        else
        {
            // Prefill: 16x16 tiled
            var pipeline = GetOrCreatePipeline("attention_score", 3, pushConstantSize: 36);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (byte* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 36,
                    (kvLen + 15) / 16, (qLen + 15) / 16, numQHeads);
            }
        }
    }

    /// <summary>
    /// Attention Value — out[h][q][d] = sum_k(attn_weights[h][q][k] * V[kv_h][k][d]).
    /// attn_weights: [num_q_heads, q_len, kv_len], V: [num_kv_heads, kv_len, head_dim]
    /// out: [num_q_heads, q_len, head_dim]
    /// </summary>
    public void AttentionValue(Buffer attnWeights, Buffer v, Buffer output,
        uint numQHeads, uint numKvHeads, uint qLen, uint kvLen, uint headDim,
        uint maxSeqLen,
        ulong weightsSize, ulong vSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("attention_value", 3, pushConstantSize: 24);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, attnWeights, weightsSize),
            (1, v, vSize),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[24];
        MemoryMarshal.Write(pc, numQHeads);
        MemoryMarshal.Write(pc[4..], numKvHeads);
        MemoryMarshal.Write(pc[8..], qLen);
        MemoryMarshal.Write(pc[12..], kvLen);
        MemoryMarshal.Write(pc[16..], headDim);
        MemoryMarshal.Write(pc[20..], maxSeqLen);
        fixed (byte* pPC = pc)
        {
            uint total = numQHeads * qLen * headDim;
            DispatchCompute(pipeline, ds, pPC, 24, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// Softmax — 각 행별 softmax (attention 전체 head 한 번에 처리).
    /// input/output: [totalRows, dim]
    /// </summary>
    public void SoftmaxBatched(Buffer input, Buffer output, uint totalRows, uint dim,
        ulong bufferSize)
    {
        Softmax(input, output, totalRows, dim, bufferSize, bufferSize);
    }

    /// <summary>
    /// Fused Attention Decode: score + softmax + weighted-V in single dispatch.
    /// For decode path (qLen=1) only. One workgroup per query head.
    /// Q: [num_q_heads, 1, head_dim], K/V cache: [num_kv_heads, max_seq_len, head_dim]
    /// output: [num_q_heads, 1, head_dim]
    /// </summary>
    public void FusedAttentionDecode(Buffer q, Buffer kCache, Buffer vCache, Buffer output,
        uint numQHeads, uint numKvHeads, uint kvLen, uint headDim,
        float scaling, uint slidingWindow, uint posOffset, uint maxSeqLen,
        ulong qSize, ulong kCacheSize, ulong vCacheSize, ulong outSize)
    {
        var pipeline = GetOrCreatePipeline("fused_attention_decode", 4, pushConstantSize: 32);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, q, qSize),
            (1, kCache, kCacheSize),
            (2, vCache, vCacheSize),
            (3, output, outSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[32];
        MemoryMarshal.Write(pc, numQHeads);
        MemoryMarshal.Write(pc[4..], numKvHeads);
        MemoryMarshal.Write(pc[8..], kvLen);
        MemoryMarshal.Write(pc[12..], headDim);
        MemoryMarshal.Write(pc[16..], scaling);
        MemoryMarshal.Write(pc[20..], slidingWindow);
        MemoryMarshal.Write(pc[24..], posOffset);
        MemoryMarshal.Write(pc[28..], maxSeqLen);
        fixed (byte* pPC = pc)
        {
            // One workgroup per query head
            DispatchCompute(pipeline, ds, pPC, 32, numQHeads, 1, 1);
        }
    }

    /// <summary>
    /// KV Cache Copy — 새로 계산된 K/V 벡터를 KV 캐시의 지정 위치에 복사.
    /// src: [num_heads, seq_len, head_dim], dst: [num_heads, max_seq_len, head_dim]
    /// </summary>
    public void KvCacheCopy(Buffer src, Buffer dst, uint numHeads, uint seqLen,
        uint headDim, uint maxSeqLen, uint posOffset, ulong srcSize, ulong dstSize)
    {
        var pipeline = GetOrCreatePipeline("kv_cache_copy", 2, pushConstantSize: 20);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, src, srcSize),
            (1, dst, dstSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[20];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], maxSeqLen);
        MemoryMarshal.Write(pc[16..], posOffset);
        fixed (byte* pPC = pc)
        {
            uint total = numHeads * seqLen * headDim;
            DispatchCompute(pipeline, ds, pPC, 20, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// KV Cache Copy (FP32 -> FP16): converts activations to FP16 while writing
    /// to halve KV cache memory/bandwidth. Layout identical to KvCacheCopy.
    /// </summary>
    public void KvCacheCopyFp16(Buffer src, Buffer dst, uint numHeads, uint seqLen,
        uint headDim, uint maxSeqLen, uint posOffset, ulong srcSize, ulong dstSize)
    {
        var shaderName = Environment.GetEnvironmentVariable("IGNIS_USE_TYPED_FP16_KV_COPY") == "1"
            ? "kv_cache_copy_fp16"
            : "kv_cache_copy_fp16_packed";
        var pipeline = GetOrCreatePipeline(shaderName, 2, pushConstantSize: 20);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, src, srcSize),
            (1, dst, dstSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[20];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], seqLen);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], maxSeqLen);
        MemoryMarshal.Write(pc[16..], posOffset);
        fixed (byte* pPC = pc)
        {
            uint total = shaderName == "kv_cache_copy_fp16_packed"
                ? (numHeads * seqLen * headDim) / 2
                : numHeads * seqLen * headDim;
            DispatchCompute(pipeline, ds, pPC, 20, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// Flash Attention reading FP16 KV cache (dequantizes on read).
    /// Same algorithm and binding layout as FlashAttentionPrefill.
    /// </summary>
    /// <summary>
    /// If true, use the BC=32 variant shader (4x fewer outer-loop iterations/barriers).
    /// Set via CLI --fa-bc32 for A/B benchmarking.
    /// </summary>
    public static bool UseFlashAttnBc32 { get; set; } = false;

    /// <summary>
    /// Split-K factor for decode Flash Attention (0 or 1 = disabled). Values 2/4/8 are typical.
    /// Only applies to FP16-KV path, qLen=1.
    /// </summary>
    public static uint DecodeSplitK { get; set; } = 16;

    public void FlashAttentionPrefillFp16Kv(Buffer q, Buffer kCache, Buffer vCache, Buffer output,
        uint numQHeads, uint numKvHeads, uint qLen, uint kvLen, uint headDim,
        float scale, uint slidingWindow, uint posOffset, uint maxSeqLen,
        ulong qSize, ulong kCacheSize, ulong vCacheSize, ulong outputSize)
    {
        var shaderName = UseFlashAttnBc32 ? "flash_attn_prefill_fp16kv_bc32" : "flash_attn_prefill_fp16kv";
        var pipeline = GetOrCreatePipeline(shaderName, 4, pushConstantSize: 36);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, q, qSize),
            (1, kCache, kCacheSize),
            (2, vCache, vCacheSize),
            (3, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[36];
        MemoryMarshal.Write(pc, numQHeads);
        MemoryMarshal.Write(pc[4..], numKvHeads);
        MemoryMarshal.Write(pc[8..], qLen);
        MemoryMarshal.Write(pc[12..], kvLen);
        MemoryMarshal.Write(pc[16..], headDim);
        MemoryMarshal.Write(pc[20..], scale);
        MemoryMarshal.Write(pc[24..], slidingWindow);
        MemoryMarshal.Write(pc[28..], posOffset);
        MemoryMarshal.Write(pc[32..], maxSeqLen);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 36, numQHeads * qLen, 1, 1);
        }
    }

    /// <summary>
    /// FlashAttention Prefill using NVIDIA CoopMat2. Same I/O layout as
    /// <see cref="FlashAttentionPrefillFp16Kv"/>. k_num=1 only (no split-K) in
    /// this initial integration — passes a dummy sink binding (not read when
    /// SINK_ENABLE spec constant is 0).
    /// </summary>
    public void FlashAttentionPrefillCm2(Buffer q, Buffer kCache, Buffer vCache, Buffer output, Buffer scratch, Buffer preserve,
        uint numQHeads, uint numKvHeads, uint qLen, uint kvLen, uint headDim,
        float scale, uint slidingWindow, uint posOffset, uint maxSeqLen,
        ulong qSize, ulong kCacheSize, ulong vCacheSize, ulong outputSize, ulong scratchSize, ulong preserveSize)
    {
        if (headDim != 256 && headDim != 512)
        {
            throw new InvalidOperationException("FA-CM2 llama-style shader currently requires headDim=256 or headDim=512.");
        }

        // 5 bindings: Q, K, V, Sinks (dummy), O. 40-byte push constants.
        // The shader processes the full 256-wide value vector in one CoopMat2 tile,
        // matching llama.cpp's flash_attn_cm2 layout instead of the previous chunked
        // scratch-reload diagnostic path.
        _ = scratch;
        _ = preserve;
        _ = scratchSize;
        _ = preserveSize;

        var pipeline = GetOrCreateFlashAttentionCm2Pipeline(headDim);
        var ds = pipeline.AllocateDescriptorSet();
        // Sinks binding is not read when Flags=0; bind Q as a harmless placeholder.
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, q, qSize),
            (1, kCache, kCacheSize),
            (2, vCache, vCacheSize),
            (3, q, qSize), // dummy sinks
            (4, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[40];
        MemoryMarshal.Write(pc,        numQHeads);
        MemoryMarshal.Write(pc[4..],   numKvHeads);
        MemoryMarshal.Write(pc[8..],   qLen);
        MemoryMarshal.Write(pc[12..],  kvLen);
        MemoryMarshal.Write(pc[16..],  posOffset);
        MemoryMarshal.Write(pc[20..],  maxSeqLen);
        MemoryMarshal.Write(pc[24..],  slidingWindow);
        MemoryMarshal.Write(pc[28..],  kvLen);        // split_kv: full KV range when k_num = 1
        MemoryMarshal.Write(pc[32..],  (uint)1);      // k_num = 1
        MemoryMarshal.Write(pc[36..],  scale);

        const uint Br = 64;
        uint Tr = (qLen + Br - 1) / Br;

        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 40, Tr, numQHeads, 1);
        }
    }

    /// <summary>
    /// FlashAttention Prefill using NVIDIA CoopMat2 with Split-K over the KV axis.
    /// Writes partial O/L/M to <paramref name="partial"/> and reduces into final
    /// <paramref name="output"/>. Intended for long prefill where one KV pass per
    /// query tile under-utilizes the GPU.
    /// </summary>
    public void FlashAttentionPrefillCm2SplitK(Buffer q, Buffer kCache, Buffer vCache, Buffer partial, Buffer output,
        uint numQHeads, uint numKvHeads, uint qLen, uint kvLen, uint headDim,
        float scale, uint slidingWindow, uint posOffset, uint maxSeqLen, uint splitK,
        ulong qSize, ulong kCacheSize, ulong vCacheSize, ulong partialSize, ulong outputSize)
    {
        if (headDim != 256 && headDim != 512)
            throw new InvalidOperationException("FA-CM2 Split-K shader currently requires headDim=256 or headDim=512.");
        if (splitK < 2)
            throw new ArgumentOutOfRangeException(nameof(splitK), "Split-K prefill requires splitK >= 2.");

        var pipeline = GetOrCreateFlashAttentionCm2Pipeline(headDim);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, q, qSize),
            (1, kCache, kCacheSize),
            (2, vCache, vCacheSize),
            (3, q, qSize), // dummy sinks
            (4, partial, partialSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        const uint Br = 64;
        const uint Bc = 32;
        uint tr = (qLen + Br - 1) / Br;
        uint rawSplitKv = (kvLen + splitK - 1) / splitK;
        uint splitKv = ((rawSplitKv + Bc - 1) / Bc) * Bc;

        Span<byte> pc = stackalloc byte[40];
        MemoryMarshal.Write(pc,        numQHeads);
        MemoryMarshal.Write(pc[4..],   numKvHeads);
        MemoryMarshal.Write(pc[8..],   qLen);
        MemoryMarshal.Write(pc[12..],  kvLen);
        MemoryMarshal.Write(pc[16..],  posOffset);
        MemoryMarshal.Write(pc[20..],  maxSeqLen);
        MemoryMarshal.Write(pc[24..],  slidingWindow);
        MemoryMarshal.Write(pc[28..],  splitKv);
        MemoryMarshal.Write(pc[32..],  splitK);
        MemoryMarshal.Write(pc[36..],  scale);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 40, tr * splitK, numQHeads, 1);
        }

        InsertBarrier();

        var reduce = GetOrCreatePipeline("flash_attn_split_k_reduce_cm2", 3, pushConstantSize: 20);
        var dsReduce = reduce.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> reduceBindings =
        [
            (0, partial, partialSize),
            (1, q, qSize), // dummy sinks
            (2, output, outputSize),
        ];
        reduce.UpdateDescriptorSet(dsReduce, reduceBindings);

        Span<uint> pcReduce = stackalloc uint[5];
        pcReduce[0] = qLen;
        pcReduce[1] = numQHeads;
        pcReduce[2] = headDim;
        pcReduce[3] = splitK;
        pcReduce[4] = 0; // sinks disabled
        fixed (uint* pPC = pcReduce)
        {
            DispatchCompute(reduce, dsReduce, pPC, 20,
                qLen,
                numQHeads,
                (headDim + 31) / 32);
        }
    }

    private ComputePipeline GetOrCreateFlashAttentionCm2Pipeline(uint headDim)
    {
        if (headDim != 256 && headDim != 512)
            throw new ArgumentOutOfRangeException(nameof(headDim), "FA-CM2 supports headDim=256 or headDim=512.");

        string key = $"flash_attn_prefill_cm2_h{headDim}";
        if (_pipelines.TryGetValue(key, out var existing))
            return existing;

        var spirv = LoadShader("IgnisCore.Shaders.flash_attn_prefill_cm2.spv");

        Span<DescriptorSetLayoutBinding> layoutBindings = new DescriptorSetLayoutBinding[5];
        for (int i = 0; i < layoutBindings.Length; i++)
        {
            layoutBindings[i] = new DescriptorSetLayoutBinding
            {
                Binding = (uint)i,
                DescriptorType = DescriptorType.StorageBuffer,
                DescriptorCount = 1,
                StageFlags = ShaderStageFlags.ComputeBit,
            };
        }

        // Spec constant map: id=0 Br, id=1 Bc, id=2 HSK, id=3 HSV, id=4 Clamp, id=5 Flags.
        var specEntries = new SpecializationMapEntry[]
        {
            new() { ConstantID = 0, Offset = 0,  Size = 4 },
            new() { ConstantID = 1, Offset = 4,  Size = 4 },
            new() { ConstantID = 2, Offset = 8,  Size = 4 },
            new() { ConstantID = 3, Offset = 12, Size = 4 },
            new() { ConstantID = 4, Offset = 16, Size = 4 },
            new() { ConstantID = 5, Offset = 20, Size = 4 },
        };

        var specData = new byte[24];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(0), 64u);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(4), 32u);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(8), headDim);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(12), headDim);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(16), 0u);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(20), 0u);

        var pipeline = new ComputePipeline(_ctx, spirv, layoutBindings, 40, specEntries, specData);
        _pipelines[key] = pipeline;
        return pipeline;
    }

    /// <summary>
    /// Split-K decode Flash Attention (qLen=1 only). Splits KV range across <paramref name="splitK"/>
    /// workgroups per head for better GPU occupancy, then reduces partials into final output.
    /// Aux buffer must be at least splitK * numQHeads * (headDim + 2) * sizeof(float) bytes.
    /// </summary>
    public void FlashAttentionDecodeSplitK(Buffer q, Buffer kCache, Buffer vCache, Buffer aux, Buffer output,
        uint numQHeads, uint numKvHeads, uint kvLen, uint headDim,
        float scale, uint slidingWindow, uint posOffset, uint maxSeqLen, uint splitK,
        ulong qSize, ulong kCacheSize, ulong vCacheSize, ulong auxSize, ulong outputSize)
    {
        var partial = GetOrCreatePipeline("flash_attn_decode_splitk", 4, pushConstantSize: 36);
        var dsPartial = partial.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> partialBindings =
        [
            (0, q, qSize),
            (1, kCache, kCacheSize),
            (2, vCache, vCacheSize),
            (3, aux, auxSize),
        ];
        partial.UpdateDescriptorSet(dsPartial, partialBindings);

        Span<byte> pc1 = stackalloc byte[36];
        MemoryMarshal.Write(pc1, numQHeads);
        MemoryMarshal.Write(pc1[4..], numKvHeads);
        MemoryMarshal.Write(pc1[8..], kvLen);
        MemoryMarshal.Write(pc1[12..], headDim);
        MemoryMarshal.Write(pc1[16..], scale);
        MemoryMarshal.Write(pc1[20..], slidingWindow);
        MemoryMarshal.Write(pc1[24..], posOffset);
        MemoryMarshal.Write(pc1[28..], maxSeqLen);
        MemoryMarshal.Write(pc1[32..], splitK);
        fixed (byte* pPC = pc1)
        {
            DispatchCompute(partial, dsPartial, pPC, 36, numQHeads * splitK, 1, 1);
        }

        InsertBarrier();

        var reduce = GetOrCreatePipeline("flash_attn_decode_splitk_reduce", 2, pushConstantSize: 12);
        var dsReduce = reduce.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> reduceBindings =
        [
            (0, aux, auxSize),
            (1, output, outputSize),
        ];
        reduce.UpdateDescriptorSet(dsReduce, reduceBindings);

        Span<uint> pc2 = stackalloc uint[3];
        pc2[0] = numQHeads; pc2[1] = headDim; pc2[2] = splitK;
        fixed (uint* pPC = pc2)
        {
            DispatchCompute(reduce, dsReduce, pPC, 12, numQHeads, 1, 1);
        }
    }
    /// A: [M, K], B: [N, K] (row-major), C: [M, N]
    /// LLM의 가중치 행렬은 [out_dim, in_dim] 형태이므로 TransB가 필요.
    /// </summary>
    public void GemmTransB(Buffer a, Buffer b, Buffer c, uint M, uint N, uint K,
        ulong sizeA, ulong sizeB, ulong sizeC)
    {
        var pipeline = GetOrCreatePipeline("gemm_transb", 3, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, sizeA),
            (1, b, sizeB),
            (2, c, sizeC),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[3];
        pc[0] = M; pc[1] = N; pc[2] = K;
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 12, (N + 15) / 16, (M + 15) / 16, 1);
        }
    }

    /// <summary>
    /// GEMM with transposed FP16 B: C = A × B_fp16^T.
    /// A: [M, K] float32,  B: [N, K] float16 (packed uint[]),  C: [M, N] float32
    /// Used for logits: hidden @ embed_tokens_fp16^T
    /// </summary>
    public void GemmTransBFP16(Buffer a, Buffer bFP16, Buffer c, uint M, uint N, uint K,
        ulong sizeA, ulong sizeBFP16, ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, sizeA),
            (1, bFP16, sizeBFP16),
            (2, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = M; pc[1] = N; pc[2] = K;

        if (M == 1)
        {
            // v2: 32×4 WG, 4 rows, no shared memory = max occupancy
            var pipeline = GetOrCreatePipeline("gemm_transb_fp16_mv_v2", 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 3) / 4, 1, 1);
            }
        }
        else if (_ctx.CooperativeMatrixSupported)
        {
            // CooperativeMatrix GEMM: 16×128 output tile per workgroup (8 subgroups × 16×16)
            var pipeline = GetOrCreatePipeline("gemm_transb_fp16_cm", 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (M + 15) / 16, (N + 127) / 128, 1);
            }
        }
        else
        {
            var pipeline = GetOrCreatePipeline("gemm_transb_fp16", 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 15) / 16, (M + 15) / 16, 1);
            }
        }
    }

    /// <summary>
    /// GEMM with transposed BF16 B: C = A × B_bf16^T.
    /// A: [M, K] float32,  B: [N, K] bf16 (packed uint[]),  C: [M, N] float32
    /// GPU-side BF16→FP32 dequant via uintBitsToFloat(u &lt;&lt; 16).
    /// </summary>
    public void GemmTransBBF16(Buffer a, Buffer bBF16, Buffer c, uint M, uint N, uint K,
        ulong sizeA, ulong sizeBBF16, ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, sizeA),
            (1, bBF16, sizeBBF16),
            (2, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = M; pc[1] = N; pc[2] = K;

        if (M == 1)
        {
            // v2: 32×4 WG, 4 rows per workgroup, no shared memory = max occupancy
            var pipeline = GetOrCreatePipeline("gemm_transb_bf16_mv_v2", 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 3) / 4, 1, 1);
            }
        }
        else if (_ctx.CooperativeMatrixSupported)
        {
            // Prefer native BF16 CM (no BF16→FP16 conversion in shared memory)
            var shaderName = _ctx.NativeBf16CooperativeMatrixSupported
                ? "gemm_transb_bf16_cm_native"
                : "gemm_transb_bf16_cm";
            var pipeline = GetOrCreatePipeline(shaderName, 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (M + 15) / 16, (N + 127) / 128, 1);
            }
        }
        else
        {
            var pipeline = GetOrCreatePipeline("gemm_transb_bf16", 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 15) / 16, (M + 15) / 16, 1);
            }
        }
    }

    /// <summary>
    /// Fused RmsNorm + BF16 Matrix-Vector Multiply (M=1 decode only).
    /// Eliminates separate RmsNorm dispatch + barrier between norm and projection.
    /// Each workgroup normalizes the input vector in shared memory then does MV.
    /// </summary>
    public void RmsNormGemmTransBBF16MV(Buffer input, Buffer normWeight, Buffer bBF16, Buffer output,
        uint N, uint K, float eps,
        ulong inputSize, ulong normSize, ulong bSize, ulong outputSize)
    {
        // v2: 32×4 WG, 4 rows, minimal shared memory = max occupancy
        var pipeline = GetOrCreatePipeline("gemm_transb_bf16_mv_norm_v2", 4, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, normWeight, normSize),
            (2, bBF16, bSize),
            (3, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        // Push constants: N (uint) + K (uint) + eps (float) = 12 bytes
        Span<byte> pc = stackalloc byte[12];
        MemoryMarshal.Write(pc, N);
        MemoryMarshal.Write(pc[4..], K);
        MemoryMarshal.Write(pc[8..], eps);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 12, (N + 3) / 4, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + Q8_0 Matrix-Vector Multiply (M=1 decode only).
    /// Eliminates separate RmsNorm dispatch + barrier between norm and projection.
    /// </summary>
    public void RmsNormGemmQ8_0MV(Buffer input, Buffer normWeight, Buffer bQ8_0, Buffer output,
        uint N, uint K, float eps,
        ulong inputSize, ulong normSize, ulong bSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("gemm_q8_0_mv_norm", 4, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, normWeight, normSize),
            (2, bQ8_0, bSize),
            (3, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[12];
        MemoryMarshal.Write(pc, N);
        MemoryMarshal.Write(pc[4..], K);
        MemoryMarshal.Write(pc[8..], eps);
        fixed (byte* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 12, (N + 3) / 4, 1, 1);
        }
    }

    /// <summary>
    /// GEMM with transposed Q8_0 B (interleaved padded blocks): C = A × B_q8_0^T.
    /// A: [M, K] float32, B: [N, K] Q8_0 interleaved, C: [M, N] float32
    /// Interleaved: 9 × uint32 per block [FP16 scale | 8 × uint32 quants]
    /// </summary>
    public void GemmQ8_0(Buffer a, Buffer bQ8_0, Buffer c, uint M, uint N, uint K,
        ulong sizeA, ulong sizeBQ8_0, ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, sizeA),
            (1, bQ8_0, sizeBQ8_0),
            (2, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = M; pc[1] = N; pc[2] = K;

        if (M == 1)
        {
            // Q8_0 interleaved MV: 32×4 WG, 4 rows per workgroup
            var pipeline = GetOrCreatePipeline("gemm_q8_0_mv", 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 3) / 4, 1, 1);
            }
        }
        else
        {
            // Q8_0 tiled GEMM interleaved for prefill (M>1)
            var pipeline = GetOrCreatePipeline("gemm_q8_0", 3, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 15) / 16, (M + 15) / 16, 1);
            }
        }
    }

    /// <summary>
    /// Q8_0 (interleaved) × float activation Matrix-Vector Multiply using inline
    /// Q8_1 quantization + hardware int8 dot product (dotPacked4x8EXT / DP4a).
    /// No separate quantize dispatch needed. Only supports M=1 decode path.
    /// </summary>
    public void GemmQ8_0Dp4a(Buffer actFloat, Buffer bQ8_0, Buffer c, uint N, uint K,
        ulong sizeActFloat, ulong sizeBQ8_0, ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, actFloat, sizeActFloat),
            (1, bQ8_0, sizeBQ8_0),
            (2, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = 1;  // M = 1
        pc[1] = N;
        pc[2] = K;

        var pipeline = GetOrCreatePipeline("gemm_q8_0_dp4a_mv", 3, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 12, (N + 3) / 4, 1, 1);
        }
    }

    /// <summary>
    /// Quantize float32 vector to Q8_1 format (int8 quants + float32 scales).
    /// Output layout: [K/4 uint32 packed quants][K/32 float32 scales as uint32].
    /// K must be a multiple of 32.
    /// </summary>
    public void QuantizeQ8_1(Buffer input, Buffer output, uint K,
        ulong inputSize, ulong outputSize)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, output, outputSize),
        ];

        Span<uint> pc = stackalloc uint[2];
        pc[0] = K;
        pc[1] = K / 4;  // scaleOffset: float32 scales start after K/4 packed quants

        var pipeline = GetOrCreatePipeline("quantize_q8_1", 2, pushConstantSize: 8);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            // One workgroup per block of 32 elements
            DispatchCompute(pipeline, ds, pPC, 8, K / 32, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + Q8_1 Quantization. Eliminates separate RmsNorm + barrier + QuantizeQ8_1.
    /// hidden → RmsNorm(eps, weight) → Q8_1 quantization → packed output.
    /// K must be a multiple of 32.
    /// </summary>
    public void RmsNormQuantizeQ8_1(Buffer hidden, Buffer normWeight, Buffer output,
        uint K, float eps, ulong hiddenSize, ulong normSize, ulong outputSize)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, hidden, hiddenSize),
            (1, normWeight, normSize),
            (2, output, outputSize),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = K;
        pc[1] = K / 4;  // scaleOffset
        pc[2] = BitConverter.SingleToUInt32Bits(eps);

        var pipeline = GetOrCreatePipeline("rmsnorm_quantize_q8_1", 3, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            // Single workgroup processes entire vector (32 threads)
            DispatchCompute(pipeline, ds, pPC, 12, 1, 1, 1);
        }
    }

    /// <summary>
    /// Fused GeLU×Mul + Q8_1 Quantization. Eliminates separate GeLUMul + barrier + QuantizeQ8_1.
    /// gate, up → gelu(gate) × up → Q8_1 quantization → packed output.
    /// N must be a multiple of 32.
    /// </summary>
    public void GeLUMulQuantizeQ8_1(Buffer gate, Buffer up, Buffer output,
        uint N, ulong gateSize, ulong upSize, ulong outputSize)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, gate, gateSize),
            (1, up, upSize),
            (2, output, outputSize),
        ];

        Span<uint> pc = stackalloc uint[2];
        pc[0] = N;
        pc[1] = N / 4;  // scaleOffset

        var pipeline = GetOrCreatePipeline("gelumul_quantize_q8_1", 3, pushConstantSize: 8);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            // One workgroup per Q8_1 block (32 threads per WG, N/32 WGs)
            DispatchCompute(pipeline, ds, pPC, 8, N / 32, 1, 1);
        }
    }

    /// <summary>
    /// Q8_0 (interleaved) × Q8_1 (quantized activation) Matrix-Vector Multiply
    /// using hardware int8 dot product (dotPacked4x8EXT / DP4a).
    /// Only supports M=1 decode path.
    /// </summary>
    public void GemmQ8_0Q8_1(Buffer actQ8_1, Buffer bQ8_0, Buffer c, uint N, uint K,
        ulong actQ8_1Size, ulong sizeBQ8_0, ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, actQ8_1, actQ8_1Size),
            (1, bQ8_0, sizeBQ8_0),
            (2, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[4];
        pc[0] = 1;              // M = 1
        pc[1] = N;
        pc[2] = K;
        pc[3] = K / 4;          // actScaleOffset: float32 scales start after K/4 packed quants

        var pipeline = GetOrCreatePipeline("gemm_q8_0_mv_q8_1", 3, pushConstantSize: 16);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            // 4 rows per workgroup (local_size_y = 4)
            DispatchCompute(pipeline, ds, pPC, 16, (N + 3) / 4, 1, 1);
        }
    }

    /// <summary>
    /// Fused RmsNorm + Q8_1 Quantization for M-row batches (prefill).
    /// Replaces separate RmsNorm + barrier + QuantizeQ8_1Batch with a single dispatch.
    /// K must be a multiple of 32.
    /// </summary>
    public void RmsNormQuantizeQ8_1Batch(Buffer hidden, Buffer normWeight, Buffer output,
        uint M, uint K, float eps, ulong hiddenSize, ulong normSize, ulong outputSize)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, hidden, hiddenSize),
            (1, normWeight, normSize),
            (2, output, outputSize),
        ];

        Span<uint> pc = stackalloc uint[4];
        pc[0] = K;
        pc[1] = K / 4;  // scaleOffset
        pc[2] = M;
        pc[3] = BitConverter.SingleToUInt32Bits(eps);

        var pipeline = GetOrCreatePipeline("rmsnorm_quantize_q8_1_batch", 3, pushConstantSize: 16);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            // One workgroup per row; WG has 256 threads
            DispatchCompute(pipeline, ds, pPC, 16, M, 1, 1);
        }
    }

    /// <summary>
    /// Fused GeLU×Mul + Q8_1 Quantization for M-row batches (prefill).
    /// Replaces separate GeLUMul + barrier + QuantizeQ8_1Batch with a single dispatch.
    /// N must be a multiple of 32.
    /// </summary>
    public void GeLUMulQuantizeQ8_1Batch(Buffer gate, Buffer up, Buffer output,
        uint M, uint N, ulong gateSize, ulong upSize, ulong outputSize)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, gate, gateSize),
            (1, up, upSize),
            (2, output, outputSize),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = N;
        pc[1] = N / 4;  // scaleOffset
        pc[2] = M;

        var pipeline = GetOrCreatePipeline("gelumul_quantize_q8_1_batch", 3, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            // (N/32, M) workgroups of 32 threads each (one WG per Q8_1 block per row)
            DispatchCompute(pipeline, ds, pPC, 12, N / 32, M, 1);
        }
    }

    /// <summary>
    /// Batch quantize float32 activations to Q8_1 format (M rows of K elements).
    /// Output layout per row: [K/4 uint32 packed quants][K/32 float32 scales].
    /// Total output size: M * (K/4 + K/32) * sizeof(uint32).
    /// </summary>
    public void QuantizeQ8_1Batch(Buffer input, Buffer output, uint M, uint K,
        ulong inputSize, ulong outputSize)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, output, outputSize),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = K;
        pc[1] = K / 4;  // scaleOffset per row
        pc[2] = M;

        var pipeline = GetOrCreatePipeline("quantize_q8_1_batch", 2, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            // M * K/32 workgroups (one per 32-element block across all rows)
            DispatchCompute(pipeline, ds, pPC, 12, M * (K / 32), 1, 1);
        }
    }

    /// <summary>
    /// Q8_0 × Q8_1 Tiled GEMM for prefill (M>1) using hardware DP4a.
    /// Activation A must be pre-quantized to Q8_1 via QuantizeQ8_1Batch.
    /// C[M, N] = A_q8_1[M, K] × B_q8_0[N, K]^T
    /// </summary>
    public void GemmQ8_0Mmq(Buffer actQ8_1, Buffer bQ8_0, Buffer c, uint M, uint N, uint K,
        ulong actQ8_1Size, ulong sizeBQ8_0, ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, actQ8_1, actQ8_1Size),
            (1, bQ8_0, sizeBQ8_0),
            (2, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[4];
        pc[0] = M;
        pc[1] = N;
        pc[2] = K;
        pc[3] = K / 4;  // actScaleOffset

        var pipeline = GetOrCreatePipeline(
            M > 32 ? "gemm_q8_0_mmq_l" : "gemm_q8_0_mmq", 3, pushConstantSize: 16);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            if (M > 32)
            {
                // Large tile: BM=64, BN=64
                DispatchCompute(pipeline, ds, pPC, 16, (N + 63) / 64, (M + 63) / 64, 1);
            }
            else
            {
                // Small tile: BM=32, BN=32
                DispatchCompute(pipeline, ds, pPC, 16, (N + 31) / 32, (M + 31) / 32, 1);
            }
        }
    }

    /// <summary>
    /// Fused RmsNorm (FP32) + FP16 conversion over M rows. Single dispatch; replaces
    /// separate <see cref="RmsNorm"/> + <see cref="ConvertF32ToF16"/> on the CoopMat2 path.
    /// </summary>
    public void RmsNormToF16Batch(Buffer input, Buffer normW, Buffer outputFp16,
        uint rows, uint dim, float eps,
        ulong inputSize, ulong normWSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("rmsnorm_to_f16_batch", 3, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, normW, normWSize),
            (2, outputFp16, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[3];
        pc[0] = dim;
        pc[1] = rows;
        pc[2] = BitConverter.SingleToUInt32Bits(eps);
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 12, rows, 1, 1);
        }
    }

    /// <summary>
    /// Convert an FP32 buffer to an FP16 buffer (element-wise).
    /// Used to prepare activations for CoopMat2 GEMM which expects FP16 B.
    /// </summary>
    public void ConvertF32ToF16(Buffer src, Buffer dst, uint totalElements,
        ulong srcSize, ulong dstSize)
    {
        var pipeline = GetOrCreatePipeline("convert_f32_to_f16", 2, pushConstantSize: 4);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, src, srcSize),
            (1, dst, dstSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[1];
        pc[0] = totalElements;
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 4, (totalElements + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// CoopMat2 GEMM: A (FP16 activations [M, K]) × B (Q8_0 weights [N, K])^T = C [M, N].
    /// Internally, the shader uses the llama.cpp convention (shader_M = weight rows,
    /// shader_N = seq_len); we swap the dimensions so the public signature matches
    /// <see cref="GemmQ8_0Mmq"/>.
    ///
    /// Requires <c>VK_NV_cooperative_matrix2</c> (checked by caller via
    /// <c>VulkanContext.NvCoopMat2Supported</c>).
    /// </summary>
    public void GemmQ8_0Cm2(Buffer actFp16, Buffer bQ8_0, Buffer c,
        uint M, uint N, uint K,
        ulong actFp16Size, ulong sizeBQ8_0, ulong sizeC)
    {
        // Shader expects A = weights (shader_M × shader_K in Q8_0) at binding 0,
        //                B = activations (shader_padded_N × shader_K in FP16) at binding 1,
        //                D = output (shader_M × shader_N in FP32) at binding 2.
        // Our public args use (M=seqLen, N=outputDim, K=inputDim) so swap.
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, bQ8_0,    sizeBQ8_0),
            (1, actFp16,  actFp16Size),
            (2, c,        sizeC),
        ];

        uint shaderM = N;
        uint shaderN = M;

        // Select l/m/s pipeline variant based on matrix dimensions
        // (matches llama.cpp tile-size selection for legacy quants)
        uint tileBM, tileBN;
        var pipeline = SelectCm2Pipeline(shaderM, shaderN, out tileBM, out tileBN);

        uint paddedN = ((shaderN + tileBN - 1) / tileBN) * tileBN;

        Span<uint> pc = stackalloc uint[7];
        pc[0] = shaderM;
        pc[1] = shaderN;
        pc[2] = K;
        pc[3] = K;                 // stride_a: weight row stride in elements (dense)
        pc[4] = K;                 // stride_b: activation row stride in FP16 elements (dense)
        pc[5] = shaderM;           // stride_d: output row stride (transposed store)
        pc[6] = paddedN;

        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 28,
                (shaderM + tileBM - 1) / tileBM,
                (shaderN + tileBN - 1) / tileBN,
                1);
        }
    }

    /// <summary>
    /// Select the appropriate CM2 GEMM pipeline variant (l/m/s) based on matrix dims.
    /// Creates the pipeline on first use with specialization constants matching llama.cpp.
    /// </summary>
    private ComputePipeline SelectCm2Pipeline(uint shaderM, uint shaderN, out uint tileBM, out uint tileBN)
    {
        // Large:  BM=128, BN=256, BK=64,  enable_smaller_matrices=true
        // Medium: BM=128, BN=128, BK=64,  enable_smaller_matrices=true
        // Small:  BM=32,  BN=64,  BK=128, enable_smaller_matrices=false
        string variant;
        if (shaderM >= 128 && shaderN >= 256)
        {
            variant = "gemm_q8_0_cm2_l";
            tileBM = 128;
            tileBN = 256;
        }
        else if (shaderM >= 128 && shaderN >= 128)
        {
            variant = "gemm_q8_0_cm2_m";
            tileBM = 128;
            tileBN = 128;
        }
        else
        {
            variant = "gemm_q8_0_cm2_s";
            tileBM = 32;
            tileBN = 64;
        }

        if (_pipelines.TryGetValue(variant, out var existing))
            return existing;

        // Build spec constants: [BM, BN, BK, enable_smaller_matrices]
        var (specBM, specBN, specBK, specSmaller) = variant switch
        {
            "gemm_q8_0_cm2_l" => (128u, 256u, 64u, 1u),
            "gemm_q8_0_cm2_m" => (128u, 128u, 64u, 1u),
            _ =>                 (32u,  64u,  128u, 0u),
        };

        return GetOrCreateCm2Pipeline(variant, specBM, specBN, specBK, specSmaller);
    }

    private ComputePipeline GetOrCreateCm2Pipeline(string name, uint bm, uint bn, uint bk, uint enableSmaller)
    {
        if (_pipelines.TryGetValue(name, out var existing))
            return existing;

        var spirv = LoadShader("IgnisCore.Shaders.gemm_q8_0_cm2.spv");

        Span<DescriptorSetLayoutBinding> layoutBindings = new DescriptorSetLayoutBinding[3];
        for (int i = 0; i < 3; i++)
        {
            layoutBindings[i] = new DescriptorSetLayoutBinding
            {
                Binding = (uint)i,
                DescriptorType = DescriptorType.StorageBuffer,
                DescriptorCount = 1,
                StageFlags = ShaderStageFlags.ComputeBit,
            };
        }

        // Spec constant map: id=0 BM, id=1 BN, id=2 BK, id=3 enable_smaller_matrices
        var specEntries = new SpecializationMapEntry[]
        {
            new() { ConstantID = 0, Offset = 0,  Size = 4 },
            new() { ConstantID = 1, Offset = 4,  Size = 4 },
            new() { ConstantID = 2, Offset = 8,  Size = 4 },
            new() { ConstantID = 3, Offset = 12, Size = 4 },
        };

        var specData = new byte[16];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(0),  bm);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(4),  bn);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(8),  bk);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(specData.AsSpan(12), enableSmaller);

        var pipeline = new ComputePipeline(_ctx, spirv, layoutBindings, 28, specEntries, specData);
        _pipelines[name] = pipeline;
        return pipeline;
    }

    /// <summary>
    /// Embedding lookup with Q8_0 table (interleaved padded blocks on GPU).
    /// output[i*dim+j] = dequant_q8_0(table[token_ids[i], j])
    /// </summary>
    public void EmbeddingQ8_0(Buffer embeddingTableQ8_0, Buffer tokenIds, Buffer output,
        uint seqLen, uint dim, ulong tableSize, ulong outputSize, uint vocabSize)
    {
        var pipeline = GetOrCreatePipeline("embedding_q8_0", 3, pushConstantSize: 12);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, embeddingTableQ8_0, tableSize),
            (1, tokenIds, seqLen * sizeof(uint)),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[3];
        pc[0] = seqLen;
        pc[1] = dim;
        pc[2] = vocabSize;
        fixed (uint* pPC = pc)
        {
            uint total = seqLen * dim;
            DispatchCompute(pipeline, ds, pPC, 12, (total + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// GPTQ INT8 Dequantization GEMM.
    /// C[m,n] = sum_k( A[m,k] * dequant(qweight, scales, qzeros, g_idx, k, n) )
    /// A:       [M, K]                float32
    /// qweight: [K/4, N]             int32 (packed 4×int8)
    /// scales:  [K/group_size, N]    float32
    /// qzeros:  [K/group_size/4, N]  int32 (packed 4×int8)
    /// g_idx:   [K]                  int32
    /// C:       [M, N]               float32
    /// </summary>
    public void GemmGptq(Buffer a, Buffer qweight, Buffer scales, Buffer qzeros, Buffer gIdx,
        Buffer c, uint M, uint N, uint K,
        ulong sizeA, ulong sizeQWeight, ulong sizeScales, ulong sizeQZeros, ulong sizeGIdx,
        ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, sizeA),
            (1, qweight, sizeQWeight),
            (2, scales, sizeScales),
            (3, qzeros, sizeQZeros),
            (4, gIdx, sizeGIdx),
            (5, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[3];
        pc[0] = M; pc[1] = N; pc[2] = K;

        if (M == 1)
        {
            // Matrix-vector specialization: 256 threads per workgroup, A in shared memory
            var pipeline = GetOrCreatePipeline("gemm_gptq_mv", 6, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 255) / 256, 1, 1);
            }
        }
        else
        {
            // Tiled GEMM for prefill (M > 1)
            var pipeline = GetOrCreatePipeline("gemm_gptq", 6, pushConstantSize: 12);
            var ds = pipeline.AllocateDescriptorSet();
            pipeline.UpdateDescriptorSet(ds, bindings);
            fixed (uint* pPC = pc)
            {
                DispatchCompute(pipeline, ds, pPC, 12, (N + 15) / 16, (M + 15) / 16, 1);
            }
        }
    }

    // Optimized GPTQ MV: no g_idx buffer, tiled shared memory for higher occupancy
    public void GemmGptqFast(Buffer a, Buffer qweight, Buffer scales, Buffer qzeros,
        Buffer c, uint M, uint N, uint K, uint groupSize,
        ulong sizeA, ulong sizeQWeight, ulong sizeScales, ulong sizeQZeros,
        ulong sizeC)
    {
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, a, sizeA),
            (1, qweight, sizeQWeight),
            (2, scales, sizeScales),
            (3, qzeros, sizeQZeros),
            (4, c, sizeC),
        ];

        Span<uint> pc = stackalloc uint[4];
        pc[0] = M; pc[1] = N; pc[2] = K; pc[3] = groupSize;

        var pipeline = GetOrCreatePipeline("gemm_gptq_mv_fast", 5, pushConstantSize: 16);
        var ds = pipeline.AllocateDescriptorSet();
        pipeline.UpdateDescriptorSet(ds, bindings);
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 16, (N + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// [seq, n_layers, dim] 에서 layer_idx번째 슬라이스 [seq, dim]을 추출한다.
    /// </summary>
    public void SlicePerLayer(Buffer input, Buffer output,
        uint seqLen, uint nLayers, uint dim, uint layerIdx,
        ulong sizeIn, ulong sizeOut)
    {
        var pipeline = GetOrCreatePipeline("slice_per_layer", 2, pushConstantSize: 16);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, sizeIn),
            (1, output, sizeOut),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[4];
        pc[0] = seqLen; pc[1] = nLayers; pc[2] = dim; pc[3] = layerIdx;
        fixed (uint* pPC = pc)
        {
            uint totalElems = seqLen * dim;
            DispatchCompute(pipeline, ds, pPC, 16, (totalElems + 63) / 64, 1, 1);
        }
    }

    // ─── Phase 9: Vision Encoder ───

    /// <summary>
    /// Vision 2D RoPE: apply rotary position embedding using per-patch (x,y) coordinates.
    /// First half_dim pairs use x position, second half use y position.
    /// </summary>
    public void VisionRoPE2D(Buffer input, Buffer output, Buffer posIds,
        uint numHeads, uint numPatches, uint headDim, float theta,
        ulong bufferSize, ulong posIdSize)
    {
        var pipeline = GetOrCreatePipeline("vision_rope_2d", 3, pushConstantSize: 16);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, bufferSize),
            (1, output, bufferSize),
            (2, posIds, posIdSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[16];
        MemoryMarshal.Write(pc, numHeads);
        MemoryMarshal.Write(pc[4..], numPatches);
        MemoryMarshal.Write(pc[8..], headDim);
        MemoryMarshal.Write(pc[12..], theta);
        fixed (byte* pPC = pc)
        {
            uint halfDim = headDim / 2;
            uint totalPairs = numHeads * numPatches * halfDim;
            DispatchCompute(pipeline, ds, pPC, 16, (totalPairs + 255) / 256, 1, 1);
        }
    }

    /// <summary>
    /// Vision Pooler: average-pool patches by position groups.
    /// Groups patches into kernel×kernel blocks and computes their mean.
    /// </summary>
    public void VisionPooler(Buffer input, Buffer posIds, Buffer output,
        uint numPatches, uint hiddenDim, uint kernelSize,
        uint maxOutputTokens, uint gridWidthPooled,
        ulong inputSize, ulong posIdSize, ulong outputSize)
    {
        var pipeline = GetOrCreatePipeline("vision_pooler", 3, pushConstantSize: 20);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, posIds, posIdSize),
            (2, output, outputSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<byte> pc = stackalloc byte[20];
        MemoryMarshal.Write(pc, numPatches);
        MemoryMarshal.Write(pc[4..], hiddenDim);
        MemoryMarshal.Write(pc[8..], kernelSize);
        MemoryMarshal.Write(pc[12..], maxOutputTokens);
        MemoryMarshal.Write(pc[16..], gridWidthPooled);
        fixed (byte* pPC = pc)
        {
            uint total = maxOutputTokens * hiddenDim;
            DispatchCompute(pipeline, ds, pPC, 20, (total + 255) / 256, 1, 1);
        }
    }

    // ─── Phase 5: TurboQuant KV Cache Compression ───

    /// <summary>
    /// GPU-side TurboQuant encode: quantize FP32 vectors to compressed TurboQuant_prod format.
    /// input: [numVecs, dim] float, output: [numVecs * compUintPerVec] uint
    /// One workgroup (256 threads) per vector.
    /// WHT-based encode: 4 bindings (no rotation/projection matrices).
    /// </summary>
    public void TqEncode(Buffer input, Buffer boundaries, Buffer centroids, Buffer output,
        Buffer rotParams,
        uint numVecs, uint dim, uint mseBitWidth, uint numBoundaries,
        uint qjlEnabled, uint compUintPerVec,
        uint mseUintOffset, uint qjlUintOffset,
        uint inputBaseFloat, uint outputBaseUint,
        ulong inputSize, ulong bndSize, ulong centSize, ulong outSize, ulong rotSize,
        uint rotMode)
    {
        var pipeline = GetOrCreatePipeline("tq_encode", 5, pushConstantSize: 44);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, inputSize),
            (1, boundaries, bndSize),
            (2, centroids, centSize),
            (3, output, outSize),
            (4, rotParams, rotSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[11];
        pc[0] = numVecs;
        pc[1] = dim;
        pc[2] = mseBitWidth;
        pc[3] = numBoundaries;
        pc[4] = qjlEnabled;
        pc[5] = compUintPerVec;
        pc[6] = mseUintOffset;
        pc[7] = qjlUintOffset;
        pc[8] = inputBaseFloat;
        pc[9] = outputBaseUint;
        pc[10] = rotMode;
        fixed (uint* pPC = pc)
        {
            // One workgroup of 256 threads per vector
            DispatchCompute(pipeline, ds, pPC, 44, numVecs, 1, 1);
        }
    }

    /// <summary>
    /// PlanarQuant decode: unpack + centroid lookup + QJL correction + inverse Givens in a single dispatch.
    /// compressed: [numVecs * compUintStride] uint, codebook: [numCentroids] float
    /// output: [numVecs, dim] float (decoded FP32 vectors)
    /// One workgroup (256 threads) per vector.
    /// </summary>
    public void TqDecode(Buffer compressed, Buffer codebook, Buffer output,
        Buffer rotParams,
        uint numVecs, uint dim, uint mseBitWidth, uint qjlEnabled,
        uint compUintStride, uint mseUintOffset, uint qjlUintOffset,
        uint numCentroids, uint baseUintOffset, uint outputBaseFloat,
        ulong compSize, ulong codebookSize, ulong outputSize, ulong rotSize,
        uint rotMode, uint kvLenPerHead = 0, uint maxSeqLen = 0)
    {
        var pipeline = GetOrCreatePipeline("tq_decode", 4, pushConstantSize: 52);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, compressed, compSize),
            (1, codebook, codebookSize),
            (2, output, outputSize),
            (3, rotParams, rotSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[13];
        pc[0] = numVecs;
        pc[1] = dim;
        pc[2] = mseBitWidth;
        pc[3] = qjlEnabled;
        pc[4] = compUintStride;
        pc[5] = mseUintOffset;
        pc[6] = qjlUintOffset;
        pc[7] = numCentroids;
        pc[8] = baseUintOffset;
        pc[9] = outputBaseFloat;
        pc[10] = rotMode;
        pc[11] = kvLenPerHead;
        pc[12] = maxSeqLen;
        fixed (uint* pPC = pc)
        {
            // One workgroup of 256 threads per vector
            DispatchCompute(pipeline, ds, pPC, 52, numVecs, 1, 1);
        }
    }

    /// <summary>
    /// FP16-output variant of TqDecode: writes decoded vectors as float16_t instead of float.
    /// Halves temp-buffer bandwidth for full-attention TQ decode path.
    /// </summary>
    public void TqDecodeFp16(Buffer compressed, Buffer codebook, Buffer output,
        Buffer rotParams,
        uint numVecs, uint dim, uint mseBitWidth, uint qjlEnabled,
        uint compUintStride, uint mseUintOffset, uint qjlUintOffset,
        uint numCentroids, uint baseUintOffset, uint outputBaseFloat,
        ulong compSize, ulong codebookSize, ulong outputSize, ulong rotSize,
        uint rotMode, uint kvLenPerHead = 0, uint maxSeqLen = 0)
    {
        var pipeline = GetOrCreatePipeline("tq_decode_fp16", 4, pushConstantSize: 52);
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, compressed, compSize),
            (1, codebook, codebookSize),
            (2, output, outputSize),
            (3, rotParams, rotSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);

        Span<uint> pc = stackalloc uint[13];
        pc[0] = numVecs;
        pc[1] = dim;
        pc[2] = mseBitWidth;
        pc[3] = qjlEnabled;
        pc[4] = compUintStride;
        pc[5] = mseUintOffset;
        pc[6] = qjlUintOffset;
        pc[7] = numCentroids;
        pc[8] = baseUintOffset;
        pc[9] = outputBaseFloat;
        pc[10] = rotMode;
        pc[11] = kvLenPerHead;
        pc[12] = maxSeqLen;
        fixed (uint* pPC = pc)
        {
            DispatchCompute(pipeline, ds, pPC, 52, numVecs, 1, 1);
        }
    }

    private ComputePipeline GetOrCreatePipeline(string name, int bindingCount, uint pushConstantSize = 4)
    {
        if (_pipelines.TryGetValue(name, out var existing))
            return existing;

        var spirv = LoadShader($"IgnisCore.Shaders.{name}.spv");

        Span<DescriptorSetLayoutBinding> bindings = new DescriptorSetLayoutBinding[bindingCount];
        for (int i = 0; i < bindingCount; i++)
        {
            bindings[i] = new DescriptorSetLayoutBinding
            {
                Binding = (uint)i,
                DescriptorType = DescriptorType.StorageBuffer,
                DescriptorCount = 1,
                StageFlags = ShaderStageFlags.ComputeBit,
            };
        }

        var pipeline = new ComputePipeline(_ctx, spirv, bindings, pushConstantSize);
        _pipelines[name] = pipeline;
        return pipeline;
    }

    private void DispatchUnary(ComputePipeline pipeline, Buffer input, Buffer output, uint count, ulong bufferSize)
    {
        var ds = pipeline.AllocateDescriptorSet();
        ReadOnlySpan<(uint, Buffer, ulong)> bindings =
        [
            (0, input, bufferSize),
            (1, output, bufferSize),
        ];
        pipeline.UpdateDescriptorSet(ds, bindings);
        DispatchCompute(pipeline, ds, &count, sizeof(uint), (count + 255) / 256, 1, 1);
    }

    /// <summary>
    /// Request a barrier before the next dispatch (dependency-driven).
    /// When MinimalBarriers is set, this is a no-op; use ForceBarrier for layer boundaries.
    /// </summary>
    public bool MinimalBarriers { get; set; }
    public void InsertBarrier()
    {
        if (!MinimalBarriers)
            _requireNextBarrier = true;
    }
    public void ForceBarrier() => _requireNextBarrier = true;

    private long _batchStartTimestamp;

    /// <summary>
    /// Begin batch command recording. All subsequent compute dispatches
    /// will be recorded into a single command buffer with memory barriers,
    /// and submitted once when EndBatch() is called.
    /// </summary>
    public void BeginBatch()
    {
        if (_batchActive)
            throw new InvalidOperationException("Batch already active");

        _batchStartTimestamp = System.Diagnostics.Stopwatch.GetTimestamp();

        var allocInfo = new CommandBufferAllocateInfo
        {
            SType = StructureType.CommandBufferAllocateInfo,
            Level = CommandBufferLevel.Primary,
            CommandPool = _ctx.CommandPool,
            CommandBufferCount = 1,
        };

        CommandBuffer cmd;
        _ctx.Vk.AllocateCommandBuffers(_ctx.Device, &allocInfo, &cmd);

        var beginInfo = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = CommandBufferUsageFlags.OneTimeSubmitBit,
        };
        _ctx.Vk.BeginCommandBuffer(cmd, &beginInfo);

        _batchCmd = cmd;
        _batchActive = true;
        _batchHasDispatches = false;
        _submittedCmds.Clear();
        _lastBoundPipeline = default;
        _batchDispatchCount = 0;
        _batchBarrierCount = 0;

        // Descriptor set replay: if cache has entries from previous decode, enter replay mode
        if (_dsCacheEnabled && _dsReplayList.Count > 0)
        {
            ComputePipeline.ReplayActive = true;
            ComputePipeline.ReplayRecording = false;
            ComputePipeline.ReplayList = _dsReplayList;
            ComputePipeline.ReplayPipelineIds = _dsReplayPipelineIds;
            ComputePipeline.ReplayBufferHandles = _dsReplayBufferHandles;
            ComputePipeline.ReplayIdx = 0;
            _dsReplayActive = true;
            _dsReplayRecording = false;
        }
        else if (_dsCacheEnabled)
        {
            ComputePipeline.ReplayActive = false;
            ComputePipeline.ReplayRecording = true;
            ComputePipeline.ReplayList = _dsReplayList;
            ComputePipeline.ReplayPipelineIds = _dsReplayPipelineIds;
            ComputePipeline.ReplayBufferHandles = _dsReplayBufferHandles;
            ComputePipeline.ReplayIdx = 0;
            _dsReplayActive = false;
            _dsReplayRecording = true;
        }
        else
        {
            ComputePipeline.ReplayActive = false;
            ComputePipeline.ReplayRecording = false;
            ComputePipeline.ReplayList = null;
            ComputePipeline.ReplayPipelineIds = null;
            ComputePipeline.ReplayBufferHandles = null;
            _dsReplayActive = false;
            _dsReplayRecording = false;
        }
        ComputePipeline.DiagAllocCount = 0;
        ComputePipeline.DiagUpdateCount = 0;
        ComputePipeline.DiagReplayHits = 0;
        ComputePipeline.DiagReplayMisses = 0;
        ComputePipeline.ReplayDesynced = false;
    }

    /// <summary>
    /// Submit the current command buffer without waiting and start a new one.
    /// Enables CPU/GPU pipelining: GPU executes submitted CBs while CPU records the next.
    /// Same-queue submissions are guaranteed to execute in submission order.
    /// </summary>
    public void SubmitAndContinueBatch()
    {
        if (!_batchActive)
            throw new InvalidOperationException("No batch active");

        _ctx.Vk.EndCommandBuffer(_batchCmd);

        // Submit current CB (no wait — GPU starts immediately)
        var cmd = _batchCmd;
        var submitInfo = new SubmitInfo
        {
            SType = StructureType.SubmitInfo,
            CommandBufferCount = 1,
            PCommandBuffers = &cmd,
        };
        var result = _ctx.Vk.QueueSubmit(_ctx.ComputeQueue, 1, &submitInfo, default);
        if (result is not Result.Success)
            throw new InvalidOperationException($"QueueSubmit failed: {result}");

        // Track submitted CB for cleanup
        _submittedCmds.Add(cmd);

        // Start new command buffer
        var allocInfo = new CommandBufferAllocateInfo
        {
            SType = StructureType.CommandBufferAllocateInfo,
            Level = CommandBufferLevel.Primary,
            CommandPool = _ctx.CommandPool,
            CommandBufferCount = 1,
        };
        _ctx.Vk.AllocateCommandBuffers(_ctx.Device, &allocInfo, &cmd);

        var beginInfo = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = CommandBufferUsageFlags.OneTimeSubmitBit,
        };
        _ctx.Vk.BeginCommandBuffer(cmd, &beginInfo);

        _batchCmd = cmd;
        _requireNextBarrier = false;
        _batchHasDispatches = false;
        _lastBoundPipeline = default;
    }

    /// <summary>
    /// Record a buffer-to-buffer copy within the current batch command buffer.
    /// Must be called between BeginBatch and EndBatch.
    /// </summary>
    public void CopyBufferInBatch(Buffer src, Buffer dst, ulong size)
    {
        if (!_batchActive)
            throw new InvalidOperationException("CopyBufferInBatch requires active batch");

        // Memory barrier: wait for prior shader writes to complete
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.TransferReadBit,
        };
        _ctx.Vk.CmdPipelineBarrier(_batchCmd,
            PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.TransferBit,
            0, 1, &barrier, 0, null, 0, null);

        var copyRegion = new BufferCopy { SrcOffset = 0, DstOffset = 0, Size = size };
        _ctx.Vk.CmdCopyBuffer(_batchCmd, src, dst, 1, &copyRegion);

        // Barrier: transfer writes visible to subsequent shader reads
        var barrier2 = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.TransferWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit,
        };
        _ctx.Vk.CmdPipelineBarrier(_batchCmd,
            PipelineStageFlags.TransferBit,
            PipelineStageFlags.ComputeShaderBit,
            0, 1, &barrier2, 0, null, 0, null);
    }

    /// <summary>
    /// Fill a GPU buffer within the current batch command buffer.
    /// Useful for diagnostics and for clearing scratch outputs before partial-write tests.
    /// </summary>
    public void FillBufferInBatch(Buffer dst, ulong size, uint data = 0)
    {
        if (!_batchActive)
            throw new InvalidOperationException("FillBufferInBatch requires active batch");

        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.TransferWriteBit,
        };
        _ctx.Vk.CmdPipelineBarrier(_batchCmd,
            PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.TransferBit,
            0, 1, &barrier, 0, null, 0, null);

        _ctx.Vk.CmdFillBuffer(_batchCmd, dst, 0, size, data);

        var barrier2 = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.TransferWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit,
        };
        _ctx.Vk.CmdPipelineBarrier(_batchCmd,
            PipelineStageFlags.TransferBit,
            PipelineStageFlags.ComputeShaderBit,
            0, 1, &barrier2, 0, null, 0, null);
    }

    /// <summary>
    /// Copy a sub-region of one GPU buffer to another within the current batch.
    /// Includes proper pipeline barriers for compute shader reads/writes.
    /// </summary>
    public void CopyBufferRegionInBatch(Buffer src, ulong srcOffset, Buffer dst, ulong dstOffset, ulong size)
    {
        if (!_batchActive)
            throw new InvalidOperationException("CopyBufferRegionInBatch requires active batch");

        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.TransferReadBit,
        };
        _ctx.Vk.CmdPipelineBarrier(_batchCmd,
            PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.TransferBit,
            0, 1, &barrier, 0, null, 0, null);

        var copyRegion = new BufferCopy { SrcOffset = srcOffset, DstOffset = dstOffset, Size = size };
        _ctx.Vk.CmdCopyBuffer(_batchCmd, src, dst, 1, &copyRegion);

        var barrier2 = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.TransferWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit,
        };
        _ctx.Vk.CmdPipelineBarrier(_batchCmd,
            PipelineStageFlags.TransferBit,
            PipelineStageFlags.ComputeShaderBit,
            0, 1, &barrier2, 0, null, 0, null);
    }

    /// <summary>
    /// End batch recording, submit the command buffer, wait for completion,
    /// and free all resources.
    /// </summary>
    public void EndBatch()
    {
        if (!_batchActive)
            throw new InvalidOperationException("No batch active");

        _requireNextBarrier = false;
        _ctx.Vk.EndCommandBuffer(_batchCmd);

        // Measure CPU recording time (everything before submit)
        var cpuEnd = System.Diagnostics.Stopwatch.GetTimestamp();
        LastCpuRecordMs = (cpuEnd - _batchStartTimestamp) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

        var cmd = _batchCmd;
        var submitInfo = new SubmitInfo
        {
            SType = StructureType.SubmitInfo,
            CommandBufferCount = 1,
            PCommandBuffers = &cmd,
        };

        var gpuStart = System.Diagnostics.Stopwatch.GetTimestamp();
        var result = _ctx.Vk.QueueSubmit(_ctx.ComputeQueue, 1, &submitInfo, default);
        if (result is not Result.Success)
            throw new InvalidOperationException($"QueueSubmit failed: {result}");
        result = _ctx.Vk.QueueWaitIdle(_ctx.ComputeQueue);
        if (result is not Result.Success)
            throw new InvalidOperationException($"QueueWaitIdle failed: {result}");
        var gpuEnd = System.Diagnostics.Stopwatch.GetTimestamp();

        LastGpuExecuteMs = (gpuEnd - gpuStart) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        LastDispatchCount = _batchDispatchCount;
        LastBarrierCount = _batchBarrierCount;

        var cleanupStart = System.Diagnostics.Stopwatch.GetTimestamp();

        // Free all submitted command buffers (from SubmitAndContinueBatch) + final one
        foreach (var submitted in _submittedCmds)
        {
            var sub = submitted;
            _ctx.Vk.FreeCommandBuffers(_ctx.Device, _ctx.CommandPool, 1, &sub);
        }
        _submittedCmds.Clear();
        _ctx.Vk.FreeCommandBuffers(_ctx.Device, _ctx.CommandPool, 1, &cmd);

        bool replayIncomplete = _dsReplayActive && ComputePipeline.ReplayIdx != _dsReplayList.Count;
        bool replayDesynced = ComputePipeline.ReplayDesynced || replayIncomplete;

        // Reset descriptor pools for all pipelines at once. Normally descriptor
        // caching keeps pools alive, but if replay desynced we must drop the old
        // sequence and re-record from scratch on the next decode token.
        if (!_dsCacheEnabled || replayDesynced)
        {
            foreach (var pipeline in _pipelines.Values)
                pipeline.ResetPool();
        }

        if (replayDesynced)
        {
            _dsReplayList.Clear();
            _dsReplayPipelineIds.Clear();
            _dsReplayBufferHandles.Clear();
            _dsReplayActive = false;
            _dsReplayRecording = false;
        }

        LastDsCacheHits = _dsReplayActive ? ComputePipeline.ReplayIdx : 0;
        LastDsCacheMisses = _dsReplayRecording ? _dsReplayList.Count : 0;

        // Diagnostics: log Allocate/Update call count to detect pairing mismatches
        if (_dsCacheEnabled && Environment.GetEnvironmentVariable("IGNIS_DSCACHE_DIAG") == "1")
        {
            Console.WriteLine($"  [DSCache] mode={(_dsReplayActive ? "replay" : "record")} " +
                $"alloc={ComputePipeline.DiagAllocCount} update={ComputePipeline.DiagUpdateCount} " +
                $"replayIdx={ComputePipeline.ReplayIdx} listCount={_dsReplayList.Count} " +
                $"hits={ComputePipeline.DiagReplayHits} misses={ComputePipeline.DiagReplayMisses}");
        }

        // Disable replay state after batch
        ComputePipeline.ReplayActive = false;
        ComputePipeline.ReplayRecording = false;
        ComputePipeline.ReplayPipelineIds = null;
        ComputePipeline.ReplayDesynced = false;

        var cleanupEnd = System.Diagnostics.Stopwatch.GetTimestamp();
        LastCleanupMs = (cleanupEnd - cleanupStart) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

        _batchCmd = default;
        _batchActive = false;
    }

    private void DispatchCompute(ComputePipeline pipeline, DescriptorSet ds,
        void* pushConstants, uint pushConstantSize,
        uint groupX, uint groupY, uint groupZ)
    {
        if (_batchActive)
        {
            // Batch mode: record into shared command buffer with memory barriers
            var cmd = _batchCmd;

            // Memory barrier before dispatch — only when explicitly requested
            // and there are pending dispatches that may have written data.
            // llama.cpp-style: barriers are dependency-driven, not per-dispatch.
            if (_requireNextBarrier && _batchHasDispatches)
            {
                // Memory barrier: ensure shader writes are visible to subsequent shader reads.
                // Proper memory barrier lets the driver optimize sync vs execution-only drain.
                var memBarrier = new MemoryBarrier
                {
                    SType = StructureType.MemoryBarrier,
                    SrcAccessMask = AccessFlags.ShaderWriteBit,
                    DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit,
                };
                _ctx.Vk.CmdPipelineBarrier(cmd,
                    PipelineStageFlags.ComputeShaderBit,
                    PipelineStageFlags.ComputeShaderBit,
                    0, 1, &memBarrier, 0, null, 0, null);
                _batchBarrierCount++;
            }
            _requireNextBarrier = false;

            // Skip redundant pipeline rebinding
            if (_lastBoundPipeline.Handle != pipeline.Pipeline.Handle)
            {
                _ctx.Vk.CmdBindPipeline(cmd, PipelineBindPoint.Compute, pipeline.Pipeline);
                _lastBoundPipeline = pipeline.Pipeline;
            }
            _ctx.Vk.CmdBindDescriptorSets(cmd, PipelineBindPoint.Compute, pipeline.PipelineLayout,
                0, 1, &ds, 0, null);
            _ctx.Vk.CmdPushConstants(cmd, pipeline.PipelineLayout,
                ShaderStageFlags.ComputeBit, 0, pushConstantSize, pushConstants);
            _ctx.Vk.CmdDispatch(cmd, groupX, groupY, groupZ);

            _batchHasDispatches = true;
            _batchDispatchCount++;
            return;
        }

        // Non-batch mode: immediate submit + wait (original behavior)
        var allocInfo = new CommandBufferAllocateInfo
        {
            SType = StructureType.CommandBufferAllocateInfo,
            Level = CommandBufferLevel.Primary,
            CommandPool = _ctx.CommandPool,
            CommandBufferCount = 1,
        };

        CommandBuffer singleCmd;
        _ctx.Vk.AllocateCommandBuffers(_ctx.Device, &allocInfo, &singleCmd);

        var beginInfo = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = CommandBufferUsageFlags.OneTimeSubmitBit,
        };
        _ctx.Vk.BeginCommandBuffer(singleCmd, &beginInfo);

        _ctx.Vk.CmdBindPipeline(singleCmd, PipelineBindPoint.Compute, pipeline.Pipeline);
        _ctx.Vk.CmdBindDescriptorSets(singleCmd, PipelineBindPoint.Compute, pipeline.PipelineLayout,
            0, 1, &ds, 0, null);
        _ctx.Vk.CmdPushConstants(singleCmd, pipeline.PipelineLayout,
            ShaderStageFlags.ComputeBit, 0, pushConstantSize, pushConstants);
        _ctx.Vk.CmdDispatch(singleCmd, groupX, groupY, groupZ);

        _ctx.Vk.EndCommandBuffer(singleCmd);

        var submitInfo = new SubmitInfo
        {
            SType = StructureType.SubmitInfo,
            CommandBufferCount = 1,
            PCommandBuffers = &singleCmd,
        };
        var result = _ctx.Vk.QueueSubmit(_ctx.ComputeQueue, 1, &submitInfo, default);
        if (result is not Result.Success)
            throw new InvalidOperationException($"QueueSubmit failed: {result}");
        result = _ctx.Vk.QueueWaitIdle(_ctx.ComputeQueue);
        if (result is not Result.Success)
            throw new InvalidOperationException($"QueueWaitIdle failed: {result}");

        _ctx.Vk.FreeCommandBuffers(_ctx.Device, _ctx.CommandPool, 1, &singleCmd);
        pipeline.FreeDescriptorSet(ds);
    }

    private static byte[] LoadShader(string resourceName)
    {
        var assembly = Assembly.GetExecutingAssembly();
        using var stream = assembly.GetManifestResourceStream(resourceName)
            ?? throw new FileNotFoundException($"셰이더 리소스를 찾을 수 없습니다: {resourceName}");
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        return ms.ToArray();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        foreach (var pipeline in _pipelines.Values)
            pipeline.Dispose();
        _pipelines.Clear();
    }
}

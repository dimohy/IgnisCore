using IgnisCore.Gpu;
using IgnisCore.Model;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IgnisCore.Engine;

/// <summary>
/// Gemma 4 Vision Tower encoder.
/// Processes image patches through 16 ViT encoder layers and projects to LLM space.
///
/// Architecture:
/// - Patch embedding: input_proj [768,768] + 2D position embedding table [2, 10240, 768]
/// - 16× VisionEncoderLayer: bidirectional self-attention (12h, d=64) + gated MLP (3072)
/// - Pooler: average pooling by position groups (kernel=3)
/// - Projection: embed_vision [2560, 768]
/// </summary>
public sealed unsafe class VisionEncoder : IDisposable
{
    private readonly TensorOps _ops;
    private readonly BufferManager _buf;
    private readonly VisionConfig _config;
    private readonly ModelConfig _textConfig;
    private readonly ModelWeights _weights;
    private bool _disposed;

    // Reusable scratch GPU buffers
    private VisionScratch _scratch;
    private Buffer _onesBuffer;
    private DeviceMemory _onesMem;

    // Position IDs buffer (uploaded per image)
    private Buffer _posIdsBuf;
    private DeviceMemory _posIdsMem;
    private ulong _posIdsBufSize;

    public VisionEncoder(TensorOps ops, VisionConfig config, ModelConfig textConfig, ModelWeights weights)
    {
        _ops = ops;
        _buf = ops.BufferManager;
        _config = config;
        _textConfig = textConfig;
        _weights = weights;

        CreateOnesBuffer();
    }

    /// <summary>
    /// Run the full vision pipeline: patches → encoder → pooler → projection.
    /// Returns GPU buffer containing [num_soft_tokens, text_hidden_size] vision embeddings.
    /// Caller must read back or use the returned buffer before the next Encode call.
    /// </summary>
    /// <param name="patchPixels">Flattened patch pixel values [num_patches, 3*patch_size^2], rescaled to [0,1].</param>
    /// <param name="positionIds">Per-patch 2D positions [num_patches, 2] (x, y). Padding = (-1, -1).</param>
    /// <param name="numSoftTokens">Number of output soft tokens after pooling.</param>
    /// <param name="gridWidthPooled">Pooled grid width for position grouping.</param>
    /// <returns>GPU buffer with vision embeddings and count of valid soft tokens.</returns>
    public (Buffer buffer, ulong byteSize, int numTokens) Encode(
        ReadOnlySpan<float> patchPixels,
        ReadOnlySpan<int> positionIds,
        int numPatches,
        int numSoftTokens,
        int gridWidthPooled)
    {
        int H = _config.HiddenSize;        // 768
        int heads = _config.NumAttentionHeads; // 12
        int headDim = _config.HeadDim;      // 64
        int interSize = _config.IntermediateSize; // 3072
        int numLayers = _config.NumHiddenLayers;  // 16
        float eps = _config.RmsNormEps;
        float ropeTheta = _config.RopeTheta;  // 100.0
        int textHidden = _textConfig.HiddenSize; // 2560

        EnsureScratchBuffers(numPatches, numSoftTokens);
        UploadPositionIds(positionIds, numPatches);

        // Upload patch pixels to GPU
        ulong patchBytes = (ulong)(numPatches * H * sizeof(float));
        UploadPatchData(patchPixels, numPatches, H);

        _ops.BeginBatch();

        // === Patch Embedding ===
        // 1. Model-level normalization: pixel_values = 2 * (pixel_values - 0.5)
        //    Equivalent to: pixel_values * 2.0 - 1.0
        //    Applied via Scale+Add — or just upload pre-normalized data from C# side
        //    (handled in ImagePreprocessor.Normalize)

        // 2. input_proj: [num_patches, 768] = patches × input_proj.weight^T
        {
            var w = _weights.GetTensor("model.vision_tower.patch_embedder.input_proj.weight");
            _ops.GemmTransB(_scratch.HiddenA, w.Buffer, _scratch.HiddenB,
                (uint)numPatches, (uint)H, (uint)H,
                patchBytes, w.ByteSize, patchBytes);
        }

        // 3. Position embedding: one_hot(pos) @ table[2, 10240, 768] → sum(x, y)
        //    Computed on CPU and uploaded, then added to hidden states
        ComputeAndAddPositionEmbedding(positionIds, numPatches);

        // After patch_embedder: HiddenA = input_proj(pixels) + pos_embed

        // === 16× Vision Encoder Layers ===
        for (int layer = 0; layer < numLayers; layer++)
        {
            RunVisionEncoderLayer(layer, numPatches, H, heads, headDim, interSize, eps, ropeTheta);
        }

        // After all layers: HiddenA = final hidden states [num_patches, 768]

        // === Pooler: average pool by position groups ===
        ulong poolOutBytes = (ulong)(numSoftTokens * H * sizeof(float));
        _ops.VisionPooler(_scratch.HiddenA, _posIdsBuf, _scratch.PoolerOut,
            (uint)numPatches, (uint)H, (uint)_config.PoolingKernelSize,
            (uint)numSoftTokens, (uint)gridWidthPooled,
            (ulong)(numPatches * H * sizeof(float)), _posIdsBufSize, poolOutBytes);

        // === embed_vision projection: [num_soft_tokens, 768] → [num_soft_tokens, 2560] ===
        ulong projOutBytes = (ulong)(numSoftTokens * textHidden * sizeof(float));
        {
            var w = _weights.GetTensor("model.embed_vision.embedding_projection.weight");
            _ops.GemmTransB(_scratch.PoolerOut, w.Buffer, _scratch.ProjectionOut,
                (uint)numSoftTokens, (uint)textHidden, (uint)H,
                poolOutBytes, w.ByteSize, projOutBytes);
        }

        _ops.EndBatch();

        return (_scratch.ProjectionOut, projOutBytes, numSoftTokens);
    }

    private void RunVisionEncoderLayer(int layer, int numPatches, int H,
        int heads, int headDim, int interSize, float eps, float ropeTheta)
    {
        string prefix = $"model.vision_tower.encoder.layers.{layer}";
        uint S = (uint)numPatches;
        ulong hiddenBytes = (ulong)(numPatches * H * sizeof(float));
        ulong qkvBytes = (ulong)(heads * numPatches * headDim * sizeof(float));
        ulong mlpBytes = (ulong)(numPatches * interSize * sizeof(float));

        // --- Pre-attention norm ---
        var normW = _weights.GetTensor($"{prefix}.input_layernorm.weight");
        _ops.InsertBarrier();
        _ops.RmsNorm(_scratch.HiddenA, normW.Buffer, _scratch.NormOut,
            S, (uint)H, eps, hiddenBytes, normW.ByteSize, hiddenBytes);

        // --- QKV Projections ---
        // Q projection
        _ops.InsertBarrier();
        LinearProjection($"{prefix}.self_attn.q_proj", _scratch.NormOut, _scratch.QBuf,
            S, (uint)(heads * headDim), (uint)H, hiddenBytes, qkvBytes);

        // Q norm (per-head RMSNorm)
        {
            var qnW = _weights.GetTensor($"{prefix}.self_attn.q_norm.weight");
            _ops.InsertBarrier();
            _ops.RmsNorm(_scratch.QBuf, qnW.Buffer, _scratch.QBuf,
                (uint)heads * S, (uint)headDim, eps,
                qkvBytes, qnW.ByteSize, qkvBytes);
        }

        // K projection (independent of Q)
        LinearProjection($"{prefix}.self_attn.k_proj", _scratch.NormOut, _scratch.KBuf,
            S, (uint)(heads * headDim), (uint)H, hiddenBytes, qkvBytes);

        // K norm
        {
            var knW = _weights.GetTensor($"{prefix}.self_attn.k_norm.weight");
            _ops.InsertBarrier();
            _ops.RmsNorm(_scratch.KBuf, knW.Buffer, _scratch.KBuf,
                (uint)heads * S, (uint)headDim, eps,
                qkvBytes, knW.ByteSize, qkvBytes);
        }

        // V projection (independent)
        LinearProjection($"{prefix}.self_attn.v_proj", _scratch.NormOut, _scratch.VBuf,
            S, (uint)(heads * headDim), (uint)H, hiddenBytes, qkvBytes);

        // V norm (no learnable scale — use ones)
        _ops.InsertBarrier();
        _ops.RmsNorm(_scratch.VBuf, _onesBuffer, _scratch.VBuf,
            (uint)heads * S, (uint)headDim, eps,
            qkvBytes, (ulong)(headDim * sizeof(float)), qkvBytes);

        // Transpose Q, K, V: [S, H, D] → [H, S, D] for attention
        _ops.InsertBarrier();
        _ops.TransposeHeads(_scratch.QBuf, _scratch.TransposeTmp, (uint)heads, S, (uint)headDim, 0, qkvBytes);
        (_scratch.QBuf, _scratch.TransposeTmp) = (_scratch.TransposeTmp, _scratch.QBuf);
        _ops.TransposeHeads(_scratch.KBuf, _scratch.TransposeTmp, (uint)heads, S, (uint)headDim, 0, qkvBytes);
        (_scratch.KBuf, _scratch.TransposeTmp) = (_scratch.TransposeTmp, _scratch.KBuf);
        _ops.TransposeHeads(_scratch.VBuf, _scratch.TransposeTmp, (uint)heads, S, (uint)headDim, 0, qkvBytes);
        (_scratch.VBuf, _scratch.TransposeTmp) = (_scratch.TransposeTmp, _scratch.VBuf);

        // Apply 2D RoPE to Q and K
        _ops.InsertBarrier();
        _ops.VisionRoPE2D(_scratch.QBuf, _scratch.QBuf, _posIdsBuf,
            (uint)heads, S, (uint)headDim, ropeTheta, qkvBytes, _posIdsBufSize);
        _ops.VisionRoPE2D(_scratch.KBuf, _scratch.KBuf, _posIdsBuf,
            (uint)heads, S, (uint)headDim, ropeTheta, qkvBytes, _posIdsBufSize);

        // --- Bidirectional Attention ---
        // Use existing AttentionScore with pos_offset=max to disable causal mask
        ulong scoresBytes = (ulong)(heads * numPatches * numPatches * sizeof(float));
        EnsureScoresBuffer(scoresBytes);

        // inv_sqrt_dim = 1/sqrt(head_dim) for standard attention scaling
        float invSqrtDim = 1.0f / MathF.Sqrt(headDim);

        _ops.InsertBarrier();
        _ops.AttentionScore(_scratch.QBuf, _scratch.KBuf, _scratch.ScoresBuf,
            (uint)heads, (uint)heads, // num_q_heads == num_kv_heads (no GQA)
            S, S, (uint)headDim,
            0, // sliding_window = 0 (full attention)
            uint.MaxValue / 2, // pos_offset = huge → disables causal mask
            S, // max_seq_len = num_patches (K is contiguous, not in cache)
            qkvBytes, qkvBytes, scoresBytes,
            invSqrtDim);

        // Softmax over scores
        _ops.InsertBarrier();
        _ops.SoftmaxBatched(_scratch.ScoresBuf, _scratch.ScoresBuf,
            (uint)(heads * numPatches), S, scoresBytes);

        // scores @ V
        _ops.InsertBarrier();
        _ops.AttentionValue(_scratch.ScoresBuf, _scratch.VBuf, _scratch.AttnOut,
            (uint)heads, (uint)heads, S, S, (uint)headDim,
            S, // max_seq_len = num_patches
            scoresBytes, qkvBytes, qkvBytes);

        // Transpose attention output: [H, S, D] → [S, H, D]
        _ops.InsertBarrier();
        _ops.TransposeHeads(_scratch.AttnOut, _scratch.TransposeTmp, (uint)heads, S, (uint)headDim, 1, qkvBytes);
        (_scratch.AttnOut, _scratch.TransposeTmp) = (_scratch.TransposeTmp, _scratch.AttnOut);

        // O projection: [S, H*D] → [S, H_hidden]
        _ops.InsertBarrier();
        LinearProjection($"{prefix}.self_attn.o_proj", _scratch.AttnOut, _scratch.ProjOut,
            S, (uint)H, (uint)(heads * headDim), qkvBytes, hiddenBytes);

        // Post-attention norm + residual
        {
            var postNormW = _weights.GetTensor($"{prefix}.post_attention_layernorm.weight");
            _ops.InsertBarrier();
            _ops.RmsNormResidual(_scratch.ProjOut, postNormW.Buffer, _scratch.HiddenA, _scratch.HiddenB,
                S, (uint)H, eps,
                hiddenBytes, postNormW.ByteSize, hiddenBytes, hiddenBytes);
        }
        // HiddenB = HiddenA + post_attn_norm(attn_output)
        // Swap so HiddenA holds current state
        (_scratch.HiddenA, _scratch.HiddenB) = (_scratch.HiddenB, _scratch.HiddenA);

        // --- MLP Block ---
        // Pre-feedforward norm
        {
            var preNormW = _weights.GetTensor($"{prefix}.pre_feedforward_layernorm.weight");
            _ops.InsertBarrier();
            _ops.RmsNorm(_scratch.HiddenA, preNormW.Buffer, _scratch.NormOut,
                S, (uint)H, eps, hiddenBytes, preNormW.ByteSize, hiddenBytes);
        }

        // Gate + Up projections
        _ops.InsertBarrier();
        LinearProjection($"{prefix}.mlp.gate_proj", _scratch.NormOut, _scratch.GateBuf,
            S, (uint)interSize, (uint)H, hiddenBytes, mlpBytes);
        LinearProjection($"{prefix}.mlp.up_proj", _scratch.NormOut, _scratch.UpBuf,
            S, (uint)interSize, (uint)H, hiddenBytes, mlpBytes);

        // Fused GeLU × Mul
        _ops.InsertBarrier();
        _ops.GeLUMul(_scratch.GateBuf, _scratch.UpBuf, _scratch.GateBuf,
            (uint)(numPatches * interSize),
            mlpBytes, mlpBytes, mlpBytes);

        // Down projection
        _ops.InsertBarrier();
        LinearProjection($"{prefix}.mlp.down_proj", _scratch.GateBuf, _scratch.ProjOut,
            S, (uint)H, (uint)interSize, mlpBytes, hiddenBytes);

        // Post-feedforward norm + residual
        {
            var postFfNormW = _weights.GetTensor($"{prefix}.post_feedforward_layernorm.weight");
            _ops.InsertBarrier();
            _ops.RmsNormResidual(_scratch.ProjOut, postFfNormW.Buffer, _scratch.HiddenA, _scratch.HiddenB,
                S, (uint)H, eps,
                hiddenBytes, postFfNormW.ByteSize, hiddenBytes, hiddenBytes);
        }
        (_scratch.HiddenA, _scratch.HiddenB) = (_scratch.HiddenB, _scratch.HiddenA);
    }

    /// <summary>
    /// Linear projection using regular FP32 GEMM (vision weights are BF16→FP32, not GPTQ).
    /// Weight naming: "{prefix}.linear.weight" for clipped_linear format.
    /// </summary>
    private void LinearProjection(string weightPrefix, Buffer input, Buffer output,
        uint M, uint N, uint K, ulong inputBytes, ulong outputBytes)
    {
        // Vision tower uses clipped_linear: weight is stored as "{prefix}.linear.weight"
        string weightName = $"{weightPrefix}.linear.weight";
        if (!_weights.HasTensor(weightName))
            weightName = $"{weightPrefix}.weight"; // fallback for non-clipped modules

        var w = _weights.GetTensor(weightName);
        _ops.GemmTransB(input, w.Buffer, output, M, N, K, inputBytes, w.ByteSize, outputBytes);
    }

    /// <summary>
    /// Compute position embeddings on CPU and add to hidden states on GPU.
    /// pos_embed = sum_over_axes(one_hot(pos_ids) @ table[2, 10240, 768])
    /// </summary>
    private void ComputeAndAddPositionEmbedding(ReadOnlySpan<int> positionIds, int numPatches)
    {
        int H = _config.HiddenSize;
        int posEmbSize = _config.PositionEmbeddingSize;

        // Read position embedding table from GPU via staging copy
        var tableTensor = _weights.GetTensor("model.vision_tower.patch_embedder.position_embedding_table");
        // table shape: [2, 10240, 768]
        int floatCount = (int)(tableTensor.ByteSize / sizeof(float));
        float[] tableData = _buf.DebugReadDeviceBuffer(tableTensor.Buffer, floatCount);

        // Compute position embeddings on CPU
        float[] posEmbed = new float[numPatches * H];
        for (int p = 0; p < numPatches; p++)
        {
            int px = positionIds[p * 2];
            int py = positionIds[p * 2 + 1];

            if (px < 0 || py < 0) continue; // padding patch

            // axis 0 (x): table[0, px, :]
            int xOffset = 0 * posEmbSize * H + Math.Clamp(px, 0, posEmbSize - 1) * H;
            // axis 1 (y): table[1, py, :]
            int yOffset = 1 * posEmbSize * H + Math.Clamp(py, 0, posEmbSize - 1) * H;

            for (int d = 0; d < H; d++)
            {
                posEmbed[p * H + d] = tableData[xOffset + d] + tableData[yOffset + d];
            }
        }

        // Upload and add to HiddenB (which has input_proj result)
        ulong hiddenBytes = (ulong)(numPatches * H * sizeof(float));
        _buf.UploadToDeviceBufferChunked(_scratch.PosEmbedBuf, posEmbed.AsSpan());
        _ops.ResidualAdd(_scratch.HiddenB, _scratch.PosEmbedBuf, _scratch.HiddenA,
            (uint)(numPatches * H), hiddenBytes);
    }

    private void UploadPatchData(ReadOnlySpan<float> patchPixels, int numPatches, int hiddenSize)
    {
        // Patch pixels are already: [num_patches, 3*patch_size^2] = [num_patches, 768]
        // Apply model normalization: x = 2*(x - 0.5) = 2*x - 1
        float[] normalized = new float[numPatches * hiddenSize];
        for (int i = 0; i < patchPixels.Length && i < normalized.Length; i++)
            normalized[i] = 2.0f * patchPixels[i] - 1.0f;

        _buf.UploadToDeviceBufferChunked(_scratch.HiddenA, normalized.AsSpan());
    }

    private void UploadPositionIds(ReadOnlySpan<int> posIds, int numPatches)
    {
        ulong needed = (ulong)(numPatches * 2 * sizeof(int));
        if (_posIdsBufSize < needed)
        {
            if (_posIdsBuf.Handle != 0) _buf.DestroyBuffer(_posIdsBuf, _posIdsMem);
            (_posIdsBuf, _posIdsMem) = _buf.CreateDeviceBuffer(needed);
            _posIdsBufSize = needed;
        }
        _buf.UploadToDeviceBufferChunked(_posIdsBuf, posIds);
    }

    private void EnsureScratchBuffers(int maxPatches, int maxSoftTokens)
    {
        if (_scratch.MaxPatches >= maxPatches) return;

        FreeScratchBuffers();

        int H = _config.HiddenSize;       // 768
        int heads = _config.NumAttentionHeads;
        int headDim = _config.HeadDim;
        int interSize = _config.IntermediateSize;
        int textHidden = _textConfig.HiddenSize;

        ulong hiddenBytes = (ulong)(maxPatches * H * sizeof(float));
        ulong qkvBytes = (ulong)(heads * maxPatches * headDim * sizeof(float));
        ulong mlpBytes = (ulong)(maxPatches * interSize * sizeof(float));
        ulong poolOutBytes = (ulong)(maxSoftTokens * H * sizeof(float));
        ulong projOutBytes = (ulong)(maxSoftTokens * textHidden * sizeof(float));

        (_scratch.HiddenA, _scratch.HiddenAMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (_scratch.HiddenB, _scratch.HiddenBMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (_scratch.NormOut, _scratch.NormOutMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (_scratch.ProjOut, _scratch.ProjOutMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (_scratch.QBuf, _scratch.QBufMem) = _buf.CreateDeviceBuffer(qkvBytes);
        (_scratch.KBuf, _scratch.KBufMem) = _buf.CreateDeviceBuffer(qkvBytes);
        (_scratch.VBuf, _scratch.VBufMem) = _buf.CreateDeviceBuffer(qkvBytes);
        (_scratch.AttnOut, _scratch.AttnOutMem) = _buf.CreateDeviceBuffer(qkvBytes);
        (_scratch.TransposeTmp, _scratch.TransposeTmpMem) = _buf.CreateDeviceBuffer(qkvBytes);
        (_scratch.GateBuf, _scratch.GateBufMem) = _buf.CreateDeviceBuffer(mlpBytes);
        (_scratch.UpBuf, _scratch.UpBufMem) = _buf.CreateDeviceBuffer(mlpBytes);
        (_scratch.PoolerOut, _scratch.PoolerOutMem) = _buf.CreateDeviceBuffer(poolOutBytes);
        (_scratch.ProjectionOut, _scratch.ProjectionOutMem) = _buf.CreateDeviceBuffer(projOutBytes);
        (_scratch.PosEmbedBuf, _scratch.PosEmbedBufMem) = _buf.CreateDeviceBuffer(hiddenBytes);

        _scratch.MaxPatches = maxPatches;
        Console.WriteLine($"  Vision scratch buffers allocated: {maxPatches} patches, " +
                          $"{(hiddenBytes * 4 + qkvBytes * 5 + mlpBytes * 2 + poolOutBytes + projOutBytes) / 1024 / 1024}MB");
    }

    private void EnsureScoresBuffer(ulong requiredSize)
    {
        if (_scratch.ScoresSize >= requiredSize) return;
        if (_scratch.ScoresBuf.Handle != 0) _buf.DestroyBuffer(_scratch.ScoresBuf, _scratch.ScoresMem);
        (_scratch.ScoresBuf, _scratch.ScoresMem) = _buf.CreateDeviceBuffer(requiredSize);
        _scratch.ScoresSize = requiredSize;
    }

    private void CreateOnesBuffer()
    {
        int maxDim = _config.HeadDim;
        ulong size = (ulong)(maxDim * sizeof(float));
        (_onesBuffer, _onesMem) = _buf.CreateBuffer(size,
            BufferUsageFlags.StorageBufferBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);
        Span<float> ones = new float[maxDim];
        ones.Fill(1.0f);
        _buf.UploadToBuffer(_onesMem, ones);
    }

    private void FreeScratchBuffers()
    {
        if (_scratch.MaxPatches == 0) return;
        _buf.DestroyBuffer(_scratch.HiddenA, _scratch.HiddenAMem);
        _buf.DestroyBuffer(_scratch.HiddenB, _scratch.HiddenBMem);
        _buf.DestroyBuffer(_scratch.NormOut, _scratch.NormOutMem);
        _buf.DestroyBuffer(_scratch.ProjOut, _scratch.ProjOutMem);
        _buf.DestroyBuffer(_scratch.QBuf, _scratch.QBufMem);
        _buf.DestroyBuffer(_scratch.KBuf, _scratch.KBufMem);
        _buf.DestroyBuffer(_scratch.VBuf, _scratch.VBufMem);
        _buf.DestroyBuffer(_scratch.AttnOut, _scratch.AttnOutMem);
        _buf.DestroyBuffer(_scratch.TransposeTmp, _scratch.TransposeTmpMem);
        _buf.DestroyBuffer(_scratch.GateBuf, _scratch.GateBufMem);
        _buf.DestroyBuffer(_scratch.UpBuf, _scratch.UpBufMem);
        _buf.DestroyBuffer(_scratch.PoolerOut, _scratch.PoolerOutMem);
        _buf.DestroyBuffer(_scratch.ProjectionOut, _scratch.ProjectionOutMem);
        _buf.DestroyBuffer(_scratch.PosEmbedBuf, _scratch.PosEmbedBufMem);
        if (_scratch.ScoresBuf.Handle != 0) _buf.DestroyBuffer(_scratch.ScoresBuf, _scratch.ScoresMem);
        _scratch = default;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        FreeScratchBuffers();
        if (_onesBuffer.Handle != 0) _buf.DestroyBuffer(_onesBuffer, _onesMem);
        if (_posIdsBuf.Handle != 0) _buf.DestroyBuffer(_posIdsBuf, _posIdsMem);
    }

    private struct VisionScratch
    {
        public int MaxPatches;
        public Buffer HiddenA, HiddenB, NormOut, ProjOut;
        public DeviceMemory HiddenAMem, HiddenBMem, NormOutMem, ProjOutMem;
        public Buffer QBuf, KBuf, VBuf, AttnOut, TransposeTmp;
        public DeviceMemory QBufMem, KBufMem, VBufMem, AttnOutMem, TransposeTmpMem;
        public Buffer GateBuf, UpBuf;
        public DeviceMemory GateBufMem, UpBufMem;
        public Buffer PoolerOut, ProjectionOut, PosEmbedBuf;
        public DeviceMemory PoolerOutMem, ProjectionOutMem, PosEmbedBufMem;
        public Buffer ScoresBuf;
        public DeviceMemory ScoresMem;
        public ulong ScoresSize;
    }
}

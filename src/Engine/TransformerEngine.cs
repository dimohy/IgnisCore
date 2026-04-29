using IgnisCore.Gpu;
using IgnisCore.Model;
using IgnisCore.TurboQuant;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IgnisCore.Engine;

/// <summary>
/// Gemma 4 Transformer inference engine.
/// Handles both prefill (full prompt processing) and decode (single token generation).
///
/// Gemma 4 specific features:
/// - Per-layer input mechanism (embed_tokens_per_layer + per_layer_model_projection)
/// - Q/K per-head RMSNorm
/// - Pre/Post feedforward RMSNorm
/// - Layer scalar
/// - KV sharing (last N layers reuse earlier layers' KV cache)
/// - Final logit softcapping (tanh)
/// </summary>
public sealed unsafe class TransformerEngine : IDisposable
{
    private readonly TensorOps _ops;
    private readonly BufferManager _buf;
    private readonly ModelConfig _config;
    private readonly ModelWeights _weights;
    private readonly KvCache _kvCache;
    private readonly bool _kvFp16;
    private readonly bool _isGptq;
    private readonly string _tensorPrefix;
    private readonly bool _hasPerLayerInput;
    private readonly float _perLayerInputScale;
    private readonly float _perLayerModelProjectionScale;
    private readonly int _perLayerDim;  // hidden_size_per_layer_input (256)
    private readonly int[] _mlpIntermediateSizes;
    private readonly int _maxMlpIntermediateSize;
    private readonly bool _cpuEmbedding; // true if embed_tokens is on CPU (too large for VRAM)
    private readonly bool _fp16Embedding; // true if embed_tokens is FP16 on GPU
    private readonly bool _bf16Embedding; // true if embed_tokens is BF16 on GPU
    private readonly bool _q8_0Embedding; // true if embed_tokens is Q8_0 on GPU
    private readonly float[] _layerScalars; // cached per-layer scalar values
    private readonly bool _hasFreqFactors; // true if rope_freqs.weight exists (GGUF proportional RoPE)
    private bool _disposed;
    private bool _fp16KvNeedsFirstDecodeIsolation;

    // Reusable scratch GPU buffers (allocated for max sequence length)
    private ScratchBuffers _scratch;

    // All-ones buffer for V norm (emulates with_scale=False)
    private Buffer _onesBuffer;
    private DeviceMemory _onesMem;

    public ModelConfig Config => _config;
    public KvCache KvCache => _kvCache;
    public TurboQuantKvCache? TqKvCache { get; set; }
    public int MaxLayersDebug { get; set; } = -1; // -1 = all layers
    public bool DebugDisableMLP { get; set; }
    public bool DebugDisablePerLayerInput { get; set; }
    public bool DebugDisablePerLayerInputDecode { get; set; } = false; // disable per-layer input for decode only
    public bool DebugDisableAttention { get; set; }
    public bool DebugForceSlowDecode { get; set; } = false; // force prefill path for decode
    public int DebugReadbackLayer { get; set; } = -1; // -1 = disabled
    public bool DebugDumpNorms { get; set; } = false; // dump hidden state norms per layer
    public bool UseCm2 { get; set; } = false;          // route prefill GEMMs to CoopMat2 Q8_0 path
    public bool UseFaCm2 { get; set; } = false;        // route prefill FlashAttn to CoopMat2 path
    public bool ApplyFinalLogitSoftcapping { get; set; } = true;
    public TensorOps Ops => _ops;
    public int LogicalMaxSeqLen { get; }
    public int PhysicalKvMaxSeqLen { get; }
    public double LastPerLayerCpuMs { get; private set; }
    public double LastDownloadMs { get; private set; }

    public TransformerEngine(TensorOps ops, ModelConfig config, ModelWeights weights, int maxSeqLen = 2048, bool kvFp16 = false, bool useTurboQuantKvCache = false)
    {
        _ops = ops;
        _buf = ops.BufferManager;
        _config = config;
        _weights = weights;
        _isGptq = config.IsGptq;
        LogicalMaxSeqLen = maxSeqLen;
        PhysicalKvMaxSeqLen = ComputeSafeFp16KvStride(maxSeqLen, kvFp16);

        // Determine tensor name prefix
        _tensorPrefix = weights.HasTensor("model.language_model.embed_tokens.weight")
                        || weights.HasCpuTensor("model.language_model.embed_tokens.weight")
            ? "model.language_model."
            : weights.HasTensor("model.embed_tokens.weight")
                        || weights.HasCpuTensor("model.embed_tokens.weight")
                ? "model."
                : "";

        // Check if embed_tokens is on CPU (too large for VRAM)
        string embedName = _tensorPrefix + "embed_tokens.weight";
        _cpuEmbedding = weights.HasCpuTensor(embedName) && !weights.HasTensor(embedName);

        // Detect FP16/BF16/Q8_0 embedding on GPU
        _fp16Embedding = weights.HasTensor(embedName) && weights.GetTensor(embedName).IsFP16;
        _bf16Embedding = weights.HasTensor(embedName) && weights.GetTensor(embedName).IsBF16;
        _q8_0Embedding = weights.HasTensor(embedName) && weights.GetTensor(embedName).IsQ8_0;

        // Per-layer input configuration
        _perLayerDim = config.HiddenSizePerLayerInput;
        _hasPerLayerInput = _perLayerDim > 0;
        _perLayerInputScale = MathF.Pow(2.0f, -0.5f); // 2^(-0.5) = 0.7071
        _perLayerModelProjectionScale = MathF.Pow(config.HiddenSize, -0.5f); // 1/sqrt(hidden_size)
        _mlpIntermediateSizes = ResolveMlpIntermediateSizes(config, weights, _tensorPrefix);
        _maxMlpIntermediateSize = _mlpIntermediateSizes.Max();

        // Determine per-layer head_dim (sliding -> head_dim, full -> global_head_dim)
        int[] headDimPerLayer = new int[config.NumHiddenLayers];
        int globalHd = config.GlobalHeadDim ?? config.HeadDim * 2;
        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            bool isFull = config.LayerTypes is not null &&
                          i < config.LayerTypes.Length &&
                          config.LayerTypes[i] == "full_attention";
            headDimPerLayer[i] = isFull ? globalHd : config.HeadDim;
        }

        bool[]? skipStandardKvCache = null;
        if (useTurboQuantKvCache)
        {
            skipStandardKvCache = new bool[config.NumHiddenLayers];
            int firstShared = config.NumHiddenLayers - config.NumKvSharedLayers;
            for (int i = 0; i < firstShared; i++)
            {
                skipStandardKvCache[i] = config.LayerTypes is not null &&
                    i < config.LayerTypes.Length &&
                    config.LayerTypes[i] == "full_attention";
            }
        }

        _kvCache = new KvCache(_buf, config.NumHiddenLayers, config.NumKvSharedLayers,
            config.NumKeyValueHeads, config.HeadDim, PhysicalKvMaxSeqLen,
            headDimPerLayer, config.LayerTypes, useFp16: kvFp16,
            skipLayerCache: skipStandardKvCache);
        _kvFp16 = kvFp16;
        _scratch = AllocateScratchBuffers(config, maxSeqLen, globalHd, _maxMlpIntermediateSize);

        // Create all-ones buffer for V norm (max head_dim size)
        int maxHd = Math.Max(config.HeadDim, globalHd);
        CreateOnesBuffer(maxHd);

        // Check for proportional RoPE freq_factors (GGUF rope_freqs.weight)
        string ropeFreqsName = _tensorPrefix + "rope_freqs.weight";
        _hasFreqFactors = weights.HasTensor(ropeFreqsName);
        if (_hasFreqFactors)
            Console.Error.WriteLine($"[INFO] Proportional RoPE enabled (rope_freqs.weight loaded)");

        // Pre-cache layer_scalar values from GPU to CPU
        _layerScalars = new float[config.NumHiddenLayers];
        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            string scalarName = $"{_tensorPrefix}layers.{i}.layer_scalar";
            if (weights.HasTensor(scalarName))
            {
                var st = weights.GetTensor(scalarName);
                var data = _buf.DebugReadDeviceBuffer(st.Buffer, 1);
                _layerScalars[i] = data[0];
            }
            else
            {
                _layerScalars[i] = 1.0f;
            }
        }
    }

    /// <summary>
    /// Returns the physical row stride used by FP16 KV buffers. Keep this identical
    /// to the logical context length; exact-stride NVIDIA Vulkan hazards are handled
    /// with command-buffer isolation instead of hidden KV stride padding.
    /// </summary>
    public static int ComputeSafeFp16KvStride(int logicalMaxSeqLen, bool kvFp16)
    {
        return logicalMaxSeqLen;
    }

    private static bool NeedsFp16KvFullAttentionIsolation(int logicalMaxSeqLen, int physicalKvMaxSeqLen, bool kvFp16)
    {
        if (!kvFp16 || physicalKvMaxSeqLen != logicalMaxSeqLen)
            return false;

        // NVIDIA Vulkan FP16 KV can device-lost on full_attention command-buffer
        // boundaries for exact logical strides. Keep the physical stride unchanged
        // and isolate full_attention batches instead of adding hidden padding.
        return logicalMaxSeqLen <= 4160 || logicalMaxSeqLen == 8192;
    }

    private static bool NeedsFp16KvFullAttentionDecodeIsolation(int logicalMaxSeqLen, int physicalKvMaxSeqLen, bool kvFp16, bool hasTurboQuantCache)
    {
        _ = hasTurboQuantCache;
        if (!kvFp16 || physicalKvMaxSeqLen != logicalMaxSeqLen)
            return false;

        // NVIDIA Vulkan FP16 KV exact-stride hazards can also appear during
        // decode when TurboQuant decompresses into exact-stride FP16 temp KV.
        return logicalMaxSeqLen <= 4160 || logicalMaxSeqLen == 8192;
    }

    private static int[] ResolveMlpIntermediateSizes(ModelConfig config, ModelWeights weights, string tensorPrefix)
    {
        int[] sizes = new int[config.NumHiddenLayers];
        for (int layer = 0; layer < sizes.Length; layer++)
        {
            string gateName = $"{tensorPrefix}layers.{layer}.mlp.gate_proj.weight";
            var gate = weights.GetTensor(gateName);
            if (gate.Shape.Length < 2 || gate.Shape[0] <= 0)
                throw new InvalidOperationException($"Invalid MLP gate tensor shape for layer {layer}: {string.Join("x", gate.Shape)}");

            int intermediateSize = gate.Shape[0];

            string upName = $"{tensorPrefix}layers.{layer}.mlp.up_proj.weight";
            var up = weights.GetTensor(upName);
            if (up.Shape.Length < 2 || up.Shape[0] != intermediateSize)
                throw new InvalidOperationException($"MLP up tensor shape mismatch for layer {layer}: gate={string.Join("x", gate.Shape)}, up={string.Join("x", up.Shape)}");

            string downName = $"{tensorPrefix}layers.{layer}.mlp.down_proj.weight";
            var down = weights.GetTensor(downName);
            if (down.Shape.Length < 2 || down.Shape[1] != intermediateSize)
                throw new InvalidOperationException($"MLP down tensor shape mismatch for layer {layer}: gate={string.Join("x", gate.Shape)}, down={string.Join("x", down.Shape)}");

            sizes[layer] = intermediateSize;
        }

        return sizes;
    }

    /// <summary>
    /// Forward pass: input token IDs -> final logits [vocabSize].
    /// seqLen > 1 = prefill, seqLen == 1 = decode.
    /// </summary>
    public void Forward(ReadOnlySpan<int> tokenIds, Span<float> outLogits)
        => Forward(tokenIds, outLogits, null);

    /// <summary>
    /// Greedy forward pass: returns argmax token ID directly via GPU-side reduction.
    /// Skips 1MB logits download + CPU argmax. Softcapping is monotonic and doesn't affect argmax.
    /// Only valid for decode (seqLen=1) with GPU embedding path.
    /// </summary>
    public int ForwardGreedy(ReadOnlySpan<int> tokenIds)
    {
        // Run full forward pass but skip logits download
        Span<float> dummyLogits = stackalloc float[0];
        ForwardCore(tokenIds, dummyLogits, null, greedy: true);

        // Read argmax result (single uint) from ArgMaxScratchBuf[0]
        Span<uint> result = stackalloc uint[1];
        _buf.DownloadFromBuffer(_scratch.ArgMaxScratchMem, result);
        return (int)result[0];
    }

    /// <summary>
    /// Forward pass with optional vision embedding injection.
    /// Vision embeddings replace image_token positions after text embedding.
    /// </summary>
    public void Forward(ReadOnlySpan<int> tokenIds, Span<float> outLogits, VisionInject? vision)
        => ForwardCore(tokenIds, outLogits, vision, greedy: false);

    private void ForwardCore(ReadOnlySpan<int> tokenIds, Span<float> outLogits, VisionInject? vision, bool greedy)
    {
        uint seqLen = (uint)tokenIds.Length;
        uint hiddenSize = (uint)_config.HiddenSize;
        uint posOffset = _kvCache.KvLength;

        // Enable descriptor set caching for decode (seqLen=1): buffers are static across tokens
        bool isDecode = seqLen == 1;
        // DSCache: replay descriptor sets across decode tokens.
        // Buffer-handle validation added (commit TBD) handles SwapHidden() rotation:
        // when ping-pong buffers swap, UpdateDescriptorSet detects the mismatch and
        // rebinds the cached descriptor set via actual vkUpdateDescriptorSets instead
        // of blindly skipping. Fast path (identical bindings) still skips the Vulkan call.
        if (isDecode && !_ops.DescriptorCacheEnabled)
            _ops.DescriptorCacheEnabled = true;
        else if (!isDecode && _ops.DescriptorCacheEnabled)
        {
            _ops.InvalidateDescriptorCache();
            _ops.DescriptorCacheEnabled = false;
        }
        ulong hiddenBytes = (ulong)(seqLen * hiddenSize * sizeof(float));

        // 1. Upload token IDs to GPU
        UploadTokenIds(tokenIds);

        // 2. Embedding lookup + scale
        float embedScale = MathF.Sqrt(_config.HiddenSize);
        string embedName = _tensorPrefix + "embed_tokens.weight";

        if (_cpuEmbedding)
        {
            // CPU-side: lookup rows from mmap, scale, upload to GPU
            float[] embedData = new float[tokenIds.Length * _config.HiddenSize];
            _weights.LookupCpuEmbeddingRows(embedName, tokenIds, embedData.AsSpan());

            for (int i = 0; i < embedData.Length; i++)
                embedData[i] *= embedScale;

            _buf.UploadToDeviceBufferChunked(_scratch.HiddenA, embedData.AsSpan());


        }

        // Per-layer input: embed_tokens_per_layer may be on CPU even when embed_tokens is on GPU
        if (_hasPerLayerInput && !_weights.HasTensor(_tensorPrefix + "embed_tokens_per_layer.weight"))
        {
            var plSw = System.Diagnostics.Stopwatch.StartNew();
            PreparePerLayerInputsCpu(tokenIds);
            plSw.Stop();
            LastPerLayerCpuMs = plSw.Elapsed.TotalMilliseconds;
        }
        else
        {
            LastPerLayerCpuMs = 0;
        }

        // Begin batched GPU command recording
        _ops.BeginBatch();

        if (_q8_0Embedding)
        {
            // Q8_0 interleaved GPU-side: embedding_q8_0 shader
            var embedTable = _weights.GetTensor(embedName);
            _ops.EmbeddingQ8_0(embedTable.Buffer, _scratch.TokenIdBuf, _scratch.HiddenA,
                seqLen, hiddenSize, embedTable.ByteSize, hiddenBytes,
                (uint)_config.VocabSize);

            // DEBUG: dump embedding output before scale
            if (Environment.GetEnvironmentVariable("IGNIS_DEBUG_EMBED") is "1")
            {
                _ops.EndBatch();
                var emb = _buf.DebugReadDeviceBuffer(_scratch.HiddenA, (int)(seqLen * hiddenSize));
                // Dump first token embedding (first 8 values)
                Console.Error.Write("  [EMBED_GPU] token0:");
                for (int di = 0; di < 8; di++) Console.Error.Write($" {emb[di]:G6}");
                Console.Error.WriteLine();
                _ops.BeginBatch();
            }

            _ops.InsertBarrier();
            _ops.Scale(_scratch.HiddenA, _scratch.HiddenB, seqLen * hiddenSize, embedScale, hiddenBytes);
            SwapHidden();
        }
        else if (_bf16Embedding)
        {
            // BF16 GPU-side: embedding_bf16 shader (dequant via u<<16)
            var embedTable = _weights.GetTensor(embedName);
            _ops.EmbeddingBF16(embedTable.Buffer, _scratch.TokenIdBuf, _scratch.HiddenA,
                seqLen, hiddenSize, embedTable.ByteSize, hiddenBytes);
            _ops.InsertBarrier();
            _ops.Scale(_scratch.HiddenA, _scratch.HiddenB, seqLen * hiddenSize, embedScale, hiddenBytes);
            SwapHidden();
        }
        else if (_fp16Embedding)
        {
            // FP16 GPU-side: embedding_fp16 shader
            var embedTable = _weights.GetTensor(embedName);
            _ops.EmbeddingFP16(embedTable.Buffer, _scratch.TokenIdBuf, _scratch.HiddenA,
                seqLen, hiddenSize, embedTable.ByteSize, hiddenBytes);
            _ops.InsertBarrier();
            _ops.Scale(_scratch.HiddenA, _scratch.HiddenB, seqLen * hiddenSize, embedScale, hiddenBytes);
            SwapHidden();
        }
        else if (!_cpuEmbedding)
        {
            // FP32 GPU-side: embedding shader
            var embedTable = _weights.GetTensor(embedName);
            _ops.Embedding(embedTable.Buffer, _scratch.TokenIdBuf, _scratch.HiddenA,
                seqLen, hiddenSize, embedTable.ByteSize, hiddenBytes);
            _ops.InsertBarrier();
            _ops.Scale(_scratch.HiddenA, _scratch.HiddenB, seqLen * hiddenSize, embedScale, hiddenBytes);
            SwapHidden();
        }

        // 2b. Vision embedding injection: replace image_token hidden states
        if (vision is { } v)
        {
            ulong dstOffset = (ulong)(v.StartPos * (int)hiddenSize * sizeof(float));
            ulong copySize = (ulong)(v.Count * (int)hiddenSize * sizeof(float));
            _ops.CopyBufferRegionInBatch(v.Buffer, 0, _scratch.HiddenA, dstOffset, copySize);
        }

        // 3. Per-layer input preparation
        if (_hasPerLayerInput)
        {
            string plEmbedName = _tensorPrefix + "embed_tokens_per_layer.weight";
            bool plOnGpu = _weights.HasTensor(plEmbedName);
            if (plOnGpu && _weights.GetTensor(plEmbedName).IsQ8_0)
                PreparePerLayerEmbedQ8_0(seqLen);
            else if (plOnGpu && _weights.GetTensor(plEmbedName).IsBF16)
                PreparePerLayerEmbedBF16(seqLen);
            else if (plOnGpu && _weights.GetTensor(plEmbedName).IsFP16)
                PreparePerLayerEmbedFP16(seqLen);
            else if (!plOnGpu)
            {
                // CPU path: already handled in PreparePerLayerInputsCpu before BeginBatch
            }
            PreparePerLayerInputsGpu(seqLen, hiddenBytes);
        }

        // 4. Run transformer layers
        int maxLayersToRun = MaxLayersDebug >= 0 ? Math.Min(MaxLayersDebug, _config.NumHiddenLayers) : _config.NumHiddenLayers;
        // Pipeline splits: submit CBs early so GPU can start while CPU records remaining layers.
        // Fewer splits = less QueueSubmit+AllocCB overhead (~55μs each).
        // 3 splits is optimal: enough pipelining, minimal overhead.
        int splitInterval = Math.Max(1, maxLayersToRun / 3);
        bool fp16KvFullAttentionIsolation = NeedsFp16KvFullAttentionIsolation(LogicalMaxSeqLen, PhysicalKvMaxSeqLen, _kvFp16);
        bool fp16KvFullAttentionDecodeIsolation = NeedsFp16KvFullAttentionDecodeIsolation(LogicalMaxSeqLen, PhysicalKvMaxSeqLen, _kvFp16, TqKvCache is not null);
        string exact8192PrefillIsolation = Environment.GetEnvironmentVariable("IGNIS_EXACT8192_PREFILL_ISOLATION") ?? "full";
        bool flushEachLayer = Environment.GetEnvironmentVariable("IGNIS_FLUSH_EACH_LAYER") == "1" ||
            (seqLen > 1 && fp16KvFullAttentionIsolation && exact8192PrefillIsolation != "full");
        bool isolateFullAttentionPrefill = seqLen > 1 && fp16KvFullAttentionIsolation && exact8192PrefillIsolation == "full";
        string defaultDecodeIsolation = LogicalMaxSeqLen <= 4160 ? "first-full" : "first-token-first-full";
        string exact8192DecodeIsolation = Environment.GetEnvironmentVariable("IGNIS_EXACT8192_DECODE_ISOLATION") ?? defaultDecodeIsolation;
        if (seqLen > 1 && fp16KvFullAttentionDecodeIsolation)
            _fp16KvNeedsFirstDecodeIsolation = true;
        bool isolateFullAttentionDecode = seqLen == 1 && !DebugForceSlowDecode && fp16KvFullAttentionDecodeIsolation &&
            exact8192DecodeIsolation != "none" &&
            (exact8192DecodeIsolation != "first-token-first-full" || _fp16KvNeedsFirstDecodeIsolation);
        int firstFullAttentionLayer = _config.LayerTypes is null
            ? -1
            : Array.IndexOf(_config.LayerTypes, "full_attention");
        bool splitPrefillBatch = Environment.GetEnvironmentVariable("IGNIS_SPLIT_PREFILL_BATCH") == "1";
        for (int layer = 0; layer < maxLayersToRun; layer++)
        {
            bool isFullAttentionLayer = _config.LayerTypes is not null && layer < _config.LayerTypes.Length &&
                _config.LayerTypes[layer] == "full_attention";
            bool isolateThisDecodeLayer = isolateFullAttentionDecode && isFullAttentionLayer &&
                (exact8192DecodeIsolation != "first-full" || layer == firstFullAttentionLayer);
            if (layer > 0 && ((isolateFullAttentionPrefill && isFullAttentionLayer) || isolateThisDecodeLayer))
            {
                _ops.EndBatch();
                _ops.BeginBatch();
            }

            // CPU/GPU pipelining: submit chunks so GPU starts executing
            if (layer > 0 && layer % splitInterval == 0 && ((seqLen == 1 && !DebugForceSlowDecode) || (seqLen > 1 && splitPrefillBatch)))
                _ops.SubmitAndContinueBatch();
            // In MinimalBarriers mode, only force barrier at layer boundaries
            if (_ops.MinimalBarriers)
                _ops.ForceBarrier();
            RunTransformerLayer(layer, seqLen, posOffset, hiddenBytes);

            if (flushEachLayer || (isolateFullAttentionPrefill && isFullAttentionLayer) || isolateThisDecodeLayer)
            {
                try
                {
                    _ops.EndBatch();
                }
                catch (Exception ex)
                {
                    throw new InvalidOperationException($"GPU batch failed after transformer layer {layer}.", ex);
                }
                _ops.BeginBatch();
            }

            // Dump hidden state norm after each layer
            if (DebugDumpNorms)
            {
                _ops.EndBatch();
                var h = _buf.DebugReadDeviceBuffer(_scratch.HiddenA, (int)(seqLen * hiddenSize));
                // Compute norm of last token's hidden state
                int start = (int)((seqLen - 1) * hiddenSize);
                float sumSq = 0;
                float maxAbs = 0;
                for (int j = start; j < start + (int)hiddenSize; j++)
                {
                    sumSq += h[j] * h[j];
                    float a = MathF.Abs(h[j]);
                    if (a > maxAbs) maxAbs = a;
                }
                float rms = MathF.Sqrt(sumSq / hiddenSize);
                string lType = _config.LayerTypes is not null && layer < _config.LayerTypes.Length
                    ? (_config.LayerTypes[layer] == "full_attention" ? "F" : "S") : "?";
                bool isShared = _kvCache.IsSharedLayer(layer);
                Console.Error.WriteLine($"  L{layer,2}({lType}{(isShared ? "s" : " ")}) rms={rms:G6} max={maxAbs:G6} h[0..3]=[{h[start]:G5},{h[start + 1]:G5},{h[start + 2]:G5},{h[start + 3]:G5}]");

                // Detailed dump matching llama.cpp l_out format (all tokens, sum + first/last 3 values)
                if (Environment.GetEnvironmentVariable("IGNIS_DUMP_DETAIL") is "1")
                {
                    float totalSum = 0;
                    for (int t = 0; t < (int)seqLen; t++)
                    {
                        int tOff = t * (int)hiddenSize;
                        float tokenSum = 0;
                        for (int d = 0; d < (int)hiddenSize; d++)
                            tokenSum += h[tOff + d];
                        totalSum += tokenSum;
                        Console.Error.Write($"    tok{t}: [{h[tOff]:F4}, {h[tOff + 1]:F4}, {h[tOff + 2]:F4}, ..., ");
                        Console.Error.WriteLine($"{h[tOff + (int)hiddenSize - 3]:F4}, {h[tOff + (int)hiddenSize - 2]:F4}, {h[tOff + (int)hiddenSize - 1]:F4}]");
                    }
                    Console.Error.WriteLine($"    sum = {totalSum:F6}");
                }

                _ops.BeginBatch();
            }
        }

        // 4b. TurboQuant prefill encode is performed inside each layer directly
        // from FP32 K/V tensors. Do not bulk-encode from _kvCache here: the main
        // cache may be FP16, and tq_encode expects float input.

        // 4c. Debug: dump pre-final-norm hidden state RMS per decode step
        if (Environment.GetEnvironmentVariable("IGNIS_DUMP_HIDDEN") is "1")
        {
            _ops.EndBatch();
            var h = _buf.DebugReadDeviceBuffer(_scratch.HiddenA, (int)(seqLen * hiddenSize));
            // For prefill, dump last token. For decode, dump the only token.
            int start = (int)((seqLen - 1) * hiddenSize);
            float sumSq = 0;
            float sumAbs = 0;
            for (int j = start; j < start + (int)hiddenSize; j++)
            {
                sumSq += h[j] * h[j];
                sumAbs += MathF.Abs(h[j]);
            }
            float rms = MathF.Sqrt(sumSq / hiddenSize);
            float meanAbs = sumAbs / hiddenSize;
            Console.Error.WriteLine($"  [HIDDEN] pos={posOffset} seqLen={seqLen} rms={rms:G6} meanAbs={meanAbs:G6} h[0..4]=[{h[start]:G5},{h[start + 1]:G5},{h[start + 2]:G5},{h[start + 3]:G5},{h[start + 4]:G5}]");
            _ops.BeginBatch();
        }

        // 5. Final RMSNorm
        var finalNorm = _weights.GetTensor(_tensorPrefix + "norm.weight");
        _ops.ForceBarrier(); // HiddenA from last layer (always needed)
        _ops.RmsNorm(_scratch.HiddenA, finalNorm.Buffer, _scratch.HiddenB,
            seqLen, hiddenSize, _config.RmsNormEps,
            hiddenBytes, finalNorm.ByteSize, hiddenBytes);


        // 6. LM Head - compute logits from last token's hidden state (inside batch)
        ulong lastHiddenBytes = (ulong)(hiddenSize * sizeof(float));
        ulong logitsBytes = (ulong)((long)_config.VocabSize * sizeof(float));

        if (!_cpuEmbedding)
        {
            // Copy last token's hidden state inside batch
            ulong srcOffset = seqLen > 1
                ? (ulong)((seqLen - 1) * hiddenSize * sizeof(float))
                : 0;
            _ops.CopyBufferRegionInBatch(_scratch.HiddenB, srcOffset,
                _scratch.LastHidden, 0, lastHiddenBytes);

            // Logits GEMM inside batch
            var embedTableLogits = _weights.GetTensor(embedName);
            if (_q8_0Embedding)
            {
                // DEBUG: dump LastHidden right before LM head
                if (Environment.GetEnvironmentVariable("IGNIS_DUMP_LAST_HIDDEN") == "1")
                {
                    _ops.EndBatch();
                    var lh = _buf.DebugReadDeviceBuffer(_scratch.LastHidden, (int)hiddenSize);
                    float sumSq = 0; for (int i = 0; i < lh.Length; i++) sumSq += lh[i] * lh[i];
                    Console.Error.WriteLine($"  [LAST_HIDDEN] seqLen={seqLen} rms={MathF.Sqrt(sumSq / hiddenSize):G5} h[0..7]=[{lh[0]:G4},{lh[1]:G4},{lh[2]:G4},{lh[3]:G4},{lh[4]:G4},{lh[5]:G4},{lh[6]:G4},{lh[7]:G4}]");
                    _ops.BeginBatch();
                }

                // DEBUG: bypass LM head Q8_1 quantization path
                if (Environment.GetEnvironmentVariable("IGNIS_LM_HEAD_FP32") == "1")
                {
                    // Use Q8_0 × FP32 path (gemm_q8_0_mv) instead of Q8_0 × Q8_1
                    _ops.GemmQ8_0(_scratch.LastHidden, embedTableLogits.Buffer, _scratch.LogitsBuf,
                        1, (uint)_config.VocabSize, hiddenSize,
                        lastHiddenBytes, embedTableLogits.ByteSize, logitsBytes);
                }
                else
                {
                    // Quantize last hidden state for dotPacked4x8EXT LM head
                    QuantizeActivation(_scratch.LastHidden, hiddenSize, lastHiddenBytes);
                    _ops.InsertBarrier();
                    _ops.GemmQ8_0Q8_1(_scratch.ActQ8_1, embedTableLogits.Buffer, _scratch.LogitsBuf,
                        (uint)_config.VocabSize, hiddenSize,
                        _scratch.ActQ8_1Size, embedTableLogits.ByteSize, logitsBytes);
                }
            }
            else if (_bf16Embedding)
            {
                _ops.GemmTransBBF16(_scratch.LastHidden, embedTableLogits.Buffer, _scratch.LogitsBuf,
                    1, (uint)_config.VocabSize, hiddenSize,
                    lastHiddenBytes, embedTableLogits.ByteSize, logitsBytes);
            }
            else if (_fp16Embedding)
            {
                _ops.GemmTransBFP16(_scratch.LastHidden, embedTableLogits.Buffer, _scratch.LogitsBuf,
                    1, (uint)_config.VocabSize, hiddenSize,
                    lastHiddenBytes, embedTableLogits.ByteSize, logitsBytes);
            }
            else
            {
                _ops.GemmTransB(_scratch.LastHidden, embedTableLogits.Buffer, _scratch.LogitsBuf,
                    1, (uint)_config.VocabSize, hiddenSize,
                    lastHiddenBytes, embedTableLogits.ByteSize, logitsBytes);
            }

            if (greedy)
            {
                // GPU-side argmax: skip 1MB logits download, just find max index
                _ops.InsertBarrier(); // LogitsBuf from GEMV
                _ops.ArgMax(_scratch.LogitsBuf, _scratch.ArgMaxScratchBuf,
                    (uint)_config.VocabSize, logitsBytes, _scratch.ArgMaxScratchSize);
                // ArgMax result written to ArgMaxScratchBuf[0] — download after EndBatch
            }
            else
            {
                // Copy logits from device-local to staging buffer (inside batch, DMA)
                _ops.CopyBufferInBatch(_scratch.LogitsBuf, _scratch.LogitsStagingBuf, logitsBytes);
            }
        }

        // End batched GPU command recording (submit + wait)
        _ops.EndBatch();
        if (seqLen == 1 && fp16KvFullAttentionDecodeIsolation && exact8192DecodeIsolation == "first-token-first-full")
            _fp16KvNeedsFirstDecodeIsolation = false;

        var dlSw = System.Diagnostics.Stopwatch.StartNew();
        if (greedy)
        {
            // Greedy: argmax result already computed on GPU.
            // ArgMaxScratchBuf[0] = argmax index. Downloaded by caller via ForwardGreedy().
            // Softcapping is monotonic (tanh) — doesn't change argmax. Skip download+softcap.
        }
        else if (_cpuEmbedding)
        {
            // CPU path: copy + logits must happen after EndBatch
            if (seqLen > 1)
            {
                ulong srcOffset = (ulong)((seqLen - 1) * hiddenSize * sizeof(float));
                _buf.CopyBufferRegion(_scratch.HiddenB, srcOffset,
                    _scratch.LastHidden, 0, lastHiddenBytes);
            }
            else
            {
                _buf.CopyBufferRegion(_scratch.HiddenB, 0,
                    _scratch.LastHidden, 0, lastHiddenBytes);
            }
            float[] lastHidden = new float[_config.HiddenSize];
            _buf.DownloadFromBuffer(_scratch.LastHiddenMem, lastHidden.AsSpan());

            float[] logitsBuf = new float[_config.VocabSize];
            ComputeLogitsCpu(lastHidden, logitsBuf);

            logitsBuf.AsSpan().CopyTo(outLogits);
        }
        else
        {
            // Invalidate CPU cache for non-coherent staging buffer, then direct memcpy
            _buf.InvalidateMemory(_scratch.LogitsStagingMem);
            ulong logitsSize = (ulong)(_config.VocabSize * sizeof(float));
            fixed (float* pDest = outLogits)
            {
                System.Buffer.MemoryCopy(_scratch.LogitsStagingMapped, pDest,
                    (long)logitsSize, (long)logitsSize);
            }
        }

        // 7. Final logit softcapping (CPU-side) — skip in greedy mode (tanh is monotonic)
        if (!greedy && ApplyFinalLogitSoftcapping && _config.FinalLogitSoftcapping is float cap && cap > 0)
        {
            // Debug: dump raw logits before softcapping
            if (Environment.GetEnvironmentVariable("IGNIS_DUMP_RAW_LOGITS") == "1")
            {
                // Find top-5 raw logits
                int vocabSize = _config.VocabSize;
                int[] topIdx = [0, 1, 2, 3, 4];
                float[] topVal = [outLogits[0], outLogits[1], outLogits[2], outLogits[3], outLogits[4]];
                for (int i = 5; i < vocabSize; i++)
                {
                    int minPos = 0;
                    for (int j = 1; j < 5; j++) { if (topVal[j] < topVal[minPos]) minPos = j; }
                    if (outLogits[i] > topVal[minPos]) { topVal[minPos] = outLogits[i]; topIdx[minPos] = i; }
                }
                // Sort by value descending
                for (int i = 0; i < 4; i++)
                    for (int j = i + 1; j < 5; j++)
                        if (topVal[j] > topVal[i]) { (topVal[i], topVal[j]) = (topVal[j], topVal[i]); (topIdx[i], topIdx[j]) = (topIdx[j], topIdx[i]); }
                float rawMean = 0;
                for (int i = 0; i < vocabSize; i++) rawMean += outLogits[i];
                rawMean /= vocabSize;
                Console.Error.WriteLine($"  [RAW_LOGIT] top5=[{topIdx[0]}:{topVal[0]:G6} {topIdx[1]}:{topVal[1]:G6} {topIdx[2]}:{topVal[2]:G6} {topIdx[3]}:{topVal[3]:G6} {topIdx[4]}:{topVal[4]:G6}] mean={rawMean:G6}");
            }
            for (int i = 0; i < _config.VocabSize; i++)
            {
                outLogits[i] = cap * MathF.Tanh(outLogits[i] / cap);
            }
        }

        // Advance KV cache position
        dlSw.Stop();
        LastDownloadMs = dlSw.Elapsed.TotalMilliseconds;
        _kvCache.Advance(tokenIds.Length);
        TqKvCache?.Advance(tokenIds.Length);
    }

    public void Reset()
    {
        _kvCache.Reset();
        TqKvCache?.Reset();
    }

    /// <summary>
    /// Dispatches the FP16 or FP32 KvCacheCopy based on the configured cache dtype.
    /// </summary>
    private void KvCacheCopyAdaptive(Buffer src, Buffer dst, uint numHeads, uint seqLen,
        uint headDim, uint maxSeqLen, uint posOffset, ulong srcSize, ulong dstSize)
    {
        if (_kvFp16)
            _ops.KvCacheCopyFp16(src, dst, numHeads, seqLen, headDim, maxSeqLen, posOffset, srcSize, dstSize);
        else
            _ops.KvCacheCopy(src, dst, numHeads, seqLen, headDim, maxSeqLen, posOffset, srcSize, dstSize);
    }

    private static bool ShouldCompareFaCm2(int layer)
    {
        if (Environment.GetEnvironmentVariable("IGNIS_COMPARE_FA_CM2") is not "1")
            return false;

        string? targetText = Environment.GetEnvironmentVariable("IGNIS_COMPARE_FA_CM2_LAYER");
        return !int.TryParse(targetText, out int targetLayer) || targetLayer == layer;
    }

    private void DumpFaCm2Comparison(int layer, uint numQHeads, uint seqLen, uint headDim,
        Buffer referenceBuffer, Buffer cm2Buffer)
    {
        int count = checked((int)(numQHeads * seqLen * headDim));
        float[] reference = _buf.DebugReadDeviceBuffer(referenceBuffer, count);
        float[] cm2 = _buf.DebugReadDeviceBuffer(cm2Buffer, count);

        double sumAbs = 0.0;
        double sumRefAbs = 0.0;
        double sumCm2Abs = 0.0;
        float maxAbs = 0.0f;
        int maxIdx = 0;
        int badCount = 0;
        int nonZeroCm2 = 0;

        for (int idx = 0; idx < count; idx++)
        {
            float a = reference[idx];
            float b = cm2[idx];
            if (!float.IsFinite(a) || !float.IsFinite(b))
                badCount++;

            float diff = MathF.Abs(a - b);
            sumAbs += diff;
            sumRefAbs += MathF.Abs(a);
            sumCm2Abs += MathF.Abs(b);
            if (MathF.Abs(b) > 1.0e-7f)
                nonZeroCm2++;
            if (diff > maxAbs)
            {
                maxAbs = diff;
                maxIdx = idx;
            }
        }

        int elemsPerToken = checked((int)(numQHeads * headDim));
        int token = maxIdx / elemsPerToken;
        int rem = maxIdx % elemsPerToken;
        int head = rem / (int)headDim;
        int dim = rem % (int)headDim;
        double meanAbs = sumAbs / count;
        double meanRefAbs = sumRefAbs / count;
        double meanCm2Abs = sumCm2Abs / count;
        double rel = meanAbs / Math.Max(meanRefAbs, 1.0e-12);

        Console.Error.WriteLine($"  [FA_CM2_COMPARE] layer={layer} qHeads={numQHeads} seq={seqLen} headDim={headDim} maxAbs={maxAbs:G6} meanAbs={meanAbs:G6} meanRefAbs={meanRefAbs:G6} meanCm2Abs={meanCm2Abs:G6} nonZeroCm2={nonZeroCm2}/{count} rel={rel:G6} bad={badCount}");
        Console.Error.WriteLine($"  [FA_CM2_COMPARE] maxAt token={token} head={head} dim={dim} ref={reference[maxIdx]:G6} cm2={cm2[maxIdx]:G6}");
    }

    // ─── Internal Implementation ───

    /// <summary>
    /// CPU-side logits computation: hidden[1, H] @ embed_tokens[V, H]^T = logits[1, V]
    /// Used when embed_tokens is too large for VRAM.
    /// </summary>
    private void ComputeLogitsCpu(ReadOnlySpan<float> hidden, Span<float> logits)
    {
        string embedName = _tensorPrefix + "embed_tokens.weight";
        int vocabSize = _config.VocabSize;
        int hiddenSize = _config.HiddenSize;

        // Read embed_tokens rows in batches for memory efficiency
        const int batchSize = 1024;
        int[] batchIds = new int[batchSize];
        float[] batchRows = new float[batchSize * hiddenSize];

        for (int vStart = 0; vStart < vocabSize; vStart += batchSize)
        {
            int count = Math.Min(batchSize, vocabSize - vStart);
            for (int i = 0; i < count; i++)
                batchIds[i] = vStart + i;

            _weights.LookupCpuEmbeddingRows(embedName, batchIds.AsSpan(0, count),
                batchRows.AsSpan(0, count * hiddenSize));

            for (int i = 0; i < count; i++)
            {
                float dot = 0;
                var row = batchRows.AsSpan(i * hiddenSize, hiddenSize);
                for (int k = 0; k < hiddenSize; k++)
                    dot += hidden[k] * row[k];
                logits[vStart + i] = dot;
            }
        }
    }

    /// <summary>
    /// CPU part of per-layer input preparation:
    /// embed_tokens_per_layer lookup, scale, and upload to host-visible GPU buffer.
    /// Must be called BEFORE BeginBatch.
    /// </summary>
    private void PreparePerLayerInputsCpu(ReadOnlySpan<int> tokenIds)
    {
        int nLayers = _config.NumHiddenLayers;
        int totalPerLayerDim = nLayers * _perLayerDim;
        uint totalElements = (uint)tokenIds.Length * (uint)totalPerLayerDim;

        string cpuEmbedName = _tensorPrefix + "embed_tokens_per_layer.weight";

        float[] embedData = new float[totalElements];
        _weights.LookupCpuEmbeddingRows(cpuEmbedName, tokenIds, embedData.AsSpan());

        float perLayerEmbedScale = MathF.Sqrt(_perLayerDim);
        for (int i = 0; i < embedData.Length; i++)
            embedData[i] *= perLayerEmbedScale;

        _buf.UploadToBuffer(_scratch.PerLayerEmbedMem, embedData.AsSpan());
    }

    /// <summary>
    /// GPU FP16 per-layer embedding lookup: reads embed_tokens_per_layer (FP16) directly on GPU.
    /// Replaces PreparePerLayerInputsCpu when embeddings are FP16 on GPU.
    /// Must be called inside BeginBatch.
    /// </summary>
    private void PreparePerLayerEmbedFP16(uint seqLen)
    {
        int nLayers = _config.NumHiddenLayers;
        int totalPerLayerDim = nLayers * _perLayerDim;
        uint totalElements = seqLen * (uint)totalPerLayerDim;
        ulong perLayerBytes = (ulong)(totalElements * sizeof(float));

        string plEmbedName = _tensorPrefix + "embed_tokens_per_layer.weight";
        var plTable = _weights.GetTensor(plEmbedName);

        // FP16 embedding lookup → FP32 output [seq, nLayers * plDim]
        _ops.EmbeddingFP16(plTable.Buffer, _scratch.TokenIdBuf, _scratch.PerLayerEmbed,
            seqLen, (uint)totalPerLayerDim, plTable.ByteSize, perLayerBytes);

        // Scale by sqrt(perLayerDim)
        float perLayerEmbedScale = MathF.Sqrt(_perLayerDim);
        _ops.InsertBarrier();
        _ops.Scale(_scratch.PerLayerEmbed, _scratch.PerLayerEmbed,
            totalElements, perLayerEmbedScale, perLayerBytes);
    }

    /// <summary>
    /// GPU BF16 per-layer embedding lookup: reads embed_tokens_per_layer (BF16) directly on GPU.
    /// BF16→FP32 dequant happens in shader via uintBitsToFloat(u &lt;&lt; 16).
    /// Must be called inside BeginBatch.
    /// </summary>
    private void PreparePerLayerEmbedBF16(uint seqLen)
    {
        int nLayers = _config.NumHiddenLayers;
        int totalPerLayerDim = nLayers * _perLayerDim;
        uint totalElements = seqLen * (uint)totalPerLayerDim;
        ulong perLayerBytes = (ulong)(totalElements * sizeof(float));

        string plEmbedName = _tensorPrefix + "embed_tokens_per_layer.weight";
        var plTable = _weights.GetTensor(plEmbedName);

        // BF16 embedding lookup → FP32 output [seq, nLayers * plDim]
        _ops.EmbeddingBF16(plTable.Buffer, _scratch.TokenIdBuf, _scratch.PerLayerEmbed,
            seqLen, (uint)totalPerLayerDim, plTable.ByteSize, perLayerBytes);

        // Scale by sqrt(perLayerDim)
        float perLayerEmbedScale = MathF.Sqrt(_perLayerDim);
        _ops.InsertBarrier();
        _ops.Scale(_scratch.PerLayerEmbed, _scratch.PerLayerEmbed,
            totalElements, perLayerEmbedScale, perLayerBytes);
    }

    /// <summary>
    /// GPU Q8_0 per-layer embedding lookup: reads embed_tokens_per_layer (Q8_0 interleaved) on GPU.
    /// Q8_0→FP32 dequant via embedding_q8_0 shader.
    /// Must be called inside BeginBatch.
    /// </summary>
    private void PreparePerLayerEmbedQ8_0(uint seqLen)
    {
        int nLayers = _config.NumHiddenLayers;
        int totalPerLayerDim = nLayers * _perLayerDim;
        uint totalElements = seqLen * (uint)totalPerLayerDim;
        ulong perLayerBytes = (ulong)(totalElements * sizeof(float));

        string plEmbedName = _tensorPrefix + "embed_tokens_per_layer.weight";
        var plTable = _weights.GetTensor(plEmbedName);

        // Q8_0 interleaved embedding lookup → FP32 output [seq, nLayers * plDim]
        _ops.EmbeddingQ8_0(plTable.Buffer, _scratch.TokenIdBuf, _scratch.PerLayerEmbed,
            seqLen, (uint)totalPerLayerDim, plTable.ByteSize, perLayerBytes,
            (uint)_config.VocabSize);

        // Scale by sqrt(perLayerDim)
        float perLayerEmbedScale = MathF.Sqrt(_perLayerDim);
        _ops.InsertBarrier();
        _ops.Scale(_scratch.PerLayerEmbed, _scratch.PerLayerEmbed,
            totalElements, perLayerEmbedScale, perLayerBytes);
    }

    /// <summary>
    /// GPU compute part of per-layer input preparation:
    /// projection, norm, combine with embedding. Runs inside batch.
    /// </summary>
    private void PreparePerLayerInputsGpu(uint seqLen, ulong hiddenBytes)
    {
        int nLayers = _config.NumHiddenLayers;
        int totalPerLayerDim = nLayers * _perLayerDim;
        uint totalElements = seqLen * (uint)totalPerLayerDim;
        ulong perLayerBytes = (ulong)(totalElements * sizeof(float));
        _ops.InsertBarrier(); // HiddenA from embedding
        LinearProjection(_tensorPrefix + "per_layer_model_projection",
            _scratch.HiddenA, _scratch.PerLayerProj,
            seqLen, (uint)totalPerLayerDim, (uint)_config.HiddenSize,
            hiddenBytes, perLayerBytes);

        // Scale by 1/sqrt(hidden_size)
        _ops.InsertBarrier();
        _ops.Scale(_scratch.PerLayerProj, _scratch.PerLayerProj,
            totalElements, _perLayerModelProjectionScale, perLayerBytes);

        // 3. RMSNorm with per_layer_projection_norm weight [perLayerDim]
        //    Processing unit: [seq * nLayers, perLayerDim]
        var normW = _weights.GetTensor(_tensorPrefix + "per_layer_projection_norm.weight");
        _ops.InsertBarrier();
        _ops.RmsNorm(_scratch.PerLayerProj, normW.Buffer, _scratch.PerLayerProj,
            seqLen * (uint)nLayers, (uint)_perLayerDim, _config.RmsNormEps,
            perLayerBytes, normW.ByteSize, perLayerBytes);

        // 4. combined = (projection + embedding) * per_layer_input_scale
        _ops.InsertBarrier();
        _ops.ResidualAdd(_scratch.PerLayerProj, _scratch.PerLayerEmbed, _scratch.PerLayerCombined,
            totalElements, perLayerBytes);
        _ops.InsertBarrier();
        _ops.Scale(_scratch.PerLayerCombined, _scratch.PerLayerCombined,
            totalElements, _perLayerInputScale, perLayerBytes);
    }

    private void RunTransformerLayer(int layer, uint seqLen, uint posOffset, ulong hiddenBytes)
    {
        string prefix = $"{_tensorPrefix}layers.{layer}";
        uint hiddenSize = (uint)_config.HiddenSize;
        bool isFullAttn = _config.LayerTypes is not null &&
                          layer < _config.LayerTypes.Length &&
                          _config.LayerTypes[layer] == "full_attention";
        int headDim = isFullAttn ? (_config.GlobalHeadDim ?? _config.HeadDim * 2) : _config.HeadDim;
        uint numQHeads = (uint)_config.NumAttentionHeads;
        uint numKvHeads = (uint)_config.NumKeyValueHeads;
        uint slidingWindow = isFullAttn ? 0u : (uint)_config.SlidingWindow;
        bool isKvShared = _kvCache.IsSharedLayer(layer);

        // RoPE parameters
        float ropeTheta = isFullAttn ? _config.FullRopeTheta : _config.SlidingRopeTheta;
        // With freq_factors (GGUF): ropeDim = head_dim (all dims rotated, freq_factors handle proportional)
        // Without (SafeTensors): ropeDim = head_dim * partial_rotary_factor (only partial dims rotated)
        uint ropeDim = (_hasFreqFactors && isFullAttn)
            ? (uint)headDim
            : isFullAttn ? (uint)(headDim * _config.FullPartialRotaryFactor) : (uint)headDim;

        // ─── Pre-Attention Norm ───
        var inputNorm = _weights.GetTensor($"{prefix}.input_layernorm.weight");
        // Fused RmsNorm+Projection: each projection normalizes HiddenA inline (decode only)
        bool fuseAttnNorm = seqLen == 1 && !DebugForceSlowDecode && !_isGptq && !_q8_0Embedding && !DebugDisableAttention;
        // BF16 fused path
        bool fuseAttnBF16 = fuseAttnNorm;
        // Q8_0 fused: disabled (Q8_1 DP4a path is faster; INT8 is ~16x FP32 throughput)
        bool fuseAttnQ8_0 = false;

        // Q8_1 MV path: quantize activation once, reuse for multiple Q8_0 GEMVs via dotPacked4x8EXT
        bool useQ8_1Mv = _q8_0Embedding && seqLen == 1 && !DebugForceSlowDecode;

        // Prefill MMQ path: quantize once, reuse for Q/K/V (and gate/up) projections
        // Saves 3 quantize dispatches + 3 barriers per layer vs per-projection quantize
        bool usePrefillMmq = _q8_0Embedding && seqLen > 1;

        // Fused RmsNorm+Q8_1: single WG of 256 threads for decode (seqLen=1).
        // Eliminates 1 dispatch + 1 barrier per invocation (2x: attn + MLP).
        bool fuseNormQuantize = useQ8_1Mv;
        // Prefill: fused RmsNorm + Q8_1 batch (M-row) — same savings as decode
        bool fuseNormQuantizePrefill = usePrefillMmq && Environment.GetEnvironmentVariable("IGNIS_DISABLE_PREFILL_FUSION") != "1";

        _ops.InsertBarrier(); // B1: HiddenA from previous layer
        if (!fuseAttnNorm && !fuseNormQuantize && !fuseNormQuantizePrefill)
        {
            _ops.RmsNorm(_scratch.HiddenA, inputNorm.Buffer, _scratch.NormOut,
                seqLen, hiddenSize, _config.RmsNormEps,
                hiddenBytes, inputNorm.ByteSize, hiddenBytes);
        }

        if (!DebugDisableAttention)
        {
        // ─── QKV Projection ───
        uint qDim = numQHeads * (uint)headDim;
        uint kvDim = numKvHeads * (uint)headDim;
        ulong qBytes = (ulong)(seqLen * qDim * sizeof(float));
        ulong kvBytes = (ulong)(seqLen * kvDim * sizeof(float));

        if (fuseAttnBF16)
        {
            // Fused BF16: HiddenA + inputNorm → QBuf directly, no B2 needed
            var qw = _weights.GetTensor($"{prefix}.self_attn.q_proj.weight");
            _ops.RmsNormGemmTransBBF16MV(_scratch.HiddenA, inputNorm.Buffer, qw.Buffer, _scratch.QBuf,
                qDim, hiddenSize, _config.RmsNormEps,
                hiddenBytes, inputNorm.ByteSize, qw.ByteSize, qBytes);

            if (!isKvShared)
            {
                var kw = _weights.GetTensor($"{prefix}.self_attn.k_proj.weight");
                _ops.RmsNormGemmTransBBF16MV(_scratch.HiddenA, inputNorm.Buffer, kw.Buffer, _scratch.KBuf,
                    kvDim, hiddenSize, _config.RmsNormEps,
                    hiddenBytes, inputNorm.ByteSize, kw.ByteSize, kvBytes);
                var vw = _weights.GetTensor($"{prefix}.self_attn.v_proj.weight");
                _ops.RmsNormGemmTransBBF16MV(_scratch.HiddenA, inputNorm.Buffer, vw.Buffer, _scratch.VBuf,
                    kvDim, hiddenSize, _config.RmsNormEps,
                    hiddenBytes, inputNorm.ByteSize, vw.ByteSize, kvBytes);
            }
        }
        else if (fuseAttnQ8_0)
        {
            // Fused Q8_0: HiddenA + inputNorm → QBuf directly, no B2 needed
            var qw = _weights.GetTensor($"{prefix}.self_attn.q_proj.weight");
            _ops.RmsNormGemmQ8_0MV(_scratch.HiddenA, inputNorm.Buffer, qw.Buffer, _scratch.QBuf,
                qDim, hiddenSize, _config.RmsNormEps,
                hiddenBytes, inputNorm.ByteSize, qw.ByteSize, qBytes);

            if (!isKvShared)
            {
                var kw = _weights.GetTensor($"{prefix}.self_attn.k_proj.weight");
                _ops.RmsNormGemmQ8_0MV(_scratch.HiddenA, inputNorm.Buffer, kw.Buffer, _scratch.KBuf,
                    kvDim, hiddenSize, _config.RmsNormEps,
                    hiddenBytes, inputNorm.ByteSize, kw.ByteSize, kvBytes);
                var vw = _weights.GetTensor($"{prefix}.self_attn.v_proj.weight");
                _ops.RmsNormGemmQ8_0MV(_scratch.HiddenA, inputNorm.Buffer, vw.Buffer, _scratch.VBuf,
                    kvDim, hiddenSize, _config.RmsNormEps,
                    hiddenBytes, inputNorm.ByteSize, vw.ByteSize, kvBytes);
            }
        }
        else
        {
            // Q is always computed
            _ops.InsertBarrier(); // B2: NormOut / HiddenA from input norm
            if (useQ8_1Mv)
            {
                if (fuseNormQuantize)
                {
                    // Fused RmsNorm + Q8_1 quantize: HiddenA → ActQ8_1 (single dispatch)
                    _ops.RmsNormQuantizeQ8_1(_scratch.HiddenA, inputNorm.Buffer, _scratch.ActQ8_1,
                        hiddenSize, _config.RmsNormEps,
                        hiddenBytes, inputNorm.ByteSize, _scratch.ActQ8_1Size);
                }
                else
                {
                    // Separate: NormOut → ActQ8_1
                    QuantizeActivation(_scratch.NormOut, hiddenSize, hiddenBytes);
                }
                _ops.InsertBarrier();
                LinearProjectionQ8_1($"{prefix}.self_attn.q_proj", _scratch.QBuf,
                    qDim, hiddenSize, qBytes);
            }
            else if (usePrefillMmq)
            {
                // Prefill: fused RmsNorm + batch Q8_1 quantize into ActQ8_1 in a single dispatch.
                // Saves 1 dispatch + 1 barrier (no separate RmsNorm + QuantizeQ8_1Batch).
                ulong actQ8_1Bytes = (ulong)seqLen * (hiddenSize / 4 + hiddenSize / 32) * sizeof(uint);
                bool cm2Q = UseCm2 && seqLen > 32;
                if (cm2Q)
                {
                    // CoopMat2 path: fused RmsNorm+FP16 → ActFp16, then GEMM cm2.
                    // K/V projections below will reuse ActFp16 (no Q8_1 quantize needed).
                    _ops.RmsNormToF16Batch(_scratch.HiddenA, inputNorm.Buffer, _scratch.ActFp16,
                        seqLen, hiddenSize, _config.RmsNormEps,
                        hiddenBytes, inputNorm.ByteSize, _scratch.ActFp16Size);
                    _ops.InsertBarrier();
                    var qw = _weights.GetTensor($"{prefix}.self_attn.q_proj.weight");
                    _ops.GemmQ8_0Cm2(_scratch.ActFp16, qw.Buffer, _scratch.QBuf, seqLen, qDim, hiddenSize,
                        _scratch.ActFp16Size, qw.ByteSize, qBytes);
                }
                else
                {
                    _ops.RmsNormQuantizeQ8_1Batch(_scratch.HiddenA, inputNorm.Buffer, _scratch.ActQ8_1,
                        seqLen, hiddenSize, _config.RmsNormEps,
                        hiddenBytes, inputNorm.ByteSize, actQ8_1Bytes);
                    _ops.InsertBarrier();
                    var qw = _weights.GetTensor($"{prefix}.self_attn.q_proj.weight");
                    _ops.GemmQ8_0Mmq(_scratch.ActQ8_1, qw.Buffer, _scratch.QBuf, seqLen, qDim, hiddenSize,
                        actQ8_1Bytes, qw.ByteSize, qBytes);
                }

                // DEBUG: read QBuf right after GEMM to catch Q-specific bug
                if (layer == DebugReadbackLayer && Environment.GetEnvironmentVariable("IGNIS_DUMP_Q_POSTGEMM") is "1")
                {
                    _ops.EndBatch();
                    var qPost = _buf.DebugReadDeviceBuffer(_scratch.QBuf, (int)(seqLen * qDim));
                    Console.WriteLine($"  [DBG L{layer}] Q POST-GEMM seqLen={seqLen} qDim={qDim} first8=[{qPost[0]:G5},{qPost[1]:G5},{qPost[2]:G5},{qPost[3]:G5},{qPost[4]:G5},{qPost[5]:G5},{qPost[6]:G5},{qPost[7]:G5}]");
                    Console.WriteLine($"  [DBG L{layer}] Q POST-GEMM stats: min={qPost.Min():G5} max={qPost.Max():G5} rms={MathF.Sqrt(qPost.Select(x => x * x).Average()):G5}");
                    _ops.BeginBatch();
                }
            }
            else
            {
                LinearProjection($"{prefix}.self_attn.q_proj", _scratch.NormOut, _scratch.QBuf,
                    seqLen, qDim, hiddenSize, hiddenBytes, qBytes);
            }
        }

        var qNorm = _weights.GetTensor($"{prefix}.self_attn.q_norm.weight");
        bool useFF = _hasFreqFactors && isFullAttn; // proportional RoPE with freq_factors
        // Fused prefill: NormTransposeRoPE produces [H, S, D] directly in AttnOut buffer
        bool fusePrefillTranspose = seqLen > 1 && !DebugForceSlowDecode;
        _ops.InsertBarrier(); // B3: QBuf from Q projection
        if (seqLen == 1 && !DebugForceSlowDecode)
        {
            // Decode: fused Q RMSNorm + RoPE in single dispatch
            if (useFF)
            {
                var ff = _weights.GetTensor(_tensorPrefix + "rope_freqs.weight");
                _ops.RmsNormRoPEFF(_scratch.QBuf, qNorm.Buffer, _scratch.QBuf, ff.Buffer,
                    numQHeads, (uint)headDim, _config.RmsNormEps,
                    ropeDim, ropeTheta, posOffset,
                    qBytes, qNorm.ByteSize, qBytes, ff.ByteSize);
            }
            else
            {
                _ops.RmsNormRoPE(_scratch.QBuf, qNorm.Buffer, _scratch.QBuf,
                    numQHeads, (uint)headDim, _config.RmsNormEps,
                    ropeDim, ropeTheta, posOffset,
                    qBytes, qNorm.ByteSize, qBytes);
            }
        }
        else if (fusePrefillTranspose)
        {
            // Fused prefill: Norm + Transpose + RoPE in one dispatch → output to AttnOut [H, S, D]
            if (useFF)
            {
                var ff = _weights.GetTensor(_tensorPrefix + "rope_freqs.weight");
                _ops.NormTransposeRoPEFF(_scratch.QBuf, qNorm.Buffer, _scratch.AttnOut, ff.Buffer,
                    numQHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                    ropeDim, ropeTheta, posOffset,
                    qBytes, qNorm.ByteSize, qBytes, ff.ByteSize);
            }
            else
            {
                _ops.NormTransposeRoPE(_scratch.QBuf, qNorm.Buffer, _scratch.AttnOut,
                    numQHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                    ropeDim, ropeTheta, posOffset,
                    qBytes, qNorm.ByteSize, qBytes);
            }
        }

        bool useDirectTqPrefillKv = TqKvCache is not null && seqLen > 1 && posOffset == 0 &&
            !isKvShared && TqKvCache.UsesTurboQuantLayer(layer);
        ulong directTqPrefillKvFp16Bytes = useDirectTqPrefillKv
            ? (ulong)(seqLen * kvDim * sizeof(ushort))
            : 0UL;

        if (!isKvShared)
        {
            if (!fuseAttnNorm)
            {
                if (useQ8_1Mv)
                {
                    // Reuse ActQ8_1 from Q projection quantization
                    LinearProjectionQ8_1($"{prefix}.self_attn.k_proj", _scratch.KBuf,
                        kvDim, hiddenSize, kvBytes);
                    LinearProjectionQ8_1($"{prefix}.self_attn.v_proj", _scratch.VBuf,
                        kvDim, hiddenSize, kvBytes);
                }
                else if (usePrefillMmq)
                {
                    // Reuse ActQ8_1 from Q quantization (NormOut unchanged, no re-quantize needed)
                    ulong actQ8_1Bytes = (ulong)seqLen * (hiddenSize / 4 + hiddenSize / 32) * sizeof(uint);
                    bool cm2KV = UseCm2 && seqLen > 32;
                    var kw = _weights.GetTensor($"{prefix}.self_attn.k_proj.weight");
                    var vw = _weights.GetTensor($"{prefix}.self_attn.v_proj.weight");
                    if (cm2KV)
                    {
                        _ops.GemmQ8_0Cm2(_scratch.ActFp16, kw.Buffer, _scratch.KBuf, seqLen, kvDim, hiddenSize,
                            _scratch.ActFp16Size, kw.ByteSize, kvBytes);
                        _ops.GemmQ8_0Cm2(_scratch.ActFp16, vw.Buffer, _scratch.VBuf, seqLen, kvDim, hiddenSize,
                            _scratch.ActFp16Size, vw.ByteSize, kvBytes);
                    }
                    else
                    {
                        _ops.GemmQ8_0Mmq(_scratch.ActQ8_1, kw.Buffer, _scratch.KBuf, seqLen, kvDim, hiddenSize,
                            actQ8_1Bytes, kw.ByteSize, kvBytes);
                        _ops.GemmQ8_0Mmq(_scratch.ActQ8_1, vw.Buffer, _scratch.VBuf, seqLen, kvDim, hiddenSize,
                            actQ8_1Bytes, vw.ByteSize, kvBytes);
                    }
                }
                else
                {
                    // Non-fused: K/V proj reads NormOut (independent of Q path, no barrier needed)
                    LinearProjection($"{prefix}.self_attn.k_proj", _scratch.NormOut, _scratch.KBuf,
                        seqLen, kvDim, hiddenSize, hiddenBytes, kvBytes);
                    LinearProjection($"{prefix}.self_attn.v_proj", _scratch.NormOut, _scratch.VBuf,
                        seqLen, kvDim, hiddenSize, hiddenBytes, kvBytes);
                }
            }

            // K per-head RMSNorm + KV Cache Update
            var kNorm = _weights.GetTensor($"{prefix}.self_attn.k_norm.weight");
            bool useTqCompressedKv = TqKvCache is not null && TqKvCache.UsesTurboQuantLayer(layer);
            Buffer kC = default;
            Buffer vC = default;
            uint maxSeqC = 0;
            ulong cacheSizeC = 0;
            if (!useTqCompressedKv)
            {
                var lc = _kvCache.GetLayerCache(layer);
                kC = lc.KCache;
                vC = lc.VCache;
                maxSeqC = lc.MaxSeqLen;
                cacheSizeC = lc.CacheSize;
            }

            // Fused decode path: NormRoPE writes directly to KV cache (saves 2 dispatches + 1 barrier).
            // Disabled when KV cache is FP16 (fused shader writes FP32 only).
            bool fuseKvNormCache = seqLen == 1 && !DebugForceSlowDecode && TqKvCache is null && !_kvFp16 && !useTqCompressedKv;

            // B4 barrier covers all Q/K/V projections (merged with B3 for fused path)
            if (!fuseAttnNorm)
                _ops.InsertBarrier(); // B4: KBuf/VBuf from K/V projections (non-fused only; fused uses B3)

            if (fuseKvNormCache)
            {
                // Decode: fused K RMSNorm + RoPE → KCache directly (no intermediate KBuf write)
                if (useFF)
                {
                    var ff = _weights.GetTensor(_tensorPrefix + "rope_freqs.weight");
                    _ops.RmsNormRoPEKvCacheFF(_scratch.KBuf, kNorm.Buffer, kC, ff.Buffer,
                        numKvHeads, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset, maxSeqC,
                        kvBytes, kNorm.ByteSize, cacheSizeC, ff.ByteSize);
                }
                else
                {
                    _ops.RmsNormRoPEKvCache(_scratch.KBuf, kNorm.Buffer, kC,
                        numKvHeads, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset, maxSeqC,
                        kvBytes, kNorm.ByteSize, cacheSizeC);
                }

                // V: fused RMSNorm → VCache directly (ropeDim=0, no RoPE)
                _ops.RmsNormRoPEKvCache(_scratch.VBuf, _onesBuffer, vC,
                    numKvHeads, (uint)headDim, _config.RmsNormEps,
                    0, 0.0f, posOffset, maxSeqC,
                    kvBytes, (ulong)(headDim * sizeof(float)), cacheSizeC);
                // No B5 barrier needed — fused norm+cache dispatches handle everything
            }
            else if (seqLen == 1 && !DebugForceSlowDecode)
            {
                // Decode with TQ: separate norm + cache copy (TQ needs KBuf/VBuf for encoding)
                if (useFF)
                {
                    var ff = _weights.GetTensor(_tensorPrefix + "rope_freqs.weight");
                    _ops.RmsNormRoPEFF(_scratch.KBuf, kNorm.Buffer, _scratch.KBuf, ff.Buffer,
                        numKvHeads, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes, ff.ByteSize);
                }
                else
                {
                    _ops.RmsNormRoPE(_scratch.KBuf, kNorm.Buffer, _scratch.KBuf,
                        numKvHeads, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes);
                }
                _ops.RmsNorm(_scratch.VBuf, _onesBuffer, _scratch.VBuf,
                    seqLen * numKvHeads, (uint)headDim, _config.RmsNormEps,
                    kvBytes, (ulong)(headDim * sizeof(float)), kvBytes);

                _ops.InsertBarrier(); // B5: K/V after norm/RoPE
                if (!useTqCompressedKv)
                {
                    KvCacheCopyAdaptive(_scratch.KBuf, kC, numKvHeads, seqLen,
                        (uint)headDim, maxSeqC, posOffset, kvBytes, cacheSizeC);
                    KvCacheCopyAdaptive(_scratch.VBuf, vC, numKvHeads, seqLen,
                        (uint)headDim, maxSeqC, posOffset, kvBytes, cacheSizeC);
                }

                TqKvCache?.WriteKV(_scratch.KBuf, _scratch.VBuf, layer,
                    numKvHeads, seqLen, (uint)headDim, posOffset, kvBytes);
            }
            else if (fusePrefillTranspose)
            {
                // Fused prefill: Norm + Transpose + RoPE for K → GateBuf [H, S, D]
                if (useDirectTqPrefillKv && useFF)
                {
                    var ff = _weights.GetTensor(_tensorPrefix + "rope_freqs.weight");
                    _ops.NormTransposeRoPEFFDualF16(_scratch.KBuf, kNorm.Buffer, _scratch.GateBuf, ff.Buffer, _scratch.ActFp16,
                        numKvHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes, ff.ByteSize, directTqPrefillKvFp16Bytes);
                }
                else if (useFF)
                {
                    var ff = _weights.GetTensor(_tensorPrefix + "rope_freqs.weight");
                    _ops.NormTransposeRoPEFF(_scratch.KBuf, kNorm.Buffer, _scratch.GateBuf, ff.Buffer,
                        numKvHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes, ff.ByteSize);
                }
                else if (useDirectTqPrefillKv)
                {
                    _ops.NormTransposeRoPEDualF16(_scratch.KBuf, kNorm.Buffer, _scratch.GateBuf, _scratch.ActFp16,
                        numKvHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes, directTqPrefillKvFp16Bytes);
                }
                else
                {
                    _ops.NormTransposeRoPE(_scratch.KBuf, kNorm.Buffer, _scratch.GateBuf,
                        numKvHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes);
                }
                if (useDirectTqPrefillKv)
                {
                    _ops.NormTransposeRoPEDualF16(_scratch.VBuf, _onesBuffer, _scratch.UpBuf, _scratch.TransposeTmp,
                        numKvHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                        0, 0.0f, 0,
                        kvBytes, (ulong)(headDim * sizeof(float)), kvBytes, directTqPrefillKvFp16Bytes);
                }
                else
                {
                    _ops.NormTransposeRoPE(_scratch.VBuf, _onesBuffer, _scratch.UpBuf,
                        numKvHeads, seqLen, (uint)headDim, _config.RmsNormEps,
                        0, 0.0f, 0,
                        kvBytes, (ulong)(headDim * sizeof(float)), kvBytes);
                }

                _ops.InsertBarrier(); // B5: K/V after fused transpose
                TqKvCache?.WriteKV(_scratch.GateBuf, _scratch.UpBuf, layer,
                    numKvHeads, seqLen, (uint)headDim, posOffset, kvBytes);
                if (!useTqCompressedKv)
                {
                    KvCacheCopyAdaptive(_scratch.GateBuf, kC, numKvHeads, seqLen,
                        (uint)headDim, maxSeqC, posOffset, kvBytes, cacheSizeC);
                    KvCacheCopyAdaptive(_scratch.UpBuf, vC, numKvHeads, seqLen,
                        (uint)headDim, maxSeqC, posOffset, kvBytes, cacheSizeC);
                }
            }
            else
            {
                // Fallback: non-fused K/V normalization (DebugForceSlowDecode)
                if (useFF)
                {
                    var ff = _weights.GetTensor(_tensorPrefix + "rope_freqs.weight");
                    _ops.RmsNormRoPEFF(_scratch.KBuf, kNorm.Buffer, _scratch.KBuf, ff.Buffer,
                        numKvHeads, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes, ff.ByteSize);
                }
                else
                {
                    _ops.RmsNormRoPE(_scratch.KBuf, kNorm.Buffer, _scratch.KBuf,
                        numKvHeads, (uint)headDim, _config.RmsNormEps,
                        ropeDim, ropeTheta, posOffset,
                        kvBytes, kNorm.ByteSize, kvBytes);
                }
                _ops.RmsNorm(_scratch.VBuf, _onesBuffer, _scratch.VBuf,
                    seqLen * numKvHeads, (uint)headDim, _config.RmsNormEps,
                    kvBytes, (ulong)(headDim * sizeof(float)), kvBytes);

                _ops.InsertBarrier(); // B5
                TqKvCache?.WriteKV(_scratch.KBuf, _scratch.VBuf, layer,
                    numKvHeads, seqLen, (uint)headDim, posOffset, kvBytes);
                if (!useTqCompressedKv)
                {
                    KvCacheCopyAdaptive(_scratch.KBuf, kC, numKvHeads, seqLen,
                        (uint)headDim, maxSeqC, posOffset, kvBytes, cacheSizeC);
                    KvCacheCopyAdaptive(_scratch.VBuf, vC, numKvHeads, seqLen,
                        (uint)headDim, maxSeqC, posOffset, kvBytes, cacheSizeC);
                }
            }
        }

        // ─── Attention Score ─── (shared layers use source layer's KV cache)
        Buffer kCacheAttn, vCacheAttn;
        uint maxSeqAttn;
        ulong cacheSizeAttn;
        bool useTqSharpening = false;
        bool attnKvIsFp16 = false;
        if (useDirectTqPrefillKv)
        {
            // Initial prefill stores compressed TQ KV for future decode. The
            // K/V norm-transpose pass also emitted FP16 temporary K/V, so the
            // attention pass can use the optimized FP16-KV FlashAttention path
            // without separate F32->F16 conversion dispatches.
            kCacheAttn = _scratch.ActFp16;
            vCacheAttn = _scratch.TransposeTmp;
            maxSeqAttn = seqLen;
            cacheSizeAttn = directTqPrefillKvFp16Bytes;
            attnKvIsFp16 = true;
        }
        else if (TqKvCache is not null)
        {
            // Use TQ-decompressed KV for full-attention, standard cache for SWA.
            uint kvLenDec = posOffset + seqLen;
            var dec = TqKvCache.DecompressForAttention(layer, kvLenDec);
            if (dec.HasValue)
            {
                // Full attention layer: use TQ-decompressed KV. Sharpen decode only;
                // prefill should preserve prompt processing as closely as possible.
                kCacheAttn = dec.Value.KBuf;
                vCacheAttn = dec.Value.VBuf;
                maxSeqAttn = dec.Value.MaxSeqLen;
                cacheSizeAttn = dec.Value.CacheSize;
                useTqSharpening = seqLen == 1;
                attnKvIsFp16 = TqKvCache.Fp16Temp;
            }
            else
            {
                // SWA layer: use main KV cache (FP32 or FP16)
                var lc = _kvCache.GetLayerCache(layer);
                kCacheAttn = lc.Item1;
                vCacheAttn = lc.Item2;
                maxSeqAttn = lc.Item5;
                cacheSizeAttn = lc.Item6;
                attnKvIsFp16 = _kvFp16;
            }
        }
        else
        {
            // Prefill or no TQ: use main KV cache (FP32 or FP16)
            var lc = _kvCache.GetLayerCache(layer);
            kCacheAttn = lc.Item1;
            vCacheAttn = lc.Item2;
            maxSeqAttn = lc.Item5;
            cacheSizeAttn = lc.Item6;
            attnKvIsFp16 = _kvFp16;
        }
        uint kvLen = posOffset + seqLen;
        ulong scoresBytes = (ulong)(numQHeads * seqLen * kvLen * sizeof(float));

        // Attention sharpening: alpha(N) = 1 + c * sqrt(ln(N)) for TQ layers
        float attnScaling = 1.0f;
        if (useTqSharpening && TqKvCache is not null && kvLen > 1)
        {
            float c = TqKvCache.SharpeningC;
            attnScaling = 1.0f + c * MathF.Sqrt(MathF.Log(kvLen));
        }

        ulong attnOutBytes = (ulong)(numQHeads * seqLen * (uint)headDim * sizeof(float));

        _ops.InsertBarrier(); // B6: KCache/VCache from copies + TQ decode
        if (seqLen == 1 && !DebugForceSlowDecode)
        {
            // Decode via FlashAttentionPrefill(qLen=1) — constant shared memory,
            // works for any kvLen (unlike fused_attention_decode which capped at 2048).
            // Q is in QBuf [H,1,D] = [H,D]; output to AttnOut [1,H,D] = [H,D]. Same layout.
            uint splitK = Gpu.TensorOps.DecodeSplitK;
            if (attnKvIsFp16 && splitK >= 2 && kvLen >= splitK * 32)
            {
                // Split-K decode: better GPU occupancy for long-ctx decode.
                // Reuse _scratch.ScoresBuf as aux (it is unused during decode attention).
                ulong auxSize = (ulong)(splitK * numQHeads * ((uint)headDim + 2) * sizeof(float));
                EnsureScoresBuffer(auxSize);
                _ops.FlashAttentionDecodeSplitK(_scratch.QBuf, kCacheAttn, vCacheAttn, _scratch.ScoresBuf, _scratch.AttnOut,
                    numQHeads, numKvHeads, kvLen, (uint)headDim,
                    attnScaling, slidingWindow, posOffset, maxSeqAttn, splitK,
                    qBytes, cacheSizeAttn, cacheSizeAttn, auxSize, attnOutBytes);
            }
            else if (attnKvIsFp16)
                _ops.FlashAttentionPrefillFp16Kv(_scratch.QBuf, kCacheAttn, vCacheAttn, _scratch.AttnOut,
                    numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                    attnScaling, slidingWindow, posOffset, maxSeqAttn,
                    qBytes, cacheSizeAttn, cacheSizeAttn, attnOutBytes);
            else
                _ops.FlashAttentionPrefill(_scratch.QBuf, kCacheAttn, vCacheAttn, _scratch.AttnOut,
                    numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                    attnScaling, slidingWindow, posOffset, maxSeqAttn,
                    qBytes, cacheSizeAttn, cacheSizeAttn, attnOutBytes);
        }
        else if (fusePrefillTranspose)
        {
            // Flash Attention prefill: fused score + online softmax + value (single dispatch)
            // Q is in AttnOut [H, S, D] from NormTransposeRoPE.
            // Output to QBuf [S, H, D] (seq-first) — no reverse transpose needed.
            // Note: Gemma models pre-scale Q via query_pre_attn_scalar, so no 1/sqrt(D) needed.
            // Recent pp sweep shows FA-CM2 wins from pp=128 upward on the target
            // RTX 5070 Ti Laptop path; keep the environment override for diagnostics.
            uint faCm2MinSeqLen = 128u;
            if (uint.TryParse(Environment.GetEnvironmentVariable("IGNIS_FA_CM2_PREFILL_MIN_SEQ"), out uint forcedFaCm2MinSeqLen))
                faCm2MinSeqLen = forcedFaCm2MinSeqLen;

            bool compareFaCm2 = ShouldCompareFaCm2(layer);
            bool useFaCm2 = UseFaCm2 && attnKvIsFp16 &&
                (seqLen >= faCm2MinSeqLen || compareFaCm2) &&
                ((uint)headDim == 256u || (uint)headDim == 512u);
            if (useFaCm2)
            {
                // Split-K is intended for full-attention long-context layers, but the current
                // Split-K partial/reduce shader is validated only for the 256-wide CM2 tile.
                // Gemma 4 full_attention uses headDim=512: the non-Split FA-CM2 path is valid
                // and fast, while Split-K currently device-losts at pp=8192. Sliding-window
                // layers only attend to a small recent window, so splitting the full KV range
                // creates many empty/low-value splits and a very large reduce dispatch.
                bool allowFaCm2SplitK = slidingWindow == 0 && (uint)headDim == 256u;
                uint faCm2SplitK = allowFaCm2SplitK
                    ? (kvLen >= 8192 ? 4u : kvLen > 4096 ? 2u : 1u)
                    : 1u;
                if (allowFaCm2SplitK && uint.TryParse(Environment.GetEnvironmentVariable("IGNIS_FA_CM2_PREFILL_SPLITK"), out uint forcedSplitK))
                    faCm2SplitK = forcedSplitK < 2 ? 1u : forcedSplitK;
                if (compareFaCm2)
                {
                    EnsureScoresBuffer(qBytes);
                    _ops.FlashAttentionPrefillFp16Kv(_scratch.AttnOut, kCacheAttn, vCacheAttn, _scratch.ScoresBuf,
                        numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                        attnScaling, slidingWindow, posOffset, maxSeqAttn,
                        attnOutBytes, cacheSizeAttn, cacheSizeAttn, qBytes);
                    _ops.InsertBarrier();
                    _ops.FillBufferInBatch(_scratch.QBuf, qBytes);
                    _ops.FlashAttentionPrefillCm2(_scratch.AttnOut, kCacheAttn, vCacheAttn, _scratch.QBuf, _scratch.QBuf, _scratch.TransposeTmp,
                        numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                        attnScaling, slidingWindow, posOffset, maxSeqAttn,
                        attnOutBytes, cacheSizeAttn, cacheSizeAttn, qBytes, qBytes, qBytes);

                    _ops.EndBatch();
                    DumpFaCm2Comparison(layer, numQHeads, seqLen, (uint)headDim, _scratch.ScoresBuf, _scratch.QBuf);
                    _ops.BeginBatch();
                }
                else if (faCm2SplitK >= 2)
                {
                    ulong partialBytes = (ulong)faCm2SplitK * seqLen * numQHeads * ((uint)headDim + 2u) * sizeof(float);
                    EnsureScoresBuffer(partialBytes);
                    _ops.FlashAttentionPrefillCm2SplitK(_scratch.AttnOut, kCacheAttn, vCacheAttn, _scratch.ScoresBuf, _scratch.QBuf,
                        numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                        attnScaling, slidingWindow, posOffset, maxSeqAttn, faCm2SplitK,
                        attnOutBytes, cacheSizeAttn, cacheSizeAttn, partialBytes, qBytes);
                }
                else
                {
                    _ops.FlashAttentionPrefillCm2(_scratch.AttnOut, kCacheAttn, vCacheAttn, _scratch.QBuf, _scratch.QBuf, _scratch.TransposeTmp,
                        numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                        attnScaling, slidingWindow, posOffset, maxSeqAttn,
                        attnOutBytes, cacheSizeAttn, cacheSizeAttn, qBytes, qBytes, qBytes);
                }
            }
            else if (attnKvIsFp16)
                _ops.FlashAttentionPrefillFp16Kv(_scratch.AttnOut, kCacheAttn, vCacheAttn, _scratch.QBuf,
                    numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                    attnScaling, slidingWindow, posOffset, maxSeqAttn,
                    attnOutBytes, cacheSizeAttn, cacheSizeAttn, qBytes);
            else
                _ops.FlashAttentionPrefill(_scratch.AttnOut, kCacheAttn, vCacheAttn, _scratch.QBuf,
                    numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                    attnScaling, slidingWindow, posOffset, maxSeqAttn,
                    attnOutBytes, cacheSizeAttn, cacheSizeAttn, qBytes);
        }
        else
        {
            // Debug slow decode: separate score/softmax/value dispatches
            EnsureScoresBuffer(scoresBytes);
            Buffer qForAttn = _scratch.QBuf;
            _ops.AttentionScore(qForAttn, kCacheAttn, _scratch.ScoresBuf,
                numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                slidingWindow, posOffset, maxSeqAttn,
                qBytes, cacheSizeAttn, scoresBytes, attnScaling);

            _ops.InsertBarrier(); // ScoresBuf from AttentionScore
            _ops.SoftmaxBatched(_scratch.ScoresBuf, _scratch.ScoresBuf,
                numQHeads * seqLen, kvLen, scoresBytes);

            _ops.InsertBarrier(); // ScoresBuf after softmax
            _ops.AttentionValue(_scratch.ScoresBuf, vCacheAttn, _scratch.AttnOut,
                numQHeads, numKvHeads, seqLen, kvLen, (uint)headDim,
                maxSeqAttn,
                scoresBytes, cacheSizeAttn, attnOutBytes);
        }

        // Transpose AttnOut: [H, S, D] -> [S, H, D] for output projection
        // Flash attention already outputs [S, H, D] to QBuf — skip transpose.
        if (!fusePrefillTranspose && (seqLen > 1 || DebugForceSlowDecode))
        {
            _ops.InsertBarrier(); // AttnOut from AttentionValue
            TransposeInPlace(_scratch.AttnOut, numQHeads, seqLen, (uint)headDim, 1, attnOutBytes);
        }

        // ─── Output Projection ───
        // Flash attention writes [S, H, D] to QBuf; otherwise AttnOut has [S, H, D].
        Buffer attnOutputForProj = fusePrefillTranspose ? _scratch.QBuf : _scratch.AttnOut;
        _ops.InsertBarrier(); // B7: AttnOut from attention
        if (useQ8_1Mv)
        {
            QuantizeActivation(attnOutputForProj, qDim, attnOutBytes);
            _ops.InsertBarrier();
            LinearProjectionQ8_1($"{prefix}.self_attn.o_proj", _scratch.ProjOut,
                hiddenSize, qDim, hiddenBytes);
        }
        else
        {
            LinearProjection($"{prefix}.self_attn.o_proj", attnOutputForProj, _scratch.ProjOut,
                seqLen, hiddenSize, qDim, attnOutBytes, hiddenBytes);
        }

        // ─── Post-Attention Norm + Residual (fused) ───
        _ops.InsertBarrier(); // B8: ProjOut from O projection
        var postAttnNorm = _weights.GetTensor($"{prefix}.post_attention_layernorm.weight");
        _ops.RmsNormResidual(_scratch.ProjOut, postAttnNorm.Buffer, _scratch.HiddenA, _scratch.HiddenB,
            seqLen, hiddenSize, _config.RmsNormEps,
            hiddenBytes, postAttnNorm.ByteSize, hiddenBytes, hiddenBytes);
        SwapHidden();  // HiddenA = hidden + attention output
        } // end DebugDisableAttention

        // ─── Debug Readback ───
        if (layer == DebugReadbackLayer && !DebugDisableAttention)
        {
            uint qDim2 = numQHeads * (uint)headDim;
            uint kvDim2 = numKvHeads * (uint)headDim;

            // End batch to flush GPU work, then read back
            _ops.EndBatch();

            // Read Q (first head, first position)
            var qData = _buf.DebugReadDeviceBuffer(_scratch.QBuf, (int)(qDim2 * seqLen));
            Console.WriteLine($"  [DBG L{layer}] Q[0,0..4]: [{qData[0]:G5}, {qData[1]:G5}, {qData[2]:G5}, {qData[3]:G5}]");
            Console.WriteLine($"  [DBG L{layer}] Q stats: min={qData.Min():G5}, max={qData.Max():G5}, rms={MathF.Sqrt(qData.Select(x => x * x).Average()):G5}");

            // Read K (first head, first position)
            var kData = _buf.DebugReadDeviceBuffer(_scratch.KBuf, (int)(kvDim2 * seqLen));
            Console.WriteLine($"  [DBG L{layer}] K[0,0..4]: [{kData[0]:G5}, {kData[1]:G5}, {kData[2]:G5}, {kData[3]:G5}]");
            Console.WriteLine($"  [DBG L{layer}] K stats: min={kData.Min():G5}, max={kData.Max():G5}, rms={MathF.Sqrt(kData.Select(x => x * x).Average()):G5}");

            // Read V (first head, first position)
            var vData = _buf.DebugReadDeviceBuffer(_scratch.VBuf, (int)(kvDim2 * seqLen));
            Console.WriteLine($"  [DBG L{layer}] V[0,0..4]: [{vData[0]:G5}, {vData[1]:G5}, {vData[2]:G5}, {vData[3]:G5}]");
            Console.WriteLine($"  [DBG L{layer}] V stats: min={vData.Min():G5}, max={vData.Max():G5}, rms={MathF.Sqrt(vData.Select(x => x * x).Average()):G5}");

            // Read NormOut (input to Q/K/V projections)
            var normData = _buf.DebugReadDeviceBuffer(_scratch.NormOut, (int)(hiddenSize * seqLen));
            Console.WriteLine($"  [DBG L{layer}] NormOut[0,0..4]: [{normData[0]:G5}, {normData[1]:G5}, {normData[2]:G5}, {normData[3]:G5}]");
            Console.WriteLine($"  [DBG L{layer}] NormOut stats: min={normData.Min():G5}, max={normData.Max():G5}, rms={MathF.Sqrt(normData.Select(x => x * x).Average()):G5}");

            // Read attention output (after o_proj, before post-attention norm)
            var projData = _buf.DebugReadDeviceBuffer(_scratch.ProjOut, (int)(hiddenSize * seqLen));
            Console.WriteLine($"  [DBG L{layer}] ProjOut[0,0..4]: [{projData[0]:G5}, {projData[1]:G5}, {projData[2]:G5}, {projData[3]:G5}]");
            Console.WriteLine($"  [DBG L{layer}] ProjOut(last tok)[0..4]: [{projData[(int)((seqLen-1)*hiddenSize)]:G5}, {projData[(int)((seqLen-1)*hiddenSize+1)]:G5}, {projData[(int)((seqLen-1)*hiddenSize+2)]:G5}, {projData[(int)((seqLen-1)*hiddenSize+3)]:G5}]");
            Console.WriteLine($"  [DBG L{layer}] ProjOut stats: min={projData.Min():G5}, max={projData.Max():G5}, rms={MathF.Sqrt(projData.Select(x => x * x).Average()):G5}");

            // Read attention scores (first head, last query position)
            uint kvLen2 = posOffset + seqLen;
            int scoresCount = (int)(numQHeads * seqLen * kvLen2);
            var scoresData = _buf.DebugReadDeviceBuffer(_scratch.ScoresBuf, scoresCount);
            // Scores for head 0, last query position
            int lastQScoreStart = (int)((seqLen - 1) * kvLen2); // head 0
            Console.Write($"  [DBG L{layer}] Scores[h0,last_q]: [");
            for (int i = 0; i < Math.Min(5, (int)kvLen2); i++)
                Console.Write($"{scoresData[lastQScoreStart + i]:G4}{(i < 4 ? ", " : "")}");
            Console.WriteLine($"...] (sum={scoresData.AsSpan(lastQScoreStart, (int)kvLen2).ToArray().Sum():G5})");

            // Restart batch for remaining work
            _ops.BeginBatch();
        }

        // ─── Pre-Feedforward Norm ───
        if (!DebugDisableMLP)
        {
        var preFFNorm = _weights.GetTensor($"{prefix}.pre_feedforward_layernorm.weight");
        bool fuseMlpNorm = seqLen == 1 && !DebugForceSlowDecode && !_isGptq && !_q8_0Embedding;
        bool fuseMlpBF16 = fuseMlpNorm;
        bool fuseMlpQ8_0 = false;

        _ops.InsertBarrier(); // B9: HiddenA from post-attention norm
        if (!fuseMlpNorm && !fuseNormQuantize && !fuseNormQuantizePrefill)
        {
            _ops.RmsNorm(_scratch.HiddenA, preFFNorm.Buffer, _scratch.NormOut,
                seqLen, hiddenSize, _config.RmsNormEps,
                hiddenBytes, preFFNorm.ByteSize, hiddenBytes);
        }

        // ─── MLP Block ───
        uint interSize = (uint)_mlpIntermediateSizes[layer];
        ulong interBytes = (ulong)(seqLen * interSize * sizeof(float));

        if (fuseMlpBF16)
        {
            // Fused BF16 RmsNorm+Projection: gate/up normalize HiddenA inline (no B10)
            var gw = _weights.GetTensor($"{prefix}.mlp.gate_proj.weight");
            _ops.RmsNormGemmTransBBF16MV(_scratch.HiddenA, preFFNorm.Buffer, gw.Buffer, _scratch.GateBuf,
                interSize, hiddenSize, _config.RmsNormEps,
                hiddenBytes, preFFNorm.ByteSize, gw.ByteSize, interBytes);
            var uw = _weights.GetTensor($"{prefix}.mlp.up_proj.weight");
            _ops.RmsNormGemmTransBBF16MV(_scratch.HiddenA, preFFNorm.Buffer, uw.Buffer, _scratch.UpBuf,
                interSize, hiddenSize, _config.RmsNormEps,
                hiddenBytes, preFFNorm.ByteSize, uw.ByteSize, interBytes);
        }
        else if (fuseMlpQ8_0)
        {
            // Fused Q8_0 RmsNorm+Projection: gate/up normalize HiddenA inline (no B10)
            var gw = _weights.GetTensor($"{prefix}.mlp.gate_proj.weight");
            _ops.RmsNormGemmQ8_0MV(_scratch.HiddenA, preFFNorm.Buffer, gw.Buffer, _scratch.GateBuf,
                interSize, hiddenSize, _config.RmsNormEps,
                hiddenBytes, preFFNorm.ByteSize, gw.ByteSize, interBytes);
            var uw = _weights.GetTensor($"{prefix}.mlp.up_proj.weight");
            _ops.RmsNormGemmQ8_0MV(_scratch.HiddenA, preFFNorm.Buffer, uw.Buffer, _scratch.UpBuf,
                interSize, hiddenSize, _config.RmsNormEps,
                hiddenBytes, preFFNorm.ByteSize, uw.ByteSize, interBytes);
        }
        else
        {
            _ops.InsertBarrier(); // B10: NormOut / HiddenA from pre-FFN norm
            if (useQ8_1Mv)
            {
                if (fuseNormQuantize)
                {
                    // Fused RmsNorm + Q8_1 quantize: HiddenA → ActQ8_1 (single dispatch)
                    _ops.RmsNormQuantizeQ8_1(_scratch.HiddenA, preFFNorm.Buffer, _scratch.ActQ8_1,
                        hiddenSize, _config.RmsNormEps,
                        hiddenBytes, preFFNorm.ByteSize, _scratch.ActQ8_1Size);
                }
                else
                {
                    QuantizeActivation(_scratch.NormOut, hiddenSize, hiddenBytes);
                }
                _ops.InsertBarrier();
                LinearProjectionQ8_1($"{prefix}.mlp.gate_proj", _scratch.GateBuf,
                    interSize, hiddenSize, interBytes);
                // up_proj reuses ActQ8_1 from NormOut — no barrier/requantize needed
                LinearProjectionQ8_1($"{prefix}.mlp.up_proj", _scratch.UpBuf,
                    interSize, hiddenSize, interBytes);
            }
            else if (usePrefillMmq)
            {
                // Prefill: fused RmsNorm + batch Q8_1 quantize (pre-FF norm).
                // Saves 1 dispatch + 1 barrier vs separate RmsNorm + QuantizeQ8_1Batch.
                ulong actQ8_1Bytes = (ulong)seqLen * (hiddenSize / 4 + hiddenSize / 32) * sizeof(uint);
                bool cm2FF = UseCm2 && seqLen > 32;
                if (cm2FF)
                {
                    // CoopMat2 path: fused RmsNorm+FP16 → ActFp16, then GEMM cm2.
                    _ops.RmsNormToF16Batch(_scratch.HiddenA, preFFNorm.Buffer, _scratch.ActFp16,
                        seqLen, hiddenSize, _config.RmsNormEps,
                        hiddenBytes, preFFNorm.ByteSize, _scratch.ActFp16Size);
                    _ops.InsertBarrier();
                    var gw = _weights.GetTensor($"{prefix}.mlp.gate_proj.weight");
                    _ops.GemmQ8_0Cm2(_scratch.ActFp16, gw.Buffer, _scratch.GateBuf, seqLen, interSize, hiddenSize,
                        _scratch.ActFp16Size, gw.ByteSize, interBytes);
                    var uw = _weights.GetTensor($"{prefix}.mlp.up_proj.weight");
                    _ops.GemmQ8_0Cm2(_scratch.ActFp16, uw.Buffer, _scratch.UpBuf, seqLen, interSize, hiddenSize,
                        _scratch.ActFp16Size, uw.ByteSize, interBytes);
                }
                else
                {
                    _ops.RmsNormQuantizeQ8_1Batch(_scratch.HiddenA, preFFNorm.Buffer, _scratch.ActQ8_1,
                        seqLen, hiddenSize, _config.RmsNormEps,
                        hiddenBytes, preFFNorm.ByteSize, actQ8_1Bytes);
                    _ops.InsertBarrier();
                    var gw = _weights.GetTensor($"{prefix}.mlp.gate_proj.weight");
                    _ops.GemmQ8_0Mmq(_scratch.ActQ8_1, gw.Buffer, _scratch.GateBuf, seqLen, interSize, hiddenSize,
                        actQ8_1Bytes, gw.ByteSize, interBytes);
                    var uw = _weights.GetTensor($"{prefix}.mlp.up_proj.weight");
                    _ops.GemmQ8_0Mmq(_scratch.ActQ8_1, uw.Buffer, _scratch.UpBuf, seqLen, interSize, hiddenSize,
                        actQ8_1Bytes, uw.ByteSize, interBytes);
                }
            }
            else
            {
                LinearProjection($"{prefix}.mlp.gate_proj", _scratch.NormOut, _scratch.GateBuf,
                    seqLen, interSize, hiddenSize, hiddenBytes, interBytes);
                // up_proj reads NormOut (not GateBuf) — no barrier needed
                LinearProjection($"{prefix}.mlp.up_proj", _scratch.NormOut, _scratch.UpBuf,
                    seqLen, interSize, hiddenSize, hiddenBytes, interBytes);
            }
        }

        // Fused GeLU + ElementwiseMul: GateBuf = gelu(GateBuf) * UpBuf
        _ops.InsertBarrier(); // B11: GateBuf + UpBuf from gate/up projections
        if (useQ8_1Mv)
        {
            // Fused GeLUMul + Q8_1 quantize (multi-WG): saves 1 dispatch + 1 barrier
            _ops.GeLUMulQuantizeQ8_1(_scratch.GateBuf, _scratch.UpBuf, _scratch.ActQ8_1,
                seqLen * interSize, interBytes, interBytes, _scratch.ActQ8_1Size);
            _ops.InsertBarrier();
            LinearProjectionQ8_1($"{prefix}.mlp.down_proj", _scratch.ProjOut,
                hiddenSize, interSize, hiddenBytes);
        }
        else if (usePrefillMmq)
        {
            // Prefill: fused GeLU×Mul + Q8_1 batch quantize (M-row) → ActQ8_1 in one dispatch.
            // Saves 1 dispatch + 1 barrier vs GeLUMul + QuantizeQ8_1Batch.
            ulong actQ8_1DownBytes = (ulong)seqLen * (interSize / 4 + interSize / 32) * sizeof(uint);
            bool cm2Down = UseCm2 && seqLen > 32;
            if (cm2Down)
            {
                // GateBuf = gelu(GateBuf) * UpBuf (FP32 element-wise)
                _ops.GeLUMul(_scratch.GateBuf, _scratch.UpBuf, _scratch.GateBuf, seqLen * interSize,
                    interBytes, interBytes, interBytes);
                _ops.InsertBarrier();
                _ops.ConvertF32ToF16(_scratch.GateBuf, _scratch.ActFp16, seqLen * interSize,
                    interBytes, _scratch.ActFp16Size);
                _ops.InsertBarrier();
                var dw = _weights.GetTensor($"{prefix}.mlp.down_proj.weight");
                _ops.GemmQ8_0Cm2(_scratch.ActFp16, dw.Buffer, _scratch.ProjOut,
                    seqLen, hiddenSize, interSize,
                    _scratch.ActFp16Size, dw.ByteSize, hiddenBytes);
            }
            else
            {
                _ops.GeLUMulQuantizeQ8_1Batch(_scratch.GateBuf, _scratch.UpBuf, _scratch.ActQ8_1,
                    seqLen, interSize, interBytes, interBytes, actQ8_1DownBytes);
                _ops.InsertBarrier();
                var dw = _weights.GetTensor($"{prefix}.mlp.down_proj.weight");
                _ops.GemmQ8_0Mmq(_scratch.ActQ8_1, dw.Buffer, _scratch.ProjOut,
                    seqLen, hiddenSize, interSize,
                    actQ8_1DownBytes, dw.ByteSize, hiddenBytes);
            }
        }
        else
        {
            _ops.GeLUMul(_scratch.GateBuf, _scratch.UpBuf, _scratch.GateBuf,
                seqLen * interSize, interBytes, interBytes, interBytes);

            _ops.InsertBarrier(); // B12: GateBuf from GeLUMul
            LinearProjection($"{prefix}.mlp.down_proj", _scratch.GateBuf, _scratch.ProjOut,
                seqLen, hiddenSize, interSize, interBytes, hiddenBytes);
        }

        // ─── Post-Feedforward Norm + Residual (fused, NO layer_scalar — applied at end per llama.cpp gemma4-iswa) ───
        float layerScalar = _layerScalars[layer];
        _ops.InsertBarrier(); // B13: ProjOut from down projection
        var postFFNorm = _weights.GetTensor($"{prefix}.post_feedforward_layernorm.weight");
        _ops.RmsNormResidual(_scratch.ProjOut, postFFNorm.Buffer, _scratch.HiddenA, _scratch.HiddenB,
            seqLen, hiddenSize, _config.RmsNormEps,
            hiddenBytes, postFFNorm.ByteSize, hiddenBytes, hiddenBytes,
            1.0f); // layer_scalar applied as final step after per_layer_input
        SwapHidden();  // HiddenA = hidden state after MLP
        }

        // ─── Per-Layer Input ───
        bool skipPerLayer = DebugDisablePerLayerInput || (DebugDisablePerLayerInputDecode && seqLen == 1);
        if (_hasPerLayerInput && !skipPerLayer)
        {
            uint plDim = (uint)_perLayerDim;
            ulong plBytes = (ulong)(seqLen * plDim * sizeof(float));
            ulong combinedBytes = (ulong)((long)seqLen * _config.NumHiddenLayers * plDim * sizeof(float));

            // Extract this layer's per_layer_input slice: [seq, nLayers, plDim] -> [seq, plDim]
            _ops.InsertBarrier(); // B14: HiddenA from post-FFN norm
            _ops.SlicePerLayer(_scratch.PerLayerCombined, _scratch.PerLayerSlice,
                seqLen, (uint)_config.NumHiddenLayers, plDim, (uint)layer,
                combinedBytes, plBytes);

            // gate: hidden → plDim
            // per_layer_input_gate reads HiddenA, writes PerLayerGateOut
            // independent of SlicePerLayer (reads PerLayerCombined, writes PerLayerSlice)
            LinearProjection($"{prefix}.per_layer_input_gate", _scratch.HiddenA, _scratch.PerLayerGateOut,
                seqLen, plDim, hiddenSize, hiddenBytes, plBytes);

            // Fused GeLU + ElementwiseMul: PerLayerGateOut = gelu(PerLayerGateOut) * PerLayerSlice
            _ops.InsertBarrier(); // B15: PerLayerGateOut + PerLayerSlice
            _ops.GeLUMul(_scratch.PerLayerGateOut, _scratch.PerLayerSlice, _scratch.PerLayerGateOut,
                seqLen * plDim, plBytes, plBytes, plBytes);

            // projection: plDim → hidden
            _ops.InsertBarrier(); // B16: PerLayerGateOut from GeLUMul
            LinearProjection($"{prefix}.per_layer_projection", _scratch.PerLayerGateOut, _scratch.ProjOut,
                seqLen, hiddenSize, plDim, plBytes, hiddenBytes);

            // post_per_layer_input_norm + Residual add (no layer_scalar — applied after)
            _ops.InsertBarrier(); // B17: ProjOut from per-layer projection
            var postPLNorm = _weights.GetTensor($"{prefix}.post_per_layer_input_norm.weight");
            _ops.RmsNormResidual(_scratch.ProjOut, postPLNorm.Buffer, _scratch.HiddenA, _scratch.HiddenB,
                seqLen, hiddenSize, _config.RmsNormEps,
                hiddenBytes, postPLNorm.ByteSize, hiddenBytes, hiddenBytes);
            SwapHidden();
        }

        // ─── Final layer_scalar (out_scale) — applied at END per llama.cpp gemma4-iswa line 227-229 ───
        float layerScalarFinal = _layerScalars[layer];
        if (layerScalarFinal != 1.0f)
        {
            _ops.InsertBarrier();
            _ops.Scale(_scratch.HiddenA, _scratch.HiddenB, seqLen * hiddenSize, layerScalarFinal, hiddenBytes);
            SwapHidden();
        }
    }

    private void UploadTokenIds(ReadOnlySpan<int> tokenIds)
    {
        Span<uint> uids = tokenIds.Length <= 256
            ? stackalloc uint[tokenIds.Length]
            : new uint[tokenIds.Length];
        for (int i = 0; i < tokenIds.Length; i++)
            uids[i] = (uint)tokenIds[i];

        _buf.UploadToBuffer(_scratch.TokenIdMem, uids);
    }

    private void SwapHidden()
    {
        (_scratch.HiddenA, _scratch.HiddenB) = (_scratch.HiddenB, _scratch.HiddenA);
        (_scratch.HiddenAMem, _scratch.HiddenBMem) = (_scratch.HiddenBMem, _scratch.HiddenAMem);
    }

    /// <summary>
    /// In-place transpose via temp buffer: buf -> TransposeTmp -> buf
    /// </summary>
    private void TransposeInPlace(Buffer buf, uint numHeads, uint seqLen, uint headDim,
        uint direction, ulong bufferSize)
    {
        _ops.TransposeHeads(buf, _scratch.TransposeTmp, numHeads, seqLen, headDim, direction, bufferSize);
        _ops.CopyBufferInBatch(_scratch.TransposeTmp, buf, bufferSize);
    }

    /// <summary>
    /// Quantize float32 activation vector to Q8_1 format in ActQ8_1 scratch buffer.
    /// Must be followed by InsertBarrier() before using ActQ8_1 in LinearProjectionQ8_1.
    /// </summary>
    private void QuantizeActivation(Buffer input, uint K, ulong inputBytes)
    {
        _ops.QuantizeQ8_1(input, _scratch.ActQ8_1, K, inputBytes, _scratch.ActQ8_1Size);
    }

    /// <summary>
    /// Q8_0 × Q8_1 projection using dotPacked4x8EXT. Requires prior QuantizeActivation + barrier.
    /// Only valid for M=1 decode path with Q8_0 weights.
    /// </summary>
    private void LinearProjectionQ8_1(string weightPrefix, Buffer output,
        uint N, uint K, ulong outputBytes)
    {
        var w = _weights.GetTensor($"{weightPrefix}.weight");
        _ops.GemmQ8_0Q8_1(_scratch.ActQ8_1, w.Buffer, output, N, K,
            _scratch.ActQ8_1Size, w.ByteSize, outputBytes);
    }

    /// <summary>
    /// Q8_0 × float MV via inline Q8_1 quantization + DP4a (dotPacked4x8EXT).
    /// No separate quantize dispatch needed — activation is quantized inline in the shader.
    /// Only valid for M=1 decode path with Q8_0 weights.
    /// </summary>
    private void LinearProjectionDp4a(string weightPrefix, Buffer input, Buffer output,
        uint N, uint K, ulong inputBytes, ulong outputBytes)
    {
        var w = _weights.GetTensor($"{weightPrefix}.weight");
        _ops.GemmQ8_0Dp4a(input, w.Buffer, output, N, K,
            inputBytes, w.ByteSize, outputBytes);
    }

    private void LinearProjection(string weightPrefix, Buffer input, Buffer output,
        uint M, uint N, uint K, ulong inputBytes, ulong outputBytes)
    {
        if (_isGptq && _weights.HasTensor($"{weightPrefix}.qweight"))
        {
            var qw = _weights.GetTensor($"{weightPrefix}.qweight");
            var sc = _weights.GetTensor($"{weightPrefix}.scales");
            var qz = _weights.GetTensor($"{weightPrefix}.qzeros");

            if (M == 1 && (_config.Quantization?.GroupSize ?? 0) > 0)
            {
                // Fast path: no g_idx read, tiled shared memory, higher occupancy
                _ops.GemmGptqFast(input, qw.Buffer, sc.Buffer, qz.Buffer, output,
                    M, N, K, (uint)_config.Quantization!.GroupSize,
                    inputBytes, qw.ByteSize, sc.ByteSize, qz.ByteSize, outputBytes);
            }
            else
            {
                var gi = _weights.GetTensor($"{weightPrefix}.g_idx");
                _ops.GemmGptq(input, qw.Buffer, sc.Buffer, qz.Buffer, gi.Buffer, output,
                    M, N, K,
                    inputBytes, qw.ByteSize, sc.ByteSize, qz.ByteSize, gi.ByteSize, outputBytes);
            }
        }
        else
        {
            var w = _weights.GetTensor($"{weightPrefix}.weight");
            if (w.IsQ8_0)
            {
                if (M > 1)
                {
                    // Prefill MMQ path: batch quantize activations to Q8_1, then tiled DP4a GEMM
                    ulong actQ8_1Bytes = (ulong)M * (K / 4 + K / 32) * sizeof(uint);
                    _ops.QuantizeQ8_1Batch(input, _scratch.ActQ8_1, M, K, inputBytes, actQ8_1Bytes);
                    _ops.InsertBarrier();
                    _ops.GemmQ8_0Mmq(_scratch.ActQ8_1, w.Buffer, output, M, N, K,
                        actQ8_1Bytes, w.ByteSize, outputBytes);
                }
                else
                {
                    _ops.GemmQ8_0(input, w.Buffer, output,
                        M, N, K, inputBytes, w.ByteSize, outputBytes);
                }
            }
            else if (w.IsBF16)
                _ops.GemmTransBBF16(input, w.Buffer, output,
                    M, N, K, inputBytes, w.ByteSize, outputBytes);
            else if (w.IsFP16)
                _ops.GemmTransBFP16(input, w.Buffer, output,
                    M, N, K, inputBytes, w.ByteSize, outputBytes);
            else
                _ops.GemmTransB(input, w.Buffer, output,
                    M, N, K, inputBytes, w.ByteSize, outputBytes);
        }
    }

    private void EnsureScoresBuffer(ulong requiredSize)
    {
        if (_scratch.ScoresSize >= requiredSize) return;

        if (_scratch.ScoresBuf.Handle != 0)
            _buf.DestroyBuffer(_scratch.ScoresBuf, _scratch.ScoresMem);

        (_scratch.ScoresBuf, _scratch.ScoresMem) = _buf.CreateDeviceBuffer(requiredSize);
        _scratch.ScoresSize = requiredSize;
    }

    private void CreateOnesBuffer(int maxHeadDim)
    {
        ulong size = (ulong)(maxHeadDim * sizeof(float));
        (_onesBuffer, _onesMem) = _buf.CreateBuffer(size,
            BufferUsageFlags.StorageBufferBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);
        Span<float> ones = new float[maxHeadDim];
        ones.Fill(1.0f);
        _buf.UploadToBuffer(_onesMem, ones);
    }

    private ScratchBuffers AllocateScratchBuffers(ModelConfig config, int maxSeqLen, int globalHeadDim, int maxMlpIntermediateSize)
    {
        uint hidden = (uint)config.HiddenSize;
        uint maxSeq = (uint)maxSeqLen;
        uint qDim = (uint)config.NumAttentionHeads * (uint)Math.Max(config.HeadDim, globalHeadDim);
        uint kvDim = (uint)config.NumKeyValueHeads * (uint)Math.Max(config.HeadDim, globalHeadDim);
        uint interSize = (uint)maxMlpIntermediateSize;

        ulong hiddenBytes = (ulong)(maxSeq * hidden * sizeof(float));
        ulong qBytes = (ulong)(maxSeq * qDim * sizeof(float));
        ulong kvBytes = (ulong)(maxSeq * kvDim * sizeof(float));
        ulong interBytes = (ulong)(maxSeq * interSize * sizeof(float));
        ulong logitsBytes = (ulong)((long)config.VocabSize * sizeof(float));
        ulong tokenIdBytes = (ulong)(maxSeq * sizeof(uint));

        var s = new ScratchBuffers();

        (s.HiddenA, s.HiddenAMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (s.HiddenB, s.HiddenBMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (s.NormOut, s.NormOutMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (s.QBuf, s.QBufMem) = _buf.CreateDeviceBuffer(qBytes);
        (s.KBuf, s.KBufMem) = _buf.CreateDeviceBuffer(kvBytes);
        (s.VBuf, s.VBufMem) = _buf.CreateDeviceBuffer(kvBytes);
        (s.AttnOut, s.AttnOutMem) = _buf.CreateDeviceBuffer(qBytes);
        (s.TransposeTmp, s.TransposeTmpMem) = _buf.CreateDeviceBuffer(qBytes); // same size as Q (largest to transpose)
        (s.ProjOut, s.ProjOutMem) = _buf.CreateDeviceBuffer(hiddenBytes);
        (s.GateBuf, s.GateBufMem) = _buf.CreateDeviceBuffer(interBytes);
        (s.UpBuf, s.UpBufMem) = _buf.CreateDeviceBuffer(interBytes);
        (s.LastHidden, s.LastHiddenMem) = _buf.CreateBuffer(
            (ulong)(config.HiddenSize * sizeof(float)),
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);

        (s.LogitsBuf, s.LogitsMem) = _buf.CreateBuffer(logitsBytes,
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferSrcBit,
            MemoryPropertyFlags.DeviceLocalBit);
        (s.LogitsStagingBuf, s.LogitsStagingMem) = _buf.CreateBuffer(logitsBytes,
            BufferUsageFlags.TransferDstBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCachedBit);
        // Persistently map staging buffer to avoid per-token Map/Unmap overhead
        s.LogitsStagingMapped = _buf.PersistentMap(s.LogitsStagingMem, logitsBytes);
        (s.TokenIdBuf, s.TokenIdMem) = _buf.CreateBuffer(tokenIdBytes,
            BufferUsageFlags.StorageBufferBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);

        // ArgMax scratch buffer: ceil(vocabSize/1024) * 8 bytes (val+idx pairs)
        // HOST_VISIBLE for direct readback of final argmax result
        uint argMaxWG = ((uint)config.VocabSize + 1023) / 1024;
        s.ArgMaxScratchSize = (ulong)(argMaxWG * 8);
        (s.ArgMaxScratchBuf, s.ArgMaxScratchMem) = _buf.CreateBuffer(
            s.ArgMaxScratchSize,
            BufferUsageFlags.StorageBufferBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);

        // ScoresBuf is intentionally allocated lazily. The optimized FlashAttention/CM2
        // paths do not need a full [heads, q, kv] score matrix; pre-allocating it for
        // long contexts (for example pp=8192) can consume multiple GiB before the
        // engine even reaches the Split-K path. Slow/debug attention and Split-K aux
        // paths call EnsureScoresBuffer with the exact required size.
        s.ScoresSize = 0;

        // Per-layer input buffers
        int perLayerDim = config.HiddenSizePerLayerInput;
        if (perLayerDim > 0)
        {
            int nLayers = config.NumHiddenLayers;
            ulong perLayerTotalBytes = (ulong)((long)maxSeq * nLayers * perLayerDim * sizeof(float));
            ulong perLayerSliceBytes = (ulong)(maxSeq * perLayerDim * sizeof(float));

            // PerLayerEmbed: device-local when embed_tokens_per_layer is on GPU (written by compute shader),
            // host-visible when CPU path (written by CPU upload)
            string plName = _tensorPrefix + "embed_tokens_per_layer.weight";
            bool plOnGpu = _weights.HasTensor(plName);
            if (plOnGpu)
                (s.PerLayerEmbed, s.PerLayerEmbedMem) = _buf.CreateDeviceBuffer(perLayerTotalBytes);
            else
                (s.PerLayerEmbed, s.PerLayerEmbedMem) = _buf.CreateBuffer(perLayerTotalBytes,
                    BufferUsageFlags.StorageBufferBit,
                    MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);
            (s.PerLayerProj, s.PerLayerProjMem) = _buf.CreateDeviceBuffer(perLayerTotalBytes);
            (s.PerLayerCombined, s.PerLayerCombinedMem) = _buf.CreateDeviceBuffer(perLayerTotalBytes);
            (s.PerLayerSlice, s.PerLayerSliceMem) = _buf.CreateDeviceBuffer(perLayerSliceBytes);
            (s.PerLayerGateOut, s.PerLayerGateOutMem) = _buf.CreateDeviceBuffer(perLayerSliceBytes);
        }

        // Q8_1 activation scratch buffer for DP4a decode (M=1) AND prefill MMQ (M>1)
        // Max activation size = max(hidden_size, intermediate_size)
        uint maxActDim = Math.Max(hidden, interSize);
        // Q8_1 layout per row: K/4 uint32 (quants) + K/32 float32 (scales)
        // Allocate for maxSeq rows to support prefill batch quantization
        s.ActQ8_1Size = (ulong)maxSeq * (maxActDim / 4 + maxActDim / 32) * sizeof(uint);
        (s.ActQ8_1, s.ActQ8_1Mem) = _buf.CreateDeviceBuffer(s.ActQ8_1Size);

        // FP16 activation scratch for CoopMat2 GEMM. Sized for maxSeq × maxActDim × FP16.
        s.ActFp16Size = (ulong)maxSeq * maxActDim * sizeof(ushort);
        (s.ActFp16, s.ActFp16Mem) = _buf.CreateDeviceBuffer(s.ActFp16Size);

        // For layer scalar CPU download
        return s;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _kvCache.Dispose();
        TqKvCache?.Dispose();
        _buf.DestroyBuffer(_onesBuffer, _onesMem);
        DestroyScratchBuffers();
    }

    private void DestroyScratchBuffers()
    {
        _buf.DestroyBuffer(_scratch.HiddenA, _scratch.HiddenAMem);
        _buf.DestroyBuffer(_scratch.HiddenB, _scratch.HiddenBMem);
        _buf.DestroyBuffer(_scratch.NormOut, _scratch.NormOutMem);
        _buf.DestroyBuffer(_scratch.QBuf, _scratch.QBufMem);
        _buf.DestroyBuffer(_scratch.KBuf, _scratch.KBufMem);
        _buf.DestroyBuffer(_scratch.VBuf, _scratch.VBufMem);
        _buf.DestroyBuffer(_scratch.AttnOut, _scratch.AttnOutMem);
        _buf.DestroyBuffer(_scratch.TransposeTmp, _scratch.TransposeTmpMem);
        _buf.DestroyBuffer(_scratch.ProjOut, _scratch.ProjOutMem);
        _buf.DestroyBuffer(_scratch.GateBuf, _scratch.GateBufMem);
        _buf.DestroyBuffer(_scratch.UpBuf, _scratch.UpBufMem);
        _buf.DestroyBuffer(_scratch.LastHidden, _scratch.LastHiddenMem);
        _buf.DestroyBuffer(_scratch.LogitsBuf, _scratch.LogitsMem);
        // Unmap persistently mapped staging buffer before destroy
        if (_scratch.LogitsStagingMapped is not null)
            _buf.PersistentUnmap(_scratch.LogitsStagingMem);
        _buf.DestroyBuffer(_scratch.LogitsStagingBuf, _scratch.LogitsStagingMem);
        _buf.DestroyBuffer(_scratch.TokenIdBuf, _scratch.TokenIdMem);
        _buf.DestroyBuffer(_scratch.ArgMaxScratchBuf, _scratch.ArgMaxScratchMem);
        if (_scratch.ScoresBuf.Handle != 0)
            _buf.DestroyBuffer(_scratch.ScoresBuf, _scratch.ScoresMem);

        if (_hasPerLayerInput)
        {
            _buf.DestroyBuffer(_scratch.PerLayerEmbed, _scratch.PerLayerEmbedMem);
            _buf.DestroyBuffer(_scratch.PerLayerProj, _scratch.PerLayerProjMem);
            _buf.DestroyBuffer(_scratch.PerLayerCombined, _scratch.PerLayerCombinedMem);
            _buf.DestroyBuffer(_scratch.PerLayerSlice, _scratch.PerLayerSliceMem);
            _buf.DestroyBuffer(_scratch.PerLayerGateOut, _scratch.PerLayerGateOutMem);
        }

        if (_scratch.ActQ8_1.Handle != 0)
            _buf.DestroyBuffer(_scratch.ActQ8_1, _scratch.ActQ8_1Mem);
        if (_scratch.ActFp16.Handle != 0)
            _buf.DestroyBuffer(_scratch.ActFp16, _scratch.ActFp16Mem);
    }

    private class ScratchBuffers
    {
        public Buffer HiddenA, HiddenB;
        public DeviceMemory HiddenAMem, HiddenBMem;
        public Buffer NormOut;
        public DeviceMemory NormOutMem;
        public Buffer QBuf, KBuf, VBuf;
        public DeviceMemory QBufMem, KBufMem, VBufMem;
        public Buffer AttnOut;
        public DeviceMemory AttnOutMem;
        public Buffer ProjOut;
        public DeviceMemory ProjOutMem;
        public Buffer GateBuf, UpBuf;
        public DeviceMemory GateBufMem, UpBufMem;
        public Buffer LastHidden;
        public DeviceMemory LastHiddenMem;
        public Buffer ScoresBuf;
        public DeviceMemory ScoresMem;
        public ulong ScoresSize;
        public Buffer LogitsBuf;
        public DeviceMemory LogitsMem;
        public Buffer LogitsStagingBuf;
        public DeviceMemory LogitsStagingMem;
        public unsafe void* LogitsStagingMapped; // Persistently mapped pointer
        public Buffer TokenIdBuf;
        public DeviceMemory TokenIdMem;

        // GPU-side argmax scratch buffer
        public Buffer ArgMaxScratchBuf;
        public DeviceMemory ArgMaxScratchMem;
        public ulong ArgMaxScratchSize;

        // Per-layer input buffers
        public Buffer PerLayerEmbed;
        public DeviceMemory PerLayerEmbedMem;
        public Buffer PerLayerProj;
        public DeviceMemory PerLayerProjMem;
        public Buffer PerLayerCombined;
        public DeviceMemory PerLayerCombinedMem;
        public Buffer PerLayerSlice;
        public DeviceMemory PerLayerSliceMem;
        public Buffer PerLayerGateOut;
        public DeviceMemory PerLayerGateOutMem;
        public Buffer TransposeTmp;
        public DeviceMemory TransposeTmpMem;

        // Q8_1 activation quantization scratch buffers
        public Buffer ActQ8_1;       // Q8_1 packed quants + scales
        public DeviceMemory ActQ8_1Mem;
        public ulong ActQ8_1Size;    // allocated size in bytes

        // FP16 activation scratch for CoopMat2 GEMM (gemm_q8_0_cm2)
        public Buffer ActFp16;
        public DeviceMemory ActFp16Mem;
        public ulong ActFp16Size;    // allocated size in bytes (= maxSeq * maxActDim * 2)
    }
}

/// <summary>
/// Vision embedding injection parameters for multimodal forward pass.
/// </summary>
public readonly record struct VisionInject(
    Buffer Buffer,
    ulong ByteSize,
    int StartPos,
    int Count);

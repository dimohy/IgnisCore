using System.Diagnostics;
using IgnisCore.Engine;
using IgnisCore.Gpu;
using IgnisCore.Model;
using IgnisCore.TurboQuant;

namespace IgnisCore;

/// <summary>
/// Manages model loading, inference, streaming generation, and multi-turn conversation state.
/// </summary>
public sealed class ChatSession : IDisposable
{
    private const int EndOfTurnId = 106; // <turn|>

    private readonly CliOptions _options;
    private readonly VulkanContext _ctx;
    private readonly BufferManager _bufMgr;
    private readonly TensorOps _ops;
    private readonly ModelWeights _weights;
    private readonly TransformerEngine _engine;
    private readonly Tokenizer _tokenizer;
    private readonly float[] _logits;
    private readonly Engine.Sampler _sampler;
    private readonly List<int> _conversationTokens = [];
    private readonly VisionEncoder? _visionEncoder;
    private bool _disposed;

    public ModelConfig Config { get; }
    public int TotalVramMB => (int)_weights.TotalVramMB;

    private ChatSession(CliOptions options, VulkanContext ctx, BufferManager bufMgr,
        TensorOps ops, ModelWeights weights, TransformerEngine engine,
        Tokenizer tokenizer, ModelConfig config, VisionEncoder? visionEncoder)
    {
        _options = options;
        _ctx = ctx;
        _bufMgr = bufMgr;
        _ops = ops;
        _weights = weights;
        _engine = engine;
        _tokenizer = tokenizer;
        Config = config;
        _logits = new float[config.VocabSize];
        _visionEncoder = visionEncoder;
        _sampler = new Engine.Sampler(seed: Random.Shared.Next())
        {
            Temperature = options.Temperature,
            TopK = options.TopK,
            TopP = options.TopP,
            RepetitionPenalty = options.RepetitionPenalty,
        };
    }

    /// <summary>
    /// Load model and create a ready-to-use chat session.
    /// </summary>
    public static ChatSession Create(CliOptions options)
    {
        string modelDir = Path.GetFullPath(options.ModelDir);
        string tokenizerDir = Path.GetFullPath(options.TokenizerDir);

        Console.Write("  Loading config... ");
        var config = ModelConfig.Load(Path.Combine(modelDir, "config.json"));
        Console.WriteLine($"OK (hidden={config.HiddenSize}, layers={config.NumHiddenLayers}, " +
                          $"vocab={config.VocabSize}, gptq={config.IsGptq})");
        if (config.Vision is { } vc)
            Console.WriteLine($"  Vision: hidden={vc.HiddenSize}, layers={vc.NumHiddenLayers}, " +
                              $"heads={vc.NumAttentionHeads}, patch={vc.PatchSize}, pool={vc.PoolingKernelSize}");

        Console.Write("  Loading tokenizer... ");
        var tokenizer = Tokenizer.Load(Path.Combine(tokenizerDir, "tokenizer.json"));
        Console.WriteLine($"OK (vocab={tokenizer.VocabSize})");

        Console.Write("  Initializing Vulkan... ");
        var ctx = new VulkanContext(enableValidation: false);
        if (options.NoCoopMat)
            ctx.DisableCooperativeMatrix();
        var bufMgr = new BufferManager(ctx);
        var ops = new TensorOps(ctx, bufMgr);
        if (options.MinimalBarriers)
            ops.MinimalBarriers = true;
        Console.WriteLine("OK");

        Console.Write("  Loading model weights");
        var sw = Stopwatch.StartNew();
        var weights = new ModelWeights(bufMgr);

        // Detect GGUF model file (filter by --gguf-type if specified)
        var ggufFiles = Directory.GetFiles(modelDir, "*.gguf").OrderBy(f => f).ToArray();
        string? ggufFile = null;
        if (options.GgufType is not null)
        {
            string pattern = $"-{options.GgufType}.gguf";
            ggufFile = ggufFiles.FirstOrDefault(f => f.EndsWith(pattern, StringComparison.OrdinalIgnoreCase))
                ?? throw new FileNotFoundException($"No GGUF file matching type '{options.GgufType}' found in {modelDir}");
        }
        else
        {
            ggufFile = ggufFiles.FirstOrDefault();
        }

        // CPU-only embedding names: for GGUF (Q8_0/BF16), all tensors fit on GPU.
        // For SafeTensors (FP32/FP16), per_layer is too large (5.3GB FP16).
        var embedNames = new HashSet<string>();
        if (ggufFile is null)
        {
            // SafeTensors only: per_layer_embed stays on CPU
            embedNames.Add("model.language_model.embed_tokens_per_layer.weight");
            embedNames.Add("model.embed_tokens_per_layer.weight");
        }

        if (ggufFile is not null)
        {
            Console.Write($" (GGUF: {Path.GetFileName(ggufFile)})");
            weights.LoadFromGguf(ggufFile, embedNames);
        }
        else
        {
            var includePrefixes = new[] { "model.language_model.", "model.embed_tokens", "model.norm",
                "model.vision_tower.", "model.embed_vision." };

            var shardFiles = Directory.GetFiles(modelDir, "model-*.safetensors")
                .OrderBy(f => f).ToArray();

            // Single file: treat as single-element shard array (same FP16 loading path)
            if (shardFiles.Length is 0)
            {
                var singleFile = Path.Combine(modelDir, "model.safetensors");
                shardFiles = [singleFile];
            }

            weights.LoadFromSafeTensorsFiles(shardFiles, embedNames, includePrefixes);
        }

        sw.Stop();
        Console.WriteLine($"... OK ({weights.AllTensors.Count} GPU tensors, {sw.Elapsed.TotalSeconds:F1}s)");

        // GC compaction after model loading
        {
            long beforeMB = GC.GetTotalMemory(false) / (1024 * 1024);
            System.Runtime.GCSettings.LargeObjectHeapCompactionMode =
                System.Runtime.GCLargeObjectHeapCompactionMode.CompactOnce;
            GC.Collect(2, GCCollectionMode.Aggressive, true, true);
            GC.WaitForPendingFinalizers();
            GC.Collect(2, GCCollectionMode.Aggressive, true, true);
            long afterMB = GC.GetTotalMemory(true) / (1024 * 1024);
            long wsMB = System.Diagnostics.Process.GetCurrentProcess().WorkingSet64 / (1024 * 1024);
            Console.WriteLine($"  Managed heap: {beforeMB}MB -> {afterMB}MB, WorkingSet: {wsMB}MB");
        }

        Console.Write("  Creating inference engine... ");
        var engine = new TransformerEngine(ops, config, weights, options.MaxSeqLen, kvFp16: options.KvFp16);
        IgnisCore.Gpu.TensorOps.UseFlashAttnBc32 = options.FaBc32;
        IgnisCore.Gpu.TensorOps.DecodeSplitK = (uint)Math.Max(0, options.FaDecodeSplitK);
        engine.UseCm2 = !options.NoCm2 && ops.Context.NvCoopMat2Supported;
        if (engine.UseCm2)
            Console.Write("[cm2] ");
        engine.UseFaCm2 = options.FaCm2 && ops.Context.NvCoopMat2Supported;
        if (engine.UseFaCm2)
            Console.Write("[fa-cm2] ");
        if (Environment.GetEnvironmentVariable("IGNIS_NO_PERLAYER") == "1")
            engine.DebugDisablePerLayerInput = true;
        if (Environment.GetEnvironmentVariable("IGNIS_NO_PERLAYER_DECODE") == "1")
            engine.DebugDisablePerLayerInputDecode = true;
        if (Environment.GetEnvironmentVariable("IGNIS_NO_ATTN") == "1")
        {
            engine.DebugDisableAttention = true;
            Console.Write("[no-attn] ");
        }
        if (int.TryParse(Environment.GetEnvironmentVariable("IGNIS_MAX_LAYERS"), out int maxLayers))
            engine.MaxLayersDebug = maxLayers;
        if (Environment.GetEnvironmentVariable("IGNIS_SLOW_DECODE") == "1")
            engine.DebugForceSlowDecode = true;
        if (Environment.GetEnvironmentVariable("IGNIS_DUMP_NORMS") == "1")
            engine.DebugDumpNorms = true;
        if (int.TryParse(Environment.GetEnvironmentVariable("IGNIS_READBACK_LAYER"), out int readbackLayer))
            engine.DebugReadbackLayer = readbackLayer;
        Console.WriteLine("OK");

        if (options.UseTurboQuant)
        {
            Console.Write($"  Creating TurboQuant KV cache (mse({options.TqMseBitWidth})b, {options.KvRotate})... ");
            int globalHd = config.GlobalHeadDim ?? config.HeadDim * 2;
            int[] hdPerLayer = new int[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
            {
                bool isFull = config.LayerTypes is not null &&
                              i < config.LayerTypes.Length &&
                              config.LayerTypes[i] == "full_attention";
                hdPerLayer[i] = isFull ? globalHd : config.HeadDim;
            }

            var tqCache = new TurboQuantKvCache(ops,
                config.NumHiddenLayers, config.NumKvSharedLayers,
                config.NumKeyValueHeads, config.HeadDim, options.MaxSeqLen,
                options.TqMseBitWidth, false, hdPerLayer, config.LayerTypes,
                options.KvRotate, seed: 42, fp16Temp: options.KvFp16);
            engine.TqKvCache = tqCache;
            Console.WriteLine("OK");
        }

        // Create VisionEncoder if vision config is available
        VisionEncoder? visionEncoder = null;
        if (config.Vision is { } vc2)
        {
            Console.Write("  Creating Vision Encoder... ");
            visionEncoder = new VisionEncoder(ops, vc2, config, weights);
            Console.WriteLine("OK");
        }

        return new ChatSession(options, ctx, bufMgr, ops, weights, engine, tokenizer, config, visionEncoder);
    }

    /// <summary>
    /// Warmup GPU pipelines by running a dummy forward pass.
    /// Forces Vulkan pipeline compilation and JIT warmup for faster first response.
    /// </summary>
    public void Warmup()
    {
        // Full prefill + decode cycle to compile all pipelines including per-layer
        string warmupPrompt = "<|turn>user\nHi<turn|>\n<|turn>model\n";
        int[] warmupIds = _tokenizer.Encode(warmupPrompt);
        _engine.Forward(warmupIds, _logits);
        int dummyTok = Engine.Sampler.Greedy(_logits);
        _engine.Forward([dummyTok], _logits);
        _engine.Reset();
    }

    /// <summary>
    /// Generate a response to the user message with streaming token output.
    /// Supports multi-turn by maintaining KV cache state.
    /// </summary>
    public void GenerateStreaming(string userMessage, Action<string> onToken, string? imagePath = null)
    {
        VisionInject? vision = null;

        // Build prompt tokens for this turn
        string turnPrompt;
        if (imagePath is not null && _visionEncoder is not null && Config.Vision is { } vc)
        {
            // Preprocess image
            Console.Write("  [Vision] Preprocessing image... ");
            var imgData = ImagePreprocessor.Preprocess(imagePath, vc.PatchSize, vc.PoolingKernelSize, vc.MaxSoftTokens);
            Console.WriteLine($"OK ({imgData.ResizedWidth}x{imgData.ResizedHeight}, " +
                              $"{imgData.NumPatches} patches → {imgData.NumSoftTokens} soft tokens)");

            // Run vision encoder
            Console.Write("  [Vision] Encoding... ");
            var (vBuf, vBytes, vCount) = _visionEncoder.Encode(
                imgData.PatchPixels, imgData.PositionIds,
                imgData.NumPatches, imgData.NumSoftTokens, imgData.GridWidthPooled);
            Console.WriteLine("OK");

            // Build prompt with image tokens: <|image> <|image|>×N <image|>
            string imageTokens = new string('X', vCount)
                .Replace("X", "<|image|>");
            turnPrompt = $"<|turn>user\n<|image>{imageTokens}<image|>\n{userMessage}<turn|>\n<|turn>model\n";
            int[] inputTokens = _tokenizer.Encode(turnPrompt);

            // Find image_token_id positions in encoded tokens
            int imageTokenId = Config.ImageTokenId;
            int startPos = -1;
            int count = 0;
            for (int i = 0; i < inputTokens.Length; i++)
            {
                if (inputTokens[i] == imageTokenId)
                {
                    if (startPos < 0) startPos = i;
                    count++;
                }
            }

            if (startPos >= 0 && count > 0)
            {
                vision = new VisionInject(vBuf, vBytes, startPos, count);
                Console.WriteLine($"  [Vision] Injecting {count} vision tokens at position {startPos}");
            }

            // Prefill with vision injection
            var prefillSw = Stopwatch.StartNew();
            _engine.Forward(inputTokens, _logits, vision);
            prefillSw.Stop();
            Console.WriteLine($"  [Perf] Prefill {inputTokens.Length} tokens, TTFT: {prefillSw.Elapsed.TotalMilliseconds:F1} ms");
            _conversationTokens.AddRange(inputTokens);
        }
        else
        {
            turnPrompt = _options.RawPrompt ? userMessage : $"<|turn>user\n{userMessage}<turn|>\n<|turn>model\n";
            int[] inputTokens = _tokenizer.Encode(turnPrompt);
            Console.Error.WriteLine($"  [TOKENS] count={inputTokens.Length} ids=[{string.Join(",", inputTokens)}]");
            var prefillSw = Stopwatch.StartNew();
            int prefillChunk = 0;
            if (int.TryParse(Environment.GetEnvironmentVariable("IGNIS_PREFILL_CHUNK"), out int pc) && pc > 0)
                prefillChunk = pc;
            if (prefillChunk > 0 && inputTokens.Length > prefillChunk)
            {
                // Chunked prefill: process in chunks to avoid long-sequence bugs
                int offset = 0;
                while (offset < inputTokens.Length)
                {
                    int chunkLen = Math.Min(prefillChunk, inputTokens.Length - offset);
                    var chunk = inputTokens[offset..(offset + chunkLen)];
                    _engine.Forward(chunk, _logits);
                    offset += chunkLen;
                }
                Console.WriteLine($"  [Perf] Chunked prefill {inputTokens.Length} tokens (chunk={prefillChunk})");
            }
            else
            {
                _engine.Forward(inputTokens, _logits);
            }
            prefillSw.Stop();
            Console.WriteLine($"  [Perf] Prefill {inputTokens.Length} tokens, TTFT: {prefillSw.Elapsed.TotalMilliseconds:F1} ms");
            _conversationTokens.AddRange(inputTokens);
        }
        var responseTokens = new List<int>();
        int prevTextLen = 0;
        var decodeSw = Stopwatch.StartNew();
        bool dumpLogits = Environment.GetEnvironmentVariable("IGNIS_DUMP_LOGITS") is "1";

        // Decode loop with streaming output
        for (int step = 0; step < _options.MaxTokens; step++)
        {
            int nextToken;
            if (step == 0)
            {
                // First response token from prefill logits
                nextToken = _sampler.Sample(_logits, _conversationTokens.ToArray());
            }
            else
            {
                _engine.Forward([responseTokens[^1]], _logits);
                nextToken = _sampler.Sample(_logits,
                    [.. _conversationTokens, .. responseTokens]);
            }

            if (nextToken == _tokenizer.EosId || nextToken == EndOfTurnId)
                break;

            responseTokens.Add(nextToken);

            // Diagnostic: dump token IDs and top logits
            if (dumpLogits)
            {
                // Find top-5 logit values and indices
                var topIndices = new int[5];
                var topValues = new float[5];
                Array.Fill(topValues, float.NegativeInfinity);
                float logitSum = 0, logitSqSum = 0, logitMin = float.MaxValue, logitMax = float.MinValue;
                for (int li = 0; li < _logits.Length; li++)
                {
                    float v = _logits[li];
                    logitSum += v;
                    logitSqSum += v * v;
                    if (v < logitMin) logitMin = v;
                    if (v > logitMax) logitMax = v;
                    if (v > topValues[4])
                    {
                        topValues[4] = v;
                        topIndices[4] = li;
                        // Bubble sort into position
                        for (int j = 3; j >= 0; j--)
                        {
                            if (topValues[j + 1] > topValues[j])
                            {
                                (topValues[j], topValues[j + 1]) = (topValues[j + 1], topValues[j]);
                                (topIndices[j], topIndices[j + 1]) = (topIndices[j + 1], topIndices[j]);
                            }
                        }
                    }
                }
                float logitMean = logitSum / _logits.Length;
                float logitStd = MathF.Sqrt(logitSqSum / _logits.Length - logitMean * logitMean);
                string topStr = string.Join(" ", Enumerable.Range(0, 5).Select(
                    i => $"{topIndices[i]}:{topValues[i]:F3}"));
                string tokenText = _tokenizer.Decode([nextToken]).Replace("\n", "\\n");
                Console.Error.WriteLine($"  [LOGIT] step={step} tok={nextToken} \"{tokenText}\" top5=[{topStr}] mean={logitMean:F3} std={logitStd:F3} range=[{logitMin:F1},{logitMax:F1}]");
            }

            // Incremental decode: decode all response tokens and emit only new text.
            // This handles multi-byte UTF-8 sequences split across byte tokens.
            string fullText = _tokenizer.Decode(responseTokens.ToArray());
            if (fullText.Length > prevTextLen)
            {
                onToken(fullText[prevTextLen..]);
                prevTextLen = fullText.Length;
            }
        }
        decodeSw.Stop();
        if (responseTokens.Count > 0)
        {
            double decMs = decodeSw.Elapsed.TotalMilliseconds;
            double tps = responseTokens.Count / (decMs / 1000.0);
            Console.WriteLine($"\n  [Perf] Decode {responseTokens.Count} tokens, {tps:F2} tok/s ({decMs / responseTokens.Count:F1} ms/tok)");
        }

        // Record response tokens for multi-turn context
        _conversationTokens.AddRange(responseTokens);
        _conversationTokens.Add(EndOfTurnId); // Close model turn
    }

    /// <summary>
    /// Reset conversation state (clears KV cache and token history).
    /// </summary>
    public void ResetConversation()
    {
        _engine.Reset();
        _conversationTokens.Clear();
    }

    /// <summary>
    /// Run performance benchmark and return results.
    /// </summary>
    public (double ttftMs, double tokPerSec, double msPerTok, int decodedTokens, double prefillTokPerSec) RunBenchmark(
        string prompt = "Hello, world", int benchTokens = 128, int ppLen = 0)
    {
        int[] inputIds;
        if (ppLen > 0)
        {
            // Synthesize a prompt of exactly ppLen tokens for long-context benchmarking.
            // Token id 100 is a plain BPE token (non-special); safe as synthetic filler.
            // llama-bench follows the same pattern for -p N measurements.
            inputIds = new int[ppLen];
            inputIds[0] = 2; // BOS
            for (int i = 1; i < ppLen; i++) inputIds[i] = 100 + (i & 0xFF);
        }
        else
        {
            string fullPrompt = $"<|turn>user\n{prompt}<turn|>\n<|turn>model\n";
            inputIds = _tokenizer.Encode(fullPrompt);
        }
        int promptLen = inputIds.Length;

        // Warmup
        _engine.Reset();
        _engine.Forward(inputIds, _logits);
        _engine.Forward([Engine.Sampler.Greedy(_logits)], _logits);

        // TTFT (prefill)
        _engine.Reset();
        var ttftSw = Stopwatch.StartNew();
        _engine.Forward(inputIds, _logits);
        ttftSw.Stop();
        double ttftMs = ttftSw.Elapsed.TotalMilliseconds;
        double prefillTokPerSec = promptLen / (ttftMs / 1000.0);

        // Prefill profiling
        Console.WriteLine($"  [Prefill Profile] CPU record: {_engine.Ops.LastCpuRecordMs:F2} ms, GPU execute: {_engine.Ops.LastGpuExecuteMs:F2} ms");
        Console.WriteLine($"  [Prefill Profile] Download: {_engine.LastDownloadMs:F2} ms, Cleanup: {_engine.Ops.LastCleanupMs:F2} ms");
        Console.WriteLine($"  [Prefill Profile] Dispatches: {_engine.Ops.LastDispatchCount}, Barriers: {_engine.Ops.LastBarrierCount}");

        // Decode throughput (ignore EOS for fair benchmarking)
        int lastTok = Engine.Sampler.Greedy(_logits);
        double sumCpuMs = 0, sumGpuMs = 0, sumCleanupMs = 0, sumPerLayerMs = 0, sumDownloadMs = 0;
        int totalDispatches = 0, totalBarriers = 0;
        long wsBeforeDecode = Process.GetCurrentProcess().WorkingSet64;
        var decodeSw = Stopwatch.StartNew();
        for (int i = 0; i < benchTokens; i++)
        {
            lastTok = _engine.ForwardGreedy([lastTok]);
            sumCpuMs += _engine.Ops.LastCpuRecordMs;
            sumGpuMs += _engine.Ops.LastGpuExecuteMs;
            sumCleanupMs += _engine.Ops.LastCleanupMs;
            sumPerLayerMs += _engine.LastPerLayerCpuMs;
            sumDownloadMs += _engine.LastDownloadMs;
            totalDispatches += _engine.Ops.LastDispatchCount;
            totalBarriers += _engine.Ops.LastBarrierCount;
        }
        decodeSw.Stop();
        long wsAfterDecode = Process.GetCurrentProcess().WorkingSet64;
        double decodeMs = decodeSw.Elapsed.TotalMilliseconds;
        double tokPerSec = benchTokens / (decodeMs / 1000.0);
        double msPerTok = decodeMs / benchTokens;

        double otherMs = (decodeMs - sumCpuMs - sumGpuMs - sumCleanupMs - sumPerLayerMs - sumDownloadMs) / benchTokens;
        Console.WriteLine($"  [Profile] CPU record: {sumCpuMs / benchTokens:F2} ms/tok, GPU execute: {sumGpuMs / benchTokens:F2} ms/tok");
        Console.WriteLine($"  [Profile] Download: {sumDownloadMs / benchTokens:F2} ms/tok, PerLayer: {sumPerLayerMs / benchTokens:F2} ms/tok");
        Console.WriteLine($"  [Profile] Cleanup: {sumCleanupMs / benchTokens:F2} ms/tok, Other: {otherMs:F2} ms/tok");
        Console.WriteLine($"  [Profile] Dispatches/tok: {totalDispatches / benchTokens}, Barriers/tok: {totalBarriers / benchTokens}");
        Console.WriteLine($"  [Memory] WorkingSet: {wsBeforeDecode / (1024 * 1024)}MB -> {wsAfterDecode / (1024 * 1024)}MB (delta: {(wsAfterDecode - wsBeforeDecode) / 1024}KB)");

        return (ttftMs, tokPerSec, msPerTok, benchTokens, prefillTokPerSec);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _visionEncoder?.Dispose();
        _engine.Dispose();
        _weights.Dispose();
        _ops.Dispose();
        _bufMgr.Dispose();
        _ctx.Dispose();
    }
}

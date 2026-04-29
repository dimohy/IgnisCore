using System.Diagnostics;
using System.Text;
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
    private int[] _samplerHistoryBuffer = [];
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
            RepetitionPenaltyLastN = options.RepetitionPenaltyLastN,
        };

        // Final logit softcapping is monotonic, so Top-K membership is identical
        // before and after softcap.  When repetition penalty is disabled, the
        // sampler can apply softcap only to the selected Top-K candidates and
        // avoid a full 262k-vocab tanh pass per generated token.
        if (config.FinalLogitSoftcapping is float cap && cap > 0 &&
            options.TopK > 0 && options.RepetitionPenalty == 1.0f)
        {
            _engine.ApplyFinalLogitSoftcapping = false;
            _sampler.FinalLogitSoftcapping = cap;
        }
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
        Console.WriteLine($"  Context: max_seq_len={options.MaxSeqLen:N0}, model_max={config.MaxPositionEmbeddings:N0}, sliding_window={config.SlidingWindow:N0}");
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
        if (options.NoDsCache)
            ops.DisableDescriptorCache();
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
        var engine = new TransformerEngine(ops, config, weights, options.MaxSeqLen,
            kvFp16: options.KvFp16, useTurboQuantKvCache: options.UseTurboQuant);
        if (engine.PhysicalKvMaxSeqLen != engine.LogicalMaxSeqLen)
            Console.Write($"[fp16-kv-stride={engine.PhysicalKvMaxSeqLen:N0}] ");
        IgnisCore.Gpu.TensorOps.UseFlashAttnBc32 = options.FaBc32;
        IgnisCore.Gpu.TensorOps.DecodeSplitK = (uint)options.FaDecodeSplitK;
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
                config.NumKeyValueHeads, config.HeadDim, engine.PhysicalKvMaxSeqLen,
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
            turnPrompt = _options.RawPrompt ? userMessage : BuildTextChatPrompt(userMessage);
            int[] inputTokens = _tokenizer.Encode(turnPrompt);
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
        var tokenDecoder = _tokenizer.CreateIncrementalDecoder(skipSpecialTokens: false);
        var displayFormatter = new Gemma4DisplayFormatter();
        var decodeSw = Stopwatch.StartNew();
        bool dumpLogits = Environment.GetEnvironmentVariable("IGNIS_DUMP_LOGITS") is "1";

        // Decode loop with streaming output
        for (int step = 0; step < _options.MaxTokens; step++)
        {
            int nextToken;
            if (step == 0)
            {
                // First response token from prefill logits
                nextToken = _sampler.Sample(_logits, GetSamplerHistory(responseTokens));
            }
            else
            {
                _engine.Forward([responseTokens[^1]], _logits);
                nextToken = _sampler.Sample(_logits, GetSamplerHistory(responseTokens));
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

            string streamedTokenText = tokenDecoder.Decode(nextToken);
            string displayText = displayFormatter.Append(streamedTokenText);
            if (displayText.Length > 0)
                onToken(displayText);
        }

        string decoderTail = tokenDecoder.Flush();
        string displayTail = displayFormatter.Append(decoderTail) + displayFormatter.Complete();
        if (displayTail.Length > 0)
            onToken(displayTail);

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

    private ReadOnlySpan<int> GetSamplerHistory(List<int> responseTokens)
    {
        if (_sampler.RepetitionPenalty == 1.0f || _sampler.RepetitionPenaltyLastN == 0)
            return default;

        int totalCount = _conversationTokens.Count + responseTokens.Count;
        int take = _sampler.RepetitionPenaltyLastN > 0
            ? Math.Min(_sampler.RepetitionPenaltyLastN, totalCount)
            : totalCount;
        if (take <= 0)
            return default;

        if (_samplerHistoryBuffer.Length < take)
            _samplerHistoryBuffer = new int[take];

        int sourceStart = totalCount - take;
        for (int i = 0; i < take; i++)
        {
            int sourceIndex = sourceStart + i;
            _samplerHistoryBuffer[i] = sourceIndex < _conversationTokens.Count
                ? _conversationTokens[sourceIndex]
                : responseTokens[sourceIndex - _conversationTokens.Count];
        }

        return _samplerHistoryBuffer.AsSpan(0, take);
    }

    private string BuildTextChatPrompt(string userMessage)
    {
        if (string.IsNullOrWhiteSpace(_options.SystemPrompt) || _conversationTokens.Count != 0)
            return $"<|turn>user\n{userMessage}<turn|>\n<|turn>model\n";

        return $"<|turn>system\n<|think|>\n{_options.SystemPrompt.Trim()}<turn|>\n<|turn>user\n{userMessage}<turn|>\n<|turn>model\n";
    }

    private sealed class Gemma4DisplayFormatter
    {
        private const string ChannelStart = "<|channel>";
        private const string ThoughtStart = "<|channel>thought";
        private const string ChannelEnd = "<channel|>";
        private const string TurnStart = "<|turn>";
        private const string TurnEnd = "<turn|>";
        private const string Think = "<|think|>";
        private static readonly string[] ControlTokens = [ThoughtStart, ChannelStart, ChannelEnd, TurnStart, TurnEnd, Think];

        private readonly StringBuilder _pending = new();
        private bool _insideThought;
        private bool _answerOpen;

        public string Append(string text)
        {
            if (text.Length is 0)
                return string.Empty;

            _pending.Append(text);
            return Drain(final: false);
        }

        public string Complete()
        {
            string tail = Drain(final: true);
            if (_insideThought)
            {
                _insideThought = false;
                return tail + "\n</thought>\n\n";
            }
            if (_answerOpen)
            {
                _answerOpen = false;
                return tail + "\n</answer>";
            }
            return tail;
        }

        private string Drain(bool final)
        {
            var output = new StringBuilder(_pending.Length + 32);

            while (_pending.Length > 0)
            {
                string pending = _pending.ToString();
                if (_insideThought)
                {
                    int end = pending.IndexOf(ChannelEnd, StringComparison.Ordinal);
                    if (end < 0)
                    {
                        if (!final && IsPotentialControlPrefix(pending))
                            break;
                        output.Append(pending);
                        _pending.Clear();
                        break;
                    }

                    output.Append(pending.AsSpan(0, end));
                    if (output.Length > 0 && output[^1] != '\n')
                        output.Append('\n');
                    output.Append("</thought>\n\n<answer>\n");
                    _insideThought = false;
                    _answerOpen = true;
                    _pending.Remove(0, end + ChannelEnd.Length);
                    continue;
                }

                if (pending.StartsWith(ThoughtStart, StringComparison.Ordinal))
                {
                    _pending.Remove(0, ThoughtStart.Length);
                    RemoveLeadingNewline();
                    output.Append("<thought>\n");
                    _insideThought = true;
                    continue;
                }

                if (pending.StartsWith(ChannelStart, StringComparison.Ordinal) && !pending.StartsWith(ThoughtStart, StringComparison.Ordinal))
                {
                    if (!final)
                        break;
                    _pending.Remove(0, ChannelStart.Length);
                    continue;
                }

                string? control = ControlTokens.FirstOrDefault(token => pending.StartsWith(token, StringComparison.Ordinal));
                if (control is not null)
                {
                    _pending.Remove(0, control.Length);
                    continue;
                }

                if (!final && IsPotentialControlPrefix(pending))
                    break;

                int nextControl = IndexOfNextControlStart(pending);
                int emitLength = nextControl < 0 ? pending.Length : nextControl;
                if (emitLength is 0)
                    emitLength = 1;

                if (!_answerOpen)
                {
                    output.Append("<answer>\n");
                    _answerOpen = true;
                }

                output.Append(pending.AsSpan(0, emitLength));
                _pending.Remove(0, emitLength);
            }

            return output.ToString();
        }

        private void RemoveLeadingNewline()
        {
            if (_pending.Length > 0 && _pending[0] == '\r')
            {
                _pending.Remove(0, 1);
                if (_pending.Length > 0 && _pending[0] == '\n')
                    _pending.Remove(0, 1);
            }
            else if (_pending.Length > 0 && _pending[0] == '\n')
            {
                _pending.Remove(0, 1);
            }
        }

        private static int IndexOfNextControlStart(string text)
        {
            int best = -1;
            foreach (string token in ControlTokens)
            {
                int index = text.IndexOf(token[0]);
                while (index >= 0)
                {
                    if (text.AsSpan(index).StartsWith(token.AsSpan(), StringComparison.Ordinal) || token.StartsWith(text[index..], StringComparison.Ordinal))
                    {
                        if (best < 0 || index < best)
                            best = index;
                        break;
                    }
                    index = text.IndexOf(token[0], index + 1);
                }
            }
            return best;
        }

        private static bool IsPotentialControlPrefix(string text)
            => ControlTokens.Any(token => token.StartsWith(text, StringComparison.Ordinal));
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

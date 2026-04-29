using IgnisCore.TurboQuant;

namespace IgnisCore;

/// <summary>
/// Command-line options for IgnisCore inference.
/// </summary>
public sealed class CliOptions
{
    public string? Model { get; set; }
    public string? ModelId { get; set; }
    public string ModelsRoot { get; set; } = "models";
    public string HfRevision { get; set; } = "main";
    public bool ForceDownload { get; set; }
    public bool DownloadOnly { get; set; }
    public string ModelDir { get; set; } = @"models\gemma-4-e4b";
    public string TokenizerDir { get; set; } = @"models\gemma-4-e4b";
    public bool TokenizerDirExplicit { get; private set; }
    public int MaxSeqLen { get; set; } = 512;
    public int MaxTokens { get; set; } = 256;
    public float Temperature { get; set; } = 0.7f;
    public int TopK { get; set; } = 40;
    public float TopP { get; set; } = 0.9f;
    public float RepetitionPenalty { get; set; } = 1.3f;
    public int RepetitionPenaltyLastN { get; set; } = 64;
    public bool UseTurboQuant { get; set; } = true;
    public int TqMseBitWidth { get; set; } = 4;
    public KvRotationMode KvRotate { get; set; } = KvRotationMode.Planar;
    public bool NoCoopMat { get; set; }
    public bool NoCm2 { get; set; }
    public bool FaCm2 { get; set; } = true;
    public bool Cm2Test { get; set; }
    public bool Benchmark { get; set; }
    public bool RawPrompt { get; set; }
    public string? Prompt { get; set; }
    public string? SystemPrompt { get; set; }
    public string? ImagePath { get; set; }
    public string? GgufType { get; set; }
    public bool MinimalBarriers { get; set; }
    /// <summary>Store KV cache as FP16 instead of FP32 (halves KV memory + bandwidth). Default: true (matches llama.cpp).</summary>
    public bool KvFp16 { get; set; } = true;
    /// <summary>Benchmark prefill length in tokens (0 = use default prompt).</summary>
    public int BenchPp { get; set; }
    /// <summary>Benchmark decode token count.</summary>
    public int BenchTg { get; set; } = 128;
    /// <summary>Comma-separated prefill lengths for sweep mode (e.g. "512,2048,4096,8192").</summary>
    public string? BenchPpList { get; set; }
    /// <summary>Use BC=32 variant of FlashAttn prefill FP16-KV shader (4x fewer outer iterations). Default: true.</summary>
    public bool FaBc32 { get; set; } = true;
    /// <summary>Use Split-K decode Flash Attention (splits KV across multiple WGs per head). 0 = disabled. Default: 16.</summary>
    public int FaDecodeSplitK { get; set; } = 16;
    /// <summary>Disable descriptor-set replay cache for decode (safety fallback if replay cache desyncs). Default: false.</summary>
    public bool NoDsCache { get; set; }

    public static CliOptions Parse(string[] args)
    {
        var opts = new CliOptions();
        bool tokenizerDirExplicit = false;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--model" when i + 1 < args.Length:
                    opts.Model = args[++i];
                    break;
                case "--model-id" when i + 1 < args.Length:
                    opts.ModelId = args[++i];
                    break;
                case "--models-root" when i + 1 < args.Length:
                    opts.ModelsRoot = args[++i];
                    break;
                case "--hf-revision" when i + 1 < args.Length:
                    opts.HfRevision = args[++i];
                    break;
                case "--force-download":
                    opts.ForceDownload = true;
                    break;
                case "--download-only":
                    opts.DownloadOnly = true;
                    break;
                case "--model-dir" when i + 1 < args.Length:
                    opts.ModelDir = args[++i];
                    break;
                case "--tokenizer-dir" when i + 1 < args.Length:
                    opts.TokenizerDir = args[++i];
                    tokenizerDirExplicit = true;
                    opts.TokenizerDirExplicit = true;
                    break;
                case "--max-seq-len" when i + 1 < args.Length:
                    opts.MaxSeqLen = int.Parse(args[++i]);
                    break;
                case "--max-tokens" when i + 1 < args.Length:
                    opts.MaxTokens = int.Parse(args[++i]);
                    break;
                case "--temperature" when i + 1 < args.Length:
                    opts.Temperature = float.Parse(args[++i]);
                    break;
                case "--top-k" when i + 1 < args.Length:
                    opts.TopK = int.Parse(args[++i]);
                    break;
                case "--top-p" when i + 1 < args.Length:
                    opts.TopP = float.Parse(args[++i]);
                    break;
                case "--rep-penalty" when i + 1 < args.Length:
                    opts.RepetitionPenalty = float.Parse(args[++i]);
                    break;
                case "--rep-last-n" when i + 1 < args.Length:
                    opts.RepetitionPenaltyLastN = int.Parse(args[++i]);
                    break;
                case "--no-turbo-quant":
                    opts.UseTurboQuant = false;
                    break;
                case "--turbo-quant":
                    opts.UseTurboQuant = true;
                    break;
                case "--no-coopmat":
                    opts.NoCoopMat = true;
                    break;
                case "--tq-bits" when i + 1 < args.Length:
                    opts.TqMseBitWidth = int.Parse(args[++i]);
                    break;
                case "--kv-rotate" when i + 1 < args.Length:
                    opts.KvRotate = args[++i].ToLowerInvariant() switch
                    {
                        "wht" => KvRotationMode.Wht,
                        "planar" => KvRotationMode.Planar,
                        "isofast" => KvRotationMode.IsoFast,
                        "isofull" => KvRotationMode.IsoFull,
                        _ => throw new ArgumentException($"Unknown rotation mode: {args[i]}. Use: wht, planar, isofast, isofull"),
                    };
                    break;
                case "--benchmark":
                    opts.Benchmark = true;
                    break;
                case "--raw":
                    opts.RawPrompt = true;
                    break;
                case "--prompt" when i + 1 < args.Length:
                    opts.Prompt = args[++i];
                    break;
                case "--system-prompt" when i + 1 < args.Length:
                    opts.SystemPrompt = args[++i];
                    break;
                case "--image" when i + 1 < args.Length:
                    opts.ImagePath = args[++i];
                    break;
                case "--gguf-type" when i + 1 < args.Length:
                    opts.GgufType = args[++i];
                    break;
                case "--minimal-barriers":
                    opts.MinimalBarriers = true;
                    break;
                case "--kv-fp16":
                    opts.KvFp16 = true;
                    break;
                case "--kv-fp32":
                    opts.KvFp16 = false;
                    break;
                case "--bench-pp" when i + 1 < args.Length:
                    opts.BenchPp = int.Parse(args[++i]);
                    break;
                case "--bench-tg" when i + 1 < args.Length:
                    opts.BenchTg = int.Parse(args[++i]);
                    break;
                case "--bench-pp-list" when i + 1 < args.Length:
                    opts.BenchPpList = args[++i];
                    break;
                case "--cm2-test":
                    opts.Cm2Test = true;
                    break;
                case "--no-cm2":
                    opts.NoCm2 = true;
                    break;
                case "--no-fa-cm2":
                    opts.FaCm2 = false;
                    break;
                case "--fa-cm2":
                    opts.FaCm2 = true;
                    break;
                case "--fa-bc32":
                    opts.FaBc32 = true;
                    break;
                case "--no-fa-bc32":
                    opts.FaBc32 = false;
                    break;
                case "--fa-decode-splitk" when i + 1 < args.Length:
                    opts.FaDecodeSplitK = int.Parse(args[++i]);
                    break;
                case "--no-ds-cache":
                    opts.NoDsCache = true;
                    break;
                case "--help":
                    PrintHelp();
                    Environment.Exit(0);
                    break;
            }
        }

        if (opts.FaDecodeSplitK is not (0 or 8 or 16 or 32))
            throw new ArgumentOutOfRangeException(nameof(FaDecodeSplitK), opts.FaDecodeSplitK,
            "Use 0 to disable, or one of the validated split counts: 8, 16, 32.");

        if (opts.Model is not null && opts.ModelId is not null)
            throw new ArgumentException("Use either --model or --model-id, not both.");

        // If tokenizer-dir was not explicitly set, default to model-dir
        if (!tokenizerDirExplicit)
            opts.TokenizerDir = opts.ModelDir;

        return opts;
    }

    private static void PrintHelp()
    {
        Console.WriteLine("""
            IgnisCore — Vulkan LLM Inference Engine

            Usage: igniscore [options]

            Options:
              --model <name|path|id>  Local model name/path, known model name, or Hugging Face repo id
              --model-id <repo>       Hugging Face repo id or known model name to download before loading
              --models-root <path>    Root directory for downloaded models (default: models)
              --hf-revision <rev>     Hugging Face revision/branch/tag (default: main)
              --force-download        Re-download files even if matching local files exist
              --download-only         Download/verify the model and exit without running inference
              --model-dir <path>      Model directory (default: models/gemma-4-e4b)
              --tokenizer-dir <path>  Tokenizer directory (default: model-dir)
              --max-seq-len <int>     Maximum sequence length (default: 512)
              --max-tokens <int>      Maximum generated tokens per turn (default: 256)
              --temperature <float>   Sampling temperature (default: 0.7)
              --top-k <int>           Top-K sampling (default: 40)
              --top-p <float>         Top-P (nucleus) sampling (default: 0.9)
              --rep-penalty <float>   Repetition penalty (default: 1.3)
              --rep-last-n <int>      Repetition penalty window size; -1=all, 0=off (default: 64)
              --turbo-quant           Enable TurboQuant KV cache compression (default)
              --no-turbo-quant        Disable TurboQuant KV cache compression
              --no-coopmat            Disable CooperativeMatrix GEMM
              --tq-bits <int>         TurboQuant MSE bit width (default: 4)
              --kv-rotate <mode>      Rotation mode: wht, planar (default), isofast, isofull
              --benchmark             Run performance benchmark and exit
              --kv-fp16               Store KV cache as FP16 (default, matches llama.cpp)
              --kv-fp32               Force KV cache to FP32 (debug/fallback)
              --bench-pp <int>        Benchmark prefill length in tokens (synthesized)
              --bench-tg <int>        Benchmark decode token count (default: 128)
              --raw                   Raw prompt mode (no chat template)
              --prompt <text>         Single prompt mode (non-interactive)
              --system-prompt <text>  System prompt prepended to the first chat turn
              --image <path>          Image file path (BMP) for vision input
              --gguf-type <type>      GGUF variant to load: bf16, q8_0, etc. (default: first found)
              --no-ds-cache           Disable descriptor-set replay cache (safety fallback for long decodes)
              --fa-decode-splitk <n>  Split-K decode Flash Attention splits (default: 16; 0=disabled; 8/16/32=forced)
              --help                  Show this help
            """);
    }
}

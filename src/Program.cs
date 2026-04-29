using IgnisCore.Model;

namespace IgnisCore;

class Program
{
    static async Task Main(string[] args)
    {
        var options = CliOptions.Parse(args);

        string resolvedModelDir = await HuggingFaceModelDownloader.EnsureModelAsync(options);
        if (options.DownloadOnly)
        {
            Console.WriteLine($"Downloaded model is ready: {resolvedModelDir}");
            return;
        }

        if (options.Cm2Test)
        {
            IgnisCore.Tests.GemmCm2Test.Run();
            return;
        }

        // Auto-bump MaxSeqLen for long-context benchmarks.
        if (options.Benchmark)
        {
            int maxPp = options.BenchPp;
            if (!string.IsNullOrWhiteSpace(options.BenchPpList))
                foreach (var p in options.BenchPpList.Split(','))
                    if (int.TryParse(p.Trim(), out var v) && v > maxPp) maxPp = v;
            if (maxPp > 0)
            {
                int needed = maxPp + options.BenchTg + 64;
                if (options.MaxSeqLen < needed) options.MaxSeqLen = needed;
            }
        }

        Console.WriteLine("=== IgnisCore — Vulkan LLM Inference Engine ===\n");
        Console.WriteLine("  Loading model...");

        using var session = ChatSession.Create(options);
        Console.WriteLine($"  Model VRAM: ~{session.TotalVramMB} MB\n");

        if (options.Benchmark)
        {
            RunBenchmark(session, options);
            return;
        }

        // Warmup GPU pipelines for faster first response
        Console.Write("  Warming up GPU pipelines... ");
        session.Warmup();
        Console.WriteLine("OK");

        if (options.Prompt is not null)
        {
            // Single prompt mode
            GenerateOnce(session, options.Prompt, options.ImagePath);
            return;
        }

        // Interactive REPL mode
        RunInteractive(session, options);
    }

    static void RunBenchmark(ChatSession session, CliOptions options)
    {
        Console.WriteLine("  === Performance Benchmark ===");

        int[] ppList;
        if (!string.IsNullOrWhiteSpace(options.BenchPpList))
        {
            ppList = options.BenchPpList.Split(',')
                .Select(s => int.Parse(s.Trim()))
                .ToArray();
        }
        else
        {
            ppList = [options.BenchPp]; // 0 = default chat prompt
        }

        var rows = new List<(int pp, double prefill, double decode, double ttftMs, double msPerTok)>();
        foreach (var pp in ppList)
        {
            if (pp > 0)
                Console.WriteLine($"\n  --- pp={pp} tg={options.BenchTg} ---");
            var (ttftMs, tokPerSec, msPerTok, decoded, prefillTokPerSec) = session.RunBenchmark(
                benchTokens: options.BenchTg, ppLen: pp);
            Console.WriteLine($"  Prefill: {prefillTokPerSec:F2} tok/s (TTFT: {ttftMs:F1} ms)");
            Console.WriteLine($"  Decode: {decoded} tokens, {tokPerSec:F2} tok/s ({msPerTok:F1} ms/tok)");
            rows.Add((pp, prefillTokPerSec, tokPerSec, ttftMs, msPerTok));
        }

        if (rows.Count > 1)
        {
            Console.WriteLine("\n  === Summary ===");
            Console.WriteLine("  | pp    | prefill tok/s | decode tok/s | TTFT ms | ms/tok |");
            Console.WriteLine("  |-------|---------------|--------------|---------|--------|");
            foreach (var r in rows)
                Console.WriteLine($"  | {r.pp,5} | {r.prefill,13:F2} | {r.decode,12:F2} | {r.ttftMs,7:F1} | {r.msPerTok,6:F2} |");
        }
    }

    static void GenerateOnce(ChatSession session, string prompt, string? imagePath = null)
    {
        session.GenerateStreaming(prompt, token => Console.Write(token), imagePath);
        Console.WriteLine();
    }

    static void RunInteractive(ChatSession session, CliOptions options)
    {
        Console.WriteLine("  Interactive mode. Type your message (or /reset, /benchmark, /quit).\n");

        while (true)
        {
            Console.ForegroundColor = ConsoleColor.Green;
            Console.Write("You> ");
            Console.ResetColor();

            string? input = Console.ReadLine();
            if (input is null) break;

            string trimmed = input.Trim();
            if (trimmed.Length == 0) continue;

            // Slash commands
            if (trimmed.StartsWith('/'))
            {
                switch (trimmed.ToLowerInvariant())
                {
                    case "/quit" or "/exit":
                        return;
                    case "/reset":
                        session.ResetConversation();
                        Console.WriteLine("  [Conversation reset]\n");
                        continue;
                    case "/benchmark":
                        RunBenchmark(session, options);
                        Console.WriteLine();
                        continue;
                    default:
                        Console.WriteLine($"  Unknown command: {trimmed}");
                        continue;
                }
            }

            Console.ForegroundColor = ConsoleColor.Cyan;
            Console.Write("Model> ");
            Console.ResetColor();

            session.GenerateStreaming(trimmed, token =>
            {
                Console.Write(token);
            });

            Console.WriteLine("\n");
        }
    }
}


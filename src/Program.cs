namespace IgnisCore;

class Program
{
    static void Main(string[] args)
    {
        var options = CliOptions.Parse(args);

        Console.WriteLine("=== IgnisCore — Vulkan LLM Inference Engine ===\n");
        Console.WriteLine("  Loading model...");

        using var session = ChatSession.Create(options);
        Console.WriteLine($"  Model VRAM: ~{session.TotalVramMB} MB\n");

        if (options.Benchmark)
        {
            RunBenchmark(session);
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
        RunInteractive(session);
    }

    static void RunBenchmark(ChatSession session)
    {
        Console.WriteLine("  === Performance Benchmark ===");
        var (ttftMs, tokPerSec, msPerTok, decoded, prefillTokPerSec) = session.RunBenchmark();
        Console.WriteLine($"  Prefill: {prefillTokPerSec:F2} tok/s (TTFT: {ttftMs:F1} ms)");
        Console.WriteLine($"  Decode: {decoded} tokens, {tokPerSec:F2} tok/s ({msPerTok:F1} ms/tok)");
    }

    static void GenerateOnce(ChatSession session, string prompt, string? imagePath = null)
    {
        session.GenerateStreaming(prompt, token => Console.Write(token), imagePath);
        Console.WriteLine();
    }

    static void RunInteractive(ChatSession session)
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
                        RunBenchmark(session);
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
                Console.Out.Flush();
            });

            Console.WriteLine("\n");
        }
    }
}


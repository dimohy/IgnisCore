using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace IgnisCore.Model;

/// <summary>
/// Downloads engine-compatible Hugging Face model repositories into the local models directory.
/// </summary>
public static class HuggingFaceModelDownloader
{
    private static readonly KnownModel[] KnownModels =
    [
        new(
            Name: "gemma-4-e4b-it",
            WeightRepoId: "unsloth/gemma-4-E4B-it-GGUF",
            MetadataRepoId: "google/gemma-4-e4b-it",
            LocalDirectoryName: "gemma-4-e4b-it",
            DefaultGgufType: "q8_0"),
        new(
            Name: "gemma-4-e2b-it",
            WeightRepoId: "unsloth/gemma-4-E2B-it-GGUF",
            MetadataRepoId: "google/gemma-4-E2B-it",
            LocalDirectoryName: "gemma-4-e2b-it",
            DefaultGgufType: "q8_0"),
    ];

    private static readonly string[] MetadataFiles =
    [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "processor_config.json",
        "preprocessor_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "quantize_config.json",
        "model.safetensors.index.json",
    ];

    public static async Task<string> EnsureModelAsync(CliOptions options, CancellationToken cancellationToken = default)
    {
        KnownModel? knownModel = null;
        if (options.Model is { Length: > 0 } model)
        {
            knownModel = ResolveModelAlias(options, model);
        }
        else if (options.ModelId is { Length: > 0 } modelId)
        {
            knownModel = TryGetKnownModel(modelId);
        }

        if (knownModel is not null)
        {
            return await EnsureKnownModelAsync(options, knownModel, cancellationToken).ConfigureAwait(false);
        }

        if (string.IsNullOrWhiteSpace(options.ModelId))
            return Path.GetFullPath(options.ModelDir);

        string repoId = NormalizeRepoId(options.ModelId);
        string localDir = Path.GetFullPath(Path.Combine(options.ModelsRoot, GetLocalDirectoryName(repoId)));
        Directory.CreateDirectory(localDir);

        Console.WriteLine($"  Model repo: {repoId}");
        Console.WriteLine($"  Local path: {localDir}");

        using var http = CreateHttpClient();
        var files = await GetRepositoryFilesAsync(http, repoId, options.HfRevision, cancellationToken).ConfigureAwait(false);
        var selectedFiles = SelectRequiredFiles(files, options.GgufType);

        foreach (var file in selectedFiles)
        {
            await DownloadFileAsync(http, repoId, options.HfRevision, file, localDir, options.ForceDownload, cancellationToken)
                .ConfigureAwait(false);
        }

        ValidateDownloadedModel(localDir, options.GgufType);

        options.ModelDir = localDir;
        if (!options.TokenizerDirExplicit)
            options.TokenizerDir = localDir;

        return localDir;
    }

    private static async Task<string> EnsureKnownModelAsync(
        CliOptions options,
        KnownModel knownModel,
        CancellationToken cancellationToken)
    {
        string ggufType = string.IsNullOrWhiteSpace(options.GgufType) ? knownModel.DefaultGgufType : options.GgufType;
        string localDir = Path.GetFullPath(Path.Combine(options.ModelsRoot, knownModel.LocalDirectoryName));

        if (!options.ForceDownload && IsModelReady(localDir, ggufType))
        {
            options.ModelDir = localDir;
            if (!options.TokenizerDirExplicit)
                options.TokenizerDir = localDir;
            return localDir;
        }

        Directory.CreateDirectory(localDir);

        Console.WriteLine($"  Model alias: {knownModel.Name}");
        Console.WriteLine($"  Metadata repo: {knownModel.MetadataRepoId}");
        Console.WriteLine($"  Weights repo: {knownModel.WeightRepoId}");
        Console.WriteLine($"  Local path: {localDir}");

        using var http = CreateHttpClient();

        var metadataRepoFiles = await GetRepositoryFilesAsync(http, knownModel.MetadataRepoId, options.HfRevision, cancellationToken)
            .ConfigureAwait(false);
        foreach (var file in SelectMetadataFiles(metadataRepoFiles))
        {
            await DownloadFileAsync(http, knownModel.MetadataRepoId, options.HfRevision, file, localDir, options.ForceDownload, cancellationToken)
                .ConfigureAwait(false);
        }

        var weightRepoFiles = await GetRepositoryFilesAsync(http, knownModel.WeightRepoId, options.HfRevision, cancellationToken)
            .ConfigureAwait(false);
        var ggufFiles = weightRepoFiles
            .Where(file => file.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            .OrderBy(file => file.Path, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (ggufFiles.Length is 0)
            throw new InvalidOperationException($"Known model '{knownModel.Name}' weights repo has no .gguf files: {knownModel.WeightRepoId}");

        await DownloadFileAsync(http, knownModel.WeightRepoId, options.HfRevision, SelectGgufFile(ggufFiles, ggufType), localDir, options.ForceDownload, cancellationToken)
            .ConfigureAwait(false);

        ValidateDownloadedModel(localDir, ggufType);

        options.ModelDir = localDir;
        if (!options.TokenizerDirExplicit)
            options.TokenizerDir = localDir;

        return localDir;
    }

    private static KnownModel? ResolveModelAlias(CliOptions options, string model)
    {
        if (Directory.Exists(model))
        {
            options.ModelDir = model;
            if (!options.TokenizerDirExplicit)
                options.TokenizerDir = model;
            return null;
        }

        var knownModel = TryGetKnownModel(model);
        if (knownModel is not null)
        {
            string knownLocalDir = Path.Combine(options.ModelsRoot, knownModel.LocalDirectoryName);
            string ggufType = string.IsNullOrWhiteSpace(options.GgufType) ? knownModel.DefaultGgufType : options.GgufType;
            if (IsModelReady(knownLocalDir, ggufType))
            {
                options.ModelDir = knownLocalDir;
                if (!options.TokenizerDirExplicit)
                    options.TokenizerDir = knownLocalDir;
                return null;
            }

            return knownModel;
        }

        string localCandidate = Path.Combine(options.ModelsRoot, GetLocalDirectoryName(model));
        if (Directory.Exists(localCandidate))
        {
            options.ModelDir = localCandidate;
            if (!options.TokenizerDirExplicit)
                options.TokenizerDir = localCandidate;
            return null;
        }

        if (model.Contains('/', StringComparison.Ordinal))
        {
            options.ModelId = model;
            return null;
        }

        throw new DirectoryNotFoundException(
            $"Local model '{model}' was not found. Use an existing directory/name under '{options.ModelsRoot}', " +
            "a known model name such as 'gemma-4-e4b-it', or a full Hugging Face repo id such as 'owner/repo'.");
    }

    private static KnownModel? TryGetKnownModel(string model)
    {
        string normalized = model.Trim().Trim('/', '\\').Replace('\\', '/');
        return KnownModels.FirstOrDefault(knownModel =>
            string.Equals(knownModel.Name, normalized, StringComparison.OrdinalIgnoreCase));
    }

    private static HttpClient CreateHttpClient()
    {
        var http = new HttpClient
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };
        http.DefaultRequestHeaders.UserAgent.ParseAdd("IgnisCore/1.0");

        string? token = ReadHuggingFaceToken();
        if (!string.IsNullOrWhiteSpace(token))
        {
            http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", token);
        }
        else
        {
            Console.WriteLine("  HF_TOKEN is not set. If Hugging Face denies access, set HF_TOKEN in .env or as an environment variable.");
            Console.WriteLine("  Example .env line: HF_TOKEN=hf_your_token_here");
        }

        return http;
    }

    private static async Task<IReadOnlyList<HfRepoFile>> GetRepositoryFilesAsync(
        HttpClient http,
        string repoId,
        string revision,
        CancellationToken cancellationToken)
    {
        string repoPath = EscapeRepoPath(repoId);
        string url = $"https://huggingface.co/api/models/{repoPath}/revision/{Uri.EscapeDataString(revision)}";
        using var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
            throw CreateHubException(response.StatusCode, repoId, revision);

        await using var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        using var doc = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken).ConfigureAwait(false);
        if (!doc.RootElement.TryGetProperty("siblings", out var siblings) || siblings.ValueKind != JsonValueKind.Array)
            throw new InvalidOperationException($"Hugging Face model metadata for '{repoId}' did not contain a siblings array.");

        List<HfRepoFile> files = [];
        foreach (var sibling in siblings.EnumerateArray())
        {
            if (!sibling.TryGetProperty("rfilename", out var nameElement))
                continue;

            string? name = nameElement.GetString();
            if (string.IsNullOrWhiteSpace(name))
                continue;

            long? size = null;
            if (sibling.TryGetProperty("size", out var sizeElement) && sizeElement.TryGetInt64(out long directSize))
            {
                size = directSize;
            }
            else if (sibling.TryGetProperty("lfs", out var lfs) &&
                     lfs.TryGetProperty("size", out var lfsSizeElement) &&
                     lfsSizeElement.TryGetInt64(out long lfsSize))
            {
                size = lfsSize;
            }

            files.Add(new HfRepoFile(name, size));
        }

        if (files.Count is 0)
            throw new InvalidOperationException($"Hugging Face repo '{repoId}' does not list downloadable files.");

        return files;
    }

    private static IReadOnlyList<HfRepoFile> SelectRequiredFiles(IReadOnlyList<HfRepoFile> files, string? ggufType)
    {
        Dictionary<string, HfRepoFile> byName = new(StringComparer.OrdinalIgnoreCase);
        foreach (var file in files)
            byName[file.Path] = file;

        List<HfRepoFile> selected = [];
        foreach (string metadata in MetadataFiles)
        {
            if (byName.TryGetValue(metadata, out var file))
                selected.Add(file);
        }

        var ggufFiles = files
            .Where(file => file.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            .OrderBy(file => file.Path, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        if (ggufFiles.Length > 0)
        {
            selected.Add(SelectGgufFile(ggufFiles, ggufType));
            RequireMetadata(selected, "config.json");
            RequireMetadata(selected, "tokenizer.json");
            return selected.DistinctBy(file => file.Path, StringComparer.OrdinalIgnoreCase).ToArray();
        }

        var safetensors = files
            .Where(file => file.Path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            .OrderBy(file => file.Path, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        if (safetensors.Length is 0)
            throw new InvalidOperationException("No .gguf or .safetensors files were found in the Hugging Face repo.");

        selected.AddRange(safetensors);
        RequireMetadata(selected, "config.json");
        RequireMetadata(selected, "tokenizer.json");
        return selected.DistinctBy(file => file.Path, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    private static IReadOnlyList<HfRepoFile> SelectMetadataFiles(IReadOnlyList<HfRepoFile> files)
    {
        Dictionary<string, HfRepoFile> byName = new(StringComparer.OrdinalIgnoreCase);
        foreach (var file in files)
            byName[file.Path] = file;

        List<HfRepoFile> selected = [];
        foreach (string metadata in MetadataFiles)
        {
            if (byName.TryGetValue(metadata, out var file))
                selected.Add(file);
        }

        RequireMetadata(selected, "config.json");
        RequireMetadata(selected, "tokenizer.json");
        return selected.DistinctBy(file => file.Path, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    private static HfRepoFile SelectGgufFile(IReadOnlyList<HfRepoFile> ggufFiles, string? ggufType)
    {
        if (!string.IsNullOrWhiteSpace(ggufType))
        {
            string suffix = $"-{ggufType}.gguf";
            var match = ggufFiles.FirstOrDefault(file => file.Path.EndsWith(suffix, StringComparison.OrdinalIgnoreCase));
            if (match.Path is not null)
                return match;

            throw new FileNotFoundException($"No GGUF file ending with '{suffix}' was found in the Hugging Face repo.");
        }

        var q8 = ggufFiles.FirstOrDefault(file => file.Path.Contains("q8_0", StringComparison.OrdinalIgnoreCase));
        if (q8.Path is not null)
            return q8;

        if (ggufFiles.Count is 1)
            return ggufFiles[0];

        string names = string.Join(", ", ggufFiles.Select(file => file.Path));
        throw new InvalidOperationException(
            "Multiple GGUF files were found and no --gguf-type was specified. " +
            $"Available files: {names}");
    }

    private static void RequireMetadata(IReadOnlyList<HfRepoFile> selected, string name)
    {
        if (!selected.Any(file => string.Equals(file.Path, name, StringComparison.OrdinalIgnoreCase)))
            throw new InvalidOperationException(
                $"The selected repo is missing '{name}'. IgnisCore currently requires config.json and tokenizer.json beside the weights.");
    }

    private static async Task DownloadFileAsync(
        HttpClient http,
        string repoId,
        string revision,
        HfRepoFile file,
        string localDir,
        bool forceDownload,
        CancellationToken cancellationToken)
    {
        string localPath = Path.Combine(localDir, file.Path.Replace('/', Path.DirectorySeparatorChar));
        string? directory = Path.GetDirectoryName(localPath);
        if (!string.IsNullOrWhiteSpace(directory))
            Directory.CreateDirectory(directory);

        if (!forceDownload && File.Exists(localPath) && FileMatchesExpectedSize(localPath, file.Size))
        {
            Console.WriteLine($"  [skip] {file.Path}");
            return;
        }

        string repoPath = EscapeRepoPath(repoId);
        string filePath = EscapeFilePath(file.Path);
        string url = $"https://huggingface.co/{repoPath}/resolve/{Uri.EscapeDataString(revision)}/{filePath}?download=true";
        string partPath = localPath + ".part";

        Console.WriteLine($"  [download] {file.Path} ({FormatBytes(file.Size)})");
        using var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
            throw CreateHubException(response.StatusCode, repoId, revision, file.Path);

        long? expectedBytes = file.Size ?? response.Content.Headers.ContentLength;
        long downloaded = 0;
        await using (var input = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false))
        await using (var output = new FileStream(partPath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024, useAsync: true))
        {
            byte[] buffer = new byte[1024 * 1024];
            long nextReport = 0;
            while (true)
            {
                int read = await input.ReadAsync(buffer, cancellationToken).ConfigureAwait(false);
                if (read is 0)
                    break;

                await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                downloaded += read;

                if (downloaded >= nextReport)
                {
                    Console.WriteLine($"    {FormatBytes(downloaded)} / {FormatBytes(expectedBytes)}");
                    nextReport = downloaded + 256L * 1024L * 1024L;
                }
            }
        }

        if (expectedBytes is not null && downloaded != expectedBytes.Value)
            throw new IOException($"Downloaded byte count mismatch for {file.Path}: got {downloaded}, expected {expectedBytes.Value}.");

        File.Move(partPath, localPath, overwrite: true);
    }

    private static void ValidateDownloadedModel(string localDir, string? ggufType)
    {
        string configPath = Path.Combine(localDir, "config.json");
        string tokenizerPath = Path.Combine(localDir, "tokenizer.json");
        if (!File.Exists(configPath))
            throw new FileNotFoundException("Downloaded model is missing config.json.", configPath);
        if (!File.Exists(tokenizerPath))
            throw new FileNotFoundException("Downloaded model is missing tokenizer.json.", tokenizerPath);

        var ggufFiles = Directory.GetFiles(localDir, "*.gguf", SearchOption.TopDirectoryOnly);
        if (ggufFiles.Length > 0)
        {
            if (!string.IsNullOrWhiteSpace(ggufType) &&
                !ggufFiles.Any(path => path.EndsWith($"-{ggufType}.gguf", StringComparison.OrdinalIgnoreCase)))
            {
                throw new FileNotFoundException($"Downloaded model is missing GGUF type '{ggufType}'.", localDir);
            }
            return;
        }

        bool hasSafeTensors = File.Exists(Path.Combine(localDir, "model.safetensors")) ||
                              Directory.GetFiles(localDir, "model-*.safetensors", SearchOption.TopDirectoryOnly).Length > 0;
        if (!hasSafeTensors)
            throw new FileNotFoundException("Downloaded model has no GGUF or SafeTensors weight files.", localDir);
    }

    private static bool IsModelReady(string localDir, string? ggufType)
    {
        if (!Directory.Exists(localDir))
            return false;

        try
        {
            ValidateDownloadedModel(localDir, ggufType);
            return true;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static Exception CreateHubException(HttpStatusCode statusCode, string repoId, string revision, string? filePath = null)
    {
        string target = filePath is null ? $"repo '{repoId}' revision '{revision}'" : $"file '{filePath}' in repo '{repoId}' revision '{revision}'";
        string message = statusCode switch
        {
            HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden =>
                $"Hugging Face denied access to {target}. Set HF_TOKEN in the environment or .env for gated/private models.",
            HttpStatusCode.NotFound => $"Hugging Face could not find {target}.",
            _ => $"Hugging Face request failed for {target}: HTTP {(int)statusCode} {statusCode}.",
        };
        return new InvalidOperationException(message);
    }

    private static string? ReadHuggingFaceToken()
    {
        string? token = Environment.GetEnvironmentVariable("HF_TOKEN");
        if (!string.IsNullOrWhiteSpace(token))
            return token.Trim();

        token = Environment.GetEnvironmentVariable("HUGGING_FACE_HUB_TOKEN");
        if (!string.IsNullOrWhiteSpace(token))
            return token.Trim();

        string? envPath = FindFileUpwards(".env");
        if (envPath is null)
            return null;

        foreach (string line in File.ReadLines(envPath))
        {
            string trimmed = line.Trim();
            if (trimmed.Length is 0 || trimmed.StartsWith('#'))
                continue;

            int equals = trimmed.IndexOf('=');
            if (equals <= 0)
                continue;

            string key = trimmed[..equals].Trim();
            if (!string.Equals(key, "HF_TOKEN", StringComparison.Ordinal) &&
                !string.Equals(key, "HUGGING_FACE_HUB_TOKEN", StringComparison.Ordinal))
            {
                continue;
            }

            string value = trimmed[(equals + 1)..].Trim().Trim('"', '\'');
            return string.IsNullOrWhiteSpace(value) ? null : value;
        }

        return null;
    }

    private static string? FindFileUpwards(string fileName)
    {
        DirectoryInfo? dir = new(Directory.GetCurrentDirectory());
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, fileName);
            if (File.Exists(candidate))
                return candidate;
            dir = dir.Parent;
        }

        return null;
    }

    private static bool FileMatchesExpectedSize(string path, long? expectedSize)
    {
        if (expectedSize is null)
            return true;
        return new FileInfo(path).Length == expectedSize.Value;
    }

    private static string NormalizeRepoId(string repoId)
    {
        string normalized = repoId.Trim().Trim('/');
        if (normalized.Length is 0 || !normalized.Contains('/', StringComparison.Ordinal))
            throw new ArgumentException("Hugging Face model id must be in 'owner/repo' form.", nameof(repoId));
        return normalized;
    }

    private static string GetLocalDirectoryName(string modelNameOrRepoId)
    {
        string name = modelNameOrRepoId.Trim().Trim('/', '\\').Replace('\\', '/');
        int slash = name.LastIndexOf('/');
        if (slash >= 0)
            name = name[(slash + 1)..];

        Span<char> invalid = stackalloc char[Path.GetInvalidFileNameChars().Length];
        Path.GetInvalidFileNameChars().CopyTo(invalid);
        char[] chars = name.ToCharArray();
        for (int i = 0; i < chars.Length; i++)
        {
            if (invalid.Contains(chars[i]))
                chars[i] = '_';
        }

        return new string(chars);
    }

    private static string EscapeRepoPath(string repoId)
        => string.Join('/', repoId.Split('/').Select(Uri.EscapeDataString));

    private static string EscapeFilePath(string filePath)
        => string.Join('/', filePath.Split('/').Select(Uri.EscapeDataString));

    private static string FormatBytes(long? value)
    {
        if (value is null)
            return "unknown";

        double size = value.Value;
        string[] units = ["B", "KiB", "MiB", "GiB", "TiB"];
        int unit = 0;
        while (size >= 1024 && unit < units.Length - 1)
        {
            size /= 1024;
            unit++;
        }

        return $"{size:F1} {units[unit]}";
    }

    private sealed record KnownModel(string Name, string WeightRepoId, string MetadataRepoId, string LocalDirectoryName, string DefaultGgufType);

    private readonly record struct HfRepoFile(string Path, long? Size);
}

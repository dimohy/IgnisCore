using IgnisCore.Model;

namespace IgnisCore.Engine;

/// <summary>
/// Gemma 4 추론 세션. Tokenizer + TransformerEngine + Sampler를 조합하여 텍스트를 생성한다.
/// </summary>
public sealed class InferenceSession : IDisposable
{
    private readonly Tokenizer _tokenizer;
    private readonly TransformerEngine _engine;
    private readonly Sampler _sampler;
    private bool _disposed;

    public TransformerEngine Engine => _engine;
    public Sampler Sampler => _sampler;

    public InferenceSession(Tokenizer tokenizer, TransformerEngine engine, Sampler? sampler = null)
    {
        _tokenizer = tokenizer;
        _engine = engine;
        _sampler = sampler ?? new Sampler();
    }

    /// <summary>
    /// 프롬프트를 입력받아 텍스트를 생성한다.
    /// </summary>
    /// <param name="prompt">입력 프롬프트</param>
    /// <param name="maxNewTokens">생성할 최대 토큰 수</param>
    /// <param name="onToken">토큰이 생성될 때마다 호출되는 콜백 (스트리밍 출력용)</param>
    /// <returns>생성된 전체 텍스트</returns>
    public string Generate(string prompt, int maxNewTokens = 256, Action<string>? onToken = null)
    {
        _engine.Reset();

        int[] promptTokens = _tokenizer.Encode(prompt);
        int vocabSize = _engine.Config.VocabSize;
        float[] logits = new float[vocabSize];
        var generatedTokens = new List<int>();

        // Prefill: 프롬프트 전체를 한 번에 처리
        _engine.Forward(promptTokens, logits);
        int nextToken = _sampler.Temperature <= 0
            ? Sampler.Greedy(logits)
            : _sampler.Sample(logits);

        generatedTokens.Add(nextToken);
        string piece = _tokenizer.IdToToken(nextToken);
        onToken?.Invoke(piece);

        // Decode: 한 토큰씩 자기회귀적으로 생성
        for (int i = 1; i < maxNewTokens; i++)
        {
            if (nextToken == _tokenizer.EosId)
                break;

            _engine.Forward([nextToken], logits);
            nextToken = _sampler.Temperature <= 0
                ? Sampler.Greedy(logits)
                : _sampler.Sample(logits);

            generatedTokens.Add(nextToken);

            if (nextToken == _tokenizer.EosId)
                break;

            piece = _tokenizer.IdToToken(nextToken);
            onToken?.Invoke(piece);
        }

        return _tokenizer.Decode(generatedTokens.ToArray());
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _engine.Dispose();
    }
}

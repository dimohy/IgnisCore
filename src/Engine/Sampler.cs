namespace IgnisCore.Engine;

/// <summary>
/// 토큰 샘플링 (temperature, top-k, top-p). CPU에서 실행한다.
/// Pre-allocates reusable buffers to avoid per-step LOH allocations.
/// </summary>
public sealed class Sampler
{
    private readonly Random _rng;

    // Pre-allocated reusable buffers (lazily sized to vocabSize)
    private float[]? _scaledBuf;
    private (float Prob, int Idx)[]? _sortedBuf;

    public float Temperature { get; set; } = 1.0f;
    public int TopK { get; set; } = 50;
    public float TopP { get; set; } = 0.9f;
    public float RepetitionPenalty { get; set; } = 1.0f;

    public Sampler(int? seed = null)
    {
        _rng = seed.HasValue ? new Random(seed.Value) : Random.Shared;
    }

    /// <summary>
    /// Greedy decoding — logits에서 가장 높은 값의 인덱스를 반환.
    /// </summary>
    public static int Greedy(ReadOnlySpan<float> logits)
    {
        int best = 0;
        float bestVal = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                best = i;
            }
        }
        return best;
    }

    /// <summary>
    /// Temperature + Top-K + Top-P 샘플링.
    /// </summary>
    public int Sample(ReadOnlySpan<float> logits, ReadOnlySpan<int> previousTokens = default)
    {
        if (Temperature <= 0f)
            return Greedy(logits);

        int vocabSize = logits.Length;

        // Reuse pre-allocated buffer to avoid LOH allocation per call
        if (_scaledBuf is null || _scaledBuf.Length < vocabSize)
            _scaledBuf = new float[vocabSize];
        Span<float> scaled = _scaledBuf.AsSpan(0, vocabSize);

        float maxVal = float.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            scaled[i] = logits[i] / Temperature;
            if (scaled[i] > maxVal) maxVal = scaled[i];
        }

        // Repetition penalty: penalize previously generated tokens
        if (RepetitionPenalty != 1.0f && previousTokens.Length > 0)
        {
            foreach (int tokId in previousTokens)
            {
                if (tokId >= 0 && tokId < vocabSize)
                {
                    if (scaled[tokId] > 0)
                        scaled[tokId] /= RepetitionPenalty;
                    else
                        scaled[tokId] *= RepetitionPenalty;
                }
            }
            // Recalculate maxVal after penalty
            maxVal = float.NegativeInfinity;
            for (int i = 0; i < vocabSize; i++)
                if (scaled[i] > maxVal) maxVal = scaled[i];
        }

        // Top-K: 상위 K개만 남기고 나머지 -inf
        if (TopK > 0 && TopK < vocabSize)
        {
            ApplyTopK(scaled, TopK);
        }

        // Softmax
        float sumExp = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            if (scaled[i] > float.NegativeInfinity)
            {
                scaled[i] = MathF.Exp(scaled[i] - maxVal);
                sumExp += scaled[i];
            }
            else
            {
                scaled[i] = 0;
            }
        }

        for (int i = 0; i < vocabSize; i++)
            scaled[i] /= sumExp;

        // Top-P (nucleus sampling)
        if (TopP < 1.0f)
        {
            ApplyTopP(scaled, TopP);
        }

        // Categorical sampling
        float r = (float)_rng.NextDouble();
        float cumSum = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            cumSum += scaled[i];
            if (cumSum >= r) return i;
        }

        return vocabSize - 1;
    }

    private static void ApplyTopK(Span<float> logits, int k)
    {
        // k번째로 큰 값을 찾아 그보다 작은 값을 -inf로 설정
        // 간단한 partial sort 대신 k번째 값 threshold를 선형 탐색
        Span<float> topValues = k <= 512
            ? stackalloc float[k]
            : new float[k];

        topValues.Fill(float.NegativeInfinity);

        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > topValues[k - 1])
            {
                topValues[k - 1] = logits[i];
                // Insertion sort to maintain order
                for (int j = k - 1; j > 0 && topValues[j] > topValues[j - 1]; j--)
                    (topValues[j], topValues[j - 1]) = (topValues[j - 1], topValues[j]);
            }
        }

        float threshold = topValues[k - 1];
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] < threshold)
                logits[i] = float.NegativeInfinity;
        }
    }

    private void ApplyTopP(Span<float> probs, float p)
    {
        // Reuse pre-allocated buffer to avoid LOH allocation per call
        int n = probs.Length;
        if (_sortedBuf is null || _sortedBuf.Length < n)
            _sortedBuf = new (float, int)[n];
        Span<(float Prob, int Idx)> sorted = _sortedBuf.AsSpan(0, n);

        for (int i = 0; i < n; i++)
            sorted[i] = (probs[i], i);

        // 내림차순 정렬
        sorted.Sort((a, b) => b.Prob.CompareTo(a.Prob));

        float cumSum = 0;
        int cutoff = n;
        for (int i = 0; i < n; i++)
        {
            cumSum += sorted[i].Prob;
            if (cumSum >= p)
            {
                cutoff = i + 1;
                break;
            }
        }

        // cutoff 이후 토큰의 확률을 0으로
        for (int i = cutoff; i < n; i++)
            probs[sorted[i].Idx] = 0;

        // 재정규화
        float newSum = 0;
        for (int i = 0; i < n; i++)
            newSum += probs[i];

        if (newSum > 0)
        {
            for (int i = 0; i < n; i++)
                probs[i] /= newSum;
        }
    }
}

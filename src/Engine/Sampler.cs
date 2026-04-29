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
    private (float Logit, int Idx)[]? _topKBuf;

    public float Temperature { get; set; } = 1.0f;
    public int TopK { get; set; } = 50;
    public float TopP { get; set; } = 0.9f;
    public float RepetitionPenalty { get; set; } = 1.0f;
    public float? FinalLogitSoftcapping { get; set; }
    /// <summary>Number of most-recent tokens to apply RepetitionPenalty over. Matches llama.cpp repeat_last_n. 0 = disabled, -1 = all.</summary>
    public int RepetitionPenaltyLastN { get; set; } = 64;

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
        bool applyRepetitionPenalty = RepetitionPenalty != 1.0f && previousTokens.Length > 0 && RepetitionPenaltyLastN != 0;

        if (!applyRepetitionPenalty && TopK > 0 && TopK < vocabSize)
        {
            int candidateCount = SelectTopKCandidates(logits, TopK);
            return SampleFromCandidates(_topKBuf!.AsSpan(0, candidateCount), alreadyScaled: false);
        }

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

        // Repetition penalty: penalize previously generated tokens (sliding window, like llama.cpp repeat_last_n)
        if (applyRepetitionPenalty)
        {
            int windowStart = RepetitionPenaltyLastN > 0 && previousTokens.Length > RepetitionPenaltyLastN
                ? previousTokens.Length - RepetitionPenaltyLastN
                : 0;
            var window = previousTokens[windowStart..];
            foreach (int tokId in window)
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

        // Top-K: default sampling uses a tiny candidate set (40~50).  Once logits
        // and repetition penalty are applied, avoid full-vocab softmax/Top-P and
        // categorical passes over the 262k Gemma vocabulary.
        if (TopK > 0 && TopK < vocabSize)
        {
            int candidateCount = SelectTopKCandidates(scaled, TopK);
            return SampleFromCandidates(_topKBuf!.AsSpan(0, candidateCount), alreadyScaled: true);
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

    private int SelectTopKCandidates(ReadOnlySpan<float> logits, int k)
    {
        if (_topKBuf is null || _topKBuf.Length < k)
            _topKBuf = new (float, int)[k];

        Span<(float Logit, int Idx)> top = _topKBuf.AsSpan(0, k);
        top.Fill((float.NegativeInfinity, -1));

        for (int i = 0; i < logits.Length; i++)
        {
            float value = logits[i];
            if (value > top[k - 1].Logit)
            {
                top[k - 1] = (value, i);
                // Insertion sort to maintain order
                for (int j = k - 1; j > 0 && top[j].Logit > top[j - 1].Logit; j--)
                    (top[j], top[j - 1]) = (top[j - 1], top[j]);
            }
        }

        int count = 0;
        while (count < k && top[count].Idx >= 0)
            count++;

        return count;
    }

    private int SampleFromCandidates(Span<(float Logit, int Idx)> candidates, bool alreadyScaled)
    {
        if (candidates.Length is 0)
            return 0;

        float maxVal = float.NegativeInfinity;
        float sumExp = 0;
        for (int i = 0; i < candidates.Length; i++)
        {
            float scaledLogit = alreadyScaled
                ? candidates[i].Logit
                : ApplyFinalSoftcap(candidates[i].Logit) / Temperature;
            candidates[i] = (scaledLogit, candidates[i].Idx);
            if (scaledLogit > maxVal)
                maxVal = scaledLogit;
        }

        for (int i = 0; i < candidates.Length; i++)
        {
            float prob = MathF.Exp(candidates[i].Logit - maxVal);
            candidates[i] = (prob, candidates[i].Idx);
            sumExp += prob;
        }

        for (int i = 0; i < candidates.Length; i++)
            candidates[i] = (candidates[i].Logit / sumExp, candidates[i].Idx);

        int cutoff = candidates.Length;
        if (TopP < 1.0f)
        {
            float cumSum = 0;
            for (int i = 0; i < candidates.Length; i++)
            {
                cumSum += candidates[i].Logit;
                if (cumSum >= TopP)
                {
                    cutoff = i + 1;
                    break;
                }
            }

            float newSum = 0;
            for (int i = 0; i < cutoff; i++)
                newSum += candidates[i].Logit;

            if (newSum > 0)
            {
                for (int i = 0; i < cutoff; i++)
                    candidates[i] = (candidates[i].Logit / newSum, candidates[i].Idx);
            }
        }

        float r = (float)_rng.NextDouble();
        float sampleSum = 0;
        for (int i = 0; i < cutoff; i++)
        {
            sampleSum += candidates[i].Logit;
            if (sampleSum >= r)
                return candidates[i].Idx;
        }

        return candidates[cutoff - 1].Idx;
    }

    private float ApplyFinalSoftcap(float logit)
    {
        if (FinalLogitSoftcapping is float cap && cap > 0)
            return cap * MathF.Tanh(logit / cap);
        return logit;
    }

    private void ApplyTopP(Span<float> probs, float p)
    {
        // Reuse pre-allocated buffer to avoid LOH allocation per call
        int n = probs.Length;
        if (_sortedBuf is null || _sortedBuf.Length < n)
            _sortedBuf = new (float, int)[n];

        int activeCount = 0;
        for (int i = 0; i < n; i++)
        {
            float prob = probs[i];
            if (prob > 0.0f)
                _sortedBuf[activeCount++] = (prob, i);
        }

        if (activeCount is 0)
            return;

        Span<(float Prob, int Idx)> sorted = _sortedBuf.AsSpan(0, activeCount);

        // 내림차순 정렬
        sorted.Sort((a, b) => b.Prob.CompareTo(a.Prob));

        float cumSum = 0;
        int cutoff = activeCount;
        for (int i = 0; i < activeCount; i++)
        {
            cumSum += sorted[i].Prob;
            if (cumSum >= p)
            {
                cutoff = i + 1;
                break;
            }
        }

        // cutoff 이후 토큰의 확률을 0으로
        for (int i = cutoff; i < activeCount; i++)
            probs[sorted[i].Idx] = 0;

        // 재정규화
        float newSum = 0;
        for (int i = 0; i < cutoff; i++)
            newSum += probs[sorted[i].Idx];

        if (newSum > 0)
        {
            for (int i = 0; i < cutoff; i++)
                probs[sorted[i].Idx] /= newSum;
        }
    }
}

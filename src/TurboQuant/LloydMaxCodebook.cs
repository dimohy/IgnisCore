namespace IgnisCore.TurboQuant;

/// <summary>
/// Pre-computed Lloyd-Max optimal scalar quantizer codebooks for N(0,1).
/// Centroids minimize MSE for the standard normal distribution.
/// Scale by 1/sqrt(d) for vectors on unit sphere in d dimensions.
/// </summary>
public static class LloydMaxCodebook
{
    // Centroids for N(0,1), sorted ascending. Symmetric around 0.
    // Computed via iterative Lloyd-Max algorithm with scipy.integrate.

    /// <summary>b=1, 2 levels. MSE/dim = 0.3634</summary>
    public static ReadOnlySpan<float> Centroids1Bit =>
    [
        -0.7978845608f, 0.7978845608f,
    ];

    /// <summary>b=2, 4 levels. MSE/dim = 0.1175</summary>
    public static ReadOnlySpan<float> Centroids2Bit =>
    [
        -1.5104176085f, -0.4527800346f, 0.4527800346f, 1.5104176085f,
    ];

    /// <summary>b=3, 8 levels. MSE/dim = 0.0345</summary>
    public static ReadOnlySpan<float> Centroids3Bit =>
    [
        -2.1519457045f, -1.3439092785f, -0.7560052812f, -0.2450941789f,
         0.2450941789f,  0.7560052812f,  1.3439092785f,  2.1519457045f,
    ];

    /// <summary>b=4, 16 levels. MSE/dim = 0.0095</summary>
    public static ReadOnlySpan<float> Centroids4Bit =>
    [
        -2.7325895710f, -2.0690172265f, -1.6180463860f, -1.2562311973f,
        -0.9423404565f, -0.6567591185f, -0.3880482995f, -0.1283950298f,
         0.1283950298f,  0.3880482995f,  0.6567591185f,  0.9423404565f,
         1.2562311973f,  1.6180463860f,  2.0690172265f,  2.7325895710f,
    ];

    // Decision boundaries (midpoints between consecutive centroids).
    // Used for fast nearest-centroid lookup.

    /// <summary>b=1 boundaries (1 value)</summary>
    public static ReadOnlySpan<float> Boundaries1Bit => [0.0f];

    /// <summary>b=2 boundaries (3 values)</summary>
    public static ReadOnlySpan<float> Boundaries2Bit =>
    [
        -0.9815988216f, 0.0f, 0.9815988216f,
    ];

    /// <summary>b=3 boundaries (7 values)</summary>
    public static ReadOnlySpan<float> Boundaries3Bit =>
    [
        -1.7479274915f, -1.0499572799f, -0.5005497301f, 0.0f,
         0.5005497301f,  1.0499572799f,  1.7479274915f,
    ];

    /// <summary>b=4 boundaries (15 values)</summary>
    public static ReadOnlySpan<float> Boundaries4Bit =>
    [
        -2.4008033987f, -1.8435318062f, -1.4371387917f, -1.0992858269f,
        -0.7995497875f, -0.5224037090f, -0.2582216647f,  0.0f,
         0.2582216647f,  0.5224037090f,  0.7995497875f,  1.0992858269f,
         1.4371387917f,  1.8435318062f,  2.4008033987f,
    ];

    /// <summary>b=5, 32 levels. MSE/dim = 0.0024</summary>
    public static ReadOnlySpan<float> Centroids5Bit =>
    [
        -3.2551561753f, -2.6847945012f, -2.3109558233f, -2.0216766387f,
        -1.7800742956f, -1.5691105792f, -1.3794052927f, -1.2051861242f,
        -1.0426087165f, -0.8889520420f, -0.7421912350f, -0.6007521779f,
        -0.4633610801f, -0.3289468382f, -0.1965740046f, -0.0653938739f,
         0.0653938739f,  0.1965740046f,  0.3289468382f,  0.4633610801f,
         0.6007521779f,  0.7421912350f,  0.8889520420f,  1.0426087165f,
         1.2051861242f,  1.3794052927f,  1.5691105792f,  1.7800742956f,
         2.0216766387f,  2.3109558233f,  2.6847945012f,  3.2551561753f,
    ];

    /// <summary>b=5 boundaries (31 values)</summary>
    public static ReadOnlySpan<float> Boundaries5Bit =>
    [
        -2.9699208360f, -2.4978151169f, -2.1662528415f, -1.9008103411f,
        -1.6745269926f, -1.4741934998f, -1.2922335445f, -1.1238387285f,
        -0.9657262852f, -0.8155231782f, -0.6714298086f, -0.5320220983f,
        -0.3961274603f, -0.2627424657f, -0.1309748737f,  0.0000000000f,
         0.1309748737f,  0.2627424657f,  0.3961274603f,  0.5320220983f,
         0.6714298086f,  0.8155231782f,  0.9657262852f,  1.1238387285f,
         1.2922335445f,  1.4741934998f,  1.6745269926f,  1.9008103411f,
         2.1662528415f,  2.4978151169f,  2.9699208360f,
    ];

    /// <summary>b=6, 64 levels. MSE/dim = 0.0006</summary>
    public static ReadOnlySpan<float> Centroids6Bit =>
    [
        -3.6011878104f, -3.0803111128f, -2.7452608685f, -2.4907864156f,
        -2.2823422372f, -2.1040516887f, -1.9472385472f, -1.8066195613f,
        -1.6787272630f, -1.5611560108f, -1.4521630237f, -1.3504405247f,
        -1.2549776206f, -1.1649724705f, -1.0797741992f, -0.9988432038f,
        -0.9217232758f, -0.8480215595f, -0.7773938576f, -0.7095336764f,
        -0.6441639408f, -0.5810306548f, -0.5198979982f, -0.4605445027f,
        -0.4027600442f, -0.3463434604f, -0.2911006474f, -0.2368430263f,
        -0.1833862938f, -0.1305493878f, -0.0781536159f, -0.0260219000f,
         0.0260219000f,  0.0781536159f,  0.1305493878f,  0.1833862938f,
         0.2368430263f,  0.2911006474f,  0.3463434604f,  0.4027600442f,
         0.4605445027f,  0.5198979982f,  0.5810306548f,  0.6441639408f,
         0.7095336764f,  0.7773938576f,  0.8480215595f,  0.9217232758f,
         0.9988432038f,  1.0797741992f,  1.1649724705f,  1.2549776206f,
         1.3504405247f,  1.4521630237f,  1.5611560108f,  1.6787272630f,
         1.8066195613f,  1.9472385472f,  2.1040516887f,  2.2823422372f,
         2.4907864156f,  2.7452608685f,  3.0803111128f,  3.6011878104f,
    ];

    /// <summary>b=6 boundaries (63 values)</summary>
    public static ReadOnlySpan<float> Boundaries6Bit =>
    [
        -3.3404015479f, -2.9124034925f, -2.6176158473f, -2.3861366693f,
        -2.1927535313f, -2.0251893800f, -1.8764641505f, -1.7422022913f,
        -1.6194671238f, -1.5061843461f, -1.4008286036f, -1.3022404891f,
        -1.2095135610f, -1.1219213800f, -1.0388686174f, -0.9598572686f,
        -0.8844626927f, -0.8123162461f, -0.7430924579f, -0.6764994120f,
        -0.6122714361f, -0.5501634818f, -0.4899467627f, -0.4314053397f,
        -0.3743334276f, -0.3185332527f, -0.2638133355f, -0.2099870996f,
        -0.1568717296f, -0.1042872187f, -0.0520555538f,  0.0000000000f,
         0.0520555538f,  0.1042872187f,  0.1568717296f,  0.2099870996f,
         0.2638133355f,  0.3185332527f,  0.3743334276f,  0.4314053397f,
         0.4899467627f,  0.5501634818f,  0.6122714361f,  0.6764994120f,
         0.7430924579f,  0.8123162461f,  0.8844626927f,  0.9598572686f,
         1.0388686174f,  1.1219213800f,  1.2095135610f,  1.3022404891f,
         1.4008286036f,  1.5061843461f,  1.6194671238f,  1.7422022913f,
         1.8764641505f,  2.0251893800f,  2.1927535313f,  2.3861366693f,
         2.6176158473f,  2.9124034925f,  3.3404015479f,
    ];

    /// <summary>
    /// Get centroids for the given bit-width (1-4), stored for N(0,1).
    /// Multiply each centroid by 1/sqrt(d) for use with d-dimensional unit vectors.
    /// </summary>
    public static ReadOnlySpan<float> GetCentroids(int bitWidth) => bitWidth switch
    {
        1 => Centroids1Bit,
        2 => Centroids2Bit,
        3 => Centroids3Bit,
        4 => Centroids4Bit,
        5 => Centroids5Bit,
        6 => Centroids6Bit,
        _ => throw new ArgumentOutOfRangeException(nameof(bitWidth), "Supported: 1-6"),
    };

    /// <summary>
    /// Get decision boundaries for the given bit-width (1-4), stored for N(0,1).
    /// </summary>
    public static ReadOnlySpan<float> GetBoundaries(int bitWidth) => bitWidth switch
    {
        1 => Boundaries1Bit,
        2 => Boundaries2Bit,
        3 => Boundaries3Bit,
        4 => Boundaries4Bit,
        5 => Boundaries5Bit,
        6 => Boundaries6Bit,
        _ => throw new ArgumentOutOfRangeException(nameof(bitWidth), "Supported: 1-6"),
    };

    /// <summary>
    /// Find the nearest centroid index for a scalar value using binary search on boundaries.
    /// </summary>
    public static int QuantizeScalar(float value, ReadOnlySpan<float> boundaries)
    {
        int idx = 0;
        for (int i = 0; i < boundaries.Length; i++)
        {
            if (value > boundaries[i])
                idx = i + 1;
            else
                break;
        }
        return idx;
    }

    /// <summary>
    /// Fill a float array with centroids scaled by 1/sqrt(dim) for GPU upload.
    /// </summary>
    public static float[] GetScaledCentroids(int bitWidth, int dim)
    {
        var raw = GetCentroids(bitWidth);
        float scale = 1.0f / MathF.Sqrt(dim);
        var scaled = new float[raw.Length];
        for (int i = 0; i < raw.Length; i++)
            scaled[i] = raw[i] * scale;
        return scaled;
    }

    /// <summary>
    /// Fill a float array with boundaries scaled by 1/sqrt(dim) for GPU upload.
    /// </summary>
    public static float[] GetScaledBoundaries(int bitWidth, int dim)
    {
        var raw = GetBoundaries(bitWidth);
        float scale = 1.0f / MathF.Sqrt(dim);
        var scaled = new float[raw.Length];
        for (int i = 0; i < raw.Length; i++)
            scaled[i] = raw[i] * scale;
        return scaled;
    }
}

namespace IgnisCore.Gpu;

/// <summary>
/// GPU 연산 검증을 위한 CPU 참조 구현.
/// </summary>
public static class CpuReference
{
    public static void GeLU(ReadOnlySpan<float> input, Span<float> output)
    {
        for (int i = 0; i < input.Length; i++)
        {
            float x = input[i];
            float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
            output[i] = 0.5f * x * (1.0f + MathF.Tanh(inner));
        }
    }

    public static void SiLU(ReadOnlySpan<float> input, Span<float> output)
    {
        for (int i = 0; i < input.Length; i++)
        {
            float x = input[i];
            output[i] = x / (1.0f + MathF.Exp(-x));
        }
    }

    public static void ResidualAdd(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c)
    {
        for (int i = 0; i < a.Length; i++)
            c[i] = a[i] + b[i];
    }

    public static void Gemm(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c,
        int M, int N, int K)
    {
        for (int i = 0; i < M; i++)
        {
            for (int j = 0; j < N; j++)
            {
                float sum = 0;
                for (int k = 0; k < K; k++)
                    sum += a[i * K + k] * b[k * N + j];
                c[i * N + j] = sum;
            }
        }
    }

    public static void RmsNorm(ReadOnlySpan<float> input, ReadOnlySpan<float> weight,
        Span<float> output, int rows, int dim, float eps)
    {
        for (int r = 0; r < rows; r++)
        {
            float sumSq = 0;
            for (int i = 0; i < dim; i++)
            {
                float v = input[r * dim + i];
                sumSq += v * v;
            }
            float rms = MathF.Sqrt(sumSq / dim + eps);
            for (int i = 0; i < dim; i++)
                output[r * dim + i] = (input[r * dim + i] / rms) * weight[i];
        }
    }

    public static void Softmax(ReadOnlySpan<float> input, Span<float> output, int rows, int dim)
    {
        for (int r = 0; r < rows; r++)
        {
            float maxVal = float.NegativeInfinity;
            for (int i = 0; i < dim; i++)
                maxVal = MathF.Max(maxVal, input[r * dim + i]);

            float sum = 0;
            for (int i = 0; i < dim; i++)
            {
                output[r * dim + i] = MathF.Exp(input[r * dim + i] - maxVal);
                sum += output[r * dim + i];
            }

            for (int i = 0; i < dim; i++)
                output[r * dim + i] /= sum;
        }
    }

    public static void RoPE(ReadOnlySpan<float> input, Span<float> output,
        int numHeads, int seqLen, int headDim, int ropeDim, float theta, int posOffset)
    {
        // 비 RoPE 차원을 먼저 복사
        input.CopyTo(output);

        for (int h = 0; h < numHeads; h++)
        {
            for (int p = 0; p < seqLen; p++)
            {
                int baseOffset = (h * seqLen + p) * headDim;
                for (int d = 0; d < ropeDim; d += 2)
                {
                    float freq = 1.0f / MathF.Pow(theta, (float)d / ropeDim);
                    float angle = (p + posOffset) * freq;
                    float cosVal = MathF.Cos(angle);
                    float sinVal = MathF.Sin(angle);

                    float x0 = input[baseOffset + d];
                    float x1 = input[baseOffset + d + 1];
                    output[baseOffset + d] = x0 * cosVal - x1 * sinVal;
                    output[baseOffset + d + 1] = x0 * sinVal + x1 * cosVal;
                }
            }
        }
    }

    /// <summary>
    /// GPTQ INT8 dequantization GEMM 참조 구현.
    /// C[m,n] = sum_k( A[m,k] * dequant(qweight, scales, qzeros, g_idx, k, n) )
    /// qweight: [K/4, N] — packed 4×int8 along K dimension
    /// scales:  [num_groups, N] — float32
    /// qzeros:  [num_groups, N/4] — packed 4×int8 along N dimension
    /// g_idx:   [K] — int32
    /// </summary>
    public static void GemmGptq(ReadOnlySpan<float> a, ReadOnlySpan<int> qweight,
        ReadOnlySpan<float> scales, ReadOnlySpan<int> qzeros, ReadOnlySpan<int> gIdx,
        Span<float> c, int M, int N, int K)
    {
        int Ndiv4 = N / 4;

        for (int m = 0; m < M; m++)
        {
            for (int n = 0; n < N; n++)
            {
                float sum = 0;

                // qzeros: packed along N — qzeros[group, n/4], extract byte at (n%4)
                int zeroCol = n >> 2;
                int zeroSub = n & 3;

                for (int k = 0; k < K; k++)
                {
                    // Unpack int8 from packed int32 (along K)
                    int packedRow = k >> 2;
                    int subIdx = k & 3;
                    int packedVal = qweight[packedRow * N + n];
                    int qVal = (packedVal >> (8 * subIdx)) & 0xFF;

                    // Get group, unpack zero point (along N)
                    int group = gIdx[k];
                    int zeroPacked = qzeros[group * Ndiv4 + zeroCol];
                    int zeroVal = (zeroPacked >> (8 * zeroSub)) & 0xFF;

                    float scale = scales[group * N + n];
                    float w = scale * (qVal - zeroVal);

                    sum += a[m * K + k] * w;
                }
                c[m * N + n] = sum;
            }
        }
    }
}

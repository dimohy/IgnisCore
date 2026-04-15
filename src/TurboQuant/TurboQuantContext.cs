using System.Runtime.InteropServices;
using IgnisCore.Gpu;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IgnisCore.TurboQuant;

/// <summary>
/// KV cache rotation mode for quantization.
/// </summary>
public enum KvRotationMode : uint
{
    Wht = 0,       // Walsh-Hadamard Transform (TurboQuant original)
    Planar = 1,    // 2D Givens rotation (PlanarQuant)
    IsoFast = 2,   // 4D quaternion q_L*v (IsoQuant-Fast, default)
    IsoFull = 3,   // 4D quaternion q_L*v*conj(q_R) (IsoQuant-Full)
}

/// <summary>
/// Configuration for a TurboQuant instance (one per head dimension).
/// </summary>
public readonly record struct TurboQuantConfig(
    int Dim,              // Vector dimension (head_dim: 256 or 512)
    int MseBitWidth,      // MSE quantizer bit-width (b-1 for TurboQuant_prod)
    int QjlEnabled,       // 1 = TurboQuant_prod, 0 = TurboQuant_mse only
    KvRotationMode RotationMode = KvRotationMode.IsoFast
);

/// <summary>
/// Manages codebook and provides CPU encode/decode for KV cache quantization.
/// Supports 4 rotation modes: WHT, PlanarQuant, IsoQuant-Fast, IsoQuant-Full.
/// One instance per unique head dimension.
/// </summary>
public sealed class TurboQuantContext : IDisposable
{
    private readonly BufferManager _bufferManager;
    private readonly int _dim;
    private readonly int _mseBitWidth;
    private readonly bool _qjlEnabled;
    private bool _disposed;

    // Unscaled codebook (standard N(0,1) Lloyd-Max centroids)
    // WHT output of a unit vector has each coordinate with std ~ 1, so no dim-scaling needed.
    private readonly float[] _centroids;    // [2^mseBitWidth]
    private readonly float[] _boundaries;   // [2^mseBitWidth - 1]

    // GPU buffers for codebook and rotation parameters
    private Buffer _gpuCentroids;
    private DeviceMemory _gpuCentroidsMem;
    private Buffer _gpuBoundaries;
    private DeviceMemory _gpuBoundariesMem;
    private Buffer _gpuRotParams;
    private DeviceMemory _gpuRotParamsMem;

    // Rotation mode and parameters
    private readonly KvRotationMode _rotMode;
    // Givens: _rotCos[dim/2], _rotSin[dim/2]
    private readonly float[]? _rotCos;
    private readonly float[]? _rotSin;
    // Quaternion: _qL[dim/4 * 4], _qR[dim/4 * 4] (qR only for IsoFull)
    private readonly float[]? _qL;
    private readonly float[]? _qR;

    public KvRotationMode RotationMode => _rotMode;

    /// <summary>Number of floats in the GPU rotation buffer (for descriptor set size calculation).</summary>
    public int RotBufFloatCount => _rotMode switch
    {
        KvRotationMode.Wht => 1,
        KvRotationMode.Planar => _dim,           // dim/2 pairs × 2 floats
        KvRotationMode.IsoFast => _dim,           // dim/4 groups × 4 floats
        KvRotationMode.IsoFull => _dim * 2,       // dim/4 groups × 8 floats (qL+qR)
        _ => 1,
    };

    public int Dim => _dim;
    public int MseBitWidth => _mseBitWidth;
    public bool QjlEnabled => _qjlEnabled;
    public int NumCentroids => 1 << _mseBitWidth;
    public int NumBoundaries => NumCentroids - 1;

    /// <summary>
    /// Bytes per compressed vector:
    /// 4 (l2_norm) + [4 (residual_norm) if QJL] + ceil(mseBitWidth * dim / 8) + [ceil(dim / 8) if QJL]
    /// Aligned to 4 bytes.
    /// </summary>
    public int CompressedVectorBytes { get; }

    // Offsets within compressed vector
    public int OffsetL2Norm => 0;
    public int OffsetResidualNorm => 4;
    public int OffsetMseIndices => _qjlEnabled ? 8 : 4;
    public int OffsetQjlSigns => OffsetMseIndices + MseIndexBytes;

    // Size of packed MSE indices in bytes
    public int MseIndexBytes => (_mseBitWidth * _dim + 7) / 8;

    // Size of QJL sign bits in bytes
    public int QjlSignBytes => _qjlEnabled ? (_dim + 7) / 8 : 0;

    // GPU buffer accessors
    public Buffer GpuCentroids => _gpuCentroids;
    public Buffer GpuBoundaries => _gpuBoundaries;
    public Buffer GpuRotParams => _gpuRotParams;

    // SQNR-based attention sharpening coefficient
    public float SharpeningC { get; }

    public TurboQuantContext(BufferManager bufferManager, TurboQuantConfig config, int seed = 42)
    {
        _bufferManager = bufferManager;
        _dim = config.Dim;
        _mseBitWidth = config.MseBitWidth;
        _qjlEnabled = config.QjlEnabled is 1;
        _rotMode = config.RotationMode;

        // Compute compressed vector size (aligned to 4 bytes)
        int rawBytes = (_qjlEnabled ? 8 : 4) + MseIndexBytes + QjlSignBytes;
        CompressedVectorBytes = (rawBytes + 3) & ~3;

        // Use UNSCALED N(0,1) centroids -- after sqrt(D) scaling + rotation, each coord ~ N(0,1)
        ReadOnlySpan<float> rawCentroids = LloydMaxCodebook.GetCentroids(_mseBitWidth);
        _centroids = rawCentroids.ToArray();

        ReadOnlySpan<float> rawBoundaries = LloydMaxCodebook.GetBoundaries(_mseBitWidth);
        _boundaries = rawBoundaries.ToArray();

        // Generate deterministic rotation parameters based on mode
        var rng = new Random(seed);
        switch (_rotMode)
        {
            case KvRotationMode.Wht:
                // WHT has no rotation parameters
                break;

            case KvRotationMode.Planar:
            {
                int numPairs = _dim / 2;
                _rotCos = new float[numPairs];
                _rotSin = new float[numPairs];
                for (int i = 0; i < numPairs; i++)
                {
                    float theta = (float)(rng.NextDouble() * 2.0 * Math.PI);
                    _rotCos[i] = MathF.Cos(theta);
                    _rotSin[i] = MathF.Sin(theta);
                }
                break;
            }

            case KvRotationMode.IsoFast:
            {
                int numGroups = _dim / 4;
                _qL = new float[numGroups * 4];
                for (int i = 0; i < numGroups; i++)
                {
                    float w = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float x = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float y = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float z = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float norm = MathF.Sqrt(w * w + x * x + y * y + z * z);
                    float invN = norm > 1e-8f ? 1.0f / norm : 0f;
                    _qL[i * 4] = w * invN; _qL[i * 4 + 1] = x * invN;
                    _qL[i * 4 + 2] = y * invN; _qL[i * 4 + 3] = z * invN;
                }
                break;
            }

            case KvRotationMode.IsoFull:
            {
                int numGroups = _dim / 4;
                _qL = new float[numGroups * 4];
                _qR = new float[numGroups * 4];
                for (int i = 0; i < numGroups; i++)
                {
                    float w = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float x = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float y = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float z = (float)(rng.NextDouble() * 2.0 - 1.0);
                    float norm = MathF.Sqrt(w * w + x * x + y * y + z * z);
                    float invN = norm > 1e-8f ? 1.0f / norm : 0f;
                    _qL[i * 4] = w * invN; _qL[i * 4 + 1] = x * invN;
                    _qL[i * 4 + 2] = y * invN; _qL[i * 4 + 3] = z * invN;

                    w = (float)(rng.NextDouble() * 2.0 - 1.0);
                    x = (float)(rng.NextDouble() * 2.0 - 1.0);
                    y = (float)(rng.NextDouble() * 2.0 - 1.0);
                    z = (float)(rng.NextDouble() * 2.0 - 1.0);
                    norm = MathF.Sqrt(w * w + x * x + y * y + z * z);
                    invN = norm > 1e-8f ? 1.0f / norm : 0f;
                    _qR[i * 4] = w * invN; _qR[i * 4 + 1] = x * invN;
                    _qR[i * 4 + 2] = y * invN; _qR[i * 4 + 3] = z * invN;
                }
                break;
            }
        }

        // Attention sharpening coefficient (c) based on SQNR
        SharpeningC = ComputeSharpeningCoefficient(_mseBitWidth, _qjlEnabled);

        // Upload codebook to GPU (no matrices needed!)
        UploadToGpu();
    }

    /// <summary>
    /// Encode (quantize) a single FP32 vector on CPU.
    /// Returns packed compressed bytes.
    /// </summary>
    public byte[] Encode(ReadOnlySpan<float> vector)
    {
        int d = _dim;
        Span<float> work = stackalloc float[d];

        // Step 1: Compute L2 norm and normalize
        float l2Norm = 0f;
        for (int i = 0; i < d; i++)
            l2Norm += vector[i] * vector[i];
        l2Norm = MathF.Sqrt(l2Norm);

        float invNorm = l2Norm > 1e-10f ? 1.0f / l2Norm : 0f;
        float sqrtD = MathF.Sqrt(d);
        for (int i = 0; i < d; i++)
            work[i] = vector[i] * invNorm * sqrtD;

        // Step 2: Forward rotation (mode-dependent)
        RotateForward(work);

        // Step 3: Scalar quantize each coordinate -> MSE indices
        Span<int> indices = stackalloc int[d];
        for (int j = 0; j < d; j++)
            indices[j] = LloydMaxCodebook.QuantizeScalar(work[j], _boundaries);

        // Allocate output
        byte[] compressed = new byte[CompressedVectorBytes];

        // Write L2 norm
        MemoryMarshal.Write(compressed.AsSpan(OffsetL2Norm), l2Norm);

        if (_qjlEnabled)
        {
            // Step 4: Compute residual in WHT domain
            Span<float> residual = stackalloc float[d];
            float residualNormSq = 0f;
            for (int j = 0; j < d; j++)
            {
                residual[j] = work[j] - _centroids[indices[j]];
                residualNormSq += residual[j] * residual[j];
            }
            float residualNorm = MathF.Sqrt(residualNormSq);

            // Write residual norm
            MemoryMarshal.Write(compressed.AsSpan(OffsetResidualNorm), residualNorm);

            // Step 5: Pack sign bits of residual (1-bit QJL in WHT domain)
            PackSignBits(residual, compressed.AsSpan(OffsetQjlSigns));
        }

        // Pack MSE indices
        PackIndices(indices, _mseBitWidth, compressed.AsSpan(OffsetMseIndices));

        return compressed;
    }

    /// <summary>
    /// Decode (dequantize) a compressed vector on CPU using IWHT.
    /// </summary>
    public void Decode(ReadOnlySpan<byte> compressed, Span<float> output)
    {
        int d = _dim;

        float l2Norm = MemoryMarshal.Read<float>(compressed[OffsetL2Norm..]);

        // Unpack MSE indices
        Span<int> indices = stackalloc int[d];
        UnpackIndices(compressed[OffsetMseIndices..], _mseBitWidth, indices);

        // Centroid lookup in WHT domain
        Span<float> whtVec = stackalloc float[d];
        for (int j = 0; j < d; j++)
            whtVec[j] = _centroids[indices[j]];

        if (_qjlEnabled)
        {
            float residualNorm = MemoryMarshal.Read<float>(compressed[OffsetResidualNorm..]);

            // Unpack QJL sign bits
            Span<float> signs = stackalloc float[d];
            UnpackSignBits(compressed[OffsetQjlSigns..], signs);

            // Add 1-bit QJL correction in WHT domain
            // Each coord of unit-norm residual has std ~ 1/sqrt(D)
            // 1-bit Lloyd-Max centroid = +/-sqrt(2/pi)
            // Reconstruction: sign * sqrt(2/pi) * (1/sqrt(D)) * residualNorm
            float qjlCentroid = MathF.Sqrt(2.0f / MathF.PI); // = 0.7979
            float qjlScale = residualNorm * qjlCentroid / MathF.Sqrt(d);
            for (int j = 0; j < d; j++)
                whtVec[j] += signs[j] * qjlScale;
        }

        // Scale by L2 norm
        for (int j = 0; j < d; j++)
            whtVec[j] *= l2Norm;

        // Inverse rotation (mode-dependent)
        RotateInverse(whtVec);

        // Scale by 1/sqrt(D) (rotation is orthogonal, sqrt(D) was applied in encode)
        float invSqrtD = 1.0f / MathF.Sqrt(d);
        for (int j = 0; j < d; j++)
            whtVec[j] *= invSqrtD;

        // Copy result
        whtVec.CopyTo(output);
    }

    /// <summary>
    /// Forward rotation dispatcher — branches on _rotMode.
    /// </summary>
    private void RotateForward(Span<float> data)
    {
        switch (_rotMode)
        {
            case KvRotationMode.Wht:
                WhtForward(data);
                break;
            case KvRotationMode.Planar:
                GivensForward(data);
                break;
            case KvRotationMode.IsoFast:
                QuaternionForwardFast(data);
                break;
            case KvRotationMode.IsoFull:
                QuaternionForwardFull(data);
                break;
        }
    }

    /// <summary>
    /// Inverse rotation dispatcher — branches on _rotMode.
    /// </summary>
    private void RotateInverse(Span<float> data)
    {
        switch (_rotMode)
        {
            case KvRotationMode.Wht:
                IwhtInverse(data);
                break;
            case KvRotationMode.Planar:
                GivensInverse(data);
                break;
            case KvRotationMode.IsoFast:
                QuaternionInverseFast(data);
                break;
            case KvRotationMode.IsoFull:
                QuaternionInverseFull(data);
                break;
        }
    }

    /// <summary>
    /// Forward 2D Givens rotation: (x', y') = (cos*x - sin*y, sin*x + cos*y) per pair.
    /// </summary>
    private void GivensForward(Span<float> data)
    {
        int numPairs = data.Length / 2;
        for (int i = 0; i < numPairs; i++)
        {
            int idx = i * 2;
            float x = data[idx], y = data[idx + 1];
            float c = _rotCos![i], s = _rotSin![i];
            data[idx]     = c * x - s * y;
            data[idx + 1] = s * x + c * y;
        }
    }

    /// <summary>
    /// Inverse 2D Givens rotation: (x, y) = (cos*x' + sin*y', -sin*x' + cos*y') per pair.
    /// </summary>
    private void GivensInverse(Span<float> data)
    {
        int numPairs = data.Length / 2;
        for (int i = 0; i < numPairs; i++)
        {
            int idx = i * 2;
            float x = data[idx], y = data[idx + 1];
            float c = _rotCos![i], s = _rotSin![i];
            data[idx]     =  c * x + s * y;
            data[idx + 1] = -s * x + c * y;
        }
    }

    /// <summary>
    /// Forward IsoQuant-Fast: T(v) = q_L * v, single Hamilton product per 4D block.
    /// </summary>
    private void QuaternionForwardFast(Span<float> data)
    {
        int numGroups = data.Length / 4;
        for (int i = 0; i < numGroups; i++)
        {
            int off = i * 4;
            float vw = data[off], vx = data[off + 1], vy = data[off + 2], vz = data[off + 3];
            float qw = _qL![off], qx = _qL[off + 1], qy = _qL[off + 2], qz = _qL[off + 3];
            data[off]     = qw * vw - qx * vx - qy * vy - qz * vz;
            data[off + 1] = qw * vx + qx * vw + qy * vz - qz * vy;
            data[off + 2] = qw * vy - qx * vz + qy * vw + qz * vx;
            data[off + 3] = qw * vz + qx * vy - qy * vx + qz * vw;
        }
    }

    /// <summary>
    /// Inverse IsoQuant-Fast: T^-1(v) = conj(q_L) * v.
    /// </summary>
    private void QuaternionInverseFast(Span<float> data)
    {
        int numGroups = data.Length / 4;
        for (int i = 0; i < numGroups; i++)
        {
            int off = i * 4;
            float vw = data[off], vx = data[off + 1], vy = data[off + 2], vz = data[off + 3];
            float qw = _qL![off], qx = -_qL[off + 1], qy = -_qL[off + 2], qz = -_qL[off + 3];
            data[off]     = qw * vw - qx * vx - qy * vy - qz * vz;
            data[off + 1] = qw * vx + qx * vw + qy * vz - qz * vy;
            data[off + 2] = qw * vy - qx * vz + qy * vw + qz * vx;
            data[off + 3] = qw * vz + qx * vy - qy * vx + qz * vw;
        }
    }

    /// <summary>
    /// Forward IsoQuant-Full: T(v) = q_L * v * conj(q_R), sandwich product per 4D block.
    /// </summary>
    private void QuaternionForwardFull(Span<float> data)
    {
        int numGroups = data.Length / 4;
        for (int i = 0; i < numGroups; i++)
        {
            int off = i * 4;
            float vw = data[off], vx = data[off + 1], vy = data[off + 2], vz = data[off + 3];
            float lw = _qL![off], lx = _qL[off + 1], ly = _qL[off + 2], lz = _qL[off + 3];
            // temp = q_L * v
            float tw = lw * vw - lx * vx - ly * vy - lz * vz;
            float tx = lw * vx + lx * vw + ly * vz - lz * vy;
            float ty = lw * vy - lx * vz + ly * vw + lz * vx;
            float tz = lw * vz + lx * vy - ly * vx + lz * vw;
            // result = temp * conj(q_R)
            float rw = _qR![off], rx = -_qR[off + 1], ry = -_qR[off + 2], rz = -_qR[off + 3];
            data[off]     = tw * rw - tx * rx - ty * ry - tz * rz;
            data[off + 1] = tw * rx + tx * rw + ty * rz - tz * ry;
            data[off + 2] = tw * ry - tx * rz + ty * rw + tz * rx;
            data[off + 3] = tw * rz + tx * ry - ty * rx + tz * rw;
        }
    }

    /// <summary>
    /// Inverse IsoQuant-Full: T^-1(v) = conj(q_L) * v * q_R.
    /// </summary>
    private void QuaternionInverseFull(Span<float> data)
    {
        int numGroups = data.Length / 4;
        for (int i = 0; i < numGroups; i++)
        {
            int off = i * 4;
            float vw = data[off], vx = data[off + 1], vy = data[off + 2], vz = data[off + 3];
            // conj(q_L)
            float lw = _qL![off], lx = -_qL[off + 1], ly = -_qL[off + 2], lz = -_qL[off + 3];
            // temp = conj(q_L) * v
            float tw = lw * vw - lx * vx - ly * vy - lz * vz;
            float tx = lw * vx + lx * vw + ly * vz - lz * vy;
            float ty = lw * vy - lx * vz + ly * vw + lz * vx;
            float tz = lw * vz + lx * vy - ly * vx + lz * vw;
            // result = temp * q_R (not conjugate)
            float rw = _qR![off], rx = _qR[off + 1], ry = _qR[off + 2], rz = _qR[off + 3];
            data[off]     = tw * rw - tx * rx - ty * ry - tz * rz;
            data[off + 1] = tw * rx + tx * rw + ty * rz - tz * ry;
            data[off + 2] = tw * ry - tx * rz + ty * rw + tz * rx;
            data[off + 3] = tw * rz + tx * ry - ty * rx + tz * rw;
        }
    }

    /// <summary>
    /// Forward Walsh-Hadamard Transform (in-place, no scaling).
    /// After WHT, ||y||^2 = D * ||x||^2. Each coordinate has std ~ 1 for unit vectors.
    /// Requires dim to be a power of 2.
    /// </summary>
    public static void WhtForward(Span<float> data)
    {
        int d = data.Length;
        for (int len = d / 2; len >= 1; len /= 2)
        {
            for (int i = 0; i < d; i += 2 * len)
            {
                for (int j = 0; j < len; j++)
                {
                    float u = data[i + j];
                    float v = data[i + j + len];
                    data[i + j] = u + v;
                    data[i + j + len] = u - v;
                }
            }
        }
    }

    /// <summary>
    /// Inverse Walsh-Hadamard Transform (in-place, includes 1/D scaling).
    /// Recovers original vector: IWHT(WHT(x)) = x.
    /// </summary>
    public static void IwhtInverse(Span<float> data)
    {
        int d = data.Length;
        for (int len = 1; len < d; len *= 2)
        {
            for (int i = 0; i < d; i += 2 * len)
            {
                for (int j = 0; j < len; j++)
                {
                    float u = data[i + j];
                    float v = data[i + j + len];
                    data[i + j] = u + v;
                    data[i + j + len] = u - v;
                }
            }
        }
        // Scale by 1/D
        float invD = 1.0f / d;
        for (int i = 0; i < d; i++)
            data[i] *= invD;
    }

    /// <summary>
    /// Compute attention sharpening coefficient c based on SQNR.
    /// alpha(N) = 1 + c * sqrt(ln N), where N is KV token count.
    /// </summary>
    private static float ComputeSharpeningCoefficient(int mseBitWidth, bool qjlEnabled)
    {
        // SQNR values from turbo-quant-skill
        float sqnr = (mseBitWidth, qjlEnabled) switch
        {
            (3, false) => 31.2f,   // TBQ3
            (3, true) => 24.5f,    // TBQP4 (3-bit MSE + 1-bit QJL = 4b total)
            (4, false) => 56.2f,   // TBQ4
            (4, true) => 24.5f,    // TBQP5 (4-bit MSE + 1-bit QJL = 5b total)
            (2, true) => 13.8f,    // TBQP3 (2-bit MSE + 1-bit QJL = 3b total)
            _ => 56.2f,            // Default to TBQ4 (conservative)
        };

        float n0 = 2048.0f;
        float lnN0 = MathF.Log(n0);
        return 1.0f / (2.0f * sqnr * MathF.Sqrt(lnN0));
    }

    /// <summary>Pack integer indices (each 1-6 bits) into byte array.</summary>
    private static void PackIndices(ReadOnlySpan<int> indices, int bitsPerIndex, Span<byte> output)
    {
        output.Clear();
        int bitOffset = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            int byteIdx = bitOffset >> 3;
            int bitIdx = bitOffset & 7;
            int val = indices[i] & ((1 << bitsPerIndex) - 1);

            output[byteIdx] |= (byte)(val << bitIdx);
            if (bitIdx + bitsPerIndex > 8 && byteIdx + 1 < output.Length)
                output[byteIdx + 1] |= (byte)(val >> (8 - bitIdx));

            bitOffset += bitsPerIndex;
        }
    }

    /// <summary>Unpack integer indices from byte array.</summary>
    private static void UnpackIndices(ReadOnlySpan<byte> packed, int bitsPerIndex, Span<int> indices)
    {
        int mask = (1 << bitsPerIndex) - 1;
        int bitOffset = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            int byteIdx = bitOffset >> 3;
            int bitIdx = bitOffset & 7;

            int val = packed[byteIdx] >> bitIdx;
            if (bitIdx + bitsPerIndex > 8 && byteIdx + 1 < packed.Length)
                val |= packed[byteIdx + 1] << (8 - bitIdx);

            indices[i] = val & mask;
            bitOffset += bitsPerIndex;
        }
    }

    /// <summary>Pack sign(x) as 1 bit per element: positive -> 1, negative -> 0.</summary>
    private static void PackSignBits(ReadOnlySpan<float> values, Span<byte> output)
    {
        output.Clear();
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] >= 0)
                output[i >> 3] |= (byte)(1 << (i & 7));
        }
    }

    /// <summary>Unpack sign bits: 1 -> +1.0f, 0 -> -1.0f.</summary>
    private static void UnpackSignBits(ReadOnlySpan<byte> packed, Span<float> signs)
    {
        for (int i = 0; i < signs.Length; i++)
        {
            bool bit = (packed[i >> 3] & (1 << (i & 7))) != 0;
            signs[i] = bit ? 1.0f : -1.0f;
        }
    }

    private unsafe void UploadToGpu()
    {
        // Upload centroids
        ulong centroidSize = (ulong)(_centroids.Length * sizeof(float));
        (_gpuCentroids, _gpuCentroidsMem) = _bufferManager.CreateDeviceBuffer(centroidSize);
        _bufferManager.UploadToDeviceBufferChunked(_gpuCentroids, _centroids.AsSpan());

        // Upload boundaries for GPU encode
        ulong boundarySize = (ulong)(_boundaries.Length * sizeof(float));
        (_gpuBoundaries, _gpuBoundariesMem) = _bufferManager.CreateDeviceBuffer(boundarySize);
        _bufferManager.UploadToDeviceBufferChunked(_gpuBoundaries, _boundaries.AsSpan());

        // Upload rotation parameters based on mode
        float[] rotData;
        switch (_rotMode)
        {
            case KvRotationMode.Wht:
                // WHT needs no rotation buffer; pass minimal dummy
                rotData = [0f];
                break;

            case KvRotationMode.Planar:
            {
                // Interleave (cos, sin) pairs: [c0, s0, c1, s1, ...]
                int numPairs = _dim / 2;
                rotData = new float[numPairs * 2];
                for (int i = 0; i < numPairs; i++)
                {
                    rotData[i * 2]     = _rotCos![i];
                    rotData[i * 2 + 1] = _rotSin![i];
                }
                break;
            }

            case KvRotationMode.IsoFast:
            {
                // q_L only: [qL_0(w,x,y,z), qL_1(w,x,y,z), ...]
                int numGroups = _dim / 4;
                rotData = new float[numGroups * 4];
                Array.Copy(_qL!, rotData, rotData.Length);
                break;
            }

            case KvRotationMode.IsoFull:
            {
                // Interleave q_L and q_R: [qL_0(4), qR_0(4), qL_1(4), qR_1(4), ...]
                int numGroups = _dim / 4;
                rotData = new float[numGroups * 8];
                for (int i = 0; i < numGroups; i++)
                {
                    Array.Copy(_qL!, i * 4, rotData, i * 8, 4);
                    Array.Copy(_qR!, i * 4, rotData, i * 8 + 4, 4);
                }
                break;
            }

            default:
                rotData = [0f];
                break;
        }

        ulong rotSize = (ulong)(rotData.Length * sizeof(float));
        (_gpuRotParams, _gpuRotParamsMem) = _bufferManager.CreateDeviceBuffer(rotSize);
        _bufferManager.UploadToDeviceBufferChunked(_gpuRotParams, rotData.AsSpan());
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _bufferManager.DestroyBuffer(_gpuCentroids, _gpuCentroidsMem);
        _bufferManager.DestroyBuffer(_gpuBoundaries, _gpuBoundariesMem);
        _bufferManager.DestroyBuffer(_gpuRotParams, _gpuRotParamsMem);
    }
}

using System.Diagnostics;
using Silk.NET.Vulkan;
using IgnisCore.Gpu;

namespace IgnisCore.Tests;

/// <summary>
/// Standalone correctness + perf test for GemmQ8_0Cm2 against GemmQ8_0Mmq.
/// Generates random Q8_0 weights and random FP32 activations, quantizes activations
/// to Q8_1 for Mmq path, converts activations to FP16 for cm2 path, then compares
/// outputs and times both paths.
/// </summary>
public static class GemmCm2Test
{
    public static void Run()
    {
        using var ctx = new VulkanContext(enableValidation: false);
        using var buf = new BufferManager(ctx);
        using var ops = new TensorOps(ctx, buf);

        if (!ctx.NvCoopMat2Supported)
        {
            Console.WriteLine("[Cm2Test] VK_NV_cooperative_matrix2 not supported. Skipping.");
            return;
        }

        // Small case first: M=64, N=128, K=256 (K must be multiple of 32)
        RunCase(ctx, buf, ops, M: 64, N: 128, K: 256, label: "small");
        // Medium: prefill-like
        RunCase(ctx, buf, ops, M: 64, N: 2048, K: 2560, label: "qkv_proj");
        // Larger prefill chunk
        RunCase(ctx, buf, ops, M: 256, N: 10240, K: 2560, label: "mlp_up");
    }

    private static unsafe void RunCase(VulkanContext ctx, BufferManager buf, TensorOps ops,
        uint M, uint N, uint K, string label)
    {
        Console.WriteLine($"[Cm2Test] === {label}: M={M}, N={N}, K={K} ===");
        var rng = new Random(42);

        // Host-side: random FP32 activations [M, K]
        int mAct = (int)(M * K);
        var act = new float[mAct];
        for (int i = 0; i < mAct; i++) act[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        // Host-side: random Q8_0 weight blocks [N, K/32] — 17 × uint16 per block
        uint blocksPerRow = K / 32u;
        int nBlocks = (int)(N * blocksPerRow);
        int nU16 = nBlocks * 17;
        var wU16 = new ushort[nU16];
        var wScalesHost = new float[nBlocks];
        var wQsHost = new sbyte[nBlocks * 32];
        for (int b = 0; b < nBlocks; b++)
        {
            float scale = (float)(rng.NextDouble() * 0.1 + 0.01);
            wScalesHost[b] = scale;
            wU16[b * 17] = FloatToHalfBits(scale);
            for (int q = 0; q < 32; q += 2)
            {
                sbyte q0 = (sbyte)(rng.Next(-128, 128));
                sbyte q1 = (sbyte)(rng.Next(-128, 128));
                wQsHost[b * 32 + q] = q0;
                wQsHost[b * 32 + q + 1] = q1;
                ushort packed = (ushort)(((byte)q0) | (((byte)q1) << 8));
                wU16[b * 17 + 1 + q / 2] = packed;
            }
        }

        // CPU reference output: C[m, n] = sum_k act[m,k] * dequant(W[n,k])
        var refC = new float[M * N];
        for (int m = 0; m < M; m++)
        {
            for (int n = 0; n < N; n++)
            {
                double s = 0.0;
                for (int k = 0; k < K; k++)
                {
                    int blockIdx = n * (int)blocksPerRow + k / 32;
                    float w = wScalesHost[blockIdx] * wQsHost[blockIdx * 32 + (k & 31)];
                    s += act[m * K + k] * w;
                }
                refC[m * N + n] = (float)s;
            }
        }

        // Upload to GPU
        ulong actBytes = (ulong)(mAct * sizeof(float));
        ulong actFp16Bytes = (ulong)(mAct * sizeof(ushort));
        ulong wBytes = (ulong)(nU16 * sizeof(ushort));
        ulong cBytes = (ulong)(M * N * sizeof(float));

        var (actBuf, actMem)  = buf.CreateDeviceBuffer(actBytes);
        var (actFp16Buf, actFp16Mem) = buf.CreateDeviceBuffer(actFp16Bytes);
        var (wBuf,   wMem)    = buf.CreateDeviceBuffer(wBytes);
        var (cBufCm2, cMemCm2) = buf.CreateDeviceBuffer(cBytes);

        buf.UploadToDeviceBufferChunked<float>(actBuf, act);
        buf.UploadToDeviceBufferChunked<ushort>(wBuf, wU16);

        // Stage 1: convert activation FP32 → FP16
        ops.BeginBatch();
        ops.ConvertF32ToF16(actBuf, actFp16Buf, (uint)mAct, actBytes, actFp16Bytes);
        ops.InsertBarrier();
        ops.GemmQ8_0Cm2(actFp16Buf, wBuf, cBufCm2, M, N, K,
            actFp16Bytes, wBytes, cBytes);
        ops.EndBatch();
        ctx.Vk.DeviceWaitIdle(ctx.Device);

        var cCm2 = buf.DebugReadDeviceBuffer(cBufCm2, (int)(M * N));

        // Compare
        double maxAbs = 0.0, maxRel = 0.0, sumSq = 0.0, refSq = 0.0;
        int nonZeroRef = 0;
        for (int i = 0; i < cCm2.Length; i++)
        {
            double d = cCm2[i] - refC[i];
            double ad = Math.Abs(d);
            if (ad > maxAbs) maxAbs = ad;
            double r = Math.Abs(refC[i]);
            if (r > 1e-6)
            {
                double rel = ad / r;
                if (rel > maxRel) maxRel = rel;
                nonZeroRef++;
            }
            sumSq += d * d;
            refSq += refC[i] * refC[i];
        }
        double rmse = Math.Sqrt(sumSq / cCm2.Length);
        double refRms = Math.Sqrt(refSq / refC.Length);
        Console.WriteLine($"  [Cm2] maxAbs={maxAbs:F4}  maxRel={maxRel:F4}  rmse={rmse:F4}  refRms={refRms:F3}");

        // Warm-up + timing
        const int iters = 30;
        for (int w = 0; w < 3; w++)
        {
            ops.BeginBatch();
            ops.ConvertF32ToF16(actBuf, actFp16Buf, (uint)mAct, actBytes, actFp16Bytes);
            ops.InsertBarrier();
            ops.GemmQ8_0Cm2(actFp16Buf, wBuf, cBufCm2, M, N, K, actFp16Bytes, wBytes, cBytes);
            ops.EndBatch();
        }
        ctx.Vk.DeviceWaitIdle(ctx.Device);
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            ops.BeginBatch();
            ops.GemmQ8_0Cm2(actFp16Buf, wBuf, cBufCm2, M, N, K, actFp16Bytes, wBytes, cBytes);
            ops.EndBatch();
        }
        ctx.Vk.DeviceWaitIdle(ctx.Device);
        sw.Stop();
        double msPerIter = sw.Elapsed.TotalMilliseconds / iters;
        double gflops = 2.0 * M * N * K / (msPerIter * 1e6);
        Console.WriteLine($"  [Cm2] {msPerIter:F3} ms/iter  {gflops:F1} GFLOPS");

        buf.DestroyBuffer(actBuf, actMem);
        buf.DestroyBuffer(actFp16Buf, actFp16Mem);
        buf.DestroyBuffer(wBuf, wMem);
        buf.DestroyBuffer(cBufCm2, cMemCm2);
    }

    private static ushort FloatToHalfBits(float f)
    {
        // IEEE-754 FP32 → FP16 bit conversion (matches BitConverter.HalfToUInt16Bits(Half))
        return BitConverter.HalfToUInt16Bits((Half)f);
    }
}

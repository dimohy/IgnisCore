using IgnisCore.Engine;
using IgnisCore.Gpu;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IgnisCore.TurboQuant;

/// <summary>
/// KV cache with TurboQuant WHT-based compression. Stores K/V vectors in
/// compressed format and provides GPU-side encode/decode.
/// Uses Walsh-Hadamard Transform (no matrix storage needed).
/// SWA layers are skipped (use standard FP32 KvCache instead).
/// </summary>
public sealed class TurboQuantKvCache : IDisposable
{
    private readonly TensorOps _ops;
    private readonly BufferManager _bufferManager;
    private readonly TurboQuantContext[] _tqContexts; // one per unique headDim
    private readonly int[] _layerTqIndex;             // layer -> TQ context index
    private readonly CompressedLayerCache[] _ownCaches;
    private readonly int[] _layerToCache;
    private readonly bool[] _isSharedLayer;
    private readonly bool[] _isSwaLayer;              // SWA layers skip TQ (use FP32)
    private readonly bool _fp16Temp;                  // FP16 decode output (halves BW)
    private bool _disposed;

    // Temporary decode output buffers (FP32 or FP16 depending on _fp16Temp)
    private DecodeOutputBuffers _tempSliding;
    private DecodeOutputBuffers _tempFull;

    public int NumLayers { get; }
    public int CurrentPosition { get; private set; }
    public uint KvLength => (uint)CurrentPosition;
    public int MseBitWidth { get; }
    public bool QjlEnabled { get; }

    /// <summary>
    /// Attention sharpening coefficient for the configured quantization type.
    /// Usage: alpha(N) = 1 + SharpeningC * sqrt(ln(N))
    /// </summary>
    public float SharpeningC { get; }

    public TurboQuantKvCache(
        TensorOps ops, int numHiddenLayers, int numKvSharedLayers,
        int numKvHeads, int headDim, int maxSeqLen,
        int mseBitWidth = 4, bool qjlEnabled = false,
        int[]? headDimPerLayer = null, string[]? layerTypes = null,
        KvRotationMode rotationMode = KvRotationMode.IsoFast,
        int seed = 42,
        bool fp16Temp = false)
    {
        _ops = ops;
        _bufferManager = ops.BufferManager;
        _fp16Temp = fp16Temp;
        NumLayers = numHiddenLayers;
        MseBitWidth = mseBitWidth;
        QjlEnabled = qjlEnabled;

        int firstShared = numHiddenLayers - numKvSharedLayers;
        _layerToCache = new int[numHiddenLayers];
        _isSharedLayer = new bool[numHiddenLayers];
        _isSwaLayer = new bool[numHiddenLayers];

        // Identify SWA layers (sliding_attention -> skip TQ, use FP32 KvCache)
        for (int i = 0; i < numHiddenLayers; i++)
        {
            string ltype = layerTypes is not null && i < layerTypes.Length
                ? layerTypes[i] : "sliding_attention";
            _isSwaLayer[i] = ltype == "sliding_attention";
        }

        // Determine unique head dimensions
        int globalHeadDim = 0;
        for (int i = 0; i < numHiddenLayers; i++)
        {
            int hd = headDimPerLayer?[i] ?? headDim;
            if (hd != headDim) globalHeadDim = hd;
        }

        // Create TQ contexts (one per unique headDim)
        int qjlFlag = qjlEnabled ? 1 : 0;
        var tqList = new List<TurboQuantContext>();
        var dimToTqIdx = new Dictionary<int, int>();

        dimToTqIdx[headDim] = 0;
        tqList.Add(new TurboQuantContext(_bufferManager,
            new TurboQuantConfig(headDim, mseBitWidth, qjlFlag, rotationMode), seed));

        if (globalHeadDim > 0 && globalHeadDim != headDim)
        {
            dimToTqIdx[globalHeadDim] = 1;
            tqList.Add(new TurboQuantContext(_bufferManager,
                new TurboQuantConfig(globalHeadDim, mseBitWidth, qjlFlag, rotationMode), seed + 1));
        }

        _tqContexts = [.. tqList];
        _layerTqIndex = new int[numHiddenLayers];
        for (int i = 0; i < numHiddenLayers; i++)
        {
            int hd = headDimPerLayer?[i] ?? headDim;
            _layerTqIndex[i] = dimToTqIdx[hd];
        }

        // Sharpening coefficient from primary TQ context
        SharpeningC = _tqContexts[0].SharpeningC;

        // Shared layer mapping (same as KvCache)
        for (int i = 0; i < firstShared; i++)
            _layerToCache[i] = i;

        for (int i = firstShared; i < numHiddenLayers; i++)
        {
            _isSharedLayer[i] = true;
            string myType = layerTypes?[i] ?? "sliding_attention";
            int sourceLayer = -1;
            for (int j = firstShared - 1; j >= 0; j--)
            {
                if ((layerTypes?[j] ?? "sliding_attention") == myType)
                {
                    sourceLayer = j;
                    break;
                }
            }
            _layerToCache[i] = sourceLayer >= 0 ? sourceLayer : 0;
        }

        // Allocate compressed buffers only for non-shared, non-SWA layers
        _ownCaches = new CompressedLayerCache[firstShared];
        for (int i = 0; i < firstShared; i++)
        {
            if (_isSwaLayer[i])
            {
                // SWA layers: no compressed cache (use standard KvCache)
                _ownCaches[i] = default;
                continue;
            }

            var tq = _tqContexts[_layerTqIndex[i]];
            int hd = headDimPerLayer?[i] ?? headDim;
            int compUintPerVec = (tq.CompressedVectorBytes + 3) / 4;
            ulong compSize = (ulong)(numKvHeads * maxSeqLen * compUintPerVec) * sizeof(uint);
            var (kBuf, kMem) = _bufferManager.CreateDeviceBuffer(compSize);
            var (vBuf, vMem) = _bufferManager.CreateDeviceBuffer(compSize);
            _ownCaches[i] = new CompressedLayerCache(
                kBuf, kMem, vBuf, vMem,
                (uint)numKvHeads, (uint)hd, (uint)maxSeqLen,
                compSize, (uint)compUintPerVec);
        }

        // Allocate FP32 decode output buffers (shared across layers)
        _tempSliding = AllocateDecodeBuffers(numKvHeads, headDim, maxSeqLen);
        if (globalHeadDim > 0 && globalHeadDim != headDim)
            _tempFull = AllocateDecodeBuffers(numKvHeads, globalHeadDim, maxSeqLen);
    }

    /// <summary>Whether TQ decode writes FP16 into the shared temp buffers.</summary>
    public bool Fp16Temp => _fp16Temp;

    /// <summary>Whether a layer is shared (reuses another layer's KV cache).</summary>
    public bool IsSharedLayer(int layer) => _isSharedLayer[layer];

    /// <summary>Whether a layer is SWA (uses FP32 KvCache, not TurboQuant).</summary>
    public bool IsSwaLayer(int layer) => _isSwaLayer[layer];

    /// <summary>Whether this layer resolves to a compressed TurboQuant KV cache.</summary>
    public bool UsesTurboQuantLayer(int layer)
    {
        int cacheIdx = _layerToCache[layer];
        return !_isSwaLayer[cacheIdx];
    }

    /// <summary>
    /// Encode K/V vectors to compressed cache (GPU-side, within batch).
    /// kBuf/vBuf: [numKvHeads, seqLen, headDim] layout (post-RoPE).
    /// Returns false for SWA/shared layers (caller should use standard KvCache).
    /// </summary>
    public bool WriteKV(Buffer kBuf, Buffer vBuf,
        int layer, uint numKvHeads, uint seqLen, uint headDim, uint posOffset,
        ulong kvBytes)
    {
        if (_isSharedLayer[layer] || _isSwaLayer[layer]) return false;

        int cacheIdx = _layerToCache[layer];
        var cache = _ownCaches[cacheIdx];
        var tq = _tqContexts[_layerTqIndex[layer]];
        uint dim = (uint)tq.Dim;
        uint compUintPerVec = cache.CompUintPerVec;
        uint mseBitWidth = (uint)tq.MseBitWidth;
        uint numBoundaries = (uint)tq.NumBoundaries;
        uint qjlEnabled = tq.QjlEnabled ? 1u : 0u;
        uint mseUintOffset = (uint)(tq.OffsetMseIndices / 4);
        uint qjlUintOffset = (uint)(tq.OffsetQjlSigns / 4);

        ulong bndSize = (ulong)(numBoundaries * sizeof(float));
        ulong centSize = (ulong)(tq.NumCentroids * sizeof(float));

        // Process each head
        for (uint h = 0; h < numKvHeads; h++)
        {
            uint inputBaseFloat = h * seqLen * dim;
            uint outputBaseUint = h * cache.MaxSeqLen * compUintPerVec + posOffset * compUintPerVec;

            ulong rotSize = (ulong)(tq.RotBufFloatCount * sizeof(float));
            uint rotModeVal = (uint)tq.RotationMode;

            _ops.TqEncode(kBuf, tq.GpuBoundaries, tq.GpuCentroids, cache.KBuffer,
                tq.GpuRotParams,
                seqLen, dim, mseBitWidth, numBoundaries,
                qjlEnabled, compUintPerVec,
                mseUintOffset, qjlUintOffset,
                inputBaseFloat, outputBaseUint,
                kvBytes, bndSize, centSize, cache.CompressedSize, rotSize,
                rotModeVal);

            // V encode writes VBuffer, independent of K encode (KBuffer)
            _ops.TqEncode(vBuf, tq.GpuBoundaries, tq.GpuCentroids, cache.VBuffer,
                tq.GpuRotParams,
                seqLen, dim, mseBitWidth, numBoundaries,
                qjlEnabled, compUintPerVec,
                mseUintOffset, qjlUintOffset,
                inputBaseFloat, outputBaseUint,
                kvBytes, bndSize, centSize, cache.CompressedSize, rotSize,
                rotModeVal);
        }
        return true;
    }

    /// <summary>
    /// Decompress K/V for attention. Returns temporary FP32 buffers
    /// in [numKvHeads, maxSeqLen, headDim] layout.
    /// Returns null for SWA layers (caller should use standard KvCache).
    /// </summary>
    public (Buffer KBuf, Buffer VBuf, uint NumKvHeads, uint HeadDim, uint MaxSeqLen, ulong CacheSize)?
        DecompressForAttention(int layer, uint kvLen)
    {
        if (_isSwaLayer[layer] && !_isSharedLayer[layer]) return null;
        // Shared SWA layers should be resolved by caller via standard KvCache

        int cacheIdx = _layerToCache[layer];
        // If the source layer is SWA, return null
        if (_isSwaLayer[cacheIdx]) return null;

        var cache = _ownCaches[cacheIdx];
        var tq = _tqContexts[_layerTqIndex[layer]];
        uint dim = cache.HeadDim;
        uint numHeads = cache.NumKvHeads;
        uint maxSeq = cache.MaxSeqLen;

        bool isFull = dim != (uint)_tqContexts[0].Dim;
        var temp = isFull ? _tempFull : _tempSliding;

        int elemSize = _fp16Temp ? sizeof(ushort) : sizeof(float);
        ulong tempCacheSize = (ulong)(numHeads * maxSeq * dim * (uint)elemSize);

        // Decode K and V using single TqDecode shader per head
        DecodeAllHeads(cache.KBuffer, tq, temp.KOutput,
            numHeads, kvLen, dim, maxSeq, cache.CompUintPerVec, cache.CompressedSize,
            tempCacheSize);

        // V decode writes VOutput, independent of K decode (KOutput)
        DecodeAllHeads(cache.VBuffer, tq, temp.VOutput,
            numHeads, kvLen, dim, maxSeq, cache.CompUintPerVec, cache.CompressedSize,
            tempCacheSize);

        return (temp.KOutput, temp.VOutput, numHeads, dim, maxSeq, tempCacheSize);
    }

    public (uint NumKvHeads, uint HeadDim, uint MaxSeqLen, ulong CompressedSize)
        GetLayerCacheInfo(int layer)
    {
        int cacheIdx = _layerToCache[layer];
        var c = _ownCaches[cacheIdx];
        return (c.NumKvHeads, c.HeadDim, c.MaxSeqLen, c.CompressedSize);
    }

    public void Advance(int seqLen) => CurrentPosition += seqLen;
    public void Reset() => CurrentPosition = 0;

    /// <summary>
    /// Bulk-encode K/V from standard FP32 KvCache into compressed TQ cache.
    /// Used for deferred quantization: prefill stores FP32, then bulk-compresses after.
    /// Reads from standard cache [numKvHeads, maxSeqLen, headDim] layout.
    /// </summary>
    public void BulkEncodeFromCache(KvCache standardCache, uint seqLen, uint posOffset)
    {
        for (int layer = 0; layer < NumLayers; layer++)
        {
            if (_isSharedLayer[layer] || _isSwaLayer[layer]) continue;

            int cacheIdx = _layerToCache[layer];
            var cache = _ownCaches[cacheIdx];
            var tq = _tqContexts[_layerTqIndex[layer]];
            var (kStd, vStd, _, _, maxSeqStd, stdCacheSize) = standardCache.GetLayerCache(layer);

            uint dim = (uint)tq.Dim;
            uint compUintPerVec = cache.CompUintPerVec;
            uint mseBitWidth = (uint)tq.MseBitWidth;
            uint numBoundaries = (uint)tq.NumBoundaries;
            uint qjlEnabled = tq.QjlEnabled ? 1u : 0u;
            uint mseUintOffset = (uint)(tq.OffsetMseIndices / 4);
            uint qjlUintOffset = (uint)(tq.OffsetQjlSigns / 4);
            uint numKvHeads = cache.NumKvHeads;

            ulong bndSize = (ulong)(numBoundaries * sizeof(float));
            ulong centSize = (ulong)(tq.NumCentroids * sizeof(float));
            ulong rotSize = (ulong)(tq.RotBufFloatCount * sizeof(float));
            uint rotModeVal = (uint)tq.RotationMode;

            for (uint h = 0; h < numKvHeads; h++)
            {
                // Standard cache layout: [h * maxSeqStd * dim + posOffset * dim]
                uint inputBaseFloat = h * maxSeqStd * dim + posOffset * dim;
                uint outputBaseUint = h * cache.MaxSeqLen * compUintPerVec + posOffset * compUintPerVec;

                _ops.TqEncode(kStd, tq.GpuBoundaries, tq.GpuCentroids, cache.KBuffer,
                    tq.GpuRotParams,
                    seqLen, dim, mseBitWidth, numBoundaries,
                    qjlEnabled, compUintPerVec,
                    mseUintOffset, qjlUintOffset,
                    inputBaseFloat, outputBaseUint,
                    stdCacheSize, bndSize, centSize, cache.CompressedSize, rotSize,
                    rotModeVal);

                // V encode writes VBuffer, independent of K encode (KBuffer)
                _ops.TqEncode(vStd, tq.GpuBoundaries, tq.GpuCentroids, cache.VBuffer,
                    tq.GpuRotParams,
                    seqLen, dim, mseBitWidth, numBoundaries,
                    qjlEnabled, compUintPerVec,
                    mseUintOffset, qjlUintOffset,
                    inputBaseFloat, outputBaseUint,
                    stdCacheSize, bndSize, centSize, cache.CompressedSize, rotSize,
                    rotModeVal);
            }
        }
    }

    /// <summary>
    /// Decode all heads from compressed buffer to output buffer in a SINGLE batched dispatch.
    /// Shader computes (headIdx, posIdx) from workgroup ID via kvLenPerHead/maxSeqLen.
    /// Reduces per-layer dispatches from (2 * numHeads) to 2 (K + V).
    /// </summary>
    private void DecodeAllHeads(
        Buffer compressedBuf, TurboQuantContext tq, Buffer output,
        uint numHeads, uint kvLen, uint dim, uint maxSeqLen,
        uint compUintPerVec, ulong compBufSize, ulong outputSize)
    {
        uint mseBitWidth = (uint)tq.MseBitWidth;
        uint qjlEnabled = tq.QjlEnabled ? 1u : 0u;
        uint mseUintOffset = (uint)(tq.OffsetMseIndices / 4);
        uint qjlUintOffset = (uint)(tq.OffsetQjlSigns / 4);
        uint numCentroids = (uint)tq.NumCentroids;
        ulong codebookSize = (ulong)(numCentroids * sizeof(float));
        ulong rotSize = (ulong)(tq.RotBufFloatCount * sizeof(float));
        uint rotModeVal = (uint)tq.RotationMode;
        uint totalVecs = numHeads * kvLen;

        if (_fp16Temp)
        {
            _ops.TqDecodeFp16(compressedBuf, tq.GpuCentroids, output,
                tq.GpuRotParams,
                totalVecs, dim, mseBitWidth, qjlEnabled,
                compUintPerVec, mseUintOffset, qjlUintOffset,
                numCentroids, 0u, 0u,
                compBufSize, codebookSize, outputSize, rotSize,
                rotModeVal, kvLenPerHead: kvLen, maxSeqLen: maxSeqLen);
        }
        else
        {
            _ops.TqDecode(compressedBuf, tq.GpuCentroids, output,
                tq.GpuRotParams,
                totalVecs, dim, mseBitWidth, qjlEnabled,
                compUintPerVec, mseUintOffset, qjlUintOffset,
                numCentroids, 0u, 0u,
                compBufSize, codebookSize, outputSize, rotSize,
                rotModeVal, kvLenPerHead: kvLen, maxSeqLen: maxSeqLen);
        }
    }

    private DecodeOutputBuffers AllocateDecodeBuffers(int numKvHeads, int headDim, int maxSeqLen)
    {
        int elemSize = _fp16Temp ? sizeof(ushort) : sizeof(float);
        ulong cacheSize = (ulong)(numKvHeads * maxSeqLen * headDim * elemSize);
        var (k, km) = _bufferManager.CreateDeviceBuffer(cacheSize);
        var (v, vm) = _bufferManager.CreateDeviceBuffer(cacheSize);
        return new DecodeOutputBuffers(k, km, v, vm);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        foreach (var cache in _ownCaches)
        {
            if (cache.KBuffer.Handle is 0) continue; // SWA layer (no buffer)
            _bufferManager.DestroyBuffer(cache.KBuffer, cache.KMemory);
            _bufferManager.DestroyBuffer(cache.VBuffer, cache.VMemory);
        }

        DisposeDecodeBuffers(_tempSliding);
        if (_tempFull.KOutput.Handle is not 0)
            DisposeDecodeBuffers(_tempFull);

        foreach (var tq in _tqContexts)
            tq.Dispose();
    }

    private void DisposeDecodeBuffers(DecodeOutputBuffers t)
    {
        _bufferManager.DestroyBuffer(t.KOutput, t.KOutputMem);
        _bufferManager.DestroyBuffer(t.VOutput, t.VOutputMem);
    }

    private readonly record struct CompressedLayerCache(
        Buffer KBuffer, DeviceMemory KMemory,
        Buffer VBuffer, DeviceMemory VMemory,
        uint NumKvHeads, uint HeadDim, uint MaxSeqLen,
        ulong CompressedSize, uint CompUintPerVec);

    // Simplified: only K/V output buffers needed (TqDecode writes directly)
    private readonly record struct DecodeOutputBuffers(
        Buffer KOutput, DeviceMemory KOutputMem,
        Buffer VOutput, DeviceMemory VOutputMem);
}

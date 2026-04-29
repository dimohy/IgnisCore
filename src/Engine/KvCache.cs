using IgnisCore.Gpu;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IgnisCore.Engine;

/// <summary>
/// 레이어별 Key/Value 캐시를 GPU 버퍼로 관리한다.
/// Sliding attention과 full attention 레이어 모두 지원한다.
/// KV 공유 레이어는 이전 비공유 레이어의 캐시를 재사용한다.
/// </summary>
public sealed class KvCache : IDisposable
{
    private readonly BufferManager _bufferManager;
    private readonly LayerCache[] _ownCaches;      // 자체 KV 버퍼를 가진 레이어의 캐시
    private readonly int[] _layerToCache;           // 레이어 인덱스 → 실제 캐시 인덱스 매핑
    private readonly bool[] _isSharedLayer;         // KV 공유 레이어 여부
    private readonly bool[] _hasOwnCache;           // 비공유 캐시에 실제 버퍼가 할당되었는지 여부
    private bool _disposed;

    public int NumLayers { get; }
    public int CurrentPosition { get; private set; }
    /// <summary>True if KV cache buffers store FP16 (uint16) per element.</summary>
    public bool UseFp16 { get; }

    /// <param name="numHiddenLayers">전체 레이어 수</param>
    /// <param name="numKvSharedLayers">KV를 공유하는 마지막 N개 레이어</param>
    /// <param name="numKvHeads">KV 헤드 수</param>
    /// <param name="headDim">기본 head_dim</param>
    /// <param name="maxSeqLen">최대 시퀀스 길이</param>
    /// <param name="headDimPerLayer">레이어별 head_dim (sliding vs full)</param>
    /// <param name="layerTypes">레이어 타입 배열 ("sliding_attention" or "full_attention")</param>
    /// <param name="useFp16">KV cache를 FP16(uint16)로 저장하여 메모리/BW 반감</param>
    /// <param name="skipLayerCache">true인 비공유 레이어는 표준 KV 버퍼를 할당하지 않음</param>
    public KvCache(BufferManager bufferManager, int numHiddenLayers, int numKvSharedLayers,
        int numKvHeads, int headDim, int maxSeqLen,
        int[]? headDimPerLayer = null, string[]? layerTypes = null,
        bool useFp16 = false, bool[]? skipLayerCache = null)
    {
        _bufferManager = bufferManager;
        NumLayers = numHiddenLayers;
        UseFp16 = useFp16;

        int firstShared = numHiddenLayers - numKvSharedLayers;
        _layerToCache = new int[numHiddenLayers];
        _isSharedLayer = new bool[numHiddenLayers];

        // 비공유 레이어: 자체 캐시 할당 (인덱스 0..firstShared-1)
        for (int i = 0; i < firstShared; i++)
            _layerToCache[i] = i;

        // 공유 레이어: 같은 타입의 마지막 비공유 레이어를 참조
        for (int i = firstShared; i < numHiddenLayers; i++)
        {
            _isSharedLayer[i] = true;
            string myType = layerTypes?[i] ?? "sliding_attention";

            // 비공유 영역에서 같은 타입의 마지막 레이어를 찾음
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

        // 비공유 레이어만 버퍼 할당
        _ownCaches = new LayerCache[firstShared];
        _hasOwnCache = new bool[firstShared];
        int elemSize = useFp16 ? sizeof(ushort) : sizeof(float);
        for (int i = 0; i < firstShared; i++)
        {
            if (skipLayerCache is not null && i < skipLayerCache.Length && skipLayerCache[i])
            {
                _ownCaches[i] = default;
                continue;
            }

            int hd = headDimPerLayer?[i] ?? headDim;
            ulong cacheSize = (ulong)(numKvHeads * maxSeqLen * hd * elemSize);
            var (kBuf, kMem) = bufferManager.CreateDeviceBuffer(cacheSize);
            var (vBuf, vMem) = bufferManager.CreateDeviceBuffer(cacheSize);
            _ownCaches[i] = new LayerCache(kBuf, kMem, vBuf, vMem, (uint)numKvHeads,
                (uint)hd, (uint)maxSeqLen, cacheSize);
            _hasOwnCache[i] = true;
        }
    }

    /// <summary>
    /// 레이어의 K/V 캐시 버퍼를 반환한다. 공유 레이어는 소스 레이어의 캐시를 반환.
    /// </summary>
    public (Buffer KCache, Buffer VCache, uint NumKvHeads, uint HeadDim, uint MaxSeqLen, ulong CacheSize)
        GetLayerCache(int layer)
    {
        int cacheIdx = _layerToCache[layer];
        if (cacheIdx < _hasOwnCache.Length && !_hasOwnCache[cacheIdx])
            throw new InvalidOperationException($"Layer {layer} does not have a standard KV cache buffer.");
        var c = _ownCaches[cacheIdx];
        return (c.KBuffer, c.VBuffer, c.NumKvHeads, c.HeadDim, c.MaxSeqLen, c.CacheSize);
    }

    /// <summary>
    /// 이 레이어가 KV 공유 레이어인지 반환한다.
    /// 공유 레이어는 K/V 프로젝션을 하지 않고 소스 레이어의 캐시를 재사용한다.
    /// </summary>
    public bool IsSharedLayer(int layer) => _isSharedLayer[layer];

    public void Advance(int seqLen) => CurrentPosition += seqLen;
    public void Reset() => CurrentPosition = 0;
    public uint KvLength => (uint)CurrentPosition;

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        foreach (var layer in _ownCaches)
        {
            if (layer.KBuffer.Handle == 0)
                continue;
            _bufferManager.DestroyBuffer(layer.KBuffer, layer.KMemory);
            _bufferManager.DestroyBuffer(layer.VBuffer, layer.VMemory);
        }
    }

    private readonly record struct LayerCache(
        Buffer KBuffer, DeviceMemory KMemory,
        Buffer VBuffer, DeviceMemory VMemory,
        uint NumKvHeads, uint HeadDim, uint MaxSeqLen, ulong CacheSize);
}

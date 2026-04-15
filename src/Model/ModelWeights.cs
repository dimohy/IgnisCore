using IgnisCore.Gpu;
using Silk.NET.Vulkan;
using Buffer = Silk.NET.Vulkan.Buffer;

namespace IgnisCore.Model;

/// <summary>
/// Loads model weights from SafeTensors or GGUF to GPU buffers.
/// Manages per-layer weights with name-based lookup.
/// Large embedding tables are kept on CPU with row-level mmap lookup.
/// </summary>
public sealed class ModelWeights : IDisposable
{
    private readonly BufferManager _bufferManager;
    private readonly Dictionary<string, GpuTensor> _tensors = [];
    private readonly List<SafeTensorsFile> _cpuFiles = [];
    private readonly Dictionary<string, (SafeTensorsFile File, string TensorName, int[] Shape)> _cpuTensors = [];
    private GgufFile? _ggufFile;
    private readonly Dictionary<string, (string GgufName, int[] Shape)> _cpuGgufTensors = [];
    private bool _disposed;

    // Reusable buffers for streaming model loading (avoids LOH fragmentation)
    private const int StreamChunkElements = 8 * 1024 * 1024; // 8M elements per chunk
    private float[]? _streamFloatBuf;
    private int[]? _streamIntBuf;
    private byte[]? _streamRawBuf;

    public ModelWeights(BufferManager bufferManager)
    {
        _bufferManager = bufferManager;
    }

    private void EnsureStreamBuffers()
    {
        _streamFloatBuf ??= new float[StreamChunkElements];
        _streamIntBuf ??= new int[StreamChunkElements];
        _streamRawBuf ??= new byte[StreamChunkElements * 4]; // worst case: 4 bytes/element
    }

    private void ReleaseStreamBuffers()
    {
        _streamFloatBuf = null;
        _streamIntBuf = null;
        _streamRawBuf = null;
    }

    /// <summary>
    /// SafeTensors 파일에서 텐서를 GPU에 업로드한다.
    /// cpuOnlyNames에 포함된 텐서는 GPU에 올리지 않고 CPU 참조만 보관한다.
    /// </summary>
    public void LoadFromSafeTensors(SafeTensorsFile safeTensors, HashSet<string>? cpuOnlyNames = null)
    {
        foreach (var (name, info) in safeTensors.Tensors)
        {
            if (cpuOnlyNames is not null && cpuOnlyNames.Contains(name))
            {
                _cpuTensors[name] = (safeTensors, name, info.Shape);
                continue;
            }

            if (info.DType is DType.Int32 or DType.Int64)
            {
                var int32Data = safeTensors.ReadTensorAsInt32(name);
                UploadTensorInt32(name, int32Data, info.Shape);
            }
            else
            {
                var fp32Data = safeTensors.ReadTensorAsFloat32(name);
                UploadTensor(name, fp32Data, info.Shape);
            }
        }
    }

    /// <summary>
    /// Load tensors from multiple sharded SafeTensors files.
    /// cpuOnlyNames: kept on CPU (files stay open for mmap access).
    /// includePrefixes: if non-null, only tensors whose name starts with one of these prefixes are loaded.
    /// </summary>
    private ulong _totalUploadedBytes;
    public double TotalVramMB => _totalUploadedBytes / (1024.0 * 1024.0);
    
    public void LoadFromSafeTensorsFiles(IEnumerable<string> paths, HashSet<string>? cpuOnlyNames = null,
        IReadOnlyList<string>? includePrefixes = null)
    {
        EnsureStreamBuffers();

        foreach (var path in paths)
        {
            var file = SafeTensorsFile.Open(path);
            bool hasCpuTensor = false;

            foreach (var (name, info) in file.Tensors)
            {
                // Skip tensors not matching any include prefix
                if (includePrefixes is not null && !MatchesAnyPrefix(name, includePrefixes))
                    continue;

                if (cpuOnlyNames is not null && cpuOnlyNames.Contains(name))
                {
                    _cpuTensors[name] = (file, name, info.Shape);
                    hasCpuTensor = true;
                    continue;
                }

                long totalElements = info.ByteLength / (info.DType switch
                {
                    DType.Float32 or DType.Int32 => 4,
                    DType.Float16 or DType.BFloat16 => 2,
                    DType.Int64 => 8,
                    _ => 4,
                });
                ulong byteSize;

                if (info.DType is DType.Int32 or DType.Int64)
                {
                    byteSize = (ulong)(totalElements * sizeof(int));
                    Console.WriteLine($"\n    [{_tensors.Count}] {name}: {info.DType} {string.Join("x", info.Shape)} => {byteSize / (1024*1024)}MB INT32");
                    UploadTensorInt32Streamed(file, name, info.Shape, totalElements);
                }
                else if (info.DType is DType.BFloat16 or DType.Float16)
                {
                    // Tensors read as float32 in shaders must be loaded as FP32, not FP16.
                    // This includes: norm weights, GPTQ scales, layer scalars.
                    // Large weight matrices stay FP16 (used by FP16-aware GEMM shaders).
                    if (RequiresFP32(name))
                    {
                        byteSize = (ulong)(totalElements * sizeof(float));
                        Console.Write($"\n    [{_tensors.Count}] {name}: {info.DType} {string.Join("x", info.Shape)} => {byteSize / (1024*1024)}MB FP32(conv)");
                        UploadTensorFloat32Streamed(file, name, info.Shape, totalElements);
                    }
                    else
                    {
                        // Load BF16/FP16 weights as FP16 on GPU (half VRAM of FP32)
                        // Note: LoadTensorAsFP16 already increments _totalUploadedBytes
                        LoadTensorAsFP16(file, name);
                        byteSize = 0; // already counted inside LoadTensorAsFP16
                    }
                }
                else
                {
                    byteSize = (ulong)(totalElements * sizeof(float));
                    Console.WriteLine($"\n    [{_tensors.Count}] {name}: {info.DType} {string.Join("x", info.Shape)} => {byteSize / (1024*1024)}MB FP32");
                    UploadTensorFloat32Streamed(file, name, info.Shape, totalElements);
                }

                _totalUploadedBytes += byteSize;
                Console.Write($"\r  Loading model weights... {_totalUploadedBytes / (1024 * 1024)}MB ({_tensors.Count} tensors)    ");
            }

            if (hasCpuTensor)
                _cpuFiles.Add(file);
            else
                file.Dispose();
        }

        ReleaseStreamBuffers();
    }

    /// <summary>
    /// Determines if a tensor must be loaded as FP32 (not FP16) because 
    /// the consuming shader reads it as float32.
    /// Applies to: norm weights, GPTQ scales, layer scalars.
    /// </summary>
    private static bool RequiresFP32(string name)
    {
        // Norm weights: *_layernorm.weight, *_norm.weight, norm.weight
        if (name.EndsWith("_norm.weight", StringComparison.Ordinal) ||
            name.EndsWith("_layernorm.weight", StringComparison.Ordinal) ||
            name.EndsWith("norm.weight", StringComparison.Ordinal))
            return true;

        // GPTQ scales: *.scales
        if (name.EndsWith(".scales", StringComparison.Ordinal))
            return true;

        // Layer scalars
        if (name.Contains("layer_scalar", StringComparison.Ordinal))
            return true;

        return false;
    }

    /// <summary>
    /// Determines if a GGUF BF16 tensor should be uploaded as FP32.
    /// Small tensors (norms, scalars, rope_freqs) need FP32 for shader compatibility.
    /// </summary>
    private static bool RequiresGgufFP32(string hfName, long totalElements)
    {
        if (totalElements <= 65536) return true;
        if (RequiresFP32(hfName)) return true;
        if (hfName.EndsWith("rope_freqs.weight", StringComparison.Ordinal)) return true;
        return false;
    }

    private static bool MatchesAnyPrefix(string name, IReadOnlyList<string> prefixes)
    {
        for (int i = 0; i < prefixes.Count; i++)
        {
            if (name.StartsWith(prefixes[i], StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    /// <summary>
    /// CPU 임베딩 테이블에서 지정된 토큰 ID의 행을 FP32로 읽는다.
    /// [seqLen, embDim] 크기의 output에 결과를 기록한다.
    /// </summary>
    public void LookupCpuEmbeddingRows(string name, ReadOnlySpan<int> tokenIds, Span<float> output)
    {
        if (_cpuGgufTensors.TryGetValue(name, out var ggufEntry))
        {
            _ggufFile!.ReadEmbeddingRows(ggufEntry.GgufName, tokenIds, output);
            return;
        }

        if (!_cpuTensors.TryGetValue(name, out var entry))
            throw new KeyNotFoundException($"CPU tensor not found: {name}");

        entry.File.ReadEmbeddingRows(entry.TensorName, tokenIds, output);
    }

    /// <summary>
    /// CPU 임베딩 테이블의 형상을 반환한다.
    /// </summary>
    public int[] GetCpuTensorShape(string name)
    {
        if (_cpuGgufTensors.TryGetValue(name, out var ggufEntry))
            return ggufEntry.Shape;

        if (!_cpuTensors.TryGetValue(name, out var entry))
            throw new KeyNotFoundException($"CPU tensor not found: {name}");
        return entry.Shape;
    }

    /// <summary>
    /// Check if a CPU tensor exists (SafeTensors or GGUF).
    /// </summary>
    public bool HasCpuTensor(string name) => _cpuTensors.ContainsKey(name) || _cpuGgufTensors.ContainsKey(name);

    /// <summary>
    /// 이름으로 GPU 텐서를 조회한다.
    /// </summary>
    public GpuTensor GetTensor(string name) =>
        _tensors.TryGetValue(name, out var tensor)
            ? tensor
            : throw new KeyNotFoundException($"텐서를 찾을 수 없습니다: {name}");

    public bool HasTensor(string name) => _tensors.ContainsKey(name);

    public IReadOnlyDictionary<string, GpuTensor> AllTensors => _tensors;

    private unsafe void UploadTensor(string name, float[] data, int[] shape)
    {
        ulong byteSize = (ulong)(data.Length * sizeof(float));

        var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);
        _bufferManager.UploadToDeviceBufferChunked(device, data.AsSpan());

        _tensors[name] = new GpuTensor(device, deviceMem, shape, data.Length, byteSize);
    }

    /// <summary>
    /// Stream-upload FP32 tensor using reusable chunk buffers (no large heap allocation).
    /// </summary>
    private void UploadTensorFloat32Streamed(SafeTensorsFile file, string name, int[] shape, long totalElements)
    {
        ulong byteSize = (ulong)(totalElements * sizeof(float));
        var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);

        file.ReadTensorAsFloat32Chunked(name, _streamFloatBuf!, _streamRawBuf!,
            (chunk, count, elementOffset) =>
            {
                ulong destByteOffset = (ulong)(elementOffset * sizeof(float));
                _bufferManager.UploadToDeviceBufferChunkedAtOffset(device,
                    chunk.AsSpan(0, count), destByteOffset);
            });

        _tensors[name] = new GpuTensor(device, deviceMem, shape,
            (int)Math.Min(totalElements, int.MaxValue), byteSize);
    }

    /// <summary>
    /// Stream-upload INT32 tensor using reusable chunk buffers (no large heap allocation).
    /// </summary>
    private void UploadTensorInt32Streamed(SafeTensorsFile file, string name, int[] shape, long totalElements)
    {
        ulong byteSize = (ulong)(totalElements * sizeof(int));
        var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);

        file.ReadTensorAsInt32Chunked(name, _streamIntBuf!, _streamRawBuf!,
            (chunk, count, elementOffset) =>
            {
                ulong destByteOffset = (ulong)(elementOffset * sizeof(int));
                _bufferManager.UploadToDeviceBufferChunkedAtOffset(device,
                    chunk.AsSpan(0, count), destByteOffset);
            });

        _tensors[name] = new GpuTensor(device, deviceMem, shape,
            (int)Math.Min(totalElements, int.MaxValue), byteSize);
    }

    private unsafe void UploadTensorInt32(string name, int[] data, int[] shape)
    {
        ulong byteSize = (ulong)(data.Length * sizeof(int));

        var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);
        _bufferManager.UploadToDeviceBufferChunked(device, data.AsSpan());

        _tensors[name] = new GpuTensor(device, deviceMem, shape, data.Length, byteSize);
    }

    private unsafe void UploadTensorFP16(string name, Half[] data, int[] shape)
    {
        ulong byteSize = (ulong)(data.Length * sizeof(ushort));

        var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);
        _bufferManager.UploadToDeviceBufferChunked(device, data.AsSpan());

        _tensors[name] = new GpuTensor(device, deviceMem, shape, data.Length, byteSize, IsFP16: true);
    }

    /// <summary>
    /// Load a tensor in FP16 format on GPU (half the VRAM of FP32).
    /// Always uses chunked streaming to avoid large managed heap allocations.
    /// </summary>
    public unsafe void LoadTensorAsFP16(SafeTensorsFile file, string name)
    {
        var info = file.Tensors[name];
        long totalElements = 1;
        foreach (int dim in info.Shape)
            totalElements *= dim;

        ulong byteSize = (ulong)(totalElements * sizeof(ushort));
        Console.Write($"\n    [{_tensors.Count}] {name}: {info.DType} {string.Join("x", info.Shape)} => {byteSize / (1024 * 1024)}MB FP16-GPU");

        // Always use chunked streaming (avoids ~2GB+ LOH allocations for embed_tokens)
        var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);
        const int chunkElements = 32 * 1024 * 1024; // ~64MB per chunk (Half = 2 bytes)

        file.ReadTensorAsHalfChunked(name, chunkElements, (chunk, elementOffset) =>
        {
            ulong destByteOffset = (ulong)elementOffset * sizeof(ushort);
            _bufferManager.UploadToDeviceBufferChunkedAtOffset(device, chunk.AsSpan(), destByteOffset);
        });

        _tensors[name] = new GpuTensor(device, deviceMem, info.Shape,
            (int)Math.Min(totalElements, int.MaxValue), byteSize, IsFP16: true);

        _totalUploadedBytes += byteSize;
        Console.Write($"\r  Loading model weights... {_totalUploadedBytes / (1024 * 1024)}MB ({_tensors.Count} tensors)    ");
    }

    /// <summary>
    /// Load model weights from a GGUF file.
    /// Embedding tensors stay on CPU; all other tensors go to GPU as FP16.
    /// GGUF tensor names are mapped to HF-convention names for TransformerEngine compatibility.
    /// </summary>
    public unsafe void LoadFromGguf(string ggufPath, HashSet<string> cpuOnlyHfNames)
    {
        _ggufFile = GgufFile.Open(ggufPath);
        const string prefix = "model.language_model.";

        foreach (var (ggufName, info) in _ggufFile.Tensors)
        {
            string? hfName = MapGgufToHfName(ggufName, prefix);
            if (hfName is null)
            {
                Console.WriteLine($"\n    [skip] {ggufName} (no mapping)");
                continue;
            }

            if (cpuOnlyHfNames.Contains(hfName))
            {
                _cpuGgufTensors[hfName] = (ggufName, info.Shape);
                Console.WriteLine($"\n    [cpu] {hfName} ({ggufName}): {string.Join("x", info.Shape)} {info.Type}");
                continue;
            }

            long totalElements = info.ElementCount;

            if (info.Type is GgmlType.I32 or GgmlType.I64)
            {
                // INT32 tensor (rare)
                ulong byteSize = (ulong)(totalElements * sizeof(int));
                Console.Write($"\n    [{_tensors.Count}] {hfName}: {info.Type} {string.Join("x", info.Shape)} => {byteSize / (1024 * 1024)}MB INT32");
                var data = _ggufFile.ReadTensorAsInt32(ggufName);
                UploadTensorInt32(hfName, data, info.Shape);
                _totalUploadedBytes += byteSize;
            }
            else if (info.Type is GgmlType.F32 && totalElements <= 65536)
            {
                // Small F32 tensors (norms, scalars) - keep as F32 on GPU
                ulong byteSize = (ulong)(totalElements * sizeof(float));
                Console.Write($"\n    [{_tensors.Count}] {hfName}: F32 {string.Join("x", info.Shape)} => {byteSize / (1024 * 1024)}MB F32");
                var data = _ggufFile.ReadTensorAsFloat32(ggufName);
                UploadTensor(hfName, data, info.Shape);
                _totalUploadedBytes += byteSize;
            }
            else if (info.Type is GgmlType.BF16)
            {
                if (RequiresGgufFP32(hfName, totalElements))
                {
                    // Small BF16 tensors (norms, scalars) -> FP32 on GPU
                    ulong byteSize = (ulong)(totalElements * sizeof(float));
                    Console.Write($"\n    [{_tensors.Count}] {hfName}: BF16 {string.Join("x", info.Shape)} => {byteSize / (1024 * 1024)}MB FP32(conv)");
                    var data = _ggufFile.ReadTensorAsFloat32(ggufName);
                    UploadTensor(hfName, data, info.Shape);
                    _totalUploadedBytes += byteSize;
                }
                else
                {
                    // BF16 weight tensors => upload as raw uint16 (GPU-side dequant via u<<16)
                    ulong byteSize = (ulong)(totalElements * sizeof(ushort));
                    Console.Write($"\n    [{_tensors.Count}] {hfName}: BF16 {string.Join("x", info.Shape)} => {byteSize / (1024 * 1024)}MB BF16-GPU");

                    var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);
                    const int chunkElements = 32 * 1024 * 1024;

                    _ggufFile.ReadTensorAsRawUint16Chunked(ggufName, chunkElements, (chunk, validCount, elementOffset) =>
                    {
                        ulong destByteOffset = (ulong)elementOffset * sizeof(ushort);
                        _bufferManager.UploadToDeviceBufferChunkedAtOffset(device, chunk.AsSpan(0, validCount), destByteOffset);
                    });

                    _tensors[hfName] = new GpuTensor(device, deviceMem, info.Shape,
                        (int)Math.Min(totalElements, int.MaxValue), byteSize, IsBF16: true);
                    _totalUploadedBytes += byteSize;
                }
            }
            else if (info.Type is GgmlType.Q8_0)
            {
                // Q8_0 split layout: [scales: FP16 as uint16[totalBlocks]] [quants: int8 packed as uint32[totalElements/4]]
                long totalBlocks = totalElements / 32;
                long scaleBytes = totalBlocks * sizeof(ushort);
                long scaleBytesAligned = (scaleBytes + 3) & ~3L; // align to 4 bytes for uint32 access
                long quantWords = totalElements / 4;
                long quantOffsetWords = scaleBytesAligned / sizeof(uint);
                ulong byteSize = (ulong)scaleBytesAligned + (ulong)(quantWords * sizeof(uint));
                Console.Write($"\n    [{_tensors.Count}] {hfName}: Q8_0 {string.Join("x", info.Shape)} => {byteSize / (1024 * 1024)}MB Q8_0-Split");

                var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);
                const int chunkBlocks = 1024 * 1024;

                _ggufFile.ReadQ8_0SplitChunked(ggufName, chunkBlocks,
                    (scaleData, validCount, scaleOff) =>
                    {
                        // Upload FP16 scales at scale section offset
                        ulong destByteOffset = (ulong)scaleOff * sizeof(ushort);
                        _bufferManager.UploadToDeviceBufferChunkedAtOffset(device,
                            scaleData.AsSpan(0, validCount), destByteOffset);
                    },
                    (quantData, validWords, quantOff) =>
                    {
                        // Upload packed int8 quants at quant section offset
                        ulong destByteOffset = (ulong)scaleBytesAligned + (ulong)quantOff * sizeof(uint);
                        _bufferManager.UploadToDeviceBufferChunkedAtOffset(device,
                            quantData.AsSpan(0, validWords), destByteOffset);
                    });

                _tensors[hfName] = new GpuTensor(device, deviceMem, info.Shape,
                    (int)Math.Min(totalElements, int.MaxValue), byteSize, IsQ8_0: true,
                    Q8_0QuantWordOffset: (uint)quantOffsetWords);
                _totalUploadedBytes += byteSize;
            }
            else
            {
                // F16/F32 weight tensors => upload as FP16
                ulong byteSize = (ulong)(totalElements * sizeof(ushort));
                Console.Write($"\n    [{_tensors.Count}] {hfName}: {info.Type} {string.Join("x", info.Shape)} => {byteSize / (1024 * 1024)}MB FP16-GPU");

                var (device, deviceMem) = _bufferManager.CreateDeviceBuffer(byteSize);
                const int chunkElements = 32 * 1024 * 1024;

                _ggufFile.ReadTensorAsHalfChunked(ggufName, chunkElements, (chunk, validCount, elementOffset) =>
                {
                    ulong destByteOffset = (ulong)elementOffset * sizeof(ushort);
                    _bufferManager.UploadToDeviceBufferChunkedAtOffset(device, chunk.AsSpan(0, validCount), destByteOffset);
                });

                _tensors[hfName] = new GpuTensor(device, deviceMem, info.Shape,
                    (int)Math.Min(totalElements, int.MaxValue), byteSize, IsFP16: true);
                _totalUploadedBytes += byteSize;
            }

            Console.Write($"\r  Loading model weights... {_totalUploadedBytes / (1024 * 1024)}MB ({_tensors.Count} tensors)    ");
        }

        // Release mmap if no CPU-side tensor lookups are needed
        if (_cpuGgufTensors.Count == 0)
        {
            _ggufFile.Dispose();
            _ggufFile = null;
        }
    }

    /// <summary>
    /// Map GGUF tensor name to HF-convention name used by TransformerEngine.
    /// Returns null if the tensor should be skipped (e.g., rope_freqs).
    /// </summary>
    private static string? MapGgufToHfName(string ggufName, string prefix)
    {
        // Global tensors
        if (ggufName == "token_embd.weight")
            return prefix + "embed_tokens.weight";
        if (ggufName == "per_layer_token_embd.weight")
            return prefix + "embed_tokens_per_layer.weight";
        if (ggufName == "output_norm.weight")
            return prefix + "norm.weight";
        if (ggufName == "per_layer_model_proj.weight")
            return prefix + "per_layer_model_projection.weight";
        if (ggufName == "per_layer_proj_norm.weight")
            return prefix + "per_layer_projection_norm.weight";
        if (ggufName == "rope_freqs.weight")
            return prefix + "rope_freqs.weight"; // Proportional RoPE freq_factors for full attention layers

        // Per-layer tensors: blk.{i}.suffix -> layers.{i}.hf_suffix
        if (!ggufName.StartsWith("blk.", StringComparison.Ordinal))
            return null;

        // Parse "blk.{i}.suffix"
        int dotAfterBlk = ggufName.IndexOf('.', 4);
        if (dotAfterBlk < 0) return null;
        string layerIdx = ggufName[4..dotAfterBlk];
        string suffix = ggufName[(dotAfterBlk + 1)..];

        string? hfSuffix = suffix switch
        {
            "attn_norm.weight" => "input_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
            "post_attention_norm.weight" => "post_attention_layernorm.weight",
            "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
            "inp_gate.weight" => "per_layer_input_gate.weight",
            "proj.weight" => "per_layer_projection.weight",
            "post_norm.weight" => "post_per_layer_input_norm.weight",
            // TransformerEngine uses "layer_scalar" (no .weight suffix)
            "layer_output_scale.weight" => "layer_scalar",
            _ => null,
        };

        if (hfSuffix is null) return null;
        return $"{prefix}layers.{layerIdx}.{hfSuffix}";
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        foreach (var tensor in _tensors.Values)
            _bufferManager.DestroyBuffer(tensor.Buffer, tensor.Memory);
        _tensors.Clear();

        foreach (var file in _cpuFiles)
            file.Dispose();
        _cpuFiles.Clear();
        _cpuTensors.Clear();

        _ggufFile?.Dispose();
        _ggufFile = null;
        _cpuGgufTensors.Clear();
    }
}

/// <summary>
/// GPU에 적재된 텐서의 참조 정보.
/// </summary>
public readonly record struct GpuTensor(
    Buffer Buffer,
    DeviceMemory Memory,
    int[] Shape,
    int ElementCount,
    ulong ByteSize,
    bool IsFP16 = false,
    bool IsBF16 = false,
    bool IsQ8_0 = false,
    uint Q8_0QuantWordOffset = 0);

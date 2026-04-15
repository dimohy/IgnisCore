using System.Buffers.Binary;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace IgnisCore.Model;

/// <summary>
/// SafeTensors 바이너리 포맷 파서. 메모리 맵 기반으로 대용량 모델 파일을 효율적으로 로딩한다.
/// </summary>
public sealed class SafeTensorsFile : IDisposable
{
    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private readonly long _dataOffset;
    private readonly Dictionary<string, TensorInfo> _tensors;
    private bool _disposed;

    public IReadOnlyDictionary<string, TensorInfo> Tensors => _tensors;
    public long DataOffset => _dataOffset;

    private SafeTensorsFile(MemoryMappedFile mmf, MemoryMappedViewAccessor accessor,
        long dataOffset, Dictionary<string, TensorInfo> tensors)
    {
        _mmf = mmf;
        _accessor = accessor;
        _dataOffset = dataOffset;
        _tensors = tensors;
    }

    public static SafeTensorsFile Open(string path)
    {
        var fileInfo = new FileInfo(path);
        var mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        var accessor = mmf.CreateViewAccessor(0, fileInfo.Length, MemoryMappedFileAccess.Read);

        // 첫 8바이트: 헤더 크기 (little-endian uint64)
        Span<byte> headerSizeBytes = stackalloc byte[8];
        accessor.ReadArray(0, headerSizeBytes.ToArray(), 0, 8);
        // ReadArray는 byte[]만 받으므로 수동으로 읽기
        long headerSize = ReadInt64LE(accessor, 0);

        // 헤더 JSON 파싱
        byte[] headerBytes = new byte[headerSize];
        accessor.ReadArray(8, headerBytes, 0, (int)headerSize);
        var headerJson = JsonDocument.Parse(headerBytes);

        long dataOffset = 8 + headerSize;
        var tensors = new Dictionary<string, TensorInfo>();

        foreach (var prop in headerJson.RootElement.EnumerateObject())
        {
            if (prop.Name is "__metadata__")
                continue;

            var dtype = ParseDType(prop.Value.GetProperty("dtype").GetString()!);
            var shapeArray = prop.Value.GetProperty("shape");
            var shape = new int[shapeArray.GetArrayLength()];
            for (int i = 0; i < shape.Length; i++)
                shape[i] = shapeArray[i].GetInt32();

            var offsets = prop.Value.GetProperty("data_offsets");
            long startOffset = offsets[0].GetInt64();
            long endOffset = offsets[1].GetInt64();

            tensors[prop.Name] = new TensorInfo(prop.Name, dtype, shape, startOffset, endOffset);
        }

        return new SafeTensorsFile(mmf, accessor, dataOffset, tensors);
    }

    /// <summary>
    /// 텐서 데이터를 FP32로 변환하여 반환한다. BF16 → FP32 변환을 지원한다.
    /// </summary>
    public float[] ReadTensorAsFloat32(string name)
    {
        var info = _tensors[name];
        long byteLength = info.EndOffset - info.StartOffset;
        long absoluteOffset = _dataOffset + info.StartOffset;

        return info.DType switch
        {
            DType.Float32 => ReadFloat32(absoluteOffset, byteLength),
            DType.Float16 => ReadFloat16AsFloat32(absoluteOffset, byteLength),
            DType.BFloat16 => ReadBFloat16AsFloat32(absoluteOffset, byteLength),
            _ => throw new NotSupportedException($"지원하지 않는 dtype: {info.DType}"),
        };
    }

    /// <summary>
    /// 텐서 원시 바이트를 읽는다.
    /// </summary>
    public byte[] ReadTensorRaw(string name)
    {
        var info = _tensors[name];
        long byteLength = info.EndOffset - info.StartOffset;
        long absoluteOffset = _dataOffset + info.StartOffset;

        byte[] data = new byte[byteLength];
        _accessor.ReadArray(absoluteOffset, data, 0, data.Length);
        return data;
    }

    /// <summary>
    /// Read tensor as IEEE FP16 (Half). BF16 is converted to FP16 via FP32 intermediate.
    /// Used for memory-efficient GPU upload (half the VRAM of FP32).
    /// </summary>
    public Half[] ReadTensorAsHalf(string name)
    {
        var info = _tensors[name];
        long byteLength = info.EndOffset - info.StartOffset;
        long absoluteOffset = _dataOffset + info.StartOffset;

        return info.DType switch
        {
            DType.Float16 => ReadFloat16Raw(absoluteOffset, byteLength),
            DType.BFloat16 => ReadBFloat16AsHalf(absoluteOffset, byteLength),
            DType.Float32 => ReadFloat32AsHalf(absoluteOffset, byteLength),
            _ => throw new NotSupportedException($"FP16 conversion not supported for dtype: {info.DType}"),
        };
    }

    /// <summary>
    /// Stream-read a tensor as FP16 (Half) in chunks, invoking a callback for each chunk.
    /// Supports tensors larger than Int32.MaxValue elements (e.g., embed_tokens_per_layer).
    /// </summary>
    public void ReadTensorAsHalfChunked(string name, int chunkElements, Action<Half[], long> onChunk)
    {
        var info = _tensors[name];
        long byteLength = info.EndOffset - info.StartOffset;
        long absoluteOffset = _dataOffset + info.StartOffset;
        int srcBytesPerElement = info.DType switch
        {
            DType.Float16 => 2,
            DType.BFloat16 => 2,
            DType.Float32 => 4,
            _ => throw new NotSupportedException($"FP16 conversion not supported for dtype: {info.DType}"),
        };

        long totalElements = byteLength / srcBytesPerElement;
        Half[] chunkBuf = new Half[chunkElements];
        byte[] rawBuf = new byte[(long)chunkElements * srcBytesPerElement];
        long elementOffset = 0;

        while (elementOffset < totalElements)
        {
            int thisCount = (int)Math.Min(chunkElements, totalElements - elementOffset);
            int thisRawBytes = thisCount * srcBytesPerElement;
            long fileOff = absoluteOffset + elementOffset * srcBytesPerElement;

            _accessor.ReadArray(fileOff, rawBuf, 0, thisRawBytes);

            switch (info.DType)
            {
                case DType.Float16:
                    MemoryMarshal.Cast<byte, Half>(rawBuf.AsSpan(0, thisRawBytes)).CopyTo(chunkBuf);
                    break;
                case DType.BFloat16:
                    for (int i = 0; i < thisCount; i++)
                    {
                        ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(rawBuf.AsSpan(i * 2));
                        float fp32 = BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
                        chunkBuf[i] = (Half)fp32;
                    }
                    break;
                case DType.Float32:
                    for (int i = 0; i < thisCount; i++)
                    {
                        float fp32 = BitConverter.Int32BitsToSingle(
                            BinaryPrimitives.ReadInt32LittleEndian(rawBuf.AsSpan(i * 4)));
                        chunkBuf[i] = (Half)fp32;
                    }
                    break;
            }

            onChunk(chunkBuf.AsSpan(0, thisCount).ToArray(), elementOffset);
            elementOffset += thisCount;
        }
    }

    public DType GetTensorDType(string name) => _tensors[name].DType;

    /// <summary>
    /// 텐서 데이터를 INT32 배열로 읽는다. GPTQ의 qweight/qzeros/g_idx 텐서용.
    /// </summary>
    public int[] ReadTensorAsInt32(string name)
    {
        var info = _tensors[name];
        long byteLength = info.EndOffset - info.StartOffset;
        long absoluteOffset = _dataOffset + info.StartOffset;

        int count = (int)(byteLength / 4);
        int[] result = new int[count];
        byte[] raw = new byte[byteLength];
        _accessor.ReadArray(absoluteOffset, raw, 0, raw.Length);
        System.Buffer.BlockCopy(raw, 0, result, 0, raw.Length);
        return result;
    }

    /// <summary>
    /// Stream tensor as FP32 in chunks using caller-provided reusable buffers.
    /// Avoids large managed heap allocations (LOH fragmentation).
    /// </summary>
    public void ReadTensorAsFloat32Chunked(string name, float[] floatBuffer, byte[] rawBuffer,
        Action<float[], int, long> onChunk)
    {
        var info = _tensors[name];
        long byteLength = info.EndOffset - info.StartOffset;
        long absoluteOffset = _dataOffset + info.StartOffset;
        int bytesPerElement = info.DType switch
        {
            DType.Float32 => 4,
            DType.Float16 => 2,
            DType.BFloat16 => 2,
            _ => throw new NotSupportedException($"FP32 streaming not supported for dtype: {info.DType}"),
        };

        long totalElements = byteLength / bytesPerElement;
        int chunkElements = floatBuffer.Length;
        long elementOffset = 0;

        while (elementOffset < totalElements)
        {
            int thisCount = (int)Math.Min(chunkElements, totalElements - elementOffset);
            int thisRawBytes = thisCount * bytesPerElement;
            long fileOff = absoluteOffset + elementOffset * bytesPerElement;

            _accessor.ReadArray(fileOff, rawBuffer, 0, thisRawBytes);

            switch (info.DType)
            {
                case DType.Float32:
                    System.Buffer.BlockCopy(rawBuffer, 0, floatBuffer, 0, thisRawBytes);
                    break;
                case DType.Float16:
                    for (int i = 0; i < thisCount; i++)
                    {
                        ushort halfBits = BinaryPrimitives.ReadUInt16LittleEndian(rawBuffer.AsSpan(i * 2));
                        floatBuffer[i] = (float)BitConverter.UInt16BitsToHalf(halfBits);
                    }
                    break;
                case DType.BFloat16:
                    for (int i = 0; i < thisCount; i++)
                    {
                        ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(rawBuffer.AsSpan(i * 2));
                        floatBuffer[i] = BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
                    }
                    break;
            }

            onChunk(floatBuffer, thisCount, elementOffset);
            elementOffset += thisCount;
        }
    }

    /// <summary>
    /// Stream tensor as INT32 in chunks using caller-provided reusable buffers.
    /// Avoids large managed heap allocations (LOH fragmentation).
    /// </summary>
    public void ReadTensorAsInt32Chunked(string name, int[] intBuffer, byte[] rawBuffer,
        Action<int[], int, long> onChunk)
    {
        var info = _tensors[name];
        long byteLength = info.EndOffset - info.StartOffset;
        long absoluteOffset = _dataOffset + info.StartOffset;
        long totalElements = byteLength / 4;
        int chunkElements = intBuffer.Length;
        long elementOffset = 0;

        while (elementOffset < totalElements)
        {
            int thisCount = (int)Math.Min(chunkElements, totalElements - elementOffset);
            int thisRawBytes = thisCount * 4;
            long fileOff = absoluteOffset + elementOffset * 4;

            _accessor.ReadArray(fileOff, rawBuffer, 0, thisRawBytes);
            System.Buffer.BlockCopy(rawBuffer, 0, intBuffer, 0, thisRawBytes);

            onChunk(intBuffer, thisCount, elementOffset);
            elementOffset += thisCount;
        }
    }

    /// <summary>
    /// 2D 임베딩 텐서에서 지정된 행(토큰 ID)만 읽어 FP32로 변환한다.
    /// BF16/FP16 텐서의 행 단위 lookup에 사용. GPU 메모리를 절약한다.
    /// </summary>
    public void ReadEmbeddingRows(string name, ReadOnlySpan<int> tokenIds, Span<float> output)
    {
        var info = _tensors[name];
        int dim = info.Shape[^1]; // 마지막 차원 = 행 크기
        int bytesPerElement = info.DType switch
        {
            DType.BFloat16 or DType.Float16 => 2,
            DType.Float32 => 4,
            _ => throw new NotSupportedException($"임베딩 lookup 미지원 dtype: {info.DType}"),
        };

        long absoluteBase = _dataOffset + info.StartOffset;
        int rowBytes = dim * bytesPerElement;
        byte[] rowBuf = new byte[rowBytes];

        for (int i = 0; i < tokenIds.Length; i++)
        {
            long rowOffset = absoluteBase + (long)tokenIds[i] * rowBytes;
            _accessor.ReadArray(rowOffset, rowBuf, 0, rowBytes);

            var outSlice = output.Slice(i * dim, dim);
            switch (info.DType)
            {
                case DType.BFloat16:
                    for (int j = 0; j < dim; j++)
                    {
                        ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(rowBuf.AsSpan(j * 2));
                        outSlice[j] = BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
                    }
                    break;
                case DType.Float16:
                    for (int j = 0; j < dim; j++)
                    {
                        ushort halfBits = BinaryPrimitives.ReadUInt16LittleEndian(rowBuf.AsSpan(j * 2));
                        outSlice[j] = (float)BitConverter.UInt16BitsToHalf(halfBits);
                    }
                    break;
                case DType.Float32:
                    rowBuf.AsSpan().CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(outSlice));
                    break;
            }
        }
    }

    private float[] ReadFloat32(long offset, long byteLength)
    {
        int count = (int)(byteLength / 4);
        float[] result = new float[count];
        byte[] raw = new byte[byteLength];
        _accessor.ReadArray(offset, raw, 0, raw.Length);

        System.Buffer.BlockCopy(raw, 0, result, 0, raw.Length);
        return result;
    }

    private float[] ReadFloat16AsFloat32(long offset, long byteLength)
    {
        int count = (int)(byteLength / 2);
        float[] result = new float[count];
        byte[] raw = new byte[byteLength];
        _accessor.ReadArray(offset, raw, 0, raw.Length);

        for (int i = 0; i < count; i++)
        {
            ushort halfBits = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2));
            result[i] = (float)BitConverter.UInt16BitsToHalf(halfBits);
        }
        return result;
    }

    private float[] ReadBFloat16AsFloat32(long offset, long byteLength)
    {
        int count = (int)(byteLength / 2);
        float[] result = new float[count];
        byte[] raw = new byte[byteLength];
        _accessor.ReadArray(offset, raw, 0, raw.Length);

        for (int i = 0; i < count; i++)
        {
            // BFloat16 → Float32: 상위 16비트에 배치
            ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2));
            uint fp32Bits = (uint)bf16 << 16;
            result[i] = BitConverter.UInt32BitsToSingle(fp32Bits);
        }
        return result;
    }

    private Half[] ReadFloat16Raw(long offset, long byteLength)
    {
        int count = (int)(byteLength / 2);
        Half[] result = new Half[count];
        byte[] raw = new byte[byteLength];
        _accessor.ReadArray(offset, raw, 0, raw.Length);
        System.Buffer.BlockCopy(raw, 0, result, 0, raw.Length);
        return result;
    }

    private Half[] ReadBFloat16AsHalf(long offset, long byteLength)
    {
        int count = (int)(byteLength / 2);
        Half[] result = new Half[count];
        byte[] raw = new byte[byteLength];
        _accessor.ReadArray(offset, raw, 0, raw.Length);

        for (int i = 0; i < count; i++)
        {
            ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2));
            // BF16 → FP32 → FP16 (lossy but acceptable for embeddings)
            float fp32 = BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
            result[i] = (Half)fp32;
        }
        return result;
    }

    private Half[] ReadFloat32AsHalf(long offset, long byteLength)
    {
        int count = (int)(byteLength / 4);
        Half[] result = new Half[count];
        byte[] raw = new byte[byteLength];
        _accessor.ReadArray(offset, raw, 0, raw.Length);

        for (int i = 0; i < count; i++)
        {
            float fp32 = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(raw.AsSpan(i * 4)));
            result[i] = (Half)fp32;
        }
        return result;
    }

    private static long ReadInt64LE(MemoryMappedViewAccessor accessor, long position)
    {
        byte[] bytes = new byte[8];
        accessor.ReadArray(position, bytes, 0, 8);
        return BinaryPrimitives.ReadInt64LittleEndian(bytes);
    }

    private static DType ParseDType(string dtype) => dtype switch
    {
        "F32" => DType.Float32,
        "F16" => DType.Float16,
        "BF16" => DType.BFloat16,
        "I32" => DType.Int32,
        "I64" => DType.Int64,
        "U8" => DType.UInt8,
        "BOOL" => DType.Bool,
        _ => throw new NotSupportedException($"지원하지 않는 dtype: {dtype}"),
    };

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _accessor.Dispose();
        _mmf.Dispose();
    }
}

public enum DType
{
    Float32,
    Float16,
    BFloat16,
    Int32,
    Int64,
    UInt8,
    Bool,
}

public readonly record struct TensorInfo(
    string Name,
    DType DType,
    int[] Shape,
    long StartOffset,
    long EndOffset)
{
    public long ByteLength => EndOffset - StartOffset;
    public int ElementCount => Shape.Aggregate(1, (a, b) => a * b);
}

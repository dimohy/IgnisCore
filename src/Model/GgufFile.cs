using System.Buffers.Binary;
using System.IO.MemoryMappedFiles;
using System.Text;

namespace IgnisCore.Model;

/// <summary>
/// GGUF binary format reader. Memory-mapped for efficient access.
/// Supports GGUF v2/v3 files produced by llama.cpp convert_hf_to_gguf.py.
/// </summary>
public sealed class GgufFile : IDisposable
{
    private const uint GgufMagic = 0x46554747; // "GGUF" in LE
    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private readonly long _dataOffset;
    private readonly Dictionary<string, GgufTensorInfo> _tensors;
    private readonly Dictionary<string, object> _metadata;
    private bool _disposed;

    public IReadOnlyDictionary<string, GgufTensorInfo> Tensors => _tensors;
    public IReadOnlyDictionary<string, object> Metadata => _metadata;
    public long DataOffset => _dataOffset;

    private GgufFile(MemoryMappedFile mmf, MemoryMappedViewAccessor accessor,
        long dataOffset, Dictionary<string, GgufTensorInfo> tensors,
        Dictionary<string, object> metadata)
    {
        _mmf = mmf;
        _accessor = accessor;
        _dataOffset = dataOffset;
        _tensors = tensors;
        _metadata = metadata;
    }

    public static GgufFile Open(string path)
    {
        var fileInfo = new FileInfo(path);
        var mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        var accessor = mmf.CreateViewAccessor(0, fileInfo.Length, MemoryMappedFileAccess.Read);

        // Read header
        uint magic = ReadU32(accessor, 0);
        if (magic != GgufMagic)
            throw new InvalidOperationException($"Invalid GGUF magic: 0x{magic:X8}");

        uint version = ReadU32(accessor, 4);
        if (version is not (2 or 3))
            throw new InvalidOperationException($"Unsupported GGUF version: {version}");

        ulong tensorCount = ReadU64(accessor, 8);
        ulong kvCount = ReadU64(accessor, 16);

        // Parse metadata
        long offset = 24;
        var metadata = new Dictionary<string, object>();
        for (ulong i = 0; i < kvCount; i++)
        {
            string key = ReadString(accessor, ref offset);
            uint valueType = ReadU32(accessor, offset);
            offset += 4;
            object value = ReadValue(accessor, (GgufValueType)valueType, ref offset);
            metadata[key] = value;
        }

        // Parse tensor info
        var tensors = new Dictionary<string, GgufTensorInfo>();
        for (ulong i = 0; i < tensorCount; i++)
        {
            string name = ReadString(accessor, ref offset);
            uint nDims = ReadU32(accessor, offset);
            offset += 4;
            var dims = new long[nDims];
            for (int d = 0; d < (int)nDims; d++)
            {
                dims[d] = (long)ReadU64(accessor, offset);
                offset += 8;
            }
            uint dtype = ReadU32(accessor, offset);
            offset += 4;
            ulong tensorOffset = ReadU64(accessor, offset);
            offset += 8;

            // GGUF dims are reversed from HF convention; reverse to [outer..inner]
            Array.Reverse(dims);

            tensors[name] = new GgufTensorInfo(name, (GgmlType)dtype, dims, (long)tensorOffset);
        }

        // Compute data offset with alignment
        int alignment = 32;
        if (metadata.TryGetValue("general.alignment", out var alignVal))
            alignment = Convert.ToInt32(alignVal);
        long padding = offset % alignment;
        long dataOffset = padding == 0 ? offset : offset + (alignment - padding);

        return new GgufFile(mmf, accessor, dataOffset, tensors, metadata);
    }

    /// <summary>
    /// Read tensor data as FP32 array. Handles F16, BF16, F32 types.
    /// </summary>
    public float[] ReadTensorAsFloat32(string name)
    {
        var info = _tensors[name];
        long physicalOffset = _dataOffset + info.Offset;
        long numElements = info.ElementCount;

        return info.Type switch
        {
            GgmlType.F32 => ReadF32(physicalOffset, numElements),
            GgmlType.F16 => ReadF16AsF32(physicalOffset, numElements),
            GgmlType.BF16 => ReadBF16AsF32(physicalOffset, numElements),
            GgmlType.Q8_0 => ReadQ8_0AsF32(physicalOffset, numElements),
            _ => throw new NotSupportedException($"ReadTensorAsFloat32 unsupported for type: {info.Type}"),
        };
    }

    /// <summary>
    /// Read tensor data as INT32 array.
    /// </summary>
    public int[] ReadTensorAsInt32(string name)
    {
        var info = _tensors[name];
        long physicalOffset = _dataOffset + info.Offset;
        long numElements = info.ElementCount;

        return info.Type switch
        {
            GgmlType.I32 => ReadI32(physicalOffset, numElements),
            _ => throw new NotSupportedException($"ReadTensorAsInt32 unsupported for type: {info.Type}"),
        };
    }

    /// <summary>
    /// Streaming read of tensor data as FP16 (Half) chunks.
    /// BF16 data is converted to FP16 on the fly.
    /// </summary>
    public void ReadTensorAsHalfChunked(string name, int chunkElements, Action<Half[], int, long> onChunk)
    {
        var info = _tensors[name];
        long physicalOffset = _dataOffset + info.Offset;
        long totalElements = info.ElementCount;

        // Q8_0 uses block-based layout — delegate to specialized reader
        if (info.Type == GgmlType.Q8_0)
        {
            ReadQ8_0AsHalfChunked(physicalOffset, totalElements, chunkElements, onChunk);
            return;
        }

        int bytesPerElement = info.Type switch
        {
            GgmlType.F16 or GgmlType.BF16 => 2,
            GgmlType.F32 => 4,
            _ => throw new NotSupportedException($"ReadTensorAsHalfChunked unsupported for type: {info.Type}"),
        };

        var chunkBuf = new Half[chunkElements];
        var rawBuf = new byte[chunkElements * bytesPerElement];
        long elementOffset = 0;

        while (elementOffset < totalElements)
        {
            int thisCount = (int)Math.Min(chunkElements, totalElements - elementOffset);
            int rawBytes = thisCount * bytesPerElement;
            _accessor.ReadArray(physicalOffset + elementOffset * bytesPerElement, rawBuf, 0, rawBytes);

            switch (info.Type)
            {
                case GgmlType.BF16:
                    for (int i = 0; i < thisCount; i++)
                    {
                        ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(rawBuf.AsSpan(i * 2));
                        float fp32 = BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
                        chunkBuf[i] = (Half)fp32;
                    }
                    break;
                case GgmlType.F16:
                    var rawSpan = rawBuf.AsSpan(0, rawBytes);
                    var halfSpan = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(rawSpan);
                    halfSpan[..thisCount].CopyTo(chunkBuf);
                    break;
                case GgmlType.F32:
                    for (int i = 0; i < thisCount; i++)
                    {
                        float fp32 = BinaryPrimitives.ReadSingleLittleEndian(rawBuf.AsSpan(i * 4));
                        chunkBuf[i] = (Half)fp32;
                    }
                    break;
            }

            onChunk(chunkBuf, thisCount, elementOffset);
            elementOffset += thisCount;
        }
    }

    /// <summary>
    /// Streaming read of Q8_0 tensor data as padded 36-byte blocks (9 × uint32 each).
    /// Each block: word[0] = FP16 scale (lower 16 bits), word[1..8] = 32 int8 quants (4 per word).
    /// The callback receives (uint[] chunk, int validWords, long wordOffset).
    /// </summary>
    public void ReadQ8_0AsPaddedUint32Chunked(string name, int chunkBlocks, Action<uint[], int, long> onChunk)
    {
        var info = _tensors[name];
        if (info.Type != GgmlType.Q8_0)
            throw new NotSupportedException($"ReadQ8_0AsPaddedUint32Chunked requires Q8_0 type, got: {info.Type}");

        long physicalOffset = _dataOffset + info.Offset;
        long totalElements = info.ElementCount;
        long totalBlocks = totalElements / Q8_0_BlockSize;

        int wordsPerChunk = chunkBlocks * 9; // 9 uint32 per padded block
        var chunkBuf = new uint[wordsPerChunk];
        var rawBuf = new byte[chunkBlocks * Q8_0_BytesPerBlock]; // 34 bytes per block
        long blockOffset = 0;
        long wordOffset = 0;

        while (blockOffset < totalBlocks)
        {
            int thisBlocks = (int)Math.Min(chunkBlocks, totalBlocks - blockOffset);
            int rawBytes = thisBlocks * Q8_0_BytesPerBlock;
            _accessor.ReadArray(physicalOffset + blockOffset * Q8_0_BytesPerBlock, rawBuf, 0, rawBytes);

            // Repack: 34-byte Q8_0 blocks → 36-byte (9×uint32) padded blocks
            for (int b = 0; b < thisBlocks; b++)
            {
                int srcOff = b * Q8_0_BytesPerBlock;
                int dstOff = b * 9;

                // Word[0]: FP16 scale in lower 16 bits, upper 16 bits zero
                chunkBuf[dstOff] = (uint)rawBuf[srcOff] | ((uint)rawBuf[srcOff + 1] << 8);

                // Word[1..8]: 4 int8 quants packed per uint32
                for (int w = 0; w < 8; w++)
                {
                    int qOff = srcOff + 2 + w * 4;
                    chunkBuf[dstOff + 1 + w] = (uint)rawBuf[qOff]
                        | ((uint)rawBuf[qOff + 1] << 8)
                        | ((uint)rawBuf[qOff + 2] << 16)
                        | ((uint)rawBuf[qOff + 3] << 24);
                }
            }

            int thisWords = thisBlocks * 9;
            onChunk(chunkBuf, thisWords, wordOffset);
            wordOffset += thisWords;
            blockOffset += thisBlocks;
        }
    }

    /// <summary>
    /// Streaming read of Q8_0 tensor data in compact 34-byte native format (no padding).
    /// Each block: 2 bytes FP16 scale + 32 bytes int8 quants = 34 bytes.
    /// The callback receives (byte[] chunk, int validBytes, long byteOffset).
    /// </summary>
    public void ReadQ8_0CompactChunked(string name, int chunkBlocks, Action<byte[], int, long> onChunk)
    {
        var info = _tensors[name];
        if (info.Type != GgmlType.Q8_0)
            throw new NotSupportedException($"ReadQ8_0CompactChunked requires Q8_0 type, got: {info.Type}");

        long physicalOffset = _dataOffset + info.Offset;
        long totalElements = info.ElementCount;
        long totalBlocks = totalElements / Q8_0_BlockSize;

        int bytesPerChunk = chunkBlocks * Q8_0_BytesPerBlock;
        var rawBuf = new byte[bytesPerChunk];
        long blockOffset = 0;
        long byteOffset = 0;

        while (blockOffset < totalBlocks)
        {
            int thisBlocks = (int)Math.Min(chunkBlocks, totalBlocks - blockOffset);
            int rawBytes = thisBlocks * Q8_0_BytesPerBlock;
            _accessor.ReadArray(physicalOffset + blockOffset * Q8_0_BytesPerBlock, rawBuf, 0, rawBytes);

            onChunk(rawBuf, rawBytes, byteOffset);
            byteOffset += rawBytes;
            blockOffset += thisBlocks;
        }
    }

    /// <summary>
    /// Split-layout Q8_0 read: scales and quants in separate contiguous sections.
    /// GPU buffer layout: [scales: FP16 packed as uint16[totalBlocks]] [quants: int8[totalElements] packed as uint32[totalElements/4]]
    /// onScaleChunk: receives (ushort[], validCount, scaleValueOffset)
    /// onQuantChunk: receives (uint[], validWords, quantWordOffset)
    /// </summary>
    public void ReadQ8_0SplitChunked(string name, int chunkBlocks,
        Action<ushort[], int, long> onScaleChunk,
        Action<uint[], int, long> onQuantChunk)
    {
        var info = _tensors[name];
        if (info.Type != GgmlType.Q8_0)
            throw new NotSupportedException($"ReadQ8_0SplitChunked requires Q8_0 type, got: {info.Type}");

        long physicalOffset = _dataOffset + info.Offset;
        long totalElements = info.ElementCount;
        long totalBlocks = totalElements / Q8_0_BlockSize;

        var rawBuf = new byte[chunkBlocks * Q8_0_BytesPerBlock];
        var scaleBuf = new ushort[chunkBlocks];
        var quantBuf = new uint[chunkBlocks * 8]; // 8 uint32 per block (32 int8 / 4)

        long blockOffset = 0;
        long scaleValueOffset = 0;
        long quantWordOffset = 0;

        while (blockOffset < totalBlocks)
        {
            int thisBlocks = (int)Math.Min(chunkBlocks, totalBlocks - blockOffset);
            int rawBytes = thisBlocks * Q8_0_BytesPerBlock;
            _accessor.ReadArray(physicalOffset + blockOffset * Q8_0_BytesPerBlock, rawBuf, 0, rawBytes);

            for (int b = 0; b < thisBlocks; b++)
            {
                int srcOff = b * Q8_0_BytesPerBlock;

                // FP16 scale (2 bytes, little-endian)
                scaleBuf[b] = (ushort)(rawBuf[srcOff] | (rawBuf[srcOff + 1] << 8));

                // 8 uint32, each packing 4 consecutive int8 quants
                int qDst = b * 8;
                for (int w = 0; w < 8; w++)
                {
                    int qOff = srcOff + 2 + w * 4;
                    quantBuf[qDst + w] = (uint)rawBuf[qOff]
                        | ((uint)rawBuf[qOff + 1] << 8)
                        | ((uint)rawBuf[qOff + 2] << 16)
                        | ((uint)rawBuf[qOff + 3] << 24);
                }
            }

            onScaleChunk(scaleBuf, thisBlocks, scaleValueOffset);
            onQuantChunk(quantBuf, thisBlocks * 8, quantWordOffset);

            scaleValueOffset += thisBlocks;
            quantWordOffset += thisBlocks * 8;
            blockOffset += thisBlocks;
        }
    }

    /// <summary>
    /// Streaming read of BF16/F16 tensor data as raw uint16 chunks (no conversion).
    /// Keeps BF16 bits intact for GPU-side dequantization via (u &lt;&lt; 16).
    /// </summary>
    public void ReadTensorAsRawUint16Chunked(string name, int chunkElements, Action<ushort[], int, long> onChunk)
    {
        var info = _tensors[name];
        if (info.Type is not (GgmlType.BF16 or GgmlType.F16))
            throw new NotSupportedException($"ReadTensorAsRawUint16Chunked requires BF16 or F16 type, got: {info.Type}");

        long physicalOffset = _dataOffset + info.Offset;
        long totalElements = info.ElementCount;

        var chunkBuf = new ushort[chunkElements];
        var rawBuf = new byte[chunkElements * 2];
        long elementOffset = 0;

        while (elementOffset < totalElements)
        {
            int thisCount = (int)Math.Min(chunkElements, totalElements - elementOffset);
            int rawBytes = thisCount * 2;
            _accessor.ReadArray(physicalOffset + elementOffset * 2, rawBuf, 0, rawBytes);

            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(rawBuf.AsSpan(0, rawBytes))
                .Slice(0, thisCount).CopyTo(chunkBuf);

            onChunk(chunkBuf, thisCount, elementOffset);
            elementOffset += thisCount;
        }
    }

    /// <summary>
    /// Read embedding rows by token IDs, returning FP32 data.
    /// Row dimension is dims[^1] (last dimension).
    /// </summary>
    public void ReadEmbeddingRows(string name, ReadOnlySpan<int> tokenIds, Span<float> output)
    {
        var info = _tensors[name];
        int dim = (int)info.Dims[^1]; // last dimension = row size
        // Q8_0 uses block-based layout — delegate to specialized reader
        if (info.Type == GgmlType.Q8_0)
        {
            ReadQ8_0EmbeddingRows(info, tokenIds, output);
            return;
        }

        int bytesPerElement = info.Type switch
        {
            GgmlType.F16 or GgmlType.BF16 => 2,
            GgmlType.F32 => 4,
            _ => throw new NotSupportedException($"Embedding lookup unsupported for type: {info.Type}"),
        };

        long physicalBase = _dataOffset + info.Offset;
        int rowBytes = dim * bytesPerElement;
        byte[] rowBuf = new byte[rowBytes];

        for (int i = 0; i < tokenIds.Length; i++)
        {
            long rowOffset = physicalBase + (long)tokenIds[i] * rowBytes;
            _accessor.ReadArray(rowOffset, rowBuf, 0, rowBytes);

            var outSlice = output.Slice(i * dim, dim);
            switch (info.Type)
            {
                case GgmlType.BF16:
                    for (int j = 0; j < dim; j++)
                    {
                        ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(rowBuf.AsSpan(j * 2));
                        outSlice[j] = BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
                    }
                    break;
                case GgmlType.F16:
                    for (int j = 0; j < dim; j++)
                    {
                        ushort halfBits = BinaryPrimitives.ReadUInt16LittleEndian(rowBuf.AsSpan(j * 2));
                        outSlice[j] = (float)BitConverter.UInt16BitsToHalf(halfBits);
                    }
                    break;
                case GgmlType.F32:
                    rowBuf.AsSpan().CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(outSlice));
                    break;
            }
        }
    }

    /// <summary>
    /// Get a metadata value by key, with type conversion.
    /// </summary>
    public T GetMetadata<T>(string key, T defaultValue = default!)
    {
        if (!_metadata.TryGetValue(key, out var val))
            return defaultValue;
        return (T)Convert.ChangeType(val, typeof(T));
    }

    public bool HasTensor(string name) => _tensors.ContainsKey(name);

    // ─── Q8_0 dequantization helpers ───
    // Q8_0 block: 32 elements = 1 FP16 scale (2 bytes) + 32 int8 values (32 bytes) = 34 bytes
    private const int Q8_0_BlockSize = 32;
    private const int Q8_0_BytesPerBlock = 34; // sizeof(half) + 32 * sizeof(int8)

    private float[] ReadQ8_0AsF32(long offset, long numElements)
    {
        long numBlocks = numElements / Q8_0_BlockSize;
        var result = new float[numElements];
        var blockBuf = new byte[Q8_0_BytesPerBlock];

        for (long b = 0; b < numBlocks; b++)
        {
            _accessor.ReadArray(offset + b * Q8_0_BytesPerBlock, blockBuf, 0, Q8_0_BytesPerBlock);
            ushort scaleBits = BinaryPrimitives.ReadUInt16LittleEndian(blockBuf);
            float scale = (float)BitConverter.UInt16BitsToHalf(scaleBits);

            int baseIdx = (int)(b * Q8_0_BlockSize);
            for (int j = 0; j < Q8_0_BlockSize; j++)
            {
                result[baseIdx + j] = scale * (sbyte)blockBuf[2 + j];
            }
        }
        return result;
    }

    private void ReadQ8_0AsHalfChunked(long physicalOffset, long totalElements, int chunkElements, Action<Half[], int, long> onChunk)
    {
        // Round chunkElements down to block boundary
        chunkElements = (chunkElements / Q8_0_BlockSize) * Q8_0_BlockSize;
        if (chunkElements == 0) chunkElements = Q8_0_BlockSize;

        long totalBlocks = totalElements / Q8_0_BlockSize;
        int blocksPerChunk = chunkElements / Q8_0_BlockSize;
        var chunkBuf = new Half[chunkElements];
        var rawBuf = new byte[blocksPerChunk * Q8_0_BytesPerBlock];
        long elementOffset = 0;
        long blockOffset = 0;

        while (blockOffset < totalBlocks)
        {
            int thisBlocks = (int)Math.Min(blocksPerChunk, totalBlocks - blockOffset);
            int thisElements = thisBlocks * Q8_0_BlockSize;
            int rawBytes = thisBlocks * Q8_0_BytesPerBlock;
            _accessor.ReadArray(physicalOffset + blockOffset * Q8_0_BytesPerBlock, rawBuf, 0, rawBytes);

            for (int b = 0; b < thisBlocks; b++)
            {
                int bOff = b * Q8_0_BytesPerBlock;
                ushort scaleBits = BinaryPrimitives.ReadUInt16LittleEndian(rawBuf.AsSpan(bOff));
                float scale = (float)BitConverter.UInt16BitsToHalf(scaleBits);

                int elemBase = b * Q8_0_BlockSize;
                for (int j = 0; j < Q8_0_BlockSize; j++)
                {
                    chunkBuf[elemBase + j] = (Half)(scale * (sbyte)rawBuf[bOff + 2 + j]);
                }
            }

            onChunk(chunkBuf, thisElements, elementOffset);
            elementOffset += thisElements;
            blockOffset += thisBlocks;
        }
    }

    private void ReadQ8_0EmbeddingRows(GgufTensorInfo info, ReadOnlySpan<int> tokenIds, Span<float> output)
    {
        int dim = (int)info.Dims[^1]; // last dimension = row size
        int blocksPerRow = dim / Q8_0_BlockSize;
        int rowBytes = blocksPerRow * Q8_0_BytesPerBlock;
        long physicalBase = _dataOffset + info.Offset;
        byte[] rowBuf = new byte[rowBytes];

        for (int i = 0; i < tokenIds.Length; i++)
        {
            long rowOffset = physicalBase + (long)tokenIds[i] * rowBytes;
            _accessor.ReadArray(rowOffset, rowBuf, 0, rowBytes);

            var outSlice = output.Slice(i * dim, dim);
            for (int b = 0; b < blocksPerRow; b++)
            {
                int bOff = b * Q8_0_BytesPerBlock;
                ushort scaleBits = BinaryPrimitives.ReadUInt16LittleEndian(rowBuf.AsSpan(bOff));
                float scale = (float)BitConverter.UInt16BitsToHalf(scaleBits);

                int elemBase = b * Q8_0_BlockSize;
                for (int j = 0; j < Q8_0_BlockSize; j++)
                {
                    outSlice[elemBase + j] = scale * (sbyte)rowBuf[bOff + 2 + j];
                }
            }
        }
    }

    // ─── Private read helpers ───

    private float[] ReadF32(long offset, long count)
    {
        var result = new float[count];
        var raw = new byte[count * 4];
        _accessor.ReadArray(offset, raw, 0, raw.Length);
        Buffer.BlockCopy(raw, 0, result, 0, raw.Length);
        return result;
    }

    private float[] ReadF16AsF32(long offset, long count)
    {
        var result = new float[count];
        var raw = new byte[count * 2];
        _accessor.ReadArray(offset, raw, 0, raw.Length);
        for (int i = 0; i < (int)count; i++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2));
            result[i] = (float)BitConverter.UInt16BitsToHalf(bits);
        }
        return result;
    }

    private float[] ReadBF16AsF32(long offset, long count)
    {
        var result = new float[count];
        var raw = new byte[count * 2];
        _accessor.ReadArray(offset, raw, 0, raw.Length);
        for (int i = 0; i < (int)count; i++)
        {
            ushort bf16 = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2));
            result[i] = BitConverter.UInt32BitsToSingle((uint)bf16 << 16);
        }
        return result;
    }

    private int[] ReadI32(long offset, long count)
    {
        var result = new int[count];
        var raw = new byte[count * 4];
        _accessor.ReadArray(offset, raw, 0, raw.Length);
        Buffer.BlockCopy(raw, 0, result, 0, raw.Length);
        return result;
    }

    private static uint ReadU32(MemoryMappedViewAccessor acc, long offset)
    {
        Span<byte> buf = stackalloc byte[4];
        for (int i = 0; i < 4; i++) buf[i] = acc.ReadByte(offset + i);
        return BinaryPrimitives.ReadUInt32LittleEndian(buf);
    }

    private static ulong ReadU64(MemoryMappedViewAccessor acc, long offset)
    {
        Span<byte> buf = stackalloc byte[8];
        for (int i = 0; i < 8; i++) buf[i] = acc.ReadByte(offset + i);
        return BinaryPrimitives.ReadUInt64LittleEndian(buf);
    }

    private static string ReadString(MemoryMappedViewAccessor acc, ref long offset)
    {
        ulong len = ReadU64(acc, offset);
        offset += 8;
        var bytes = new byte[len];
        acc.ReadArray(offset, bytes, 0, (int)len);
        offset += (long)len;
        return Encoding.UTF8.GetString(bytes);
    }

    private static object ReadValue(MemoryMappedViewAccessor acc, GgufValueType type, ref long offset)
    {
        switch (type)
        {
            case GgufValueType.UInt8:
                byte u8 = acc.ReadByte(offset); offset += 1; return u8;
            case GgufValueType.Int8:
                sbyte i8 = (sbyte)acc.ReadByte(offset); offset += 1; return i8;
            case GgufValueType.UInt16:
                Span<byte> bu16 = stackalloc byte[2];
                for (int i = 0; i < 2; i++) bu16[i] = acc.ReadByte(offset + i);
                offset += 2;
                return BinaryPrimitives.ReadUInt16LittleEndian(bu16);
            case GgufValueType.Int16:
                Span<byte> s16 = stackalloc byte[2];
                for (int i = 0; i < 2; i++) s16[i] = acc.ReadByte(offset + i);
                offset += 2;
                return BinaryPrimitives.ReadInt16LittleEndian(s16);
            case GgufValueType.UInt32:
                uint u32 = ReadU32(acc, offset); offset += 4; return u32;
            case GgufValueType.Int32:
                Span<byte> s32 = stackalloc byte[4];
                for (int i = 0; i < 4; i++) s32[i] = acc.ReadByte(offset + i);
                offset += 4;
                return BinaryPrimitives.ReadInt32LittleEndian(s32);
            case GgufValueType.Float32:
                Span<byte> f32 = stackalloc byte[4];
                for (int i = 0; i < 4; i++) f32[i] = acc.ReadByte(offset + i);
                offset += 4;
                return BinaryPrimitives.ReadSingleLittleEndian(f32);
            case GgufValueType.Bool:
                bool b = acc.ReadByte(offset) != 0; offset += 1; return b;
            case GgufValueType.String:
                return ReadString(acc, ref offset);
            case GgufValueType.Array:
                uint elemType = ReadU32(acc, offset); offset += 4;
                ulong count = ReadU64(acc, offset); offset += 8;
                var arr = new object[count];
                for (ulong i = 0; i < count; i++)
                    arr[i] = ReadValue(acc, (GgufValueType)elemType, ref offset);
                return arr;
            case GgufValueType.UInt64:
                ulong u64 = ReadU64(acc, offset); offset += 8; return u64;
            case GgufValueType.Int64:
                Span<byte> s64 = stackalloc byte[8];
                for (int i = 0; i < 8; i++) s64[i] = acc.ReadByte(offset + i);
                offset += 8;
                return BinaryPrimitives.ReadInt64LittleEndian(s64);
            case GgufValueType.Float64:
                Span<byte> f64 = stackalloc byte[8];
                for (int i = 0; i < 8; i++) f64[i] = acc.ReadByte(offset + i);
                offset += 8;
                return BitConverter.Int64BitsToDouble(BinaryPrimitives.ReadInt64LittleEndian(f64));
            default:
                throw new NotSupportedException($"Unknown GGUF value type: {type}");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _accessor.Dispose();
        _mmf.Dispose();
    }
}

/// <summary>
/// GGML quantization type enum (matches llama.cpp ggml_type).
/// </summary>
public enum GgmlType : uint
{
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
}

/// <summary>
/// GGUF metadata value types.
/// </summary>
public enum GgufValueType : uint
{
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

/// <summary>
/// Tensor metadata from GGUF file.
/// </summary>
public readonly record struct GgufTensorInfo(
    string Name,
    GgmlType Type,
    long[] Dims,
    long Offset)
{
    public long ElementCount => Dims.Aggregate(1L, (a, b) => a * b);

    /// <summary>
    /// Byte size of this tensor's data in the file.
    /// </summary>
    public long ByteSize
    {
        get
        {
            var (blockSize, typeSize) = GgmlQuantSizes.Get(Type);
            return ElementCount * typeSize / blockSize;
        }
    }

    /// <summary>
    /// Convert GGUF dims to int[] shape for compatibility with existing code.
    /// </summary>
    public int[] Shape => Dims.Select(d => (int)d).ToArray();
}

/// <summary>
/// Block size and type size for GGML quantization types.
/// </summary>
public static class GgmlQuantSizes
{
    public static (int BlockSize, int TypeSize) Get(GgmlType type) => type switch
    {
        GgmlType.F32 => (1, 4),
        GgmlType.F16 => (1, 2),
        GgmlType.BF16 => (1, 2),
        GgmlType.F64 => (1, 8),
        GgmlType.I8 => (1, 1),
        GgmlType.I16 => (1, 2),
        GgmlType.I32 => (1, 4),
        GgmlType.I64 => (1, 8),
        GgmlType.Q4_0 => (32, 18),
        GgmlType.Q4_1 => (32, 20),
        GgmlType.Q5_0 => (32, 22),
        GgmlType.Q5_1 => (32, 24),
        GgmlType.Q8_0 => (32, 34),
        GgmlType.Q8_1 => (32, 40),
        GgmlType.Q2_K => (256, 84),
        GgmlType.Q3_K => (256, 110),
        GgmlType.Q4_K => (256, 144),
        GgmlType.Q5_K => (256, 176),
        GgmlType.Q6_K => (256, 210),
        GgmlType.Q8_K => (256, 388),
        _ => throw new NotSupportedException($"Unknown GGML type: {type}"),
    };
}

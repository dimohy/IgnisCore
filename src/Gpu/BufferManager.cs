using Silk.NET.Vulkan;

namespace IgnisCore.Gpu;

/// <summary>
/// GPU 버퍼 할당/해제, 스테이징→디바이스 로컬 전송을 관리한다.
/// </summary>
public sealed unsafe class BufferManager : IDisposable
{
    private readonly VulkanContext _ctx;
    private bool _disposed;

    public BufferManager(VulkanContext ctx) => _ctx = ctx;

    /// <summary>
    /// 지정된 용도와 메모리 속성으로 Vulkan 버퍼를 생성한다.
    /// </summary>
    public (Silk.NET.Vulkan.Buffer Buffer, DeviceMemory Memory) CreateBuffer(
        ulong size,
        BufferUsageFlags usage,
        MemoryPropertyFlags memoryProperties)
    {
        var bufferInfo = new BufferCreateInfo
        {
            SType = StructureType.BufferCreateInfo,
            Size = size,
            Usage = usage,
            SharingMode = SharingMode.Exclusive,
        };

        Silk.NET.Vulkan.Buffer buffer;
        var result = _ctx.Vk.CreateBuffer(_ctx.Device, &bufferInfo, null, &buffer);
        if (result is not Result.Success)
            throw new InvalidOperationException($"버퍼 생성 실패: {result}");

        MemoryRequirements memRequirements;
        _ctx.Vk.GetBufferMemoryRequirements(_ctx.Device, buffer, &memRequirements);

        // If buffer uses SHADER_DEVICE_ADDRESS, allocation must opt in via MemoryAllocateFlagsInfo.
        bool needsDeviceAddress = (usage & BufferUsageFlags.ShaderDeviceAddressBit) != 0;
        var flagsInfo = new MemoryAllocateFlagsInfo
        {
            SType = StructureType.MemoryAllocateFlagsInfo,
            Flags = MemoryAllocateFlags.DeviceAddressBit,
        };

        var allocInfo = new MemoryAllocateInfo
        {
            SType = StructureType.MemoryAllocateInfo,
            PNext = needsDeviceAddress ? &flagsInfo : null,
            AllocationSize = memRequirements.Size,
            MemoryTypeIndex = FindMemoryType(memRequirements.MemoryTypeBits, memoryProperties),
        };

        DeviceMemory memory;
        result = _ctx.Vk.AllocateMemory(_ctx.Device, &allocInfo, null, &memory);
        if (result is not Result.Success)
        {
            _ctx.Vk.DestroyBuffer(_ctx.Device, buffer, null);
            throw new InvalidOperationException($"메모리 할당 실패: {result}");
        }

        result = _ctx.Vk.BindBufferMemory(_ctx.Device, buffer, memory, 0);
        if (result is not Result.Success)
        {
            _ctx.Vk.FreeMemory(_ctx.Device, memory, null);
            _ctx.Vk.DestroyBuffer(_ctx.Device, buffer, null);
            throw new InvalidOperationException($"버퍼-메모리 바인딩 실패: {result}");
        }

        return (buffer, memory);
    }

    /// <summary>
    /// Host-visible 스테이징 버퍼를 생성한다.
    /// </summary>
    public (Silk.NET.Vulkan.Buffer Buffer, DeviceMemory Memory) CreateStagingBuffer(ulong size) =>
        CreateBuffer(
            size,
            BufferUsageFlags.TransferSrcBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);

    /// <summary>
    /// Device-local 스토리지 버퍼를 생성한다 (Compute Shader 용).
    /// ShaderDeviceAddressBit 포함 — GL_NV_cooperative_matrix2 decode funcs는
    /// buffer_reference 를 통해 A 행렬을 읽으므로 반드시 필요.
    /// </summary>
    public (Silk.NET.Vulkan.Buffer Buffer, DeviceMemory Memory) CreateDeviceBuffer(ulong size) =>
        CreateBuffer(
            size,
            BufferUsageFlags.StorageBufferBit | BufferUsageFlags.TransferDstBit |
                BufferUsageFlags.TransferSrcBit | BufferUsageFlags.ShaderDeviceAddressBit,
            MemoryPropertyFlags.DeviceLocalBit);

    /// <summary>
    /// CPU 데이터를 스테이징 버퍼에 기록한다.
    /// </summary>
    public void UploadToBuffer<T>(DeviceMemory memory, ReadOnlySpan<T> data) where T : unmanaged
    {
        ulong size = (ulong)(data.Length * sizeof(T));
        void* mapped;
        var result = _ctx.Vk.MapMemory(_ctx.Device, memory, 0, size, 0, &mapped);
        if (result is not Result.Success)
            throw new InvalidOperationException($"메모리 매핑 실패: {result}");

        fixed (T* pData = data)
        {
            System.Buffer.MemoryCopy(pData, mapped, (long)size, (long)size);
        }

        _ctx.Vk.UnmapMemory(_ctx.Device, memory);
    }

    /// <summary>
    /// GPU 메모리에서 CPU로 데이터를 읽어온다.
    /// </summary>
    public void DownloadFromBuffer<T>(DeviceMemory memory, Span<T> destination, bool invalidate = false) where T : unmanaged
    {
        ulong size = (ulong)(destination.Length * sizeof(T));
        void* mapped;
        var result = _ctx.Vk.MapMemory(_ctx.Device, memory, 0, size, 0, &mapped);
        if (result is not Result.Success)
            throw new InvalidOperationException($"메모리 매핑 실패: {result}");

        // For non-coherent (HOST_CACHED) memory, invalidate CPU cache before reading
        if (invalidate)
        {
            var range = new MappedMemoryRange
            {
                SType = StructureType.MappedMemoryRange,
                Memory = memory,
                Offset = 0,
                Size = Vk.WholeSize,
            };
            _ctx.Vk.InvalidateMappedMemoryRanges(_ctx.Device, 1, &range);
        }

        fixed (T* pDest = destination)
        {
            System.Buffer.MemoryCopy(mapped, pDest, (long)size, (long)size);
        }

        _ctx.Vk.UnmapMemory(_ctx.Device, memory);
    }

    /// <summary>
    /// Persistently map a HOST_VISIBLE buffer. Returns the mapped pointer.
    /// </summary>
    public void* PersistentMap(DeviceMemory memory, ulong size)
    {
        void* mapped;
        var result = _ctx.Vk.MapMemory(_ctx.Device, memory, 0, size, 0, &mapped);
        if (result is not Result.Success)
            throw new InvalidOperationException($"Persistent mapping failed: {result}");
        return mapped;
    }

    /// <summary>
    /// Unmap a persistently mapped buffer.
    /// </summary>
    public void PersistentUnmap(DeviceMemory memory)
        => _ctx.Vk.UnmapMemory(_ctx.Device, memory);

    /// <summary>
    /// Invalidate CPU caches for a non-coherent mapped memory range.
    /// </summary>
    public void InvalidateMemory(DeviceMemory memory)
    {
        var range = new MappedMemoryRange
        {
            SType = StructureType.MappedMemoryRange,
            Memory = memory,
            Offset = 0,
            Size = Vk.WholeSize,
        };
        _ctx.Vk.InvalidateMappedMemoryRanges(_ctx.Device, 1, &range);
    }

    /// <summary>
    /// 스테이징 버퍼 → 디바이스 로컬 버퍼 GPU 복사 (커맨드 버퍼 사용).
    /// </summary>
    public void CopyBuffer(Silk.NET.Vulkan.Buffer src, Silk.NET.Vulkan.Buffer dst, ulong size)
        => CopyBufferRegion(src, 0, dst, 0, size);

    /// <summary>
    /// offset 기반 GPU 버퍼 복사. 소스/대상 버퍼의 특정 영역을 복사한다.
    /// </summary>
    public void CopyBufferRegion(Silk.NET.Vulkan.Buffer src, ulong srcOffset,
        Silk.NET.Vulkan.Buffer dst, ulong dstOffset, ulong size)
    {
        var allocInfo = new CommandBufferAllocateInfo
        {
            SType = StructureType.CommandBufferAllocateInfo,
            Level = CommandBufferLevel.Primary,
            CommandPool = _ctx.CommandPool,
            CommandBufferCount = 1,
        };

        CommandBuffer commandBuffer;
        var res = _ctx.Vk.AllocateCommandBuffers(_ctx.Device, &allocInfo, &commandBuffer);
        if (res is not Result.Success)
            throw new InvalidOperationException($"AllocateCommandBuffers failed: {res}");

        var beginInfo = new CommandBufferBeginInfo
        {
            SType = StructureType.CommandBufferBeginInfo,
            Flags = CommandBufferUsageFlags.OneTimeSubmitBit,
        };
        res = _ctx.Vk.BeginCommandBuffer(commandBuffer, &beginInfo);
        if (res is not Result.Success)
            throw new InvalidOperationException($"BeginCommandBuffer failed: {res}");

        var copyRegion = new BufferCopy { SrcOffset = srcOffset, DstOffset = dstOffset, Size = size };
        _ctx.Vk.CmdCopyBuffer(commandBuffer, src, dst, 1, &copyRegion);

        res = _ctx.Vk.EndCommandBuffer(commandBuffer);
        if (res is not Result.Success)
            throw new InvalidOperationException($"EndCommandBuffer failed: {res}");

        // Use a fence for robust synchronization instead of QueueWaitIdle
        var fenceInfo = new FenceCreateInfo { SType = StructureType.FenceCreateInfo };
        Fence fence;
        res = _ctx.Vk.CreateFence(_ctx.Device, &fenceInfo, null, &fence);
        if (res is not Result.Success)
            throw new InvalidOperationException($"CreateFence failed: {res}");

        var submitInfo = new SubmitInfo
        {
            SType = StructureType.SubmitInfo,
            CommandBufferCount = 1,
            PCommandBuffers = &commandBuffer,
        };
        res = _ctx.Vk.QueueSubmit(_ctx.ComputeQueue, 1, &submitInfo, fence);
        if (res is not Result.Success)
        {
            _ctx.Vk.DestroyFence(_ctx.Device, fence, null);
            throw new InvalidOperationException($"QueueSubmit failed: {res}");
        }

        res = _ctx.Vk.WaitForFences(_ctx.Device, 1, &fence, true, ulong.MaxValue);
        if (res is not Result.Success)
            throw new InvalidOperationException($"WaitForFences failed: {res}");

        _ctx.Vk.DestroyFence(_ctx.Device, fence, null);
        _ctx.Vk.FreeCommandBuffers(_ctx.Device, _ctx.CommandPool, 1, &commandBuffer);
    }

    /// <summary>
    /// Upload large data to a device-local buffer using chunked staging transfers.
    /// Uses a small staging buffer (64MB) to avoid BAR size limitations.
    /// </summary>
    public void UploadToDeviceBufferChunked<T>(Silk.NET.Vulkan.Buffer deviceBuffer, ReadOnlySpan<T> data) where T : unmanaged
    {
        UploadToDeviceBufferChunkedAtOffset(deviceBuffer, data, 0);
    }

    /// <summary>
    /// Upload data to a device-local buffer at a specific byte offset using chunked staging transfers.
    /// </summary>
    public void UploadToDeviceBufferChunkedAtOffset<T>(Silk.NET.Vulkan.Buffer deviceBuffer, ReadOnlySpan<T> data, ulong destOffset) where T : unmanaged
    {
        const ulong chunkSize = 64 * 1024 * 1024; // 64 MB staging buffer
        ulong totalSize = (ulong)(data.Length * sizeof(T));
        ulong actualChunk = Math.Min(chunkSize, totalSize);

        var (staging, stagingMem) = CreateStagingBuffer(actualChunk);

        ulong offset = 0;
        while (offset < totalSize)
        {
            ulong remaining = totalSize - offset;
            ulong thisChunk = Math.Min(actualChunk, remaining);
            int elemStart = (int)(offset / (ulong)sizeof(T));
            int elemCount = (int)(thisChunk / (ulong)sizeof(T));

            var slice = data.Slice(elemStart, elemCount);
            UploadToBuffer(stagingMem, slice);
            CopyBufferRegion(staging, 0, deviceBuffer, destOffset + offset, thisChunk);
            offset += thisChunk;
        }

        DestroyBuffer(staging, stagingMem);
    }

    /// <summary>
    /// 버퍼와 메모리를 해제한다.
    /// </summary>
    public void DestroyBuffer(Silk.NET.Vulkan.Buffer buffer, DeviceMemory memory)
    {
        _ctx.Vk.DestroyBuffer(_ctx.Device, buffer, null);
        _ctx.Vk.FreeMemory(_ctx.Device, memory, null);
    }

    /// <summary>
    /// Debug helper: read first N floats from a device-local buffer via staging copy.
    /// </summary>
    public float[] DebugReadDeviceBuffer(Silk.NET.Vulkan.Buffer deviceBuffer, int floatCount)
    {
        ulong size = (ulong)(floatCount * sizeof(float));
        var (staging, stagingMem) = CreateBuffer(size,
            BufferUsageFlags.TransferDstBit,
            MemoryPropertyFlags.HostVisibleBit | MemoryPropertyFlags.HostCoherentBit);
        CopyBufferRegion(deviceBuffer, 0, staging, 0, size);
        float[] result = new float[floatCount];
        DownloadFromBuffer(stagingMem, result.AsSpan());
        DestroyBuffer(staging, stagingMem);
        return result;
    }

    private uint FindMemoryType(uint typeFilter, MemoryPropertyFlags properties)
    {
        PhysicalDeviceMemoryProperties memProperties;
        _ctx.Vk.GetPhysicalDeviceMemoryProperties(_ctx.PhysicalDevice, &memProperties);

        for (uint i = 0; i < memProperties.MemoryTypeCount; i++)
        {
            if ((typeFilter & (1u << (int)i)) != 0 &&
                (memProperties.MemoryTypes[(int)i].PropertyFlags & properties) == properties)
            {
                return i;
            }
        }

        throw new InvalidOperationException($"요청된 메모리 타입을 찾을 수 없습니다: {properties}");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        // 개별 버퍼는 소유자가 DestroyBuffer로 해제
    }
}

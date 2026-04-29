using Silk.NET.Vulkan;

namespace IgnisCore.Gpu;

/// <summary>
/// SPIR-V Compute Shader로부터 Compute Pipeline을 구성한다.
/// </summary>
public sealed unsafe class ComputePipeline : IDisposable
{
    private readonly VulkanContext _ctx;
    private ShaderModule _shaderModule;
    private DescriptorSetLayout _descriptorSetLayout;
    private PipelineLayout _pipelineLayout;
    private Pipeline _pipeline;
    private DescriptorPool _descriptorPool;
    private static int s_nextReplayId;
    private readonly int _replayId;
    private bool _disposed;

    // Sequential descriptor set replay (controlled by TensorOps)
    // Eliminates vkAllocateDescriptorSets + vkUpdateDescriptorSets in decode.
    internal static List<DescriptorSet>? ReplayList;
    internal static List<int>? ReplayPipelineIds;
    // Parallel list: recorded buffer handles for each descriptor set (for stale-binding detection)
    internal static List<ulong[]>? ReplayBufferHandles;
    internal static int ReplayIdx;
    internal static bool ReplayActive;
    internal static bool ReplayRecording;
    internal static bool ReplayDesynced;

    // Diagnostics: count Allocate/Update calls to verify pairing
    internal static int DiagAllocCount;
    internal static int DiagUpdateCount;
    internal static int DiagReplayHits;  // replay with matching buffers (skipped update)
    internal static int DiagReplayMisses; // replay with mismatched buffers (forced update)

    public Pipeline Pipeline => _pipeline;
    public PipelineLayout PipelineLayout => _pipelineLayout;
    public DescriptorSetLayout DescriptorSetLayout => _descriptorSetLayout;
    public DescriptorPool DescriptorPool => _descriptorPool;

    public ComputePipeline(
        VulkanContext ctx,
        ReadOnlySpan<byte> spirvCode,
        ReadOnlySpan<DescriptorSetLayoutBinding> bindings,
        uint pushConstantSize = 0)
    {
        _ctx = ctx;
        _replayId = System.Threading.Interlocked.Increment(ref s_nextReplayId);
        CreateShaderModule(spirvCode);
        CreateDescriptorSetLayout(bindings);
        CreatePipelineLayout(pushConstantSize);
        CreatePipeline(null, null);
        CreateDescriptorPool(bindings);
    }

    /// <summary>
    /// Construct pipeline with specialization constants injected at VkPipeline creation.
    /// </summary>
    public ComputePipeline(
        VulkanContext ctx,
        ReadOnlySpan<byte> spirvCode,
        ReadOnlySpan<DescriptorSetLayoutBinding> bindings,
        uint pushConstantSize,
        SpecializationMapEntry[] specMapEntries,
        byte[] specData)
    {
        _ctx = ctx;
        _replayId = System.Threading.Interlocked.Increment(ref s_nextReplayId);
        CreateShaderModule(spirvCode);
        CreateDescriptorSetLayout(bindings);
        CreatePipelineLayout(pushConstantSize);
        CreatePipeline(specMapEntries, specData);
        CreateDescriptorPool(bindings);
    }

    public DescriptorSet AllocateDescriptorSet()
    {
        DiagAllocCount++;
        // Replay mode: return cached descriptor set (skip vkAllocateDescriptorSets)
        if (ReplayActive && ReplayList is not null && ReplayPipelineIds is not null)
        {
            if (ReplayIdx < ReplayList.Count && ReplayPipelineIds[ReplayIdx] == _replayId)
                return ReplayList[ReplayIdx]; // index advanced in UpdateDescriptorSet

            // The decode dispatch sequence changed (for example a split-K or TQ
            // branch became active). Stop replaying this batch and let TensorOps
            // clear/re-record the cache after the GPU finishes the current work.
            ReplayDesynced = true;
            ReplayActive = false;
            ReplayRecording = false;
        }

        var layout = _descriptorSetLayout;
        var allocInfo = new DescriptorSetAllocateInfo
        {
            SType = StructureType.DescriptorSetAllocateInfo,
            DescriptorPool = _descriptorPool,
            DescriptorSetCount = 1,
            PSetLayouts = &layout,
        };

        DescriptorSet descriptorSet;
        var result = _ctx.Vk.AllocateDescriptorSets(_ctx.Device, &allocInfo, &descriptorSet);
        if (result is not Result.Success)
            throw new InvalidOperationException($"DescriptorSet 할당 실패: {result}");

        return descriptorSet;
    }

    public void FreeDescriptorSet(DescriptorSet descriptorSet)
    {
        _ctx.Vk.FreeDescriptorSets(_ctx.Device, _descriptorPool, 1, &descriptorSet);
    }

    /// <summary>
    /// Reset the entire descriptor pool, reclaiming all allocated sets at once.
    /// Much faster than individually freeing sets — use at EndBatch.
    /// </summary>
    public void ResetPool()
    {
        _ctx.Vk.ResetDescriptorPool(_ctx.Device, _descriptorPool, 0);
    }

    public void UpdateDescriptorSet(
        DescriptorSet descriptorSet,
        ReadOnlySpan<(uint Binding, Silk.NET.Vulkan.Buffer Buffer, ulong Size)> bufferBindings)
    {
        DiagUpdateCount++;
        // Replay mode: check buffer handles against recorded ones.
        // If match → skip vkUpdateDescriptorSets (bindings unchanged, fast path).
        // If mismatch (e.g. SwapHidden rotated ping-pong buffers) → force actual update.
        bool forceUpdate = false;
        if (ReplayActive && ReplayList is not null && ReplayBufferHandles is not null && ReplayIdx < ReplayList.Count)
        {
            var recorded = ReplayBufferHandles[ReplayIdx];
            bool match = recorded.Length == bufferBindings.Length;
            if (match)
            {
                for (int i = 0; i < bufferBindings.Length; i++)
                {
                    if (recorded[i] != bufferBindings[i].Buffer.Handle)
                    {
                        match = false;
                        break;
                    }
                }
            }
            if (match)
            {
                DiagReplayHits++;
                ReplayIdx++;
                return; // fast path: identical bindings, skip vkUpdateDescriptorSets
            }
            // Mismatch: update recorded handles and perform real vkUpdateDescriptorSets on the cached ds
            DiagReplayMisses++;
            if (recorded.Length != bufferBindings.Length)
            {
                ReplayDesynced = true;
                ReplayActive = false;
                ReplayRecording = false;
                throw new InvalidOperationException(
                    $"Descriptor replay desynchronized: recorded {recorded.Length} bindings, got {bufferBindings.Length}.");
            }
            for (int i = 0; i < bufferBindings.Length; i++)
                recorded[i] = bufferBindings[i].Buffer.Handle;
            ReplayIdx++;
            forceUpdate = true;
        }

        // Recording mode: save descriptor set + buffer handles for future replay
        if (!forceUpdate && ReplayRecording && ReplayList is not null && ReplayBufferHandles is not null)
        {
            ReplayList.Add(descriptorSet);
            ReplayPipelineIds?.Add(_replayId);
            var handles = new ulong[bufferBindings.Length];
            for (int i = 0; i < bufferBindings.Length; i++)
                handles[i] = bufferBindings[i].Buffer.Handle;
            ReplayBufferHandles.Add(handles);
        }

        Span<WriteDescriptorSet> writes = stackalloc WriteDescriptorSet[bufferBindings.Length];
        Span<DescriptorBufferInfo> bufferInfos = stackalloc DescriptorBufferInfo[bufferBindings.Length];

        for (int i = 0; i < bufferBindings.Length; i++)
        {
            bufferInfos[i] = new DescriptorBufferInfo
            {
                Buffer = bufferBindings[i].Buffer,
                Offset = 0,
                Range = bufferBindings[i].Size,
            };
        }

        for (int i = 0; i < bufferBindings.Length; i++)
        {
            fixed (DescriptorBufferInfo* pBufferInfo = &bufferInfos[i])
            {
                writes[i] = new WriteDescriptorSet
                {
                    SType = StructureType.WriteDescriptorSet,
                    DstSet = descriptorSet,
                    DstBinding = bufferBindings[i].Binding,
                    DstArrayElement = 0,
                    DescriptorCount = 1,
                    DescriptorType = DescriptorType.StorageBuffer,
                    PBufferInfo = pBufferInfo,
                };
            }
        }

        fixed (WriteDescriptorSet* pWrites = writes)
        {
            _ctx.Vk.UpdateDescriptorSets(_ctx.Device, (uint)writes.Length, pWrites, 0, null);
        }
    }

    private void CreateShaderModule(ReadOnlySpan<byte> spirvCode)
    {
        fixed (byte* pCode = spirvCode)
        {
            var createInfo = new ShaderModuleCreateInfo
            {
                SType = StructureType.ShaderModuleCreateInfo,
                CodeSize = (nuint)spirvCode.Length,
                PCode = (uint*)pCode,
            };

            fixed (ShaderModule* pModule = &_shaderModule)
            {
                var result = _ctx.Vk.CreateShaderModule(_ctx.Device, &createInfo, null, pModule);
                if (result is not Result.Success)
                    throw new InvalidOperationException($"ShaderModule 생성 실패: {result}");
            }
        }
    }

    private void CreateDescriptorSetLayout(ReadOnlySpan<DescriptorSetLayoutBinding> bindings)
    {
        fixed (DescriptorSetLayoutBinding* pBindings = bindings)
        {
            var layoutInfo = new DescriptorSetLayoutCreateInfo
            {
                SType = StructureType.DescriptorSetLayoutCreateInfo,
                BindingCount = (uint)bindings.Length,
                PBindings = pBindings,
            };

            fixed (DescriptorSetLayout* pLayout = &_descriptorSetLayout)
            {
                var result = _ctx.Vk.CreateDescriptorSetLayout(_ctx.Device, &layoutInfo, null, pLayout);
                if (result is not Result.Success)
                    throw new InvalidOperationException($"DescriptorSetLayout 생성 실패: {result}");
            }
        }
    }

    private void CreatePipelineLayout(uint pushConstantSize)
    {
        var setLayout = _descriptorSetLayout;

        PushConstantRange pushConstantRange = default;
        PushConstantRange* pPushConstantRange = null;
        uint pushConstantRangeCount = 0;

        if (pushConstantSize > 0)
        {
            pushConstantRange = new PushConstantRange
            {
                StageFlags = ShaderStageFlags.ComputeBit,
                Offset = 0,
                Size = pushConstantSize,
            };
            pPushConstantRange = &pushConstantRange;
            pushConstantRangeCount = 1;
        }

        var layoutInfo = new PipelineLayoutCreateInfo
        {
            SType = StructureType.PipelineLayoutCreateInfo,
            SetLayoutCount = 1,
            PSetLayouts = &setLayout,
            PushConstantRangeCount = pushConstantRangeCount,
            PPushConstantRanges = pPushConstantRange,
        };

        fixed (PipelineLayout* pLayout = &_pipelineLayout)
        {
            var result = _ctx.Vk.CreatePipelineLayout(_ctx.Device, &layoutInfo, null, pLayout);
            if (result is not Result.Success)
                throw new InvalidOperationException($"PipelineLayout 생성 실패: {result}");
        }
    }

    private void CreatePipeline(SpecializationMapEntry[]? specEntries, byte[]? specData)
    {
        var entryPoint = "main"u8;
        fixed (byte* pEntryPoint = entryPoint)
        {
            SpecializationInfo specInfo = default;
            SpecializationInfo* pSpecInfo = null;

            if (specEntries is { Length: > 0 } && specData is { Length: > 0 })
            {
                fixed (SpecializationMapEntry* pEntries = specEntries)
                fixed (byte* pData = specData)
                {
                    specInfo = new SpecializationInfo
                    {
                        MapEntryCount = (uint)specEntries.Length,
                        PMapEntries = pEntries,
                        DataSize = (nuint)specData.Length,
                        PData = pData,
                    };
                    pSpecInfo = &specInfo;

                    var stageInfo = new PipelineShaderStageCreateInfo
                    {
                        SType = StructureType.PipelineShaderStageCreateInfo,
                        Stage = ShaderStageFlags.ComputeBit,
                        Module = _shaderModule,
                        PName = pEntryPoint,
                        PSpecializationInfo = pSpecInfo,
                    };

                    var pipelineInfo = new ComputePipelineCreateInfo
                    {
                        SType = StructureType.ComputePipelineCreateInfo,
                        Stage = stageInfo,
                        Layout = _pipelineLayout,
                    };

                    fixed (Pipeline* pPipeline = &_pipeline)
                    {
                        var result = _ctx.Vk.CreateComputePipelines(
                            _ctx.Device, default, 1, &pipelineInfo, null, pPipeline);
                        if (result is not Result.Success)
                            throw new InvalidOperationException($"Compute Pipeline 생성 실패: {result}");
                    }
                }
                return;
            }

            var stageInfoNoSpec = new PipelineShaderStageCreateInfo
            {
                SType = StructureType.PipelineShaderStageCreateInfo,
                Stage = ShaderStageFlags.ComputeBit,
                Module = _shaderModule,
                PName = pEntryPoint,
            };

            var pipelineInfoNoSpec = new ComputePipelineCreateInfo
            {
                SType = StructureType.ComputePipelineCreateInfo,
                Stage = stageInfoNoSpec,
                Layout = _pipelineLayout,
            };

            fixed (Pipeline* pPipeline = &_pipeline)
            {
                var result = _ctx.Vk.CreateComputePipelines(
                    _ctx.Device, default, 1, &pipelineInfoNoSpec, null, pPipeline);
                if (result is not Result.Success)
                    throw new InvalidOperationException($"Compute Pipeline 생성 실패: {result}");
            }
        }
    }

    private void CreateDescriptorPool(ReadOnlySpan<DescriptorSetLayoutBinding> bindings)
    {
        const uint maxSets = 2048; // Must accommodate all dispatches in a batched forward pass
        var poolSize = new DescriptorPoolSize
        {
            Type = DescriptorType.StorageBuffer,
            DescriptorCount = (uint)bindings.Length * maxSets,
        };

        var poolInfo = new DescriptorPoolCreateInfo
        {
            SType = StructureType.DescriptorPoolCreateInfo,
            Flags = DescriptorPoolCreateFlags.FreeDescriptorSetBit,
            MaxSets = maxSets,
            PoolSizeCount = 1,
            PPoolSizes = &poolSize,
        };

        fixed (DescriptorPool* pPool = &_descriptorPool)
        {
            var result = _ctx.Vk.CreateDescriptorPool(_ctx.Device, &poolInfo, null, pPool);
            if (result is not Result.Success)
                throw new InvalidOperationException($"DescriptorPool 생성 실패: {result}");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _ctx.Vk.DestroyDescriptorPool(_ctx.Device, _descriptorPool, null);
        _ctx.Vk.DestroyPipeline(_ctx.Device, _pipeline, null);
        _ctx.Vk.DestroyPipelineLayout(_ctx.Device, _pipelineLayout, null);
        _ctx.Vk.DestroyDescriptorSetLayout(_ctx.Device, _descriptorSetLayout, null);
        _ctx.Vk.DestroyShaderModule(_ctx.Device, _shaderModule, null);
    }
}

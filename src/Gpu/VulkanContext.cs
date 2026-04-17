using System.Runtime.InteropServices;
using Silk.NET.Vulkan;

namespace IgnisCore.Gpu;

/// <summary>
/// Vulkan Compute 전용 컨텍스트: Instance → PhysicalDevice → LogicalDevice → ComputeQueue → CommandPool
/// </summary>
public sealed unsafe class VulkanContext : IDisposable
{
    private readonly Vk _vk;
    private Instance _instance;
    private PhysicalDevice _physicalDevice;
    private Device _device;
    private Queue _computeQueue;
    private CommandPool _commandPool;
    private uint _computeQueueFamilyIndex;
    private bool _disposed;
    private bool _cooperativeMatrixSupported;
    private bool _nativeBf16CooperativeMatrixSupported;
    private bool _nvCoopMat2Supported;
    private CooperativeMatrixPropertiesKHR[] _cooperativeMatrixProperties = [];

    public Vk Vk => _vk;
    public Instance Instance => _instance;
    public PhysicalDevice PhysicalDevice => _physicalDevice;
    public Device Device => _device;
    public Queue ComputeQueue => _computeQueue;
    public CommandPool CommandPool => _commandPool;
    public uint ComputeQueueFamilyIndex => _computeQueueFamilyIndex;
    public bool CooperativeMatrixSupported => _cooperativeMatrixSupported;
    public bool NativeBf16CooperativeMatrixSupported => _nativeBf16CooperativeMatrixSupported;
    public bool NvCoopMat2Supported => _nvCoopMat2Supported;
    public ReadOnlySpan<CooperativeMatrixPropertiesKHR> CooperativeMatrixProperties => _cooperativeMatrixProperties;

    public void DisableCooperativeMatrix() => _cooperativeMatrixSupported = false;

    public VulkanContext(bool enableValidation = true)
    {
        _vk = Vk.GetApi();
        CreateInstance(enableValidation);
        PickPhysicalDevice();
        DetectCooperativeMatrix();
        CreateLogicalDevice();
        CreateCommandPool();
    }

    private void CreateInstance(bool enableValidation)
    {
        var appNamePtr = Marshal.StringToHGlobalAnsi("IgnisCore");
        var engineNamePtr = Marshal.StringToHGlobalAnsi("IgnisCore");

        try
        {
            var appInfo = new ApplicationInfo
            {
                SType = StructureType.ApplicationInfo,
                PApplicationName = (byte*)appNamePtr,
                ApplicationVersion = Vk.MakeVersion(0, 1, 0),
                PEngineName = (byte*)engineNamePtr,
                EngineVersion = Vk.MakeVersion(0, 1, 0),
                ApiVersion = Vk.Version13,
            };

            nint layerNamePtr = 0;
            byte** ppEnabledLayerNames = null;
            uint enabledLayerCount = 0;

            if (enableValidation)
            {
                layerNamePtr = Marshal.StringToHGlobalAnsi("VK_LAYER_KHRONOS_validation");
                var layerPtr = (byte*)layerNamePtr;
                ppEnabledLayerNames = &layerPtr;
                enabledLayerCount = 1;
            }

            try
            {
                var createInfo = new InstanceCreateInfo
                {
                    SType = StructureType.InstanceCreateInfo,
                    PApplicationInfo = &appInfo,
                    EnabledLayerCount = enabledLayerCount,
                    PpEnabledLayerNames = ppEnabledLayerNames,
                };

                fixed (Instance* pInstance = &_instance)
                {
                    var result = _vk.CreateInstance(&createInfo, null, pInstance);
                    if (result is not Result.Success)
                        throw new InvalidOperationException($"Vulkan Instance 생성 실패: {result}");
                }
            }
            finally
            {
                if (layerNamePtr != 0)
                    Marshal.FreeHGlobal(layerNamePtr);
            }
        }
        finally
        {
            Marshal.FreeHGlobal(appNamePtr);
            Marshal.FreeHGlobal(engineNamePtr);
        }
    }

    private void PickPhysicalDevice()
    {
        uint deviceCount = 0;
        _vk.EnumeratePhysicalDevices(_instance, &deviceCount, null);
        if (deviceCount is 0)
            throw new InvalidOperationException("Vulkan 지원 GPU를 찾을 수 없습니다.");

        Span<PhysicalDevice> devices = new PhysicalDevice[deviceCount];
        fixed (PhysicalDevice* pDevices = devices)
        {
            _vk.EnumeratePhysicalDevices(_instance, &deviceCount, pDevices);
        }

        // Compute Queue를 지원하는 디스크리트 GPU 우선 선택
        PhysicalDevice? selectedDevice = null;
        uint selectedQueueFamily = 0;
        bool selectedIsDiscrete = false;

        foreach (var device in devices)
        {
            if (!TryFindComputeQueueFamily(device, out var queueFamily))
                continue;

            PhysicalDeviceProperties props;
            _vk.GetPhysicalDeviceProperties(device, &props);

            bool isDiscrete = props.DeviceType is PhysicalDeviceType.DiscreteGpu;

            if (selectedDevice is null || (isDiscrete && !selectedIsDiscrete))
            {
                selectedDevice = device;
                selectedQueueFamily = queueFamily;
                selectedIsDiscrete = isDiscrete;
            }
        }

        if (selectedDevice is null)
            throw new InvalidOperationException("Compute Queue를 지원하는 GPU를 찾을 수 없습니다.");

        _physicalDevice = selectedDevice.Value;
        _computeQueueFamilyIndex = selectedQueueFamily;

        PhysicalDeviceProperties selectedProps;
        _vk.GetPhysicalDeviceProperties(_physicalDevice, &selectedProps);
        var deviceName = Marshal.PtrToStringAnsi((nint)selectedProps.DeviceName);
        Console.WriteLine($"[Vulkan] 선택된 GPU: {deviceName} (queue family {_computeQueueFamilyIndex})");

        // Print queue family info for diagnostics
        uint diagCount = 0;
        _vk.GetPhysicalDeviceQueueFamilyProperties(_physicalDevice, &diagCount, null);
        Span<QueueFamilyProperties> diagFamilies = new QueueFamilyProperties[diagCount];
        fixed (QueueFamilyProperties* p = diagFamilies)
            _vk.GetPhysicalDeviceQueueFamilyProperties(_physicalDevice, &diagCount, p);
        for (int i = 0; i < (int)diagCount; i++)
            Console.Error.WriteLine($"[Vulkan] QueueFamily[{i}]: flags={diagFamilies[i].QueueFlags} count={diagFamilies[i].QueueCount}");
    }

    private bool TryFindComputeQueueFamily(PhysicalDevice device, out uint queueFamilyIndex)
    {
        queueFamilyIndex = 0;
        uint queueFamilyCount = 0;
        _vk.GetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, null);

        Span<QueueFamilyProperties> queueFamilies = new QueueFamilyProperties[queueFamilyCount];
        fixed (QueueFamilyProperties* pQueueFamilies = queueFamilies)
        {
            _vk.GetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, pQueueFamilies);
        }

        // Prefer Graphics+Compute queue (most reliable for transfer ops).
        // Compute-only queues on some GPUs (e.g. RTX 50xx) may have
        // driver issues with vkCmdCopyBuffer.
        uint? graphicsCompute = null;
        uint? computeAny = null;

        for (uint i = 0; i < queueFamilies.Length; i++)
        {
            var flags = queueFamilies[(int)i].QueueFlags;
            if ((flags & QueueFlags.ComputeBit) is 0)
                continue;

            computeAny ??= i;

            if ((flags & QueueFlags.GraphicsBit) != 0)
            {
                graphicsCompute ??= i;
            }
        }

        if (graphicsCompute.HasValue)
        {
            queueFamilyIndex = graphicsCompute.Value;
            return true;
        }

        if (computeAny.HasValue)
        {
            queueFamilyIndex = computeAny.Value;
            return true;
        }

        return false;
    }

    /// <summary>
    /// Detect VK_KHR_cooperative_matrix support and enumerate available matrix types.
    /// Must be called after PickPhysicalDevice() and before CreateLogicalDevice().
    /// </summary>
    private void DetectCooperativeMatrix()
    {
        // Check if VK_KHR_cooperative_matrix is advertised
        uint extCount = 0;
        _vk.EnumerateDeviceExtensionProperties(_physicalDevice, (byte*)null, &extCount, null);
        Span<ExtensionProperties> extensions = new ExtensionProperties[extCount];
        fixed (ExtensionProperties* pExt = extensions)
            _vk.EnumerateDeviceExtensionProperties(_physicalDevice, (byte*)null, &extCount, pExt);

        bool found = false;
        for (int i = 0; i < (int)extCount; i++)
        {
            fixed (byte* pName = extensions[i].ExtensionName)
            {
                var name = Marshal.PtrToStringAnsi((nint)pName);
                if (name == "VK_KHR_cooperative_matrix")
                {
                    found = true;
                }
                else if (name == "VK_NV_cooperative_matrix2")
                {
                    _nvCoopMat2Supported = true;
                }
            }
        }

        if (!found)
        {
            Console.Error.WriteLine("[Vulkan] VK_KHR_cooperative_matrix: not supported");
            return;
        }

        // Check feature support
        var coopFeatures = new PhysicalDeviceCooperativeMatrixFeaturesKHR
        {
            SType = StructureType.PhysicalDeviceCooperativeMatrixFeaturesKhr,
        };
        var features2 = new PhysicalDeviceFeatures2
        {
            SType = StructureType.PhysicalDeviceFeatures2,
            PNext = &coopFeatures,
        };
        _vk.GetPhysicalDeviceFeatures2(_physicalDevice, &features2);

        if (!coopFeatures.CooperativeMatrix)
        {
            Console.Error.WriteLine("[Vulkan] VK_KHR_cooperative_matrix: extension present but feature disabled");
            return;
        }

        _cooperativeMatrixSupported = true;

        // Enumerate supported cooperative matrix properties via raw function pointer
        var funcNamePtr = Marshal.StringToHGlobalAnsi("vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        try
        {
            var funcPtr = _vk.GetInstanceProcAddr(_instance, (byte*)funcNamePtr);
            if (funcPtr.Handle == default)
            {
                Console.Error.WriteLine("[Vulkan] VK_KHR_cooperative_matrix: failed to load vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
                _cooperativeMatrixSupported = false;
                return;
            }

            var getCoopProps = (delegate* unmanaged<PhysicalDevice, uint*, CooperativeMatrixPropertiesKHR*, Result>)funcPtr.Handle;

            uint propCount = 0;
            getCoopProps(_physicalDevice, &propCount, null);

            if (propCount == 0)
            {
                Console.Error.WriteLine("[Vulkan] VK_KHR_cooperative_matrix: no matrix types supported");
                _cooperativeMatrixSupported = false;
                return;
            }

            _cooperativeMatrixProperties = new CooperativeMatrixPropertiesKHR[propCount];
            for (int i = 0; i < (int)propCount; i++)
                _cooperativeMatrixProperties[i].SType = StructureType.CooperativeMatrixPropertiesKhr;

            fixed (CooperativeMatrixPropertiesKHR* pProps = _cooperativeMatrixProperties)
                getCoopProps(_physicalDevice, &propCount, pProps);

            Console.Error.WriteLine($"[Vulkan] VK_KHR_cooperative_matrix: {propCount} matrix types supported");
            for (int i = 0; i < (int)propCount; i++)
            {
                ref var p = ref _cooperativeMatrixProperties[i];
                Console.Error.WriteLine($"  [{i}] M={p.MSize} N={p.NSize} K={p.KSize} " +
                    $"A={p.AType} B={p.BType} C={p.CType} Result={p.ResultType} " +
                    $"scope={p.Scope} saturating={p.SaturatingAccumulation}");
            }

            // Detect native BF16 cooperative matrix: A=BF16, B=BF16, C=FP32, Result=FP32, 16×16×16
            for (int i = 0; i < (int)propCount; i++)
            {
                ref var p = ref _cooperativeMatrixProperties[i];
                if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16 &&
                    p.AType == ComponentTypeKHR.Bfloat16Khr &&
                    p.BType == ComponentTypeKHR.Bfloat16Khr &&
                    p.CType == ComponentTypeKHR.Float32Khr &&
                    p.ResultType == ComponentTypeKHR.Float32Khr)
                {
                    _nativeBf16CooperativeMatrixSupported = true;
                    Console.Error.WriteLine($"[Vulkan] Native BF16 cooperative matrix detected (type [{i}])");
                    break;
                }
            }
        }
        finally
        {
            Marshal.FreeHGlobal(funcNamePtr);
        }

        // Check NV_cooperative_matrix2 feature set (requires VK_NV_cooperative_matrix2)
        if (_nvCoopMat2Supported)
        {
            var nv2Features = new PhysicalDeviceCooperativeMatrix2FeaturesNV
            {
                SType = StructureType.PhysicalDeviceCooperativeMatrix2FeaturesNV,
            };
            var f2 = new PhysicalDeviceFeatures2
            {
                SType = StructureType.PhysicalDeviceFeatures2,
                PNext = &nv2Features,
            };
            _vk.GetPhysicalDeviceFeatures2(_physicalDevice, &f2);
            if (!nv2Features.CooperativeMatrixWorkgroupScope ||
                !nv2Features.CooperativeMatrixBlockLoads ||
                !nv2Features.CooperativeMatrixTensorAddressing)
            {
                Console.Error.WriteLine("[Vulkan] VK_NV_cooperative_matrix2: required features not supported, disabling.");
                _nvCoopMat2Supported = false;
            }
            else
            {
                Console.Error.WriteLine("[Vulkan] VK_NV_cooperative_matrix2: supported (workgroupScope+blockLoads+tensorAddressing).");
            }
        }
    }

    private void CreateLogicalDevice()
    {
        float queuePriority = 1.0f;
        var queueCreateInfo = new DeviceQueueCreateInfo
        {
            SType = StructureType.DeviceQueueCreateInfo,
            QueueFamilyIndex = _computeQueueFamilyIndex,
            QueueCount = 1,
            PQueuePriorities = &queuePriority,
        };

        // Enable FP16 shader arithmetic (shaderFloat16)
        var float16Features = new PhysicalDeviceShaderFloat16Int8Features
        {
            SType = StructureType.PhysicalDeviceShaderFloat16Int8Features,
            ShaderFloat16 = true,
            ShaderInt8 = true,
        };

        // Enable 16-bit storage access (read/write float16 from storage buffers)
        var storage16Features = new PhysicalDevice16BitStorageFeatures
        {
            SType = StructureType.PhysicalDevice16BitStorageFeatures,
            PNext = &float16Features,
            StorageBuffer16BitAccess = true,
        };

        // Enable Vulkan 1.3 shaderIntegerDotProduct for dotPacked4x8EXT (DP4a)
        var vk13Features = new PhysicalDeviceVulkan13Features
        {
            SType = StructureType.PhysicalDeviceVulkan13Features,
            PNext = &storage16Features,
            ShaderIntegerDotProduct = true,
        };

        // Enable buffer_device_address (Vulkan 1.2 core) — required by
        // GL_NV_cooperative_matrix2 `coopMatLoadTensorNV` with decode functions
        // (decode funcs receive buffer_reference pointers into A matrix).
        var bdaFeatures = new PhysicalDeviceBufferDeviceAddressFeatures
        {
            SType = StructureType.PhysicalDeviceBufferDeviceAddressFeatures,
            PNext = &vk13Features,
            BufferDeviceAddress = true,
        };

        // Chain cooperative matrix features if supported
        void* pNextChain = &bdaFeatures;
        PhysicalDeviceCooperativeMatrixFeaturesKHR coopFeatures = default;
        PhysicalDeviceCooperativeMatrix2FeaturesNV nvCm2Features = default;
        nint extKhrPtr = 0;
        nint extNv2Ptr = 0;
        byte** ppExtNames = null;
        uint extCount = 0;
        byte*[] extNamesArr = new byte*[2];

        if (_cooperativeMatrixSupported)
        {
            coopFeatures = new PhysicalDeviceCooperativeMatrixFeaturesKHR
            {
                SType = StructureType.PhysicalDeviceCooperativeMatrixFeaturesKhr,
                PNext = pNextChain,
                CooperativeMatrix = true,
            };
            pNextChain = &coopFeatures;

            extKhrPtr = Marshal.StringToHGlobalAnsi("VK_KHR_cooperative_matrix");
            extNamesArr[extCount++] = (byte*)extKhrPtr;

            if (_nvCoopMat2Supported)
            {
                nvCm2Features = new PhysicalDeviceCooperativeMatrix2FeaturesNV
                {
                    SType = StructureType.PhysicalDeviceCooperativeMatrix2FeaturesNV,
                    PNext = pNextChain,
                    CooperativeMatrixWorkgroupScope = true,
                    CooperativeMatrixBlockLoads = true,
                    CooperativeMatrixTensorAddressing = true,
                };
                pNextChain = &nvCm2Features;

                extNv2Ptr = Marshal.StringToHGlobalAnsi("VK_NV_cooperative_matrix2");
                extNamesArr[extCount++] = (byte*)extNv2Ptr;
            }
        }

        fixed (byte** ppArr = extNamesArr)
        {
            ppExtNames = (extCount > 0) ? ppArr : null;

            try
            {
                var deviceCreateInfo = new DeviceCreateInfo
                {
                    SType = StructureType.DeviceCreateInfo,
                    PNext = pNextChain,
                    QueueCreateInfoCount = 1,
                    PQueueCreateInfos = &queueCreateInfo,
                    EnabledExtensionCount = extCount,
                    PpEnabledExtensionNames = ppExtNames,
                };

                fixed (Device* pDevice = &_device)
                {
                    var result = _vk.CreateDevice(_physicalDevice, &deviceCreateInfo, null, pDevice);
                    if (result is not Result.Success)
                        throw new InvalidOperationException($"Vulkan Logical Device 생성 실패: {result}");
                }
            }
            finally
            {
                if (extKhrPtr != 0) Marshal.FreeHGlobal(extKhrPtr);
                if (extNv2Ptr != 0) Marshal.FreeHGlobal(extNv2Ptr);
            }
        }

        fixed (Queue* pQueue = &_computeQueue)
        {
            _vk.GetDeviceQueue(_device, _computeQueueFamilyIndex, 0, pQueue);
        }
    }

    private void CreateCommandPool()
    {
        var poolInfo = new CommandPoolCreateInfo
        {
            SType = StructureType.CommandPoolCreateInfo,
            QueueFamilyIndex = _computeQueueFamilyIndex,
            Flags = CommandPoolCreateFlags.ResetCommandBufferBit,
        };

        fixed (CommandPool* pPool = &_commandPool)
        {
            var result = _vk.CreateCommandPool(_device, &poolInfo, null, pPool);
            if (result is not Result.Success)
                throw new InvalidOperationException($"Vulkan CommandPool 생성 실패: {result}");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _vk.DestroyCommandPool(_device, _commandPool, null);
        _vk.DestroyDevice(_device, null);
        _vk.DestroyInstance(_instance, null);
        _vk.Dispose();
    }
}

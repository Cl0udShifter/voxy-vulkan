package me.cortex.voxy.client.core.vk;

import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import me.cortex.voxy.client.mixin.minecraft.vulkan.VulkanDeviceAccessor;
import me.cortex.voxy.common.Logger;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VK11;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties2;
import org.lwjgl.vulkan.VkPhysicalDeviceVulkan11Properties;

public final class VulkanCapabilities {
    private static volatile @Nullable VulkanCapabilities INSTANCE;

    public final String deviceName;
    public final String vendor;
    public final String driver;
    public final int apiMajor;
    public final int apiMinor;
    public final int apiPatch;
    public final boolean drawIndirectCount;
    public final boolean shaderInt64;
    public final boolean fragmentStoresAndAtomics;
    public final boolean subgroupArithmetic;
    public final int subgroupSize;
    public final long maxStorageBufferRange;
    public final long minStorageBufferOffsetAlignment;
    public final int maxDrawIndirectCount;
    public final int maxComputeSharedMemorySize;
    public final int graphicsQueueFamily;
    public final int computeQueueFamily;
    public final int transferQueueFamily;
    public final boolean hasVma;
    public final boolean hasShaderc;

    private VulkanCapabilities(VulkanDevice device) {
        var info = device.getDeviceInfo();
        this.deviceName = info.name();
        this.vendor = info.vendorName();
        this.driver = info.driverInfo();

        var enabledFeatures = ((VulkanDeviceAccessor) device).voxy$getEnabledFeatures();
        this.drawIndirectCount = enabledFeatures.contains(VulkanFeatureRegistry.VOXY_DRAW_INDIRECT_COUNT);
        this.shaderInt64 = enabledFeatures.contains(VulkanFeatureRegistry.VOXY_SHADER_INT64);
        this.fragmentStoresAndAtomics = enabledFeatures.contains(VulkanFeatureRegistry.VOXY_FRAGMENT_STORES_AND_ATOMICS);

        this.graphicsQueueFamily = device.graphicsQueue().queueFamilyIndex();
        this.computeQueueFamily = device.computeQueue().queueFamilyIndex();
        this.transferQueueFamily = device.transferQueue().queueFamilyIndex();
        this.hasVma = device.vma() != 0L;

        int major = 0, minor = 0, patch = 0;
        int sgSize = 0;
        boolean sgArith = false;
        long maxSsbo = 0L;
        long ssboAlign = 0L;
        int maxIndirect = 0;
        int maxSharedMem = 0;

        var phys = device.vkDevice().getPhysicalDevice();
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPhysicalDeviceVulkan11Properties vk11Props = VkPhysicalDeviceVulkan11Properties.calloc(stack)
                    .sType(VK12.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES);
            VkPhysicalDeviceProperties2 props2 = VkPhysicalDeviceProperties2.calloc(stack)
                    .sType(VK11.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2)
                    .pNext(vk11Props.address());
            VK11.vkGetPhysicalDeviceProperties2(phys, props2);

            int apiVersion = props2.properties().apiVersion();
            major = VK10.VK_API_VERSION_MAJOR(apiVersion);
            minor = VK10.VK_API_VERSION_MINOR(apiVersion);
            patch = VK10.VK_API_VERSION_PATCH(apiVersion);

            var limits = props2.properties().limits();
            maxSsbo = Integer.toUnsignedLong(limits.maxStorageBufferRange());
            ssboAlign = limits.minStorageBufferOffsetAlignment();
            maxIndirect = limits.maxDrawIndirectCount();
            maxSharedMem = limits.maxComputeSharedMemorySize();

            sgSize = vk11Props.subgroupSize();
            int ops = vk11Props.subgroupSupportedOperations();
            int stages = vk11Props.subgroupSupportedStages();
            boolean hasComputeStage = (stages & VK10.VK_SHADER_STAGE_COMPUTE_BIT) != 0;
            boolean hasBasic = (ops & VK11.VK_SUBGROUP_FEATURE_BASIC_BIT) != 0;
            boolean hasArith = (ops & VK11.VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
            sgArith = hasComputeStage && hasBasic && hasArith;
        }

        this.apiMajor = major;
        this.apiMinor = minor;
        this.apiPatch = patch;
        this.subgroupSize = sgSize;
        this.subgroupArithmetic = sgArith;
        this.maxStorageBufferRange = maxSsbo;
        this.minStorageBufferOffsetAlignment = ssboAlign;
        this.maxDrawIndirectCount = maxIndirect;
        this.maxComputeSharedMemorySize = maxSharedMem;
        this.hasShaderc = probeShaderc();
    }

    private static boolean probeShaderc() {
        long compiler = 0L;
        try {
            compiler = Shaderc.shaderc_compiler_initialize();
            return compiler != 0L;
        } catch (Throwable t) {
            Logger.warn("[Voxy/Vulkan] Shaderc probe failed: " + t);
            return false;
        } finally {
            if (compiler != 0L) {
                Shaderc.shaderc_compiler_release(compiler);
            }
        }
    }

    public static VulkanCapabilities init(VulkanDevice device) {
        VulkanCapabilities caps = new VulkanCapabilities(device);
        INSTANCE = caps;
        caps.logSummary();
        return caps;
    }

    public static @Nullable VulkanCapabilities get() {
        return INSTANCE;
    }

    public boolean isSupported() {
        return this.drawIndirectCount && this.hasVma && this.hasShaderc;
    }

    public void logSummary() {
        Logger.info("[Voxy/Vulkan] === Vulkan Device Capabilities (Marco 0) ===");
        Logger.info("[Voxy/Vulkan] GPU: " + this.deviceName + " (" + this.vendor + "), driver: " + this.driver);
        Logger.info("[Voxy/Vulkan] Vulkan API: " + this.apiMajor + "." + this.apiMinor + "." + this.apiPatch);
        Logger.info("[Voxy/Vulkan] Queues (graphics/compute/transfer): "
                + this.graphicsQueueFamily + " / " + this.computeQueueFamily + " / " + this.transferQueueFamily);
        Logger.info("[Voxy/Vulkan] Features: drawIndirectCount=" + this.drawIndirectCount
                + ", shaderInt64=" + this.shaderInt64
                + ", subgroupArithmetic=" + this.subgroupArithmetic + " (size=" + this.subgroupSize + ")");
        Logger.info("[Voxy/Vulkan] Limits: maxSSBO=" + this.maxStorageBufferRange
                + "B, ssboAlign=" + this.minStorageBufferOffsetAlignment
                + "B, maxIndirectDraws=" + Integer.toUnsignedString(this.maxDrawIndirectCount)
                + ", maxSharedMem=" + this.maxComputeSharedMemorySize + "B");
        Logger.info("[Voxy/Vulkan] Infrastructure: VMA=" + this.hasVma
                + ", Shaderc=" + this.hasShaderc
                + ", voxyVulkanReady=" + this.isSupported());
    }
}

package me.cortex.voxy.client.core.vk;

import com.mojang.renderpearl.api.commands.GpuFence;
import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.client.core.vk.render.VkIrisPipeline;
import me.cortex.voxy.client.mixin.minecraft.vulkan.VulkanCommandEncoderAccessor;
import me.cortex.voxy.common.Logger;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkPipelineCacheCreateInfo;

import java.nio.LongBuffer;

public final class VkContext {
    private static volatile @Nullable VkContext INSTANCE;

    private final VulkanDevice renderPearlDevice;
    private final VkDevice vkDevice;
    private final long vma;
    private final VulkanCommandEncoder encoder;
    private final VulkanCapabilities capabilities;
    private final long pipelineCache;
    private final VkDescriptorAllocator descriptorAllocator;
    private final VkShaderCompiler shaderCompiler;
    private final VkUploadStream uploadStream;
    private final VkDownloadStream downloadStream;

    private volatile boolean shuttingDown = false;

    private VkContext(VulkanDevice device, VulkanCapabilities capabilities) {
        this.renderPearlDevice = device;
        this.vkDevice = device.vkDevice();
        this.vma = device.vma();
        this.encoder = device.createCommandEncoder();
        this.capabilities = capabilities;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPipelineCacheCreateInfo cacheInfo = VkPipelineCacheCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
            LongBuffer pCache = stack.mallocLong(1);
            checkVk(VK10.vkCreatePipelineCache(this.vkDevice, cacheInfo, null, pCache), "vkCreatePipelineCache");
            this.pipelineCache = pCache.get(0);
        }

        this.descriptorAllocator = new VkDescriptorAllocator(this);
        this.shaderCompiler = new VkShaderCompiler(this);
        this.uploadStream = new VkUploadStream(this, 64L * 1024L * 1024L);
        this.downloadStream = new VkDownloadStream(this, 8L * 1024L * 1024L);
    }

    public static VkContext init(VulkanDevice device, VulkanCapabilities capabilities) {
        if (INSTANCE != null) {
            throw new IllegalStateException("VkContext already initialized");
        }
        VkContext ctx = new VkContext(device, capabilities);
        INSTANCE = ctx;
        return ctx;
    }

    public static VkContext get() {
        VkContext ctx = INSTANCE;
        if (ctx == null) {
            throw new IllegalStateException("VkContext has not been initialized");
        }
        return ctx;
    }

    public static @Nullable VkContext getNullable() {
        return INSTANCE;
    }

    public static void shutdownIfInitialized() {
        VkContext ctx = INSTANCE;
        if (ctx != null) {
            INSTANCE = null;
            ctx.shutdown();
        }
    }

    public VulkanDevice renderPearlDevice() {
        return this.renderPearlDevice;
    }

    public VkDevice device() {
        return this.vkDevice;
    }

    public long vma() {
        return this.vma;
    }

    public VulkanCommandEncoder encoder() {
        return this.encoder;
    }

    public VulkanCapabilities capabilities() {
        return this.capabilities;
    }

    public long pipelineCache() {
        return this.pipelineCache;
    }

    public VkDescriptorAllocator descriptorAllocator() {
        return this.descriptorAllocator;
    }

    public VkShaderCompiler shaderCompiler() {
        return this.shaderCompiler;
    }

    public VkUploadStream uploadStream() {
        return this.uploadStream;
    }

    public VkDownloadStream downloadStream() {
        return this.downloadStream;
    }

    public long currentSubmitIndex() {
        return ((VulkanCommandEncoderAccessor) this.encoder).voxy$getCurrentSubmitIndex();
    }

    public long completedSubmitIndex() {
        return ((VulkanCommandEncoderAccessor) this.encoder).voxy$getCompletedSubmitIndex();
    }

    public boolean isInRenderPass() {
        return ((VulkanCommandEncoderAccessor) this.encoder).voxy$getCurrentRenderPass() != null;
    }

    public VkCommandBuffer commandBuffer() {
        if (this.isInRenderPass()) {
            throw new IllegalStateException("Cannot record Voxy compute/transfer commands while inside an active VulkanRenderPass");
        }
        return ((VulkanCommandEncoderAccessor) this.encoder).voxy$commandBuffer();
    }

    public GpuFence createFence() {
        return this.encoder.createFence();
    }

    public void submitAndWait() {
        try (GpuFence fence = this.encoder.createFence()) {
            this.encoder.submit();
            if (!fence.awaitCompletion(10_000_000_000L)) {
                throw new IllegalStateException("Timed out waiting for Vulkan GPU submission");
            }
        }
    }

    public void deferDestroy(Runnable destroyAction) {
        if (this.shuttingDown) {
            destroyAction.run();
        } else {
            this.encoder.queueForDestroy(destroyAction::run);
        }
    }

    public boolean isShuttingDown() {
        return this.shuttingDown;
    }

    public void tick() {
        this.downloadStream.tick();
        this.uploadStream.tick();
        this.descriptorAllocator.reclaimCompleted();
    }

    private void shutdown() {
        this.shuttingDown = true;
        Logger.info("[Voxy/Vulkan] Shutting down VkContext");
        VK10.vkDeviceWaitIdle(this.vkDevice);
        if (IrisUtil.IRIS_INSTALLED) {
            VkIrisPipeline.shutdownFallbackImages();
        }
        this.downloadStream.close();
        this.uploadStream.close();
        this.descriptorAllocator.close();
        this.shaderCompiler.close();
        VK10.vkDestroyPipelineCache(this.vkDevice, this.pipelineCache, null);
    }

    public static void checkVk(int result, String operation) {
        if (result != VK10.VK_SUCCESS) {
            throw new IllegalStateException("[Voxy/Vulkan] " + operation + " failed with VkResult=" + result);
        }
    }
}

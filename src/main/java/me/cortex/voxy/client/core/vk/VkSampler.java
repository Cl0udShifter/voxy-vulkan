package me.cortex.voxy.client.core.vk;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkSamplerCreateInfo;

import java.nio.LongBuffer;

public final class VkSampler implements AutoCloseable {
    private final VkContext ctx;
    private final long handle;
    private boolean closed;

    public VkSampler(
            VkContext ctx,
            int minFilter,
            int magFilter,
            int mipmapMode,
            int addressMode,
            float maxLod,
            boolean compareEnable,
            int compareOp
    ) {
        this.ctx = ctx;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSamplerCreateInfo info = VkSamplerCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO)
                    .minFilter(minFilter)
                    .magFilter(magFilter)
                    .mipmapMode(mipmapMode)
                    .addressModeU(addressMode)
                    .addressModeV(addressMode)
                    .addressModeW(addressMode)
                    .minLod(0.0f)
                    .maxLod(maxLod)
                    .compareEnable(compareEnable)
                    .compareOp(compareOp)
                    .borderColor(VK10.VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);

            LongBuffer pSampler = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateSampler(ctx.device(), info, null, pSampler), "vkCreateSampler");
            this.handle = pSampler.get(0);
        }
    }

    public VkSampler(VkContext ctx, int minFilter, int magFilter, int mipmapMode, int addressMode) {
        this(ctx, minFilter, magFilter, mipmapMode, addressMode, VK10.VK_LOD_CLAMP_NONE, false, VK10.VK_COMPARE_OP_LESS_OR_EQUAL);
    }

    public static VkSampler createNearestClamp(VkContext ctx) {
        return new VkSampler(
                ctx,
                VK10.VK_FILTER_NEAREST,
                VK10.VK_FILTER_NEAREST,
                VK10.VK_SAMPLER_MIPMAP_MODE_NEAREST,
                VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        );
    }

    public static VkSampler createLinearClamp(VkContext ctx) {
        return new VkSampler(
                ctx,
                VK10.VK_FILTER_LINEAR,
                VK10.VK_FILTER_LINEAR,
                VK10.VK_SAMPLER_MIPMAP_MODE_LINEAR,
                VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        );
    }

    public long handle() {
        if (this.closed) throw new IllegalStateException("VkSampler already closed");
        return this.handle;
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        VkDevice dev = this.ctx.device();
        long s = this.handle;
        this.ctx.deferDestroy(() -> VK10.vkDestroySampler(dev, s, null));
    }
}

package me.cortex.voxy.client.core.vk.compute;

import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkImage;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkSync;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDevice;

import java.nio.ByteBuffer;

/**
 * Pure-compute Vulkan Hierarchical-Z depth pyramid (R32_SFLOAT, power-of-two dimensions, full mip chain).
 * Supports both Reverse-Z (min reduction, MC 26.4 default) and standard Z (max reduction).
 */
public final class VkHiZBuffer implements AutoCloseable {
    private final VkContext ctx;
    private final VkComputePipeline reducePipe;
    private final VkSampler sampler;

    private VkImage image;
    private long[] mipViews;
    private int width;
    private int height;
    private int levels;
    private boolean closed;

    public VkHiZBuffer(VkContext ctx, boolean reverseZ) {
        this.ctx = ctx;
        this.sampler = VkSampler.createNearestClamp(ctx);

        String src = VkShaderSource.of("voxy:vk/hiz/hiz_reduce.comp")
                .defineIf("USE_REVERSE_Z", reverseZ)
                .define("USE_ZERO_ONE_DEPTH")
                .build();

        this.reducePipe = VkComputePipeline.builder(ctx, "vk/hiz/hiz_reduce.comp", src)
                .combinedImageSampler(0)
                .storageImage(1)
                .pushConstants(20)
                .build();
    }

    private void ensureAllocated(int srcWidth, int srcHeight) {
        int targetW = Math.max(1, Integer.highestOneBit(srcWidth));
        int targetH = Math.max(1, Integer.highestOneBit(srcHeight));
        if (this.image != null && this.width == targetW && this.height == targetH) {
            return;
        }
        destroyImageAndViews();

        this.width = targetW;
        this.height = targetH;
        this.levels = 1 + (31 - Integer.numberOfLeadingZeros(Math.max(targetW, targetH)));

        this.image = new VkImage(
                this.ctx,
                VK10.VK_FORMAT_R32_SFLOAT,
                VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                targetW,
                targetH,
                this.levels,
                1,
                VK10.VK_IMAGE_USAGE_STORAGE_BIT
                        | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                        | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );

        this.mipViews = new long[this.levels];
        for (int i = 0; i < this.levels; i++) {
            this.mipViews[i] = this.image.createMipView(i);
        }
    }

    /**
     * Builds the entire Hi-Z mip chain from srcDepthView (in SHADER_READ_ONLY_OPTIMAL).
     * Leaves all mip levels of this Hi-Z image in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.
     */
    public void buildFromDepthView(VkCommandBuffer cmd, long srcDepthView, int srcWidth, int srcHeight) {
        buildFromDepthView(cmd, srcDepthView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, srcWidth, srcHeight);
    }

    /**
     * Builds the entire Hi-Z mip chain from srcDepthView in the given layout (e.g. GENERAL or SHADER_READ_ONLY_OPTIMAL).
     * Leaves all mip levels of this Hi-Z image in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.
     */
    public void buildFromDepthView(VkCommandBuffer cmd, long srcDepthView, int srcLayout, int srcWidth, int srcHeight) {
        ensureAllocated(srcWidth, srcHeight);

        // Transition all mips -> GENERAL for compute writes (discarding previous frame contents)
        VkSync.imageBarrier(
                cmd,
                this.image.image(),
                VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                0, this.levels,
                0, 1,
                VK10.VK_IMAGE_LAYOUT_UNDEFINED,
                VK10.VK_IMAGE_LAYOUT_GENERAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                0L,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer pc = stack.malloc(20);

            int prevW = srcWidth;
            int prevH = srcHeight;
            long prevView = srcDepthView;
            int prevLayout = srcLayout;
            int dstW = this.width;
            int dstH = this.height;

            for (int lvl = 0; lvl < this.levels; lvl++) {
                pc.putInt(0, prevW);
                pc.putInt(4, prevH);
                pc.putInt(8, dstW);
                pc.putInt(12, dstH);
                pc.putInt(16, 0);

                this.reducePipe.beginDispatch(cmd)
                        .combinedImageSampler(0, prevView, prevLayout, this.sampler)
                        .storageImage(1, this.mipViews[lvl], VK10.VK_IMAGE_LAYOUT_GENERAL)
                        .pushConstants(pc)
                        .dispatch((dstW + 15) / 16, (dstH + 15) / 16, 1);

                // Transition this mip from GENERAL -> SHADER_READ_ONLY_OPTIMAL before next mip or traversal reads it
                VkSync.imageBarrier(
                        cmd,
                        this.image.image(),
                        VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                        lvl, 1,
                        0, 1,
                        VK10.VK_IMAGE_LAYOUT_GENERAL,
                        VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                );

                prevW = dstW;
                prevH = dstH;
                prevView = this.mipViews[lvl];
                prevLayout = VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dstW = Math.max(1, dstW >> 1);
                dstH = Math.max(1, dstH >> 1);
            }
        }

        this.image.setTrackedLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    public VkImage image() {
        return this.image;
    }

    public long fullView() {
        return this.image.view();
    }

    public VkSampler sampler() {
        return this.sampler;
    }

    public int width() {
        return this.width;
    }

    public int height() {
        return this.height;
    }

    public int levels() {
        return this.levels;
    }

    public int packedSize() {
        return (this.width << 16) | (this.height & 0xFFFF);
    }

    private void destroyImageAndViews() {
        if (this.mipViews != null) {
            VkDevice dev = this.ctx.device();
            long[] viewsToFree = this.mipViews;
            this.mipViews = null;
            this.ctx.deferDestroy(() -> {
                for (long v : viewsToFree) {
                    if (v != VK10.VK_NULL_HANDLE) {
                        VK10.vkDestroyImageView(dev, v, null);
                    }
                }
            });
        }
        if (this.image != null) {
            this.image.close();
            this.image = null;
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        destroyImageAndViews();
        this.sampler.close();
        this.reducePipe.close();
    }
}

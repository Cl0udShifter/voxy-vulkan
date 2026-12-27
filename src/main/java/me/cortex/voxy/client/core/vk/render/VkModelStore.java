package me.cortex.voxy.client.core.vk.render;

import me.cortex.voxy.client.core.model.ModelFactory;
import me.cortex.voxy.client.core.model.ModelStore;
import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkImage;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.common.util.MemoryBuffer;
import net.minecraft.client.Minecraft;
import net.minecraft.resources.Identifier;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkSamplerCreateInfo;

import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;

/**
 * Vulkan backing for ModelStore: model SSBO (4 MiB), biome colour SSBO (256 KiB),
 * 12288x8192 RGBA8 4-mip block face atlas VkImage, and staged sub-image upload queue.
 */
public final class VkModelStore implements AutoCloseable {
    private record PendingTexUpload(int modelId, boolean hasMips, MemoryBuffer pixels) {
    }

    private final VkContext ctx;
    private final VkBuffer modelBuffer;
    private final VkBuffer modelColourBuffer;
    private final VkImage atlas;
    private final long blockSampler;
    private final List<PendingTexUpload> pendingAtlasUploads = new ArrayList<>();
    private VkBuffer texStaging;
    private long texStagingCap = 0L;
    private boolean atlasInitialized = false;
    private boolean closed;

    public VkModelStore(VkContext ctx) {
        this.ctx = ctx;
        this.modelBuffer = VkBuffer.createDeviceLocal(ctx, (long) ModelStore.MODEL_SIZE * (1 << 16), VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        this.modelColourBuffer = VkBuffer.createDeviceLocal(ctx, 4L * (1 << 16), VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

        int mips = Integer.numberOfTrailingZeros(ModelFactory.MODEL_TEXTURE_SIZE); // 4
        int atlasW = ModelFactory.MODEL_TEXTURE_SIZE * 3 * 256; // 12288
        int atlasH = ModelFactory.MODEL_TEXTURE_SIZE * 2 * 256; // 8192

        this.atlas = new VkImage(
                ctx,
                VK10.VK_FORMAT_R8G8B8A8_UNORM,
                VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                atlasW,
                atlasH,
                mips,
                1,
                VK10.VK_IMAGE_USAGE_SAMPLED_BIT | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );

        int maxLod = mips;
        try {
            maxLod = Math.min(mips, Minecraft.getInstance().getTextureManager()
                    .getTexture(Identifier.fromNamespaceAndPath("minecraft", "textures/atlas/blocks.png"))
                    .textureView().mipLevels());
        } catch (Throwable ignored) {
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSamplerCreateInfo info = VkSamplerCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO)
                    .minFilter(VK10.VK_FILTER_NEAREST)
                    .magFilter(VK10.VK_FILTER_NEAREST)
                    .mipmapMode(VK10.VK_SAMPLER_MIPMAP_MODE_LINEAR)
                    .addressModeU(VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .addressModeV(VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .addressModeW(VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE)
                    .minLod(0.0f)
                    .maxLod((float) maxLod);
            LongBuffer pS = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateSampler(ctx.device(), info, null, pS), "vkCreateSampler(blockAtlas)");
            this.blockSampler = pS.get(0);
        }
    }

    public VkBuffer modelBuffer() {
        return this.modelBuffer;
    }

    public VkBuffer modelColourBuffer() {
        return this.modelColourBuffer;
    }

    public VkImage atlas() {
        return this.atlas;
    }

    public long blockSampler() {
        return this.blockSampler;
    }

    public void queueModelUpload(int modelId, MemoryBuffer model, int biomeUploadIndex, MemoryBuffer biomeUpload, MemoryBuffer texture, boolean hasMips) {
        model.cpyTo(this.ctx.uploadStream().upload(this.modelBuffer, (long) modelId * ModelStore.MODEL_SIZE, ModelStore.MODEL_SIZE));
        if (biomeUploadIndex != -1 && biomeUpload != null) {
            biomeUpload.cpyTo(this.ctx.uploadStream().upload(this.modelColourBuffer, biomeUploadIndex * 4L, biomeUpload.size));
        }

        MemoryBuffer copy = new MemoryBuffer(texture.size).cpyFrom(texture.address);
        this.pendingAtlasUploads.add(new PendingTexUpload(modelId, hasMips, copy));
    }

    public void queueBiomeTableUpload(MemoryBuffer biomeColourBuffer, MemoryBuffer modelBiomeIndexPairs) {
        if (this.ctx.uploadStream().hasPending()) {
            VkCommandBuffer cmd = this.ctx.commandBuffer();
            this.ctx.uploadStream().commit(cmd, false);
            VkSync.memoryBarrier(
                    cmd,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
        }
        biomeColourBuffer.cpyTo(this.ctx.uploadStream().upload(this.modelColourBuffer, 0L, biomeColourBuffer.size));
        long ptr = modelBiomeIndexPairs.address;
        for (long offset = 0; offset < modelBiomeIndexPairs.size; offset += 8) {
            long v = MemoryUtil.memGetLong(ptr);
            ptr += 8;
            long dstOffset = (long) ModelStore.MODEL_SIZE * (v & 0xFFFFFFFFL) + 4L * 6L + 4L;
            MemoryUtil.memPutInt(this.ctx.uploadStream().upload(this.modelBuffer, dstOffset, 4L), (int) (v >>> 32));
        }
    }

    /**
     * Flushes any queued block-face atlas uploads onto cmd and ensures atlas is in SHADER_READ_ONLY_OPTIMAL.
     */
    public VkCommandBuffer flushAtlasUploads(VkCommandBuffer cmd) {
        if (!this.atlasInitialized) {
            this.atlasInitialized = true;
            this.atlas.transition(
                    cmd,
                    VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
            );
        }

        if (this.pendingAtlasUploads.isEmpty()) {
            return cmd;
        }

        long totalBytes = 0L;
        int totalRegions = 0;
        for (PendingTexUpload u : this.pendingAtlasUploads) {
            totalBytes += (u.pixels.size + 15L) & ~15L;
            totalRegions += u.hasMips ? ModelFactory.LAYERS : 1;
        }

        // Prefer persistent staging ring scratch slice (zero vmaCreateBuffer churn); fall back to transient buffer only if oversized
        VkBuffer ownedStaging = null;
        long stagingHandle;
        long stagingBaseOffset;
        long baseAddr;
        if (totalBytes <= 16L * 1024L * 1024L) {
            var slice = this.ctx.uploadStream().allocScratch(totalBytes);
            cmd = this.ctx.commandBuffer();
            stagingHandle = slice.buffer().handle();
            stagingBaseOffset = slice.offset();
            baseAddr = slice.mappedAddress();
        } else {
            ownedStaging = VkBuffer.createHostUpload(this.ctx, totalBytes, 0);
            stagingHandle = ownedStaging.handle();
            stagingBaseOffset = 0L;
            baseAddr = ownedStaging.mappedAddress();
        }

        try {
            this.atlas.transition(
                    cmd,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );

            VkBufferImageCopy.Buffer regions = VkBufferImageCopy.calloc(totalRegions);
            try {
                long cursor = 0L;
                int rIdx = 0;
                for (PendingTexUpload u : this.pendingAtlasUploads) {
                    long startOffset = cursor;
                    MemoryUtil.memCopy(u.pixels.address, baseAddr + startOffset, u.pixels.size);
                    cursor = (startOffset + u.pixels.size + 15L) & ~15L;

                    int baseX = (u.modelId & 0xFF) * ModelFactory.MODEL_TEXTURE_SIZE * 3;
                    int baseY = ((u.modelId >> 8) & 0xFF) * ModelFactory.MODEL_TEXTURE_SIZE * 2;

                    long mipOffset = stagingBaseOffset + startOffset;
                    int mipCount = u.hasMips ? ModelFactory.LAYERS : 1;
                    for (int lvl = 0; lvl < mipCount; lvl++) {
                        int mw = (ModelFactory.MODEL_TEXTURE_SIZE * 3) >> lvl;
                        int mh = (ModelFactory.MODEL_TEXTURE_SIZE * 2) >> lvl;
                        VkBufferImageCopy reg = regions.get(rIdx++);
                        reg.bufferOffset(mipOffset);
                        reg.imageSubresource()
                                .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                                .mipLevel(lvl)
                                .baseArrayLayer(0)
                                .layerCount(1);
                        reg.imageOffset().set(baseX >> lvl, baseY >> lvl, 0);
                        reg.imageExtent().set(mw, mh, 1);
                        mipOffset += (long) mw * mh * 4L;
                    }
                }

                if (ownedStaging != null) {
                    ownedStaging.flush(0L, VK10.VK_WHOLE_SIZE);
                } else {
                    this.ctx.uploadStream().flushRange(stagingBaseOffset, totalBytes);
                }
                VK10.vkCmdCopyBufferToImage(cmd, stagingHandle, this.atlas.image(), VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions);
            } finally {
                regions.free();
            }

            this.atlas.transition(
                    cmd,
                    VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
            );
        } finally {
            if (ownedStaging != null) {
                ownedStaging.close();
            }
        }

        for (PendingTexUpload u : this.pendingAtlasUploads) {
            u.pixels.free();
        }
        this.pendingAtlasUploads.clear();
        return cmd;
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        for (PendingTexUpload u : this.pendingAtlasUploads) {
            u.pixels.free();
        }
        this.pendingAtlasUploads.clear();
        if (this.texStaging != null) {
            this.texStaging.close();
            this.texStaging = null;
        }
        long s = this.blockSampler;
        var dev = this.ctx.device();
        this.ctx.deferDestroy(() -> VK10.vkDestroySampler(dev, s, null));
        this.atlas.close();
        this.modelColourBuffer.close();
        this.modelBuffer.close();
    }
}

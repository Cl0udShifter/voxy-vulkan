package me.cortex.voxy.client.core.vk.render;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkSync;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

/**
 * Shared 16-bit quad index buffer matching SharedIndexBuffer.generateQuadIndicesShort(16380).
 */
public final class VkSharedIndexBuffer implements AutoCloseable {
    public static final int QUAD_COUNT = 16380;
    public static final long BYTE_SIZE = QUAD_COUNT * 6L * 2L;

    private final VkBuffer indexBuffer;
    private boolean closed;

    public VkSharedIndexBuffer(VkContext ctx) {
        this.indexBuffer = VkBuffer.createDeviceLocal(ctx, BYTE_SIZE, VK10.VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        long ptr = ctx.uploadStream().upload(this.indexBuffer, 0L, BYTE_SIZE);
        for (int i = 0; i < QUAD_COUNT * 4; i += 4) {
            MemoryUtil.memPutShort(ptr + 0, (short) (i + 1));
            MemoryUtil.memPutShort(ptr + 2, (short) (i + 2));
            MemoryUtil.memPutShort(ptr + 4, (short) (i + 0));
            MemoryUtil.memPutShort(ptr + 6, (short) (i + 1));
            MemoryUtil.memPutShort(ptr + 8, (short) (i + 3));
            MemoryUtil.memPutShort(ptr + 10, (short) (i + 2));
            ptr += 12;
        }
        VkCommandBuffer cmd = ctx.commandBuffer();
        ctx.uploadStream().commit(cmd, false);
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_INDEX_READ_BIT_KHR
        );
    }

    public VkBuffer buffer() {
        return this.indexBuffer;
    }

    public void bind(VkCommandBuffer cmd) {
        VK10.vkCmdBindIndexBuffer(cmd, this.indexBuffer.handle(), 0L, VK10.VK_INDEX_TYPE_UINT16);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.indexBuffer.close();
    }
}

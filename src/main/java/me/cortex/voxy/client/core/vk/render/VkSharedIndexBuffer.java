package me.cortex.voxy.client.core.vk.render;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkSync;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

/**
 * Shared 16-bit quad index buffer (16380 quads) + 16-bit unit cube index buffer (12 triangles / 36 indices)
 * for hardware raster AABB occlusion culling.
 */
public final class VkSharedIndexBuffer implements AutoCloseable {
    public static final int QUAD_COUNT = 16380;
    public static final long BYTE_SIZE = QUAD_COUNT * 6L * 2L;
    public static final int CUBE_INDEX_COUNT = 36;
    public static final long CUBE_BYTE_SIZE = CUBE_INDEX_COUNT * 2L;
    public static final int BOUND_CUBES_BATCH = 32;
    public static final long BOUND_CUBES_BYTE_SIZE = (long) BOUND_CUBES_BATCH * CUBE_INDEX_COUNT * 2L;

    private static final short[] CUBE_INDICES = {
            // bottom (-Y)
            0, 1, 2, 3, 2, 1,
            // top (+Y)
            6, 5, 4, 5, 6, 7,
            // north (-Z)
            0, 4, 1, 5, 1, 4,
            // south (+Z)
            3, 6, 2, 6, 3, 7,
            // west (-X)
            2, 4, 0, 4, 2, 6,
            // east (+X)
            1, 5, 3, 7, 3, 5
    };

    private final VkBuffer indexBuffer;
    private final VkBuffer cubeIndexBuffer;
    private final VkBuffer boundCubesIndexBuffer;
    private boolean closed;

    public VkSharedIndexBuffer(VkContext ctx) {
        this.indexBuffer = VkBuffer.createDeviceLocal(ctx, BYTE_SIZE, VK10.VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        this.cubeIndexBuffer = VkBuffer.createDeviceLocal(ctx, CUBE_BYTE_SIZE, VK10.VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
        this.boundCubesIndexBuffer = VkBuffer.createDeviceLocal(ctx, BOUND_CUBES_BYTE_SIZE, VK10.VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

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

        long cptr = ctx.uploadStream().upload(this.cubeIndexBuffer, 0L, CUBE_BYTE_SIZE);
        for (int i = 0; i < CUBE_INDICES.length; i++) {
            MemoryUtil.memPutShort(cptr + (i * 2L), CUBE_INDICES[i]);
        }

        long bptr = ctx.uploadStream().upload(this.boundCubesIndexBuffer, 0L, BOUND_CUBES_BYTE_SIZE);
        for (int c = 0; c < BOUND_CUBES_BATCH; c++) {
            int base = c * 8;
            for (int i = 0; i < CUBE_INDICES.length; i++) {
                MemoryUtil.memPutShort(bptr, (short) (CUBE_INDICES[i] + base));
                bptr += 2L;
            }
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

    public void bindCube(VkCommandBuffer cmd) {
        VK10.vkCmdBindIndexBuffer(cmd, this.cubeIndexBuffer.handle(), 0L, VK10.VK_INDEX_TYPE_UINT16);
    }

    public void bindBoundCubes(VkCommandBuffer cmd) {
        VK10.vkCmdBindIndexBuffer(cmd, this.boundCubesIndexBuffer.handle(), 0L, VK10.VK_INDEX_TYPE_UINT16);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.boundCubesIndexBuffer.close();
        this.cubeIndexBuffer.close();
        this.indexBuffer.close();
    }
}

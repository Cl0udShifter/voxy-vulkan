package me.cortex.voxy.client.core.vk.compute;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkSync;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;

/**
 * Vulkan GPU visibility cleaner pipelines matching NodeCleaner (batch_visibility_set, sort_visibility, result_transformer).
 */
public final class VkNodeCleaner implements AutoCloseable {
    public static final int SORTING_WORKER_SIZE = 64;
    public static final int WORK_PER_THREAD = 8;
    public static final int OUTPUT_COUNT = 256;

    private final VkComputePipeline batchSetPipe;
    private final VkComputePipeline sortPipe;
    private final VkComputePipeline transformPipe;
    private boolean closed;

    public VkNodeCleaner(VkContext ctx) {
        String batchSrc = VkShaderSource.of("voxy:vk/hierarchical/cleaner_batch_set.comp")
                .define("VISIBILITY_BUFFER_BINDING", 0)
                .define("LIST_BUFFER_BINDING", 1)
                .build();
        this.batchSetPipe = VkComputePipeline.builder(ctx, "vk/hierarchical/cleaner_batch_set.comp", batchSrc)
                .storageBuffer(0)
                .storageBuffer(1)
                .pushConstants(8)
                .build();

        String sortSrc = VkShaderSource.of("voxy:vk/hierarchical/cleaner_sort.comp")
                .define("WORK_SIZE", SORTING_WORKER_SIZE)
                .define("ELEMS_PER_THREAD", WORK_PER_THREAD)
                .define("OUTPUT_SIZE", OUTPUT_COUNT)
                .define("VISIBILITY_BUFFER_BINDING", 1)
                .define("OUTPUT_BUFFER_BINDING", 2)
                .define("NODE_DATA_BINDING", 3)
                .build();
        this.sortPipe = VkComputePipeline.builder(ctx, "vk/hierarchical/cleaner_sort.comp", sortSrc)
                .storageBuffer(1)
                .storageBuffer(2)
                .storageBuffer(3)
                .build();

        String transformSrc = VkShaderSource.of("voxy:vk/hierarchical/cleaner_transform.comp")
                .define("OUTPUT_SIZE", OUTPUT_COUNT)
                .define("MIN_ID_BUFFER_BINDING", 0)
                .define("NODE_BUFFER_BINDING", 1)
                .define("OUTPUT_BUFFER_BINDING", 2)
                .define("VISIBILITY_BUFFER_BINDING", 3)
                .build();
        this.transformPipe = VkComputePipeline.builder(ctx, "vk/hierarchical/cleaner_transform.comp", transformSrc)
                .storageBuffer(0)
                .storageBuffer(1)
                .storageBuffer(2)
                .storageBuffer(3)
                .pushConstants(4)
                .build();
    }

    public void dispatchBatchSet(VkCommandBuffer cmd, VkBuffer visibilityBuf, VkBuffer idListBuf, int count, int setTo) {
        dispatchBatchSet(cmd, visibilityBuf, idListBuf, 0L, VK10.VK_WHOLE_SIZE, count, setTo);
    }

    public void dispatchBatchSet(
            VkCommandBuffer cmd,
            VkBuffer visibilityBuf,
            VkBuffer idListBuf, long idOffset, long idRange,
            int count,
            int setTo
    ) {
        if (count <= 0) return;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer pc = stack.malloc(8);
            pc.putInt(0, count);
            pc.putInt(4, setTo);
            this.batchSetPipe.beginDispatch(cmd)
                    .storageBuffer(0, visibilityBuf)
                    .storageBuffer(1, idListBuf, idOffset, idRange)
                    .pushConstants(pc)
                    .dispatch((count + 127) / 128, 1, 1);
        }
    }

    public void dispatchSortAndTransform(
            VkCommandBuffer cmd,
            VkBuffer visibilityBuf,
            VkBuffer nodeDataBuf,
            VkBuffer outputBuf,
            int maxNodeId,
            int visibilityCounter
    ) {
        int groups = (maxNodeId + (SORTING_WORKER_SIZE * WORK_PER_THREAD) - 1) / (SORTING_WORKER_SIZE * WORK_PER_THREAD);
        if (groups <= 0) return;

        this.sortPipe.beginDispatch(cmd)
                .storageBuffer(1, visibilityBuf)
                .storageBuffer(2, outputBuf, 0L, OUTPUT_COUNT * 4L)
                .storageBuffer(3, nodeDataBuf)
                .dispatch(groups, 1, 1);

        VkSync.computeWriteToComputeReadWrite(cmd);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer pc = stack.malloc(4);
            pc.putInt(0, visibilityCounter);
            this.transformPipe.beginDispatch(cmd)
                    .storageBuffer(0, outputBuf, 0L, OUTPUT_COUNT * 4L)
                    .storageBuffer(1, nodeDataBuf)
                    .storageBuffer(2, outputBuf, OUTPUT_COUNT * 4L, OUTPUT_COUNT * 8L)
                    .storageBuffer(3, visibilityBuf)
                    .pushConstants(pc)
                    .dispatch(1, 1, 1);
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.batchSetPipe.close();
        this.sortPipe.close();
        this.transformPipe.close();
    }
}

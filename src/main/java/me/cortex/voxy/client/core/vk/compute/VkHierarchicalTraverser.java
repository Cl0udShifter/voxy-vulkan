package me.cortex.voxy.client.core.vk.compute;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.common.world.WorldEngine;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;

/**
 * Vulkan GPU-driven hierarchical LOD occlusion traverser.
 * Mirrors HierarchicalOcclusionTraverser's multi-iteration indirect compute dispatch.
 */
public final class VkHierarchicalTraverser implements AutoCloseable {
    public static final int MAX_ITERATIONS = WorldEngine.MAX_LOD_LAYER + 1;
    public static final int LOCAL_WORK_SIZE_BITS = 5;
    public static final int MAX_REQUEST_QUEUE_SIZE = 50;

    private static final int HIZ_BINDING = 0;
    private static final int SCENE_UNIFORM_BINDING = 1;
    private static final int REQUEST_QUEUE_BINDING = 2;
    private static final int RENDER_QUEUE_BINDING = 3;
    private static final int NODE_DATA_BINDING = 4;
    private static final int NODE_QUEUE_META_BINDING = 5;
    private static final int NODE_QUEUE_SOURCE_BINDING = 6;
    private static final int NODE_QUEUE_SINK_BINDING = 7;
    private static final int RENDER_TRACKER_BINDING = 8;

    private final VkComputePipeline traversalPipe;
    private boolean closed;

    public VkHierarchicalTraverser(VkContext ctx, boolean reverseZ) {
        String src = VkShaderSource.of("voxy:vk/hierarchical/traversal.comp")
                .defineIf("USE_REVERSE_Z", reverseZ)
                .define("USE_ZERO_ONE_DEPTH")
                .define("MAX_ITERATIONS", MAX_ITERATIONS)
                .define("LOCAL_SIZE_BITS", LOCAL_WORK_SIZE_BITS)
                .define("MAX_REQUEST_QUEUE_SIZE", MAX_REQUEST_QUEUE_SIZE)
                .define("HIZ_BINDING", HIZ_BINDING)
                .define("SCENE_UNIFORM_BINDING", SCENE_UNIFORM_BINDING)
                .define("REQUEST_QUEUE_BINDING", REQUEST_QUEUE_BINDING)
                .define("RENDER_QUEUE_BINDING", RENDER_QUEUE_BINDING)
                .define("NODE_DATA_BINDING", NODE_DATA_BINDING)
                .define("NODE_QUEUE_META_BINDING", NODE_QUEUE_META_BINDING)
                .define("NODE_QUEUE_SOURCE_BINDING", NODE_QUEUE_SOURCE_BINDING)
                .define("NODE_QUEUE_SINK_BINDING", NODE_QUEUE_SINK_BINDING)
                .define("RENDER_TRACKER_BINDING", RENDER_TRACKER_BINDING)
                .build();

        this.traversalPipe = VkComputePipeline.builder(ctx, "vk/hierarchical/traversal.comp", src)
                .combinedImageSampler(HIZ_BINDING)
                .uniformBuffer(SCENE_UNIFORM_BINDING)
                .storageBuffer(REQUEST_QUEUE_BINDING)
                .storageBuffer(RENDER_QUEUE_BINDING)
                .storageBuffer(NODE_DATA_BINDING)
                .storageBuffer(NODE_QUEUE_META_BINDING)
                .storageBuffer(NODE_QUEUE_SOURCE_BINDING)
                .storageBuffer(NODE_QUEUE_SINK_BINDING)
                .storageBuffer(RENDER_TRACKER_BINDING)
                .pushConstants(4)
                .build();
    }

    /**
     * Runs all MAX_ITERATIONS levels of the hierarchical LOD traversal using vkCmdDispatchIndirect.
     * Caller must have initialized queueMetaBuffer[0] with {groupCountX, 1, 1, topNodeCount}
     * and queueMetaBuffer[1..MAX_ITERATIONS-1] with {0, 1, 1, 0}.
     */
    public void dispatchAllLevels(
            VkCommandBuffer cmd,
            long hizView,
            VkSampler hizSampler,
            VkBuffer sceneUniform,
            VkBuffer requestQueue,
            VkBuffer renderQueue,
            VkBuffer nodeData,
            VkBuffer queueMetaBuffer,
            VkBuffer topNodeIds,
            VkBuffer scratchQueueA,
            VkBuffer scratchQueueB,
            VkBuffer renderTracker
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer pc = stack.malloc(4);

            for (int iter = 0; iter < MAX_ITERATIONS; iter++) {
                VkBuffer srcQueue = (iter == 0) ? topNodeIds : ((iter & 1) == 1 ? scratchQueueA : scratchQueueB);
                VkBuffer dstQueue = ((iter & 1) == 0) ? scratchQueueA : scratchQueueB;

                pc.putInt(0, iter);
                this.traversalPipe.beginDispatch(cmd)
                        .combinedImageSampler(HIZ_BINDING, hizView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, hizSampler)
                        .uniformBuffer(SCENE_UNIFORM_BINDING, sceneUniform, 0L, VK10.VK_WHOLE_SIZE)
                        .storageBuffer(REQUEST_QUEUE_BINDING, requestQueue)
                        .storageBuffer(RENDER_QUEUE_BINDING, renderQueue)
                        .storageBuffer(NODE_DATA_BINDING, nodeData)
                        .storageBuffer(NODE_QUEUE_META_BINDING, queueMetaBuffer)
                        .storageBuffer(NODE_QUEUE_SOURCE_BINDING, srcQueue)
                        .storageBuffer(NODE_QUEUE_SINK_BINDING, dstQueue)
                        .storageBuffer(RENDER_TRACKER_BINDING, renderTracker)
                        .pushConstants(pc)
                        .dispatchIndirect(queueMetaBuffer, iter * 16L);

                if (iter + 1 < MAX_ITERATIONS) {
                    VkSync.memoryBarrier(
                            cmd,
                            KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                            KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                            KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR
                                    | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                            KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR
                                    | KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
                                    | KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                    );
                }
            }
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.traversalPipe.close();
    }
}

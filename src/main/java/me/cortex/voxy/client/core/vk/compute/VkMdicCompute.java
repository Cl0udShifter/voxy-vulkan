package me.cortex.voxy.client.core.vk.compute;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkSync;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

/**
 * Vulkan MDIC command-generation compute pipeline (prep -> cmdgen -> prefixsum -> buildtranslucents).
 * Produces VkDrawIndexedIndirectCommand buffers and draw counts for vkCmdDrawIndexedIndirectCount.
 */
public final class VkMdicCompute implements AutoCloseable {
    public static final int MAX_QUADS_PER_DRAW = ((1 << 16) / 4) - 4;
    public static final int OPAQUE_DRAW_COUNT = 400_000;
    public static final int TRANSLUCENT_DRAW_COUNT = 100_000;
    public static final int TEMPORAL_DRAW_COUNT = 100_000;
    public static final int TRANSLUCENT_OFFSET = OPAQUE_DRAW_COUNT;
    public static final int TEMPORAL_OFFSET = TRANSLUCENT_OFFSET + TRANSLUCENT_DRAW_COUNT;
    public static final int TRANSLUCENT_WRITE_BASE = 1024;

    private final VkComputePipeline prepPipe;
    private final VkComputePipeline cmdGenPipe;
    private final VkComputePipeline buildTranslucentsPipe;
    private final VkBufferOps bufferOps;
    private boolean closed;

    public VkMdicCompute(VkContext ctx, VkBufferOps bufferOps) {
        this.bufferOps = bufferOps;

        String prepSrc = VkShaderSource.of("voxy:vk/mdic/prep.comp").build();
        this.prepPipe = VkComputePipeline.builder(ctx, "vk/mdic/prep.comp", prepSrc)
                .uniformBuffer(0)
                .storageBuffer(1)
                .storageBuffer(2)
                .build();

        String cmdGenSrc = VkShaderSource.of("voxy:vk/mdic/cmdgen.comp")
                .define("TRANSLUCENT_WRITE_BASE", TRANSLUCENT_WRITE_BASE)
                .define("TEMPORAL_OFFSET", TEMPORAL_OFFSET)
                .define("MAX_QUADS_PER_DRAW", MAX_QUADS_PER_DRAW)
                .define("TRANSLUCENT_DISTANCE_BUFFER_BINDING", 7)
                .build();
        this.cmdGenPipe = VkComputePipeline.builder(ctx, "vk/mdic/cmdgen.comp", cmdGenSrc)
                .uniformBuffer(0)
                .storageBuffer(1)
                .storageBuffer(2)
                .storageBuffer(3)
                .storageBuffer(4)
                .storageBuffer(5)
                .storageBuffer(6)
                .storageBuffer(7)
                .build();

        String translucentSrc = VkShaderSource.of("voxy:vk/mdic/buildtranslucents.comp")
                .define("TRANSLUCENT_WRITE_BASE", TRANSLUCENT_WRITE_BASE)
                .define("TRANSLUCENT_DISTANCE_BUFFER_BINDING", 5)
                .define("TRANSLUCENT_OFFSET", TRANSLUCENT_OFFSET)
                .define("MAX_QUADS_PER_DRAW", MAX_QUADS_PER_DRAW)
                .build();
        this.buildTranslucentsPipe = VkComputePipeline.builder(ctx, "vk/mdic/buildtranslucents.comp", translucentSrc)
                .uniformBuffer(0)
                .storageBuffer(1)
                .storageBuffer(2)
                .storageBuffer(3)
                .storageBuffer(4)
                .storageBuffer(5)
                .build();
    }

    public void dispatchPrep(VkCommandBuffer cmd, VkBuffer sceneUniform, VkBuffer drawCountBuf, VkBuffer indirectLookupBuf) {
        this.prepPipe.beginDispatch(cmd)
                .uniformBuffer(0, sceneUniform, 0L, VK10.VK_WHOLE_SIZE)
                .storageBuffer(1, drawCountBuf)
                .storageBuffer(2, indirectLookupBuf)
                .dispatch(1, 1, 1);

        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR
        );
    }

    public void dispatchCmdGenAndTranslucents(
            VkCommandBuffer cmd,
            VkBuffer sceneUniform,
            VkBuffer drawCmdBuf,
            VkBuffer drawCountBuf,
            VkBuffer sectionMetaBuf,
            VkBuffer visibilityBuf,
            VkBuffer indirectLookupBuf,
            VkBuffer positionScratchBuf,
            VkBuffer translucentDistBuf
    ) {
        // Zero translucent distance histogram (first 1024 uints = 4096 bytes)
        translucentDistBuf.cmdFill(cmd, 0L, TRANSLUCENT_WRITE_BASE * 4L, 0);
        VkSync.transferWriteToComputeRead(cmd);

        this.cmdGenPipe.beginDispatch(cmd)
                .uniformBuffer(0, sceneUniform, 0L, VK10.VK_WHOLE_SIZE)
                .storageBuffer(1, drawCmdBuf)
                .storageBuffer(2, drawCountBuf)
                .storageBuffer(3, sectionMetaBuf)
                .storageBuffer(4, visibilityBuf)
                .storageBuffer(5, indirectLookupBuf)
                .storageBuffer(6, positionScratchBuf)
                .storageBuffer(7, translucentDistBuf)
                .dispatchIndirect(drawCountBuf, 0L);

        VkSync.computeWriteToComputeReadWrite(cmd);

        // Exclusive prefix sum over the 1024 translucent distance buckets
        this.bufferOps.dispatchPrefixSum1024(cmd, translucentDistBuf);
        VkSync.computeWriteToComputeReadWrite(cmd);

        // Emit sorted translucent draw commands into drawCmdBuf[TRANSLUCENT_OFFSET..]
        this.buildTranslucentsPipe.beginDispatch(cmd)
                .uniformBuffer(0, sceneUniform, 0L, VK10.VK_WHOLE_SIZE)
                .storageBuffer(1, drawCmdBuf)
                .storageBuffer(2, drawCountBuf)
                .storageBuffer(3, sectionMetaBuf)
                .storageBuffer(4, indirectLookupBuf)
                .storageBuffer(5, translucentDistBuf)
                .dispatchIndirect(drawCountBuf, 0L);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.prepPipe.close();
        this.cmdGenPipe.close();
        this.buildTranslucentsPipe.close();
    }
}

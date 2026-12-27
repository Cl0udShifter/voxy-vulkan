package me.cortex.voxy.client.core.vk.compute;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;

/**
 * Reusable Vulkan compute utilities matching Voxy's GL util shaders:
 * memcpy (uvec2 scatter-copy), scatter (uvec4 dual-buffer scatter), set (uint scatter),
 * and 1024-element subgroup exclusive prefix sum.
 */
public final class VkBufferOps implements AutoCloseable {
    private final VkComputePipeline memcpyPipe;
    private final VkComputePipeline scatterPipe;
    private final VkComputePipeline setUintPipe;
    private final VkComputePipeline prefixSumPipe;
    private boolean closed;

    public VkBufferOps(VkContext ctx) {
        String memcpySrc = VkShaderSource.of("voxy:vk/util/memcpy.comp")
                .define("INPUT_HEADER_BUFFER_BINDING", 0)
                .define("INPUT_DATA_BUFFER_BINDING", 1)
                .define("OUTPUT_BUFFER_BINDING", 2)
                .build();
        this.memcpyPipe = VkComputePipeline.builder(ctx, "vk/util/memcpy.comp", memcpySrc)
                .storageBuffer(0)
                .storageBuffer(1)
                .storageBuffer(2)
                .build();

        String scatterSrc = VkShaderSource.of("voxy:vk/util/scatter.comp")
                .define("INPUT_BUFFER_BINDING", 0)
                .define("OUTPUT_BUFFER1_BINDING", 1)
                .define("OUTPUT_BUFFER2_BINDING", 2)
                .build();
        this.scatterPipe = VkComputePipeline.builder(ctx, "vk/util/scatter.comp", scatterSrc)
                .storageBuffer(0)
                .storageBuffer(1)
                .storageBuffer(2)
                .pushConstants(4)
                .build();

        String setUintSrc = VkShaderSource.of("voxy:vk/util/set.comp")
                .define("SETTING_BUFFER_BINDING", 0)
                .define("ENTRY_BUFFER_BINDING", 1)
                .define("TYPE", "uint")
                .build();
        this.setUintPipe = VkComputePipeline.builder(ctx, "vk/util/set.comp", setUintSrc)
                .storageBuffer(0)
                .storageBuffer(1)
                .pushConstants(4)
                .build();

        String prefixSrc = VkShaderSource.of("voxy:vk/util/prefixsum.comp")
                .define("IO_BUFFER", 0)
                .build();
        this.prefixSumPipe = VkComputePipeline.builder(ctx, "vk/util/prefixsum.comp", prefixSrc)
                .storageBuffer(0)
                .build();
    }

    public void dispatchMemcpy(VkCommandBuffer cmd, VkBuffer headerBuf, VkBuffer dataInBuf, VkBuffer outputBuf, int jobCount) {
        dispatchMemcpy(cmd, headerBuf, 0L, VK10.VK_WHOLE_SIZE, dataInBuf, 0L, VK10.VK_WHOLE_SIZE, outputBuf, jobCount);
    }

    public void dispatchMemcpy(
            VkCommandBuffer cmd,
            VkBuffer headerBuf, long headerOffset, long headerRange,
            VkBuffer dataInBuf, long dataOffset, long dataRange,
            VkBuffer outputBuf,
            int jobCount
    ) {
        if (jobCount <= 0) return;
        this.memcpyPipe.beginDispatch(cmd)
                .storageBuffer(0, headerBuf, headerOffset, headerRange)
                .storageBuffer(1, dataInBuf, dataOffset, dataRange)
                .storageBuffer(2, outputBuf)
                .dispatch(jobCount, 1, 1);
    }

    public void dispatchScatter(VkCommandBuffer cmd, VkBuffer inputBuf, VkBuffer output1, VkBuffer output2, int count) {
        dispatchScatter(cmd, inputBuf, 0L, VK10.VK_WHOLE_SIZE, output1, output2, count);
    }

    public void dispatchScatter(
            VkCommandBuffer cmd,
            VkBuffer inputBuf, long inputOffset, long inputRange,
            VkBuffer output1,
            VkBuffer output2,
            int count
    ) {
        if (count <= 0) return;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer pc = stack.malloc(4);
            pc.putInt(0, count);
            this.scatterPipe.beginDispatch(cmd)
                    .storageBuffer(0, inputBuf, inputOffset, inputRange)
                    .storageBuffer(1, output1)
                    .storageBuffer(2, output2)
                    .pushConstants(pc)
                    .dispatch((count + 127) / 128, 1, 1);
        }
    }

    public void dispatchSetUint(VkCommandBuffer cmd, VkBuffer targetBuf, VkBuffer entryBuf, int count) {
        if (count <= 0) return;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer pc = stack.malloc(4);
            pc.putInt(0, count);
            this.setUintPipe.beginDispatch(cmd)
                    .storageBuffer(0, targetBuf)
                    .storageBuffer(1, entryBuf)
                    .pushConstants(pc)
                    .dispatch((count + 127) / 128, 1, 1);
        }
    }

    /**
     * Runs an in-place exclusive prefix sum over 1024 uint elements (256 uvec4s) at offset 0 of ioBuffer.
     */
    public void dispatchPrefixSum1024(VkCommandBuffer cmd, VkBuffer ioBuffer) {
        this.prefixSumPipe.beginDispatch(cmd)
                .storageBuffer(0, ioBuffer, 0L, 1024L * 4L)
                .dispatch(1, 1, 1);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.memcpyPipe.close();
        this.scatterPipe.close();
        this.setUintPipe.close();
        this.prefixSumPipe.close();
    }
}

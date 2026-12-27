package me.cortex.voxy.client.core.vk;

import me.cortex.voxy.common.Logger;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Marco 1 startup self-test: verifies VMA buffer/image allocation, VkUploadStream,
 * Shaderc GLSL->SPIR-V compilation, VkComputePipeline + push constants, sync2 barriers,
 * VkImage layout transitions + storage image writes, and VkDownloadStream readback.
 */
public final class VkSelfTest {
    private static final String SSBO_COMPUTE_GLSL = """
            #version 460 core
            layout(local_size_x = 64) in;

            layout(std430, set = 0, binding = 0) readonly buffer InBuf {
                uint inData[];
            };
            layout(std430, set = 0, binding = 1) writeonly buffer OutBuf {
                uint outData[];
            };

            layout(push_constant) uniform Push {
                uint multiplier;
                uint bias;
            } pc;

            void main() {
                uint idx = gl_GlobalInvocationID.x;
                outData[idx] = inData[idx] * pc.multiplier + pc.bias;
            }
            """;

    private static final String IMAGE_COMPUTE_GLSL = """
            #version 460 core
            layout(local_size_x = 8, local_size_y = 8) in;

            layout(r32f, set = 0, binding = 0) writeonly uniform image2D outImg;

            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                float v = float(p.x + p.y * 64) + 0.5;
                imageStore(outImg, p, vec4(v, 0.0, 0.0, 1.0));
            }
            """;

    private VkSelfTest() {
    }

    public static boolean run(VkContext ctx) {
        long startNs = System.nanoTime();
        try {
            int ssboChecked = testSsboComputeRoundtrip(ctx);
            int imgChecked = testStorageImageRoundtrip(ctx);
            long elapsedMs = (System.nanoTime() - startNs) / 1_000_000L;
            Logger.info("[Voxy/Vulkan] Marco 1 GPU self-test PASSED (compute SSBO: "
                    + ssboChecked + "/256 ok, storage image: " + imgChecked + "/4096 ok, elapsed=" + elapsedMs + "ms)");
            return true;
        } catch (Throwable t) {
            Logger.error("[Voxy/Vulkan] Marco 1 GPU self-test FAILED", t);
            return false;
        }
    }

    private static int testSsboComputeRoundtrip(VkContext ctx) {
        final int count = 256;
        final long byteSize = count * 4L;
        final int mult = 3;
        final int bias = 17;

        AtomicInteger verified = new AtomicInteger(0);

        try (
                VkBuffer inBuf = VkBuffer.createDeviceLocal(ctx, byteSize, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer outBuf = VkBuffer.createDeviceLocal(ctx, byteSize, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkComputePipeline pipe = VkComputePipeline.builder(ctx, "voxy_selftest_ssbo.comp", SSBO_COMPUTE_GLSL)
                        .storageBuffer(0)
                        .storageBuffer(1)
                        .pushConstants(8)
                        .build()
        ) {
            long uploadAddr = ctx.uploadStream().upload(inBuf, 0L, byteSize);
            for (int i = 0; i < count; i++) {
                MemoryUtil.memPutInt(uploadAddr + (i * 4L), i);
            }

            VkCommandBuffer cmd = ctx.commandBuffer();
            ctx.uploadStream().commit(cmd, true);

            try (MemoryStack stack = MemoryStack.stackPush()) {
                ByteBuffer push = stack.malloc(8);
                push.putInt(0, mult);
                push.putInt(4, bias);
                pipe.beginDispatch(cmd)
                        .storageBuffer(0, inBuf)
                        .storageBuffer(1, outBuf)
                        .pushConstants(push)
                        .dispatch(count / 64, 1, 1);
            }

            VkSync.computeWriteToTransferRead(cmd);
            ctx.downloadStream().download(cmd, outBuf, 0L, byteSize, addr -> {
                for (int i = 0; i < count; i++) {
                    int actual = MemoryUtil.memGetInt(addr + (i * 4L));
                    int expected = i * mult + bias;
                    if (actual != expected) {
                        throw new IllegalStateException("SSBO mismatch at [" + i + "]: expected " + expected + ", got " + actual);
                    }
                }
                verified.set(count);
            });

            ctx.downloadStream().flushAndWait();
            ctx.tick();
        }

        if (verified.get() != count) {
            throw new IllegalStateException("SSBO readback callback did not execute");
        }
        return verified.get();
    }

    private static int testStorageImageRoundtrip(VkContext ctx) {
        final int width = 64;
        final int height = 64;
        final int total = width * height;
        final long byteSize = total * 4L;

        try (
                VkImage img = new VkImage(
                        ctx,
                        VK10.VK_FORMAT_R32_SFLOAT,
                        VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                        width,
                        height,
                        1,
                        1,
                        VK10.VK_IMAGE_USAGE_STORAGE_BIT | VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                );
                VkBuffer readback = VkBuffer.createHostReadback(ctx, byteSize, 0);
                VkComputePipeline pipe = VkComputePipeline.builder(ctx, "voxy_selftest_image.comp", IMAGE_COMPUTE_GLSL)
                        .storageImage(0)
                        .build()
        ) {
            VkCommandBuffer cmd = ctx.commandBuffer();

            img.transition(
                    cmd,
                    VK10.VK_IMAGE_LAYOUT_GENERAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR,
                    0L,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
            );

            pipe.beginDispatch(cmd)
                    .storageImage(0, img.view(), VK10.VK_IMAGE_LAYOUT_GENERAL)
                    .dispatch(width / 8, height / 8, 1);

            img.transition(
                    cmd,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR
            );

            img.cmdCopyToBuffer(cmd, readback, 0L, 0);
            VkSync.transferWriteToHostRead(cmd);

            ctx.submitAndWait();
            readback.invalidate(0L, VK10.VK_WHOLE_SIZE);

            long addr = readback.mappedAddress();
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    int idx = x + y * width;
                    float actual = MemoryUtil.memGetFloat(addr + (idx * 4L));
                    float expected = (float) idx + 0.5f;
                    if (Math.abs(actual - expected) > 1e-5f) {
                        throw new IllegalStateException("Image mismatch at (" + x + "," + y + "): expected " + expected + ", got " + actual);
                    }
                }
            }
            ctx.tick();
        }
        return total;
    }
}

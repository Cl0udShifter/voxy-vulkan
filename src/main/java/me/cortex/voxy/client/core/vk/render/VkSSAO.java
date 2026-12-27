package me.cortex.voxy.client.core.vk.render;

import me.cortex.voxy.client.core.RenderProperties;
import me.cortex.voxy.client.core.SSAO;
import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkImage;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.client.core.vk.compute.VkShaderSource;
import org.joml.Matrix4f;
import org.joml.Matrix4fc;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;

import java.util.List;

/**
 * Vulkan 1.2 compute SSAO matching OpenGL SSAO.java (BASIC, BETTER 12 spp, BEST 24 spp).
 * Reads opaque lodColor (with encoded face/hasAO in .a), lodDepth, and MC source depth,
 * and writes shaded opaque color with alpha=1.0 into lodSsaoColor.
 */
public final class VkSSAO implements AutoCloseable {
    private final VkContext ctx;
    private final VkComputePipeline pipeline;
    private final VkBuffer uniformBuffer;
    private final boolean betterSSAO;
    private final int spp;
    private boolean closed;

    private VkSSAO(VkContext ctx, RenderProperties properties, boolean betterSSAO, int samples) {
        this.ctx = ctx;
        this.betterSSAO = betterSSAO;
        this.spp = samples;

        VkShaderSource srcBuilder = VkShaderSource.of("voxy:vk/post/ssao.comp")
                .defineIf("USE_ZERO_ONE_DEPTH", properties.isZero2One())
                .defineIf("USE_REVERSE_Z", properties.isReverseZ());

        if (betterSSAO) {
            srcBuilder.define("BETTER_SSAO")
                    .define("SSAO_STEPS", samples);
            StringBuilder arr = new StringBuilder();
            for (int i = 0; i < samples; i++) {
                float a = (i + 0.5f) * (1.0f / samples);
                float base = (float) (i * (1.0 / 1.6180339887) + 0.5);
                float r = (float) Math.sqrt(base % 1.0f);
                float theta = a * 6.2831853f;
                arr.append("vec2(")
                        .append((float) (r * Math.cos(theta)))
                        .append(", ")
                        .append((float) (r * Math.sin(theta)))
                        .append(")");
                if (i != samples - 1) {
                    arr.append(", ");
                }
            }
            srcBuilder.replace("%%CONST_ARRAY%%", arr.toString());
        }

        String glsl = srcBuilder.build();
        VkComputePipeline.Builder pb = VkComputePipeline.builder(ctx, "vk/post/ssao.comp", glsl)
                .uniformBuffer(0)
                .storageImage(1)
                .combinedImageSampler(2)
                .combinedImageSampler(3);
        if (betterSSAO) {
            pb.combinedImageSampler(4);
        }
        this.pipeline = pb.build();
        this.uniformBuffer = VkBuffer.createDeviceLocal(ctx, 256L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    }

    public static VkSSAO create(VkContext ctx, RenderProperties properties, SSAO.SSAOMode mode) {
        return switch (mode) {
            case BASIC -> new VkSSAO(ctx, properties, false, 0);
            case BETTER -> new VkSSAO(ctx, properties, true, 12);
            case BEST -> new VkSSAO(ctx, properties, true, 24);
            case AUTO -> {
                long vram = queryDedicatedVramBytes(ctx);
                if (vram >= 7_000_000_000L) {
                    yield new VkSSAO(ctx, properties, true, 24);
                } else if (vram >= 2_500_000_000L) {
                    yield new VkSSAO(ctx, properties, true, 12);
                } else {
                    yield new VkSSAO(ctx, properties, false, 0);
                }
            }
        };
    }

    private static long queryDedicatedVramBytes(VkContext ctx) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPhysicalDeviceMemoryProperties memProps = VkPhysicalDeviceMemoryProperties.calloc(stack);
            VK10.vkGetPhysicalDeviceMemoryProperties(ctx.device().getPhysicalDevice(), memProps);
            long total = 0L;
            int count = memProps.memoryHeapCount();
            for (int i = 0; i < count; i++) {
                var heap = memProps.memoryHeaps(i);
                if ((heap.flags() & VK10.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                    total += heap.size();
                }
            }
            return total;
        }
    }

    public VkCommandBuffer dispatch(
            VkCommandBuffer cmd,
            Matrix4fc voxyProj,
            Matrix4fc modelView,
            Matrix4fc vanillaProj,
            Matrix4fc voxyMVP,
            VkImage colourOut,
            VkImage colourIn,
            VkImage lodDepth,
            long mcDepthSampleView,
            VkSampler nearestSampler,
            VkSampler linearSampler,
            int width,
            int height
    ) {
        Matrix4f scratch = new Matrix4f();
        if (this.betterSSAO) {
            long ptr = this.ctx.uploadStream().upload(this.uniformBuffer, 0L, 256L);
            voxyProj.getToAddress(ptr); ptr += 64L;
            voxyProj.invert(scratch).getToAddress(ptr); ptr += 64L;
            modelView.getToAddress(ptr); ptr += 64L;
            vanillaProj.invert(scratch).getToAddress(ptr);
        } else {
            long ptr = this.ctx.uploadStream().upload(this.uniformBuffer, 0L, 128L);
            voxyMVP.getToAddress(ptr); ptr += 64L;
            voxyMVP.invert(scratch).getToAddress(ptr);
        }
        cmd = this.ctx.commandBuffer();
        this.ctx.uploadStream().commit(cmd, true);

        VkSampler depthSampler = this.betterSSAO ? nearestSampler : linearSampler;
        var dispatch = this.pipeline.beginDispatch(cmd)
                .uniformBuffer(0, this.uniformBuffer, 0L, VK10.VK_WHOLE_SIZE)
                .storageImage(1, colourOut.view(), VK10.VK_IMAGE_LAYOUT_GENERAL)
                .combinedImageSampler(2, colourIn.view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, nearestSampler)
                .combinedImageSampler(3, lodDepth.view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, depthSampler);
        if (this.betterSSAO) {
            dispatch.combinedImageSampler(4, mcDepthSampleView, VK10.VK_IMAGE_LAYOUT_GENERAL, nearestSampler);
        }
        dispatch.dispatch((width + 7) / 8, (height + 7) / 8, 1);
        return cmd;
    }

    public void addDebugInfo(List<String> debug) {
        debug.add("SSAO: " + (this.betterSSAO ? ("new (" + this.spp + " spp)") : "basic"));
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.pipeline.close();
        this.uniformBuffer.close();
    }
}

package me.cortex.voxy.client.core.vk.render;

import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.vulkan.VulkanConst;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuBuffer;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuSampler;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import it.unimi.dsi.fastutil.ints.Int2ObjectMap;
import me.cortex.voxy.client.core.RenderProperties;
import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkImage;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.client.core.vk.compute.VkMdicCompute;
import me.cortex.voxy.client.core.vk.compute.VkShaderSource;
import me.cortex.voxy.client.iris.IrisShaderPatch;
import me.cortex.voxy.client.iris.IrisVoxyRenderPipelineData;
import me.cortex.voxy.common.Logger;
import net.irisshaders.iris.Iris;
import net.irisshaders.iris.backend.IrisImage;
import net.irisshaders.iris.gl.sampler.GlSampler;
import net.irisshaders.iris.vulkan.VulkanRenderBackend;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix4f;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL33;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkAttachmentDescription;
import org.lwjgl.vulkan.VkAttachmentReference;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkClearDepthStencilValue;
import org.lwjgl.vulkan.VkClearValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkFormatProperties;
import org.lwjgl.vulkan.VkFramebufferCreateInfo;
import org.lwjgl.vulkan.VkImageCopy;
import org.lwjgl.vulkan.VkImageSubresourceRange;
import org.lwjgl.vulkan.VkImageViewCreateInfo;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderPassBeginInfo;
import org.lwjgl.vulkan.VkRenderPassCreateInfo;
import org.lwjgl.vulkan.VkSubpassDependency;
import org.lwjgl.vulkan.VkSubpassDescription;
import org.lwjgl.vulkan.VkViewport;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Native Vulkan 1.2 Iris shaderpack render pipeline for Voxy.
 * Renders opaque and translucent LODs directly into Iris's MRT RenderTargets (VK_IMAGE_LAYOUT_GENERAL),
 * maintains two depth-stencil targets (vxDepthTexOpaque and vxDepthTexTrans) with stencil masking and
 * shaderDepthHackFix, and binds all voxy.json uniforms, SSBOs, and samplers (including sampler2DShadow).
 */
public final class VkIrisPipeline implements AutoCloseable {
    private static final int UNIFORM_BINDING_POINT = 7;
    private static final int BASE_BUFFER_BINDING_INDEX = 10;

    private record SamplerKey(boolean linear, boolean mipmapped, boolean linearMips, boolean clamp, boolean hardwareShadow) {
    }

    // Shared 1x1 fallback images so Iris's VulkanSamplerHeap never receives VK_NULL_HANDLE
    private static @Nullable VkImage fallbackDepthImage;
    private static @Nullable VkImage fallbackColorImage;
    private static boolean fallbackInitialized = false;

    public static long getFallbackDepthView() {
        VkContext ctx = VkContext.getNullable();
        if (ctx == null) {
            return VK10.VK_NULL_HANDLE;
        }
        ensureFallbackImages(ctx);
        return fallbackDepthImage != null ? fallbackDepthImage.view() : VK10.VK_NULL_HANDLE;
    }

    public static void shutdownFallbackImages() {
        if (fallbackDepthImage != null) {
            fallbackDepthImage.close();
            fallbackDepthImage = null;
        }
        if (fallbackColorImage != null) {
            fallbackColorImage.close();
            fallbackColorImage = null;
        }
        fallbackInitialized = false;
    }

    private static long getFallbackColorView(VkContext ctx) {
        ensureFallbackImages(ctx);
        return fallbackColorImage != null ? fallbackColorImage.view() : VK10.VK_NULL_HANDLE;
    }

    private static void ensureFallbackImages(VkContext ctx) {
        if (fallbackDepthImage == null) {
            fallbackDepthImage = new VkImage(
                    ctx,
                    VK10.VK_FORMAT_D32_SFLOAT,
                    VK10.VK_IMAGE_ASPECT_DEPTH_BIT,
                    1, 1, 1, 1,
                    VK10.VK_IMAGE_USAGE_SAMPLED_BIT | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT
            );
            fallbackColorImage = new VkImage(
                    ctx,
                    VK10.VK_FORMAT_R8G8B8A8_UNORM,
                    VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                    1, 1, 1, 1,
                    VK10.VK_IMAGE_USAGE_SAMPLED_BIT | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT
            );
            fallbackInitialized = false;
        }
        if (!fallbackInitialized && !ctx.isInRenderPass()) {
            VkCommandBuffer cmd = ctx.commandBuffer();
            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkSync.imageBarrier(
                        cmd,
                        fallbackDepthImage.image(),
                        VK10.VK_IMAGE_ASPECT_DEPTH_BIT,
                        0, 1, 0, 1,
                        VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
                );
                VkSync.imageBarrier(
                        cmd,
                        fallbackColorImage.image(),
                        VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                        0, 1, 0, 1,
                        VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
                );

                VkImageSubresourceRange depthRange = VkImageSubresourceRange.calloc(stack)
                        .aspectMask(VK10.VK_IMAGE_ASPECT_DEPTH_BIT)
                        .baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
                VkClearDepthStencilValue clearDepth = VkClearDepthStencilValue.calloc(stack)
                        .depth(RenderProperties.getRenderProperties().clearDepth())
                        .stencil(0);
                VK10.vkCmdClearDepthStencilImage(cmd, fallbackDepthImage.image(), VK10.VK_IMAGE_LAYOUT_GENERAL, clearDepth, depthRange);

                VkImageSubresourceRange colorRange = VkImageSubresourceRange.calloc(stack)
                        .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                        .baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
                VkClearColorValue clearColor = VkClearColorValue.calloc(stack);
                clearColor.float32(0, 0.0f).float32(1, 0.0f).float32(2, 0.0f).float32(3, 0.0f);
                VK10.vkCmdClearColorImage(cmd, fallbackColorImage.image(), VK10.VK_IMAGE_LAYOUT_GENERAL, clearColor, colorRange);

                VkSync.imageBarrier(
                        cmd,
                        fallbackDepthImage.image(),
                        VK10.VK_IMAGE_ASPECT_DEPTH_BIT,
                        0, 1, 0, 1,
                        VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_GENERAL,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                );
                VkSync.imageBarrier(
                        cmd,
                        fallbackColorImage.image(),
                        VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                        0, 1, 0, 1,
                        VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_GENERAL,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                );
            }
            fallbackDepthImage.setTrackedLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);
            fallbackColorImage.setTrackedLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);
            fallbackInitialized = true;
        }
    }

    private final VkContext ctx;
    private final RenderProperties properties;
    private final IrisVoxyRenderPipelineData data;
    private final int depthStencilFormat;
    private final int baseSamplerBinding;
    private final int ssboCount;
    private final int samplerCount;

    // Shaderpack std140 UBO
    private final @Nullable VkBuffer shaderUniformBuffer;
    // Optional depth reprojection UBO (only used when data.renderToVanillaDepth is true)
    private final @Nullable VkBuffer reprojectUniformBuffer;

    // Sampler cache keyed by GlSampler.Description flags
    private final Map<SamplerKey, VkSampler> samplerCache = new HashMap<>();

    // Two depth-stencil targets (vxDepthTexOpaque and vxDepthTexTrans)
    private @Nullable VkImage depthOpaque;
    private long depthOpaqueSampleView = VK10.VK_NULL_HANDLE;
    private @Nullable VkImage depthTrans;
    private long depthTransSampleView = VK10.VK_NULL_HANDLE;
    private int depthWidth = 0;
    private int depthHeight = 0;

    // Cull RenderPass & Pipeline (depth-stencil only, format fixed to depthStencilFormat)
    private final long cullRenderPass;
    private final @Nullable VkGraphicsPipeline cullRasterPipe;
    private long cullFramebuffer = VK10.VK_NULL_HANDLE;

    // Opaque MRT RenderPasses, Pipelines, and Framebuffers (rebuilt if Iris attachment formats change)
    private int[] cachedOpaqueFormats = null;
    private long opaquePass1RenderPass = VK10.VK_NULL_HANDLE;
    private long opaquePass2RenderPass = VK10.VK_NULL_HANDLE;
    private @Nullable VkGraphicsPipeline setupDepthStencilPipe;
    private @Nullable VkGraphicsPipeline opaquePipe;
    private @Nullable VkGraphicsPipeline depthHackFixPipe;
    private long[] cachedOpaqueFbViews = null;
    private long opaquePass1Fb = VK10.VK_NULL_HANDLE;
    private long opaquePass2Fb = VK10.VK_NULL_HANDLE;
    private int cachedOpaqueFbW = 0;
    private int cachedOpaqueFbH = 0;

    // Translucent MRT RenderPass, Pipeline, and Framebuffer
    private int[] cachedTranslucentFormats = null;
    private long translucentRenderPass = VK10.VK_NULL_HANDLE;
    private @Nullable VkGraphicsPipeline translucentPipe;
    private long[] cachedTransFbViews = null;
    private long translucentFb = VK10.VK_NULL_HANDLE;
    private int cachedTransFbW = 0;
    private int cachedTransFbH = 0;

    // Optional vanilla depth reprojection pass (when excludeLodsFromVanillaDepth == false)
    private int cachedVanillaDepthFmt = VK10.VK_FORMAT_UNDEFINED;
    private long vanillaDepthRenderPass = VK10.VK_NULL_HANDLE;
    private @Nullable VkGraphicsPipeline vanillaDepthReprojectPipe;
    private long cachedVanillaDepthImage = VK10.VK_NULL_HANDLE;
    private long cachedVanillaDepthAttView = VK10.VK_NULL_HANDLE;
    private long vanillaDepthFb = VK10.VK_NULL_HANDLE;
    private int cachedVanillaDepthW = 0;
    private int cachedVanillaDepthH = 0;

    // Pre-built shader sources (compiled into pipelines once MRT formats are known)
    private final String vertSource;
    private final String opaqueFragSource;
    private final String translucentFragSource;

    private boolean closed = false;

    public VkIrisPipeline(VkContext ctx, RenderProperties properties, IrisVoxyRenderPipelineData data) {
        this.ctx = ctx;
        this.properties = properties;
        this.data = data;
        ensureFallbackImages(ctx);

        this.depthStencilFormat = pickDepthStencilFormat(ctx);
        this.ssboCount = data.getVkSsboSet() != null ? data.getVkSsboSet().entries().size() : 0;
        this.samplerCount = data.getVkImageSet() != null ? data.getVkImageSet().entries().size() : 0;
        this.baseSamplerBinding = BASE_BUFFER_BINDING_INDEX + this.ssboCount;

        if (data.getUniforms() != null && data.getUniforms().size() > 0) {
            int alignedSize = (data.getUniforms().size() + 15) & ~15;
            this.shaderUniformBuffer = VkBuffer.createDeviceLocal(ctx, alignedSize, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        } else {
            this.shaderUniformBuffer = null;
        }

        if (data.renderToVanillaDepth) {
            this.reprojectUniformBuffer = VkBuffer.createDeviceLocal(ctx, 128L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        } else {
            this.reprojectUniformBuffer = null;
        }

        this.vertSource = buildVertexSource();
        this.opaqueFragSource = buildFragmentSource(false);
        this.translucentFragSource = buildFragmentSource(true);

        this.cullRenderPass = createCullRenderPass();
        if (ctx.capabilities().fragmentStoresAndAtomics) {
            String cullVertSrc = buildCullVertexSource();
            String cullFragSrc = VkShaderSource.of("voxy:vk/mdic/cull_raster.frag").build();
            int depthCompare = properties.isReverseZ() ? VK10.VK_COMPARE_OP_GREATER_OR_EQUAL : VK10.VK_COMPARE_OP_LESS_OR_EQUAL;
            VkGraphicsPipeline.Builder cb = VkGraphicsPipeline.builder(ctx, "vk/iris/cull_raster", cullVertSrc, cullFragSrc, this.cullRenderPass)
                    .uniformBuffer(0, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(1, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(2, VK10.VK_SHADER_STAGE_VERTEX_BIT | VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .storageBuffer(3, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .cullMode(VK10.VK_CULL_MODE_NONE)
                    .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                    .depth(true, false, depthCompare)
                    .stencil(new VkGraphicsPipeline.StencilSpec(
                            true, VK10.VK_COMPARE_OP_EQUAL,
                            VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_KEEP,
                            0xFF, 0x00, 1
                    ))
                    .depthOnly();
            if (hasTaaUniforms()) {
                cb.uniformBuffer(UNIFORM_BINDING_POINT, VK10.VK_SHADER_STAGE_VERTEX_BIT);
            }
            this.cullRasterPipe = cb.build();
        } else {
            this.cullRasterPipe = null;
        }

        Logger.info("[Voxy/Vulkan/Iris] VkIrisPipeline initialized (depthStencilFmt=" + this.depthStencilFormat
                + ", uboBytes=" + (data.getUniforms() != null ? data.getUniforms().size() : 0)
                + ", ssbos=" + this.ssboCount
                + ", samplers=" + this.samplerCount
                + ", taa=" + (data.TAA != null)
                + ", renderToVanillaDepth=" + data.renderToVanillaDepth + ")");
    }

    private boolean hasTaaUniforms() {
        return this.data.TAA != null && this.data.getUniforms() != null;
    }

    private String buildVertexSource() {
        String base = VkShaderSource.of("voxy:vk/mdic/quads.vert")
                .define("PATCHED_SHADER")
                .defineIf("TAA_PATCH", this.data.TAA != null)
                .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                .build();
        if (this.data.TAA == null) {
            return base;
        }
        StringBuilder sb = new StringBuilder(base).append("\n\n");
        if (this.data.getUniforms() != null) {
            sb.append("layout(set = 0, binding = ").append(UNIFORM_BINDING_POINT)
                    .append(", std140) uniform ShaderUniformBindings ")
                    .append(this.data.getUniforms().layout())
                    .append(";\n\n");
        }
        sb.append("vec2 taaShift()\n").append(this.data.TAA).append("\n");
        return sb.toString();
    }

    private String buildCullVertexSource() {
        String base = VkShaderSource.of("voxy:vk/mdic/cull_raster.vert")
                .defineIf("TAA_PATCH", this.data.TAA != null)
                .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                .build();
        if (this.data.TAA == null) {
            return base;
        }
        StringBuilder sb = new StringBuilder(base).append("\n\n");
        if (this.data.getUniforms() != null) {
            sb.append("layout(set = 0, binding = ").append(UNIFORM_BINDING_POINT)
                    .append(", std140) uniform ShaderUniformBindings ")
                    .append(this.data.getUniforms().layout())
                    .append(";\n\n");
        }
        sb.append("vec2 taaShift()\n").append(this.data.TAA).append("\n");
        return sb.toString();
    }

    private String buildFragmentSource(boolean translucent) {
        String base = VkShaderSource.of("voxy:vk/mdic/quads.frag")
                .define("PATCHED_SHADER")
                .define("FRAGMENT_SHADER")
                .defineIf("TRANSLUCENT", translucent)
                .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                .build();

        StringBuilder sb = new StringBuilder(base).append("\n\n");
        if (this.data.getUniforms() != null) {
            sb.append("layout(set = 0, binding = ").append(UNIFORM_BINDING_POINT)
                    .append(", std140) uniform ShaderUniformBindings ")
                    .append(this.data.getUniforms().layout())
                    .append(";\n\n");
        }
        if (this.data.getVkSsboSet() != null) {
            sb.append("#define BUFFER_BINDING_INDEX_BASE ").append(BASE_BUFFER_BINDING_INDEX).append("\n");
            sb.append(this.data.getVkSsboSet().layout()).append("\n\n");
        }
        if (this.data.getVkImageSet() != null) {
            sb.append("#define BASE_SAMPLER_BINDING_INDEX ").append(this.baseSamplerBinding).append("\n");
            sb.append(this.data.getVkImageSet().layout()).append("\n\n");
        }

        String patch = (translucent && this.data.translucentFragPatch() != null)
                ? this.data.translucentFragPatch()
                : this.data.opaqueFragPatch();
        sb.append(patch).append("\n");
        return sb.toString();
    }

    public IrisVoxyRenderPipelineData data() {
        return this.data;
    }

    public @Nullable VkBuffer shaderUniformBuffer() {
        return this.shaderUniformBuffer;
    }

    public long opaqueDepthSampleView() {
        return this.depthOpaqueSampleView != VK10.VK_NULL_HANDLE ? this.depthOpaqueSampleView : getFallbackDepthView();
    }

    public long translucentDepthSampleView() {
        return this.depthTransSampleView != VK10.VK_NULL_HANDLE ? this.depthTransSampleView : getFallbackDepthView();
    }

    public boolean ensureDepthTargets(int width, int height) {
        if (this.depthWidth == width && this.depthHeight == height && this.depthOpaque != null && this.depthTrans != null) {
            return false;
        }
        destroyDepthTargets();
        this.depthWidth = width;
        this.depthHeight = height;

        int aspect = VK10.VK_IMAGE_ASPECT_DEPTH_BIT | VK10.VK_IMAGE_ASPECT_STENCIL_BIT;
        this.depthOpaque = new VkImage(
                this.ctx,
                this.depthStencilFormat,
                aspect,
                width, height, 1, 1,
                VK10.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                        | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT
        );
        this.depthTrans = new VkImage(
                this.ctx,
                this.depthStencilFormat,
                aspect,
                width, height, 1, 1,
                VK10.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                        | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                        | VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
        this.depthOpaqueSampleView = createDepthOnlyView(this.depthOpaque.image(), this.depthStencilFormat);
        this.depthTransSampleView = createDepthOnlyView(this.depthTrans.image(), this.depthStencilFormat);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkFramebufferCreateInfo cfbInfo = VkFramebufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                    .renderPass(this.cullRenderPass)
                    .pAttachments(stack.longs(this.depthOpaque.view()))
                    .width(width)
                    .height(height)
                    .layers(1);
            LongBuffer pFb = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), cfbInfo, null, pFb), "vkCreateFramebuffer(irisCull)");
            this.cullFramebuffer = pFb.get(0);
        }
        return true;
    }

    public void uploadShaderpackUniforms() {
        if (this.shaderUniformBuffer == null || this.data.getUniforms() == null) {
            return;
        }
        long ptr = this.ctx.uploadStream().upload(this.shaderUniformBuffer, 0L, this.data.getUniforms().size());
        this.data.getUniforms().updater().accept(ptr);
    }

    public void flushIrisDeferredClears() {
        if (Iris.getRenderBackend() instanceof VulkanRenderBackend vkBackend) {
            vkBackend.textures.flush();
        }
    }

    public void beginOpaquePass1(
            VkCommandBuffer cmd,
            VulkanGpuTextureView[] opaqueTargets,
            long vanillaDepthSampleView,
            long depthBoundView,
            VkSampler nearestSampler,
            float scaleX,
            float scaleY,
            boolean hasPreviousDraws,
            int prevSectionCount,
            VkSharedIndexBuffer sharedIndexBuffer,
            VkBuffer mdicUniformBuffer,
            VkBuffer geometryBuffer,
            VkModelStore vkModelStore,
            VkBuffer positionScratchBuffer,
            VkBuffer drawCmdBuffer,
            VkBuffer drawCountBuffer,
            long lightmapView,
            int width,
            int height
    ) {
        ensureOpaquePassAndFramebuffers(opaqueTargets, width, height);

        // Make sure all prior Iris color/depth/shadow/compute/clear writes are visible before we load, sample, and write
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_MEMORY_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            int colorCount = opaqueTargets.length;
            VkClearValue.Buffer clears = VkClearValue.calloc(colorCount + 1, stack);
            clears.get(colorCount).depthStencil().depth(this.properties.clearDepth()).stencil(1);

            VkRenderPassBeginInfo rpBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.opaquePass1RenderPass)
                    .framebuffer(this.opaquePass1Fb)
                    .pClearValues(clears);
            rpBegin.renderArea().offset().set(0, 0);
            rpBegin.renderArea().extent().set(width, height);

            VK10.vkCmdBeginRenderPass(cmd, rpBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, width, height);

            // 1a. Initialize depth=NEAR and stencil=0 wherever vanilla terrain was drawn
            ByteBuffer pc = stack.malloc(8);
            pc.putFloat(0, scaleX).putFloat(4, scaleY);
            this.setupDepthStencilPipe.beginBind(cmd)
                    .combinedImageSampler(0, vanillaDepthSampleView, VK10.VK_IMAGE_LAYOUT_GENERAL, nearestSampler)
                    .pushConstants(pc)
                    .bind();
            VK10.vkCmdDraw(cmd, 3, 1, 0, 0);

            // 1b. Temporal Pass 1: draw previous-frame visible opaque LODs where stencil == 1
            if (hasPreviousDraws && prevSectionCount > 0) {
                sharedIndexBuffer.bind(cmd);
                bindTerrainPipeline(
                        this.opaquePipe, cmd, false,
                        mdicUniformBuffer, geometryBuffer, vkModelStore, positionScratchBuffer,
                        lightmapView, depthBoundView, nearestSampler
                );
                int maxOpaque = Math.min((int) (prevSectionCount * 4.4f + 128), VkMdicCompute.OPAQUE_DRAW_COUNT);
                VK12.vkCmdDrawIndexedIndirectCount(
                        cmd,
                        drawCmdBuffer.handle(),
                        0L,
                        drawCountBuffer.handle(),
                        12L,
                        maxOpaque,
                        20
                );
            }

            VK10.vkCmdEndRenderPass(cmd);
        }

        // Transition depthOpaque -> SHADER_READ_ONLY_OPTIMAL for Hi-Z build
        VkSync.imageBarrier(
                cmd,
                this.depthOpaque.image(),
                VK10.VK_IMAGE_ASPECT_DEPTH_BIT | VK10.VK_IMAGE_ASPECT_STENCIL_BIT,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
        );
    }

    public boolean hasHardwareCull() {
        return this.cullRasterPipe != null;
    }

    public void runHardwareCull(
            VkCommandBuffer cmd,
            VkSharedIndexBuffer sharedIndexBuffer,
            VkBuffer mdicUniformBuffer,
            VkBuffer sectionMetaBuffer,
            VkBuffer visibilityBuffer,
            VkBuffer renderQueueBuffer,
            VkBuffer drawCountBuffer,
            int width,
            int height
    ) {
        // Transition depthOpaque SHADER_READ_ONLY_OPTIMAL -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        VkSync.imageBarrier(
                cmd,
                this.depthOpaque.image(),
                VK10.VK_IMAGE_ASPECT_DEPTH_BIT | VK10.VK_IMAGE_ASPECT_STENCIL_BIT,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkRenderPassBeginInfo cullBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.cullRenderPass)
                    .framebuffer(this.cullFramebuffer);
            cullBegin.renderArea().offset().set(0, 0);
            cullBegin.renderArea().extent().set(width, height);

            VK10.vkCmdBeginRenderPass(cmd, cullBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, width, height);
            sharedIndexBuffer.bindCube(cmd);
            VkGraphicsPipeline.Binder b = this.cullRasterPipe.beginBind(cmd)
                    .uniformBuffer(0, mdicUniformBuffer)
                    .storageBuffer(1, sectionMetaBuffer)
                    .storageBuffer(2, visibilityBuffer)
                    .storageBuffer(3, renderQueueBuffer);
            if (hasTaaUniforms() && this.shaderUniformBuffer != null) {
                b.uniformBuffer(UNIFORM_BINDING_POINT, this.shaderUniformBuffer);
            }
            b.bind();
            VK10.vkCmdDrawIndexedIndirect(cmd, drawCountBuffer.handle(), 24L, 1, 20);
            VK10.vkCmdEndRenderPass(cmd);
        }
    }

    public void transitionDepthOpaqueBackToAttachment(VkCommandBuffer cmd) {
        VkSync.imageBarrier(
                cmd,
                this.depthOpaque.image(),
                VK10.VK_IMAGE_ASPECT_DEPTH_BIT | VK10.VK_IMAGE_ASPECT_STENCIL_BIT,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
        );
    }

    public void runOpaquePass2AndCopyDepth(
            VkCommandBuffer cmd,
            int currentSections,
            VkSharedIndexBuffer sharedIndexBuffer,
            VkBuffer mdicUniformBuffer,
            VkBuffer geometryBuffer,
            VkModelStore vkModelStore,
            VkBuffer positionScratchBuffer,
            VkBuffer drawCmdBuffer,
            VkBuffer drawCountBuffer,
            long lightmapView,
            long depthBoundView,
            VkSampler nearestSampler,
            int width,
            int height
    ) {
        // Ensure hardware cull depth reads and Pass 1 color writes complete before Pass 2 writes depthOpaque/opaqueTargets
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
        );

        // Pass 2: draw newly visible temporal opaque LODs + run shaderDepthHackFix (sets depth=FAR where stencil==0)
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkRenderPassBeginInfo tempBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.opaquePass2RenderPass)
                    .framebuffer(this.opaquePass2Fb);
            tempBegin.renderArea().offset().set(0, 0);
            tempBegin.renderArea().extent().set(width, height);

            VK10.vkCmdBeginRenderPass(cmd, tempBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, width, height);

            if (currentSections > 0) {
                sharedIndexBuffer.bind(cmd);
                bindTerrainPipeline(
                        this.opaquePipe, cmd, false,
                        mdicUniformBuffer, geometryBuffer, vkModelStore, positionScratchBuffer,
                        lightmapView, depthBoundView, nearestSampler
                );
                int maxTemporal = Math.min((int) (currentSections * 4.4f + 128), VkMdicCompute.TEMPORAL_DRAW_COUNT);
                VK12.vkCmdDrawIndexedIndirectCount(
                        cmd,
                        drawCmdBuffer.handle(),
                        (long) VkMdicCompute.TEMPORAL_OFFSET * 20L,
                        drawCountBuffer.handle(),
                        20L,
                        maxTemporal,
                        20
                );
            }

            if (!this.data.skipShaderDepthHackFix && this.depthHackFixPipe != null) {
                this.depthHackFixPipe.beginBind(cmd).bind();
                VK10.vkCmdDraw(cmd, 3, 1, 0, 0);
            }

            VK10.vkCmdEndRenderPass(cmd);
        }

        // Copy depthOpaque (DEPTH + STENCIL) -> depthTrans, then leave depthOpaque in GENERAL (for vxDepthTexOpaque)
        // and depthTrans in DEPTH_STENCIL_ATTACHMENT_OPTIMAL (for translucent pass)
        int aspect = VK10.VK_IMAGE_ASPECT_DEPTH_BIT | VK10.VK_IMAGE_ASPECT_STENCIL_BIT;
        VkSync.imageBarrier(
                cmd,
                this.depthOpaque.image(),
                aspect,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR
        );
        VkSync.imageBarrier(
                cmd,
                this.depthTrans.image(),
                aspect,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR,
                0L,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageCopy.Buffer copy = VkImageCopy.calloc(1, stack);
            copy.get(0).srcSubresource().aspectMask(aspect).mipLevel(0).baseArrayLayer(0).layerCount(1);
            copy.get(0).srcOffset().set(0, 0, 0);
            copy.get(0).dstSubresource().aspectMask(aspect).mipLevel(0).baseArrayLayer(0).layerCount(1);
            copy.get(0).dstOffset().set(0, 0, 0);
            copy.get(0).extent().set(width, height, 1);
            VK10.vkCmdCopyImage(
                    cmd,
                    this.depthOpaque.image(), VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    this.depthTrans.image(), VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    copy
            );
        }

        VkSync.imageBarrier(
                cmd,
                this.depthOpaque.image(),
                aspect,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK10.VK_IMAGE_LAYOUT_GENERAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
        );
        VkSync.imageBarrier(
                cmd,
                this.depthTrans.image(),
                aspect,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
        );
    }

    public void runTranslucentPass(
            VkCommandBuffer cmd,
            VulkanGpuTextureView[] translucentTargets,
            int currentSections,
            VkSharedIndexBuffer sharedIndexBuffer,
            VkBuffer mdicUniformBuffer,
            VkBuffer geometryBuffer,
            VkModelStore vkModelStore,
            VkBuffer positionScratchBuffer,
            VkBuffer drawCmdBuffer,
            VkBuffer drawCountBuffer,
            long lightmapView,
            long depthBoundView,
            VkSampler nearestSampler,
            int width,
            int height
    ) {
        ensureTranslucentPassAndFramebuffer(translucentTargets, width, height);

        // Ensure opaque color writes are visible before translucent blending/sampling
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkRenderPassBeginInfo transBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.translucentRenderPass)
                    .framebuffer(this.translucentFb);
            transBegin.renderArea().offset().set(0, 0);
            transBegin.renderArea().extent().set(width, height);

            VK10.vkCmdBeginRenderPass(cmd, transBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, width, height);

            if (currentSections > 0) {
                sharedIndexBuffer.bind(cmd);
                bindTerrainPipeline(
                        this.translucentPipe, cmd, true,
                        mdicUniformBuffer, geometryBuffer, vkModelStore, positionScratchBuffer,
                        lightmapView, depthBoundView, nearestSampler
                );
                int maxTranslucent = Math.min(currentSections, VkMdicCompute.TRANSLUCENT_DRAW_COUNT);
                VK12.vkCmdDrawIndexedIndirectCount(
                        cmd,
                        drawCmdBuffer.handle(),
                        (long) VkMdicCompute.TRANSLUCENT_OFFSET * 20L,
                        drawCountBuffer.handle(),
                        16L,
                        maxTranslucent,
                        20
                );
            }

            VK10.vkCmdEndRenderPass(cmd);
        }
    }

    public void runOptionalVanillaDepthReprojection(
            VkCommandBuffer cmd,
            GpuTexture irisDepthTex,
            VkSampler nearestSampler,
            Matrix4f voxyMVP,
            Matrix4f vanillaMVP,
            int dstWidth,
            int dstHeight
    ) {
        if (!this.data.renderToVanillaDepth || this.reprojectUniformBuffer == null) {
            return;
        }
        if (!(irisDepthTex instanceof VulkanGpuTexture vkDepthTex)) {
            return;
        }
        if (!this.data.useViewportDims && (dstWidth != this.depthWidth || dstHeight != this.depthHeight)) {
            return;
        }

        long ptr = this.ctx.uploadStream().upload(this.reprojectUniformBuffer, 0L, 128L);
        new Matrix4f(voxyMVP).invert().getToAddress(ptr);
        vanillaMVP.getToAddress(ptr + 64L);
        this.ctx.uploadStream().commit(cmd, false);

        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
        );

        ensureVanillaDepthReprojectPass(vkDepthTex, dstWidth, dstHeight);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkRenderPassBeginInfo rpBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.vanillaDepthRenderPass)
                    .framebuffer(this.vanillaDepthFb);
            rpBegin.renderArea().offset().set(0, 0);
            rpBegin.renderArea().extent().set(dstWidth, dstHeight);

            VK10.vkCmdBeginRenderPass(cmd, rpBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, dstWidth, dstHeight);
            this.vanillaDepthReprojectPipe.beginBind(cmd)
                    .uniformBuffer(0, this.reprojectUniformBuffer)
                    .combinedImageSampler(1, this.depthTransSampleView, VK10.VK_IMAGE_LAYOUT_GENERAL, nearestSampler)
                    .bind();
            VK10.vkCmdDraw(cmd, 3, 1, 0, 0);
            VK10.vkCmdEndRenderPass(cmd);
        }
    }

    private void bindTerrainPipeline(
            VkGraphicsPipeline pipe,
            VkCommandBuffer cmd,
            boolean isTranslucentPass,
            VkBuffer mdicUniformBuffer,
            VkBuffer geometryBuffer,
            VkModelStore vkModelStore,
            VkBuffer positionScratchBuffer,
            long lightmapView,
            long depthBoundView,
            VkSampler nearestSampler
    ) {
        VkGraphicsPipeline.Binder b = pipe.beginBind(cmd)
                .uniformBuffer(0, mdicUniformBuffer)
                .storageBuffer(1, geometryBuffer)
                .storageBuffer(2, vkModelStore.modelBuffer())
                .storageBuffer(3, vkModelStore.modelColourBuffer())
                .storageBuffer(4, positionScratchBuffer)
                .combinedImageSampler(6, vkModelStore.atlas().view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vkModelStore.blockSampler())
                .combinedImageSampler(8, depthBoundView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, nearestSampler);

        if (this.shaderUniformBuffer != null) {
            b.uniformBuffer(UNIFORM_BINDING_POINT, this.shaderUniformBuffer);
        }

        IrisVoxyRenderPipelineData.VkSSBOSet ssboSet = this.data.getVkSsboSet();
        if (ssboSet != null) {
            for (var entry : ssboSet.entries()) {
                var ssbo = ssboSet.holder().getBuffer(entry.irisIndex());
                if (ssbo != null && ssbo.buffer() instanceof VulkanGpuBuffer vkBuf) {
                    b.storageBuffer(BASE_BUFFER_BINDING_INDEX + entry.bindingOffset(), vkBuf.vkBuffer(), 0L, VK10.VK_WHOLE_SIZE);
                } else {
                    b.storageBuffer(BASE_BUFFER_BINDING_INDEX + entry.bindingOffset(), positionScratchBuffer);
                }
            }
        }

        IrisVoxyRenderPipelineData.VkImageSet imgSet = this.data.getVkImageSet();
        if (imgSet != null) {
            long fallbackDepth = getFallbackDepthView();
            long fallbackColor = getFallbackColorView(this.ctx);
            List<IrisVoxyRenderPipelineData.VkSamplerEntry> entries = imgSet.entries();
            for (int i = 0; i < entries.size(); i++) {
                var entry = entries.get(i);
                long view = resolveSamplerView(entry, isTranslucentPass, lightmapView, fallbackDepth, fallbackColor);
                long sampler = resolveSamplerHandle(entry);
                b.combinedImageSampler(this.baseSamplerBinding + i, view, VK10.VK_IMAGE_LAYOUT_GENERAL, sampler);
            }
        }

        b.bind();
    }

    private long resolveSamplerView(
            IrisVoxyRenderPipelineData.VkSamplerEntry entry,
            boolean isTranslucentPass,
            long lightmapView,
            long fallbackDepth,
            long fallbackColor
    ) {
        if (entry.isLightmap()) {
            return lightmapView;
        }
        // Prevent binding an actively-written depth attachment as a sampled image
        if ("vxDepthTexOpaque".equals(entry.name())) {
            return isTranslucentPass && this.depthOpaqueSampleView != VK10.VK_NULL_HANDLE
                    ? this.depthOpaqueSampleView
                    : fallbackDepth;
        }
        if ("vxDepthTexTrans".equals(entry.name())) {
            return fallbackDepth;
        }
        long view = VK10.VK_NULL_HANDLE;
        if (entry.imageSupplier() != null) {
            IrisImage img = entry.imageSupplier().get();
            if (img != null) {
                view = img.getView();
            }
        } else if (entry.textureSupplier() != null) {
            GpuTextureView gtv = entry.textureSupplier().get();
            if (gtv instanceof VulkanGpuTextureView vkView) {
                view = vkView.vkImageView();
            }
        }
        if (view == VK10.VK_NULL_HANDLE) {
            return entry.isShadow() ? fallbackDepth : fallbackColor;
        }
        return view;
    }

    private long resolveSamplerHandle(IrisVoxyRenderPipelineData.VkSamplerEntry entry) {
        if (!entry.isShadow() && entry.nativeSamplerSupplier() != null) {
            GpuSampler ns = entry.nativeSamplerSupplier().get();
            if (ns instanceof VulkanGpuSampler vgs) {
                return vgs.vkSampler();
            }
        }
        GlSampler gs = entry.irisSamplerSupplier() != null ? entry.irisSamplerSupplier().get() : GlSampler.NEAREST;
        if (gs == null) {
            gs = GlSampler.NEAREST;
        }
        GlSampler.Description desc = gs.description();
        SamplerKey key = new SamplerKey(
                desc.linear(),
                desc.mipmapped(),
                desc.linearMips(),
                desc.clamp(),
                entry.isShadow() || desc.hardwareShadow()
        );
        return this.samplerCache.computeIfAbsent(key, k -> {
            int filter = k.linear() ? VK10.VK_FILTER_LINEAR : VK10.VK_FILTER_NEAREST;
            int mipMode = (k.mipmapped() && k.linearMips()) ? VK10.VK_SAMPLER_MIPMAP_MODE_LINEAR : VK10.VK_SAMPLER_MIPMAP_MODE_NEAREST;
            int addr = k.clamp() ? VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK10.VK_SAMPLER_ADDRESS_MODE_REPEAT;
            float maxLod = k.mipmapped() ? 1000.0f : 0.0f;
            return new VkSampler(this.ctx, filter, filter, mipMode, addr, maxLod, k.hardwareShadow(), VK10.VK_COMPARE_OP_LESS_OR_EQUAL);
        }).handle();
    }

    private void ensureOpaquePassAndFramebuffers(VulkanGpuTextureView[] targets, int width, int height) {
        int[] formats = extractFormats(targets);
        if (this.opaquePass1RenderPass == VK10.VK_NULL_HANDLE || !Arrays.equals(this.cachedOpaqueFormats, formats)) {
            destroyOpaquePassAndPipelines();
            this.cachedOpaqueFormats = formats;
            this.opaquePass1RenderPass = createMrtRenderPass(formats, true, VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, "irisOpaque1");
            this.opaquePass2RenderPass = createMrtRenderPass(formats, false, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, "irisOpaque2");

            int depthCompare = this.properties.isReverseZ() ? VK10.VK_COMPARE_OP_GREATER_OR_EQUAL : VK10.VK_COMPARE_OP_LESS_OR_EQUAL;

            List<VkGraphicsPipeline.ColorBlendSpec> noColorWrite = new ArrayList<>(formats.length);
            List<VkGraphicsPipeline.ColorBlendSpec> opaqueBlendOff = new ArrayList<>(formats.length);
            for (int i = 0; i < formats.length; i++) {
                noColorWrite.add(VkGraphicsPipeline.ColorBlendSpec.disabled(false));
                opaqueBlendOff.add(VkGraphicsPipeline.ColorBlendSpec.disabled(true));
            }

            // Setup depth + stencil mask pipeline (sets depth=NEAR, stencil=0 where vanilla terrain exists)
            String setupVert = VkShaderSource.of("voxy:vk/post/composite.vert").build();
            String setupFrag = VkShaderSource.of("voxy:vk/post/setup_depth.frag")
                    .define("USE_SCALE_FACTOR")
                    .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                    .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                    .build();
            this.setupDepthStencilPipe = VkGraphicsPipeline.builder(this.ctx, "vk/iris/setup_depth_stencil", setupVert, setupFrag, this.opaquePass1RenderPass)
                    .combinedImageSampler(0, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .pushConstants(8, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .cullMode(VK10.VK_CULL_MODE_NONE)
                    .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                    .depth(true, true, VK10.VK_COMPARE_OP_ALWAYS)
                    .stencil(new VkGraphicsPipeline.StencilSpec(
                            true, VK10.VK_COMPARE_OP_ALWAYS,
                            VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_REPLACE, VK10.VK_STENCIL_OP_KEEP,
                            0xFF, 0xFF, 0
                    ))
                    .colorAttachments(noColorWrite)
                    .build();

            // Opaque terrain pipeline (only renders where stencil == 1)
            this.opaquePipe = buildTerrainPipeline("vk/iris/quads_opaque", this.opaqueFragSource, this.opaquePass1RenderPass, depthCompare, opaqueBlendOff);

            // shaderDepthHackFix pipeline (resets depth=FAR where stencil == 0 after opaque pass 2)
            if (!this.data.skipShaderDepthHackFix) {
                String fixFrag = VkShaderSource.of("voxy:vk/post/depth_hack_fix.frag")
                        .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                        .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                        .build();
                this.depthHackFixPipe = VkGraphicsPipeline.builder(this.ctx, "vk/iris/depth_hack_fix", setupVert, fixFrag, this.opaquePass2RenderPass)
                        .cullMode(VK10.VK_CULL_MODE_NONE)
                        .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                        .depth(true, true, VK10.VK_COMPARE_OP_ALWAYS)
                        .stencil(new VkGraphicsPipeline.StencilSpec(
                                true, VK10.VK_COMPARE_OP_EQUAL,
                                VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_KEEP,
                                0xFF, 0x00, 0
                        ))
                        .colorAttachments(noColorWrite)
                        .build();
            }
        }

        long[] views = extractViewsWithDepth(targets, this.depthOpaque.view());
        if (this.opaquePass1Fb == VK10.VK_NULL_HANDLE
                || !Arrays.equals(this.cachedOpaqueFbViews, views)
                || this.cachedOpaqueFbW != width
                || this.cachedOpaqueFbH != height) {
            destroyOpaqueFramebuffers();
            this.cachedOpaqueFbViews = views;
            this.cachedOpaqueFbW = width;
            this.cachedOpaqueFbH = height;
            this.opaquePass1Fb = createFramebuffer(this.opaquePass1RenderPass, views, width, height, "irisOpaque1");
            this.opaquePass2Fb = createFramebuffer(this.opaquePass2RenderPass, views, width, height, "irisOpaque2");
        }
    }

    private void ensureTranslucentPassAndFramebuffer(VulkanGpuTextureView[] targets, int width, int height) {
        int[] formats = extractFormats(targets);
        if (this.translucentRenderPass == VK10.VK_NULL_HANDLE || !Arrays.equals(this.cachedTranslucentFormats, formats)) {
            destroyTranslucentPassAndPipeline();
            this.cachedTranslucentFormats = formats;
            this.translucentRenderPass = createMrtRenderPass(
                    formats, false,
                    VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK10.VK_IMAGE_LAYOUT_GENERAL,
                    "irisTranslucent"
            );

            int depthCompare = this.properties.isReverseZ() ? VK10.VK_COMPARE_OP_GREATER_OR_EQUAL : VK10.VK_COMPARE_OP_LESS_OR_EQUAL;
            List<VkGraphicsPipeline.ColorBlendSpec> blendSpecs = buildTranslucentBlendSpecs(formats.length, this.data.blendStates);
            this.translucentPipe = buildTerrainPipeline("vk/iris/quads_translucent", this.translucentFragSource, this.translucentRenderPass, depthCompare, blendSpecs);
        }

        long[] views = extractViewsWithDepth(targets, this.depthTrans.view());
        if (this.translucentFb == VK10.VK_NULL_HANDLE
                || !Arrays.equals(this.cachedTransFbViews, views)
                || this.cachedTransFbW != width
                || this.cachedTransFbH != height) {
            destroyTranslucentFramebuffer();
            this.cachedTransFbViews = views;
            this.cachedTransFbW = width;
            this.cachedTransFbH = height;
            this.translucentFb = createFramebuffer(this.translucentRenderPass, views, width, height, "irisTranslucent");
        }
    }

    private void ensureVanillaDepthReprojectPass(VulkanGpuTexture vkDepthTex, int width, int height) {
        int fmt = VulkanConst.toVk(vkDepthTex.getFormat());
        if (this.vanillaDepthRenderPass == VK10.VK_NULL_HANDLE || this.cachedVanillaDepthFmt != fmt) {
            destroyVanillaDepthReproject();
            this.cachedVanillaDepthFmt = fmt;
            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(1, stack);
                atts.get(0)
                        .format(fmt)
                        .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                        .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                        .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                        .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                        .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                        .initialLayout(VK10.VK_IMAGE_LAYOUT_GENERAL)
                        .finalLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

                VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                        .attachment(0)
                        .layout(VK10.VK_IMAGE_LAYOUT_GENERAL);

                VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
                subpass.get(0)
                        .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                        .colorAttachmentCount(0)
                        .pDepthStencilAttachment(depthRef);

                VkRenderPassCreateInfo rpInfo = VkRenderPassCreateInfo.calloc(stack)
                        .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                        .pAttachments(atts)
                        .pSubpasses(subpass);
                LongBuffer pRp = stack.mallocLong(1);
                VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), rpInfo, null, pRp), "vkCreateRenderPass(irisVanillaDepth)");
                this.vanillaDepthRenderPass = pRp.get(0);
            }

            String vert = VkShaderSource.of("voxy:vk/post/composite.vert").build();
            String frag = VkShaderSource.of("voxy:vk/post/reproject_depth.frag")
                    .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                    .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                    .build();
            int depthCompare = this.properties.isReverseZ() ? VK10.VK_COMPARE_OP_GREATER_OR_EQUAL : VK10.VK_COMPARE_OP_LESS_OR_EQUAL;
            this.vanillaDepthReprojectPipe = VkGraphicsPipeline.builder(this.ctx, "vk/iris/reproject_depth", vert, frag, this.vanillaDepthRenderPass)
                    .uniformBuffer(0, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .combinedImageSampler(1, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .cullMode(VK10.VK_CULL_MODE_NONE)
                    .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                    .depth(true, true, depthCompare)
                    .depthOnly()
                    .build();
        }

        long img = vkDepthTex.vkImage();
        if (this.vanillaDepthFb == VK10.VK_NULL_HANDLE
                || this.cachedVanillaDepthImage != img
                || this.cachedVanillaDepthW != width
                || this.cachedVanillaDepthH != height) {
            VkDevice dev = this.ctx.device();
            if (this.vanillaDepthFb != VK10.VK_NULL_HANDLE) {
                long old = this.vanillaDepthFb;
                this.vanillaDepthFb = VK10.VK_NULL_HANDLE;
                this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, old, null));
            }
            if (this.cachedVanillaDepthImage != img && this.cachedVanillaDepthAttView != VK10.VK_NULL_HANDLE) {
                long oldView = this.cachedVanillaDepthAttView;
                this.cachedVanillaDepthAttView = VK10.VK_NULL_HANDLE;
                this.ctx.deferDestroy(() -> VK10.vkDestroyImageView(dev, oldView, null));
            }
            if (this.cachedVanillaDepthAttView == VK10.VK_NULL_HANDLE) {
                try (MemoryStack stack = MemoryStack.stackPush()) {
                    VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                            .sType(VK10.VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO)
                            .image(img)
                            .viewType(VK10.VK_IMAGE_VIEW_TYPE_2D)
                            .format(fmt);
                    viewInfo.subresourceRange()
                            .aspectMask(VulkanConst.formatAspectMask(vkDepthTex.getFormat()))
                            .baseMipLevel(0)
                            .levelCount(1)
                            .baseArrayLayer(0)
                            .layerCount(1);
                    LongBuffer pView = stack.mallocLong(1);
                    VkContext.checkVk(VK10.vkCreateImageView(dev, viewInfo, null, pView), "vkCreateImageView(irisVanillaDepthAtt)");
                    this.cachedVanillaDepthAttView = pView.get(0);
                }
            }
            this.cachedVanillaDepthImage = img;
            this.cachedVanillaDepthW = width;
            this.cachedVanillaDepthH = height;
            this.vanillaDepthFb = createFramebuffer(this.vanillaDepthRenderPass, new long[]{this.cachedVanillaDepthAttView}, width, height, "irisVanillaDepth");
        }
    }

    private VkGraphicsPipeline buildTerrainPipeline(
            String name,
            String fragSrc,
            long renderPass,
            int depthCompare,
            List<VkGraphicsPipeline.ColorBlendSpec> colorAttachments
    ) {
        VkGraphicsPipeline.Builder b = VkGraphicsPipeline.builder(this.ctx, name, this.vertSource, fragSrc, renderPass)
                .uniformBuffer(0, VK10.VK_SHADER_STAGE_VERTEX_BIT | VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                .storageBuffer(1, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                .storageBuffer(2, VK10.VK_SHADER_STAGE_VERTEX_BIT | VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                .storageBuffer(3, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                .storageBuffer(4, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                .combinedImageSampler(6, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                .combinedImageSampler(8, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                .cullMode(VK10.VK_CULL_MODE_NONE)
                .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                .depth(true, true, depthCompare)
                .stencil(new VkGraphicsPipeline.StencilSpec(
                        true, VK10.VK_COMPARE_OP_EQUAL,
                        VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_KEEP,
                        0xFF, 0x00, 1
                ))
                .colorAttachments(colorAttachments);

        if (this.shaderUniformBuffer != null) {
            int stages = VK10.VK_SHADER_STAGE_FRAGMENT_BIT | (this.data.TAA != null ? VK10.VK_SHADER_STAGE_VERTEX_BIT : 0);
            b.uniformBuffer(UNIFORM_BINDING_POINT, stages);
        }
        for (int i = 0; i < this.ssboCount; i++) {
            b.storageBuffer(BASE_BUFFER_BINDING_INDEX + i, VK10.VK_SHADER_STAGE_FRAGMENT_BIT);
        }
        for (int i = 0; i < this.samplerCount; i++) {
            b.combinedImageSampler(this.baseSamplerBinding + i, VK10.VK_SHADER_STAGE_FRAGMENT_BIT);
        }
        return b.build();
    }

    private long createCullRenderPass() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(1, stack);
            atts.get(0)
                    .format(this.depthStencilFormat)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                    .attachment(0)
                    .layout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
            subpass.get(0)
                    .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                    .colorAttachmentCount(0)
                    .pDepthStencilAttachment(depthRef);

            VkRenderPassCreateInfo info = VkRenderPassCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                    .pAttachments(atts)
                    .pSubpasses(subpass);

            LongBuffer pRp = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), info, null, pRp), "vkCreateRenderPass(irisCull)");
            return pRp.get(0);
        }
    }

    private long createMrtRenderPass(
            int[] colorFormats,
            boolean clearDepthStencil,
            int depthInitialLayout,
            int depthFinalLayout,
            String debugName
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            int n = colorFormats.length;
            VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(n + 1, stack);
            VkAttachmentReference.Buffer colorRefs = VkAttachmentReference.calloc(n, stack);

            for (int i = 0; i < n; i++) {
                atts.get(i)
                        .format(colorFormats[i])
                        .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                        .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                        .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                        .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                        .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                        .initialLayout(VK10.VK_IMAGE_LAYOUT_GENERAL)
                        .finalLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);
                colorRefs.get(i).attachment(i).layout(VK10.VK_IMAGE_LAYOUT_GENERAL);
            }

            atts.get(n)
                    .format(this.depthStencilFormat)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(clearDepthStencil ? VK10.VK_ATTACHMENT_LOAD_OP_CLEAR : VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(clearDepthStencil ? VK10.VK_ATTACHMENT_LOAD_OP_CLEAR : VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .initialLayout(depthInitialLayout)
                    .finalLayout(depthFinalLayout);

            VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                    .attachment(n)
                    .layout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
            subpass.get(0)
                    .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                    .colorAttachmentCount(n)
                    .pColorAttachments(colorRefs)
                    .pDepthStencilAttachment(depthRef);

            VkSubpassDependency.Buffer deps = VkSubpassDependency.calloc(1, stack);
            deps.get(0)
                    .srcSubpass(0)
                    .dstSubpass(VK10.VK_SUBPASS_EXTERNAL)
                    .srcStageMask(VK10.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK10.VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                    .srcAccessMask(VK10.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK10.VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                    .dstStageMask(VK10.VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK10.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT)
                    .dstAccessMask(VK10.VK_ACCESS_SHADER_READ_BIT | VK10.VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK10.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);

            VkRenderPassCreateInfo info = VkRenderPassCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                    .pAttachments(atts)
                    .pSubpasses(subpass)
                    .pDependencies(deps);

            LongBuffer pRp = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), info, null, pRp), "vkCreateRenderPass(" + debugName + ")");
            return pRp.get(0);
        }
    }

    private long createFramebuffer(long renderPass, long[] views, int width, int height, String debugName) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer pViews = stack.mallocLong(views.length);
            for (long v : views) {
                pViews.put(v);
            }
            pViews.flip();
            VkFramebufferCreateInfo fbInfo = VkFramebufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                    .renderPass(renderPass)
                    .pAttachments(pViews)
                    .width(width)
                    .height(height)
                    .layers(1);
            LongBuffer pFb = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), fbInfo, null, pFb), "vkCreateFramebuffer(" + debugName + ")");
            return pFb.get(0);
        }
    }

    private long createDepthOnlyView(long image, int format) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO)
                    .image(image)
                    .viewType(VK10.VK_IMAGE_VIEW_TYPE_2D)
                    .format(format);
            viewInfo.subresourceRange()
                    .aspectMask(VK10.VK_IMAGE_ASPECT_DEPTH_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            LongBuffer pView = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateImageView(this.ctx.device(), viewInfo, null, pView), "vkCreateImageView(irisDepthSample)");
            return pView.get(0);
        }
    }

    private static int pickDepthStencilFormat(VkContext ctx) {
        int required = VK10.VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
                | VK10.VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkFormatProperties props = VkFormatProperties.calloc(stack);
            VK10.vkGetPhysicalDeviceFormatProperties(ctx.device().getPhysicalDevice(), VK10.VK_FORMAT_D32_SFLOAT_S8_UINT, props);
            if ((props.optimalTilingFeatures() & required) == required) {
                return VK10.VK_FORMAT_D32_SFLOAT_S8_UINT;
            }
            VK10.vkGetPhysicalDeviceFormatProperties(ctx.device().getPhysicalDevice(), VK10.VK_FORMAT_D24_UNORM_S8_UINT, props);
            if ((props.optimalTilingFeatures() & required) == required) {
                return VK10.VK_FORMAT_D24_UNORM_S8_UINT;
            }
        }
        return VK10.VK_FORMAT_D32_SFLOAT_S8_UINT;
    }

    private static int[] extractFormats(VulkanGpuTextureView[] targets) {
        int[] fmts = new int[targets.length];
        for (int i = 0; i < targets.length; i++) {
            fmts[i] = VulkanConst.toVk(targets[i].texture().getFormat());
        }
        return fmts;
    }

    private static long[] extractViewsWithDepth(VulkanGpuTextureView[] targets, long depthView) {
        long[] views = new long[targets.length + 1];
        for (int i = 0; i < targets.length; i++) {
            views[i] = targets[i].vkImageView();
        }
        views[targets.length] = depthView;
        return views;
    }

    private static List<VkGraphicsPipeline.ColorBlendSpec> buildTranslucentBlendSpecs(
            int count,
            @Nullable Int2ObjectMap<IrisShaderPatch.BlendState> blendStates
    ) {
        List<VkGraphicsPipeline.ColorBlendSpec> specs = new ArrayList<>(count);
        VkGraphicsPipeline.ColorBlendSpec def = VkGraphicsPipeline.ColorBlendSpec.alphaBlend();
        if (blendStates != null && !blendStates.isEmpty()) {
            IrisShaderPatch.BlendState init = blendStates.get(-1);
            if (init != null) {
                def = toVkBlendSpec(init);
            }
        }
        for (int i = 0; i < count; i++) {
            VkGraphicsPipeline.ColorBlendSpec spec = def;
            if (blendStates != null && blendStates.containsKey(i)) {
                spec = toVkBlendSpec(blendStates.get(i));
            }
            specs.add(spec);
        }
        return specs;
    }

    private static VkGraphicsPipeline.ColorBlendSpec toVkBlendSpec(IrisShaderPatch.BlendState s) {
        if (s == null || s.off()) {
            return VkGraphicsPipeline.ColorBlendSpec.disabled(true);
        }
        return new VkGraphicsPipeline.ColorBlendSpec(
                true,
                glToVkBlendFactor(s.sRGB()),
                glToVkBlendFactor(s.dRGB()),
                glToVkBlendFactor(s.sA()),
                glToVkBlendFactor(s.dA()),
                VkGraphicsPipeline.ColorBlendSpec.ALL_CHANNELS
        );
    }

    private static int glToVkBlendFactor(int gl) {
        return switch (gl) {
            case GL11.GL_ZERO -> VK10.VK_BLEND_FACTOR_ZERO;
            case GL11.GL_ONE -> VK10.VK_BLEND_FACTOR_ONE;
            case GL11.GL_SRC_COLOR -> VK10.VK_BLEND_FACTOR_SRC_COLOR;
            case GL11.GL_ONE_MINUS_SRC_COLOR -> VK10.VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            case GL11.GL_DST_COLOR -> VK10.VK_BLEND_FACTOR_DST_COLOR;
            case GL11.GL_ONE_MINUS_DST_COLOR -> VK10.VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
            case GL11.GL_SRC_ALPHA -> VK10.VK_BLEND_FACTOR_SRC_ALPHA;
            case GL11.GL_ONE_MINUS_SRC_ALPHA -> VK10.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            case GL11.GL_DST_ALPHA -> VK10.VK_BLEND_FACTOR_DST_ALPHA;
            case GL11.GL_ONE_MINUS_DST_ALPHA -> VK10.VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
            case GL11.GL_SRC_ALPHA_SATURATE -> VK10.VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
            case GL33.GL_SRC1_COLOR -> VK10.VK_BLEND_FACTOR_SRC1_COLOR;
            case GL33.GL_ONE_MINUS_SRC1_COLOR -> VK10.VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
            case GL33.GL_ONE_MINUS_SRC1_ALPHA -> VK10.VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
            default -> VK10.VK_BLEND_FACTOR_ONE;
        };
    }

    private static void setViewportAndScissor(MemoryStack stack, VkCommandBuffer cmd, int w, int h) {
        VkViewport.Buffer vp = VkViewport.calloc(1, stack);
        vp.get(0).x(0.0f).y(0.0f).width(w).height(h).minDepth(0.0f).maxDepth(1.0f);
        VK10.vkCmdSetViewport(cmd, 0, vp);

        VkRect2D.Buffer scissor = VkRect2D.calloc(1, stack);
        scissor.get(0).offset().set(0, 0);
        scissor.get(0).extent().set(w, h);
        VK10.vkCmdSetScissor(cmd, 0, scissor);
    }

    private void destroyDepthTargets() {
        VkDevice dev = this.ctx.device();
        if (this.cullFramebuffer != VK10.VK_NULL_HANDLE) {
            long fb = this.cullFramebuffer;
            this.cullFramebuffer = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        destroyOpaqueFramebuffers();
        destroyTranslucentFramebuffer();
        if (this.depthOpaqueSampleView != VK10.VK_NULL_HANDLE) {
            long v = this.depthOpaqueSampleView;
            this.depthOpaqueSampleView = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyImageView(dev, v, null));
        }
        if (this.depthTransSampleView != VK10.VK_NULL_HANDLE) {
            long v = this.depthTransSampleView;
            this.depthTransSampleView = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyImageView(dev, v, null));
        }
        if (this.depthOpaque != null) {
            this.depthOpaque.close();
            this.depthOpaque = null;
        }
        if (this.depthTrans != null) {
            this.depthTrans.close();
            this.depthTrans = null;
        }
    }

    private void destroyOpaqueFramebuffers() {
        VkDevice dev = this.ctx.device();
        if (this.opaquePass1Fb != VK10.VK_NULL_HANDLE) {
            long fb = this.opaquePass1Fb;
            this.opaquePass1Fb = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        if (this.opaquePass2Fb != VK10.VK_NULL_HANDLE) {
            long fb = this.opaquePass2Fb;
            this.opaquePass2Fb = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        this.cachedOpaqueFbViews = null;
    }

    private void destroyOpaquePassAndPipelines() {
        destroyOpaqueFramebuffers();
        if (this.setupDepthStencilPipe != null) {
            this.setupDepthStencilPipe.close();
            this.setupDepthStencilPipe = null;
        }
        if (this.opaquePipe != null) {
            this.opaquePipe.close();
            this.opaquePipe = null;
        }
        if (this.depthHackFixPipe != null) {
            this.depthHackFixPipe.close();
            this.depthHackFixPipe = null;
        }
        VkDevice dev = this.ctx.device();
        if (this.opaquePass1RenderPass != VK10.VK_NULL_HANDLE) {
            long rp = this.opaquePass1RenderPass;
            this.opaquePass1RenderPass = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyRenderPass(dev, rp, null));
        }
        if (this.opaquePass2RenderPass != VK10.VK_NULL_HANDLE) {
            long rp = this.opaquePass2RenderPass;
            this.opaquePass2RenderPass = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyRenderPass(dev, rp, null));
        }
    }

    private void destroyTranslucentFramebuffer() {
        if (this.translucentFb != VK10.VK_NULL_HANDLE) {
            long fb = this.translucentFb;
            VkDevice dev = this.ctx.device();
            this.translucentFb = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        this.cachedTransFbViews = null;
    }

    private void destroyTranslucentPassAndPipeline() {
        destroyTranslucentFramebuffer();
        if (this.translucentPipe != null) {
            this.translucentPipe.close();
            this.translucentPipe = null;
        }
        if (this.translucentRenderPass != VK10.VK_NULL_HANDLE) {
            long rp = this.translucentRenderPass;
            VkDevice dev = this.ctx.device();
            this.translucentRenderPass = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyRenderPass(dev, rp, null));
        }
    }

    private void destroyVanillaDepthReproject() {
        VkDevice dev = this.ctx.device();
        if (this.vanillaDepthFb != VK10.VK_NULL_HANDLE) {
            long fb = this.vanillaDepthFb;
            this.vanillaDepthFb = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        if (this.cachedVanillaDepthAttView != VK10.VK_NULL_HANDLE) {
            long v = this.cachedVanillaDepthAttView;
            this.cachedVanillaDepthAttView = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyImageView(dev, v, null));
        }
        this.cachedVanillaDepthImage = VK10.VK_NULL_HANDLE;
        if (this.vanillaDepthReprojectPipe != null) {
            this.vanillaDepthReprojectPipe.close();
            this.vanillaDepthReprojectPipe = null;
        }
        if (this.vanillaDepthRenderPass != VK10.VK_NULL_HANDLE) {
            long rp = this.vanillaDepthRenderPass;
            this.vanillaDepthRenderPass = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyRenderPass(dev, rp, null));
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;

        destroyVanillaDepthReproject();
        destroyTranslucentPassAndPipeline();
        destroyOpaquePassAndPipelines();
        destroyDepthTargets();

        if (this.cullRasterPipe != null) {
            this.cullRasterPipe.close();
        }
        VkDevice dev = this.ctx.device();
        long crp = this.cullRenderPass;
        this.ctx.deferDestroy(() -> VK10.vkDestroyRenderPass(dev, crp, null));

        for (VkSampler s : this.samplerCache.values()) {
            s.close();
        }
        this.samplerCache.clear();

        if (this.shaderUniformBuffer != null) {
            this.shaderUniformBuffer.close();
        }
        if (this.reprojectUniformBuffer != null) {
            this.reprojectUniformBuffer.close();
        }
    }
}

package me.cortex.voxy.client.core.vk.render;

import me.cortex.voxy.client.VoxyClient;
import me.cortex.voxy.client.core.RenderProperties;
import me.cortex.voxy.client.core.rendering.bounding.IBoundStore;
import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkImage;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.client.core.vk.compute.VkShaderSource;
import me.cortex.voxy.client.iris.IrisVoxyRenderPipelineData;
import me.cortex.voxy.common.util.UnsafeUtil;
import net.minecraft.client.Minecraft;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.joml.Vector3i;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkAttachmentDescription;
import org.lwjgl.vulkan.VkAttachmentReference;
import org.lwjgl.vulkan.VkClearValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkFramebufferCreateInfo;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderPassBeginInfo;
import org.lwjgl.vulkan.VkRenderPassCreateInfo;
import org.lwjgl.vulkan.VkSubpassDependency;
import org.lwjgl.vulkan.VkSubpassDescription;
import org.lwjgl.vulkan.VkViewport;

import java.nio.LongBuffer;
import java.util.Arrays;

/**
 * Native Vulkan port of BoundRenderer + StreamedBoundStore.
 * Renders back faces of all loaded vanilla Sodium chunk section AABBs into a D32_SFLOAT depth buffer
 * so Voxy LOD shaders discard any fragment falling inside a loaded vanilla chunk section.
 */
public final class VkBoundRenderer implements AutoCloseable {
    private static final int INIT_MAX_CHUNK_COUNT = 1 << 12;
    private static final int IRIS_UNIFORM_BINDING = 7;

    private final VkContext ctx;
    private final RenderProperties properties;
    private final VkBuffer uniformBuffer;
    private final long renderPass;
    private final VkGraphicsPipeline vanillaPipe;

    // Optional TAA-enabled pipeline for active Iris shaderpack
    private @Nullable IrisVoxyRenderPipelineData cachedIrisData;
    private @Nullable VkGraphicsPipeline irisPipe;

    // Streamed visible vanilla chunk section coordinates (2 ints per section)
    private int[] visibleSections = new int[INIT_MAX_CHUNK_COUNT * 2];
    private int intCount = 0;
    private boolean sectionsDirty = true;
    private VkBuffer chunkPosBuffer;

    // Depth bounding target (D32_SFLOAT, kept in SHADER_READ_ONLY_OPTIMAL after render)
    private @Nullable VkImage depthImage;
    private long framebuffer = VK10.VK_NULL_HANDLE;
    private int width = 0;
    private int height = 0;
    private boolean closed = false;

    public VkBoundRenderer(VkContext ctx, RenderProperties properties) {
        this.ctx = ctx;
        this.properties = properties;
        this.uniformBuffer = VkBuffer.createDeviceLocal(ctx, 128L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        this.chunkPosBuffer = VkBuffer.createDeviceLocal(ctx, INIT_MAX_CHUNK_COUNT * 8L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        this.renderPass = createDepthRenderPass();
        this.vanillaPipe = createOutlinePipeline("vk/chunkoutline/vanilla", null);
    }

    public void reset() {
        this.intCount = 0;
        this.sectionsDirty = true;
    }

    public void put(long pos) {
        pos = IBoundStore.transformBeforeStore(pos);
        if (this.intCount + 2 > this.visibleSections.length) {
            this.visibleSections = Arrays.copyOf(this.visibleSections, (int) (this.visibleSections.length * 1.25));
        }
        this.visibleSections[this.intCount++] = (int) (pos & 0xFFFFFFFFL);
        this.visibleSections[this.intCount++] = (int) ((pos >>> 32) & 0xFFFFFFFFL);
        this.sectionsDirty = true;
    }

    public long depthView() {
        return this.depthImage != null ? this.depthImage.view() : VK10.VK_NULL_HANDLE;
    }

    public int chunkCount() {
        return this.intCount >> 1;
    }

    public long[] copyBoundChunksSnapshot() {
        int count = this.intCount >> 1;
        long[] out = new long[count];
        for (int i = 0; i < count; i++) {
            long lo = Integer.toUnsignedLong(this.visibleSections[i * 2]);
            long hi = Integer.toUnsignedLong(this.visibleSections[i * 2 + 1]);
            out[i] = lo | (hi << 32);
        }
        return out;
    }

    public VkCommandBuffer render(
            VkCommandBuffer cmd,
            VkSharedIndexBuffer sharedIndexBuffer,
            Matrix4f voxyMVP,
            double cameraX,
            double cameraY,
            double cameraZ,
            int targetWidth,
            int targetHeight,
            @Nullable IrisVoxyRenderPipelineData irisData,
            @Nullable VkBuffer irisUniformBuffer
    ) {
        ensureTarget(targetWidth, targetHeight);

        int chunkCount = VoxyClient.disableSodiumChunkRender() ? 0 : (this.intCount >> 1);
        VkGraphicsPipeline activePipe = this.vanillaPipe;
        boolean useIrisTaa = irisData != null && irisData.TAA != null && irisUniformBuffer != null;
        if (useIrisTaa) {
            if (this.cachedIrisData != irisData || this.irisPipe == null) {
                if (this.irisPipe != null) {
                    this.irisPipe.close();
                    this.irisPipe = null;
                }
                this.cachedIrisData = irisData;
                this.irisPipe = createOutlinePipeline("vk/chunkoutline/iris_taa", irisData);
            }
            activePipe = this.irisPipe;
        }

        if (chunkCount > 0) {
            // Upload section positions if changed
            if (this.sectionsDirty) {
                long neededBytes = (long) this.intCount * 4L;
                if (neededBytes > this.chunkPosBuffer.size()) {
                    long newCap = (long) Math.ceil(neededBytes * 1.25);
                    this.chunkPosBuffer.close();
                    this.chunkPosBuffer = VkBuffer.createDeviceLocal(this.ctx, newCap, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                }
                long dst = this.ctx.uploadStream().upload(this.chunkPosBuffer, 0L, neededBytes);
                UnsafeUtil.memcpy(this.visibleSections, this.intCount, dst);
                this.sectionsDirty = false;
            }

            // Upload uniform buffer (128 bytes: MVP, cameraBlockPos, negInnerBlock + renderDistanceBlocks)
            int bx = (int) Math.floor(cameraX);
            int by = (int) Math.floor(cameraY);
            int bz = (int) Math.floor(cameraZ);
            Vector3f negInnerBlock = new Vector3f(
                    (float) (cameraX - bx),
                    (float) (cameraY - by),
                    (float) (cameraZ - bz)
            );
            float renderDistanceBlocks = Minecraft.getInstance().options.getEffectiveRenderDistance() * 16.0f;

            long ptr = this.ctx.uploadStream().upload(this.uniformBuffer, 0L, 128L);
            voxyMVP.translate(new Vector3f(negInnerBlock).negate(), new Matrix4f()).getToAddress(ptr);
            ptr += 64L;
            new Vector3i(bx, by, bz).getToAddress(ptr);
            MemoryUtil.memPutInt(ptr + 12L, 0);
            ptr += 16L;
            negInnerBlock.getToAddress(ptr);
            MemoryUtil.memPutFloat(ptr + 12L, renderDistanceBlocks);

            cmd = this.ctx.commandBuffer();
            VkSync.memoryBarrier(
                    cmd,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_READ_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
            this.ctx.uploadStream().commit(cmd, false);
            VkSync.memoryBarrier(
                    cmd,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_READ_BIT_KHR
            );
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkClearValue.Buffer clears = VkClearValue.calloc(1, stack);
            clears.get(0).depthStencil().depth(this.properties.inverseClearDepth()).stencil(0);

            VkRenderPassBeginInfo rpBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.renderPass)
                    .framebuffer(this.framebuffer)
                    .pClearValues(clears);
            rpBegin.renderArea().offset().set(0, 0);
            rpBegin.renderArea().extent().set(targetWidth, targetHeight);

            VK10.vkCmdBeginRenderPass(cmd, rpBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            if (chunkCount > 0) {
                VkViewport.Buffer vp = VkViewport.calloc(1, stack);
                vp.get(0).x(0.0f).y(0.0f).width(targetWidth).height(targetHeight).minDepth(0.0f).maxDepth(1.0f);
                VK10.vkCmdSetViewport(cmd, 0, vp);

                VkRect2D.Buffer scissor = VkRect2D.calloc(1, stack);
                scissor.get(0).offset().set(0, 0);
                scissor.get(0).extent().set(targetWidth, targetHeight);
                VK10.vkCmdSetScissor(cmd, 0, scissor);

                sharedIndexBuffer.bindBoundCubes(cmd);
                VkGraphicsPipeline.Binder b = activePipe.beginBind(cmd)
                        .uniformBuffer(0, this.uniformBuffer)
                        .storageBuffer(1, this.chunkPosBuffer);
                if (useIrisTaa) {
                    b.uniformBuffer(IRIS_UNIFORM_BINDING, irisUniformBuffer);
                }
                b.bind();

                int fullBatches = chunkCount / VkSharedIndexBuffer.BOUND_CUBES_BATCH;
                int rem = chunkCount % VkSharedIndexBuffer.BOUND_CUBES_BATCH;
                if (fullBatches > 0) {
                    VK10.vkCmdDrawIndexed(
                            cmd,
                            VkSharedIndexBuffer.CUBE_INDEX_COUNT * VkSharedIndexBuffer.BOUND_CUBES_BATCH,
                            fullBatches,
                            0, 0, 0
                    );
                }
                if (rem > 0) {
                    VK10.vkCmdDrawIndexed(
                            cmd,
                            VkSharedIndexBuffer.CUBE_INDEX_COUNT * rem,
                            1,
                            0, 0, fullBatches
                    );
                }
            }
            VK10.vkCmdEndRenderPass(cmd);
        }

        return cmd;
    }

    private VkGraphicsPipeline createOutlinePipeline(String name, @Nullable IrisVoxyRenderPipelineData irisData) {
        boolean hasTaa = irisData != null && irisData.TAA != null;
        String vert = VkShaderSource.of("voxy:vk/chunkoutline/outline.vert")
                .defineIf("TAA", hasTaa)
                .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                .build();
        if (hasTaa) {
            StringBuilder sb = new StringBuilder(vert).append("\n\n");
            if (irisData.getUniforms() != null) {
                sb.append("layout(set = 0, binding = ").append(IRIS_UNIFORM_BINDING)
                        .append(", std140) uniform ShaderUniformBindings ")
                        .append(irisData.getUniforms().layout())
                        .append(";\n\n");
            }
            sb.append("vec2 getTAA()\n").append(irisData.TAA).append("\n");
            vert = sb.toString();
        }
        String frag = VkShaderSource.of("voxy:vk/chunkoutline/outline.frag").build();

        // Keep farthest back-face depth (RevZ: LESS, StdZ: GREATER) with front-face culling (draws back faces)
        int furtherCompare = this.properties.isReverseZ() ? VK10.VK_COMPARE_OP_LESS : VK10.VK_COMPARE_OP_GREATER;
        VkGraphicsPipeline.Builder b = VkGraphicsPipeline.builder(this.ctx, name, vert, frag, this.renderPass)
                .uniformBuffer(0, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                .storageBuffer(1, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                .cullMode(VK10.VK_CULL_MODE_FRONT_BIT)
                .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                .depth(true, true, furtherCompare)
                .depthOnly();
        if (hasTaa && irisData.getUniforms() != null) {
            b.uniformBuffer(IRIS_UNIFORM_BINDING, VK10.VK_SHADER_STAGE_VERTEX_BIT);
        }
        return b.build();
    }

    private long createDepthRenderPass() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(1, stack);
            atts.get(0)
                    .format(VK10.VK_FORMAT_D32_SFLOAT)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_CLEAR)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                    .attachment(0)
                    .layout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
            subpass.get(0)
                    .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                    .colorAttachmentCount(0)
                    .pDepthStencilAttachment(depthRef);

            VkSubpassDependency.Buffer deps = VkSubpassDependency.calloc(1, stack);
            deps.get(0)
                    .srcSubpass(0)
                    .dstSubpass(VK10.VK_SUBPASS_EXTERNAL)
                    .srcStageMask(VK10.VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                    .srcAccessMask(VK10.VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                    .dstStageMask(VK10.VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                    .dstAccessMask(VK10.VK_ACCESS_SHADER_READ_BIT);

            VkRenderPassCreateInfo info = VkRenderPassCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                    .pAttachments(atts)
                    .pSubpasses(subpass)
                    .pDependencies(deps);
            LongBuffer pRp = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), info, null, pRp), "vkCreateRenderPass(boundDepth)");
            return pRp.get(0);
        }
    }

    private void ensureTarget(int w, int h) {
        if (this.width == w && this.height == h && this.depthImage != null && this.framebuffer != VK10.VK_NULL_HANDLE) {
            return;
        }
        destroyTarget();
        this.width = w;
        this.height = h;
        this.depthImage = new VkImage(
                this.ctx,
                VK10.VK_FORMAT_D32_SFLOAT,
                VK10.VK_IMAGE_ASPECT_DEPTH_BIT,
                w, h, 1, 1,
                VK10.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
        );
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkFramebufferCreateInfo fbInfo = VkFramebufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                    .renderPass(this.renderPass)
                    .pAttachments(stack.longs(this.depthImage.view()))
                    .width(w)
                    .height(h)
                    .layers(1);
            LongBuffer pFb = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), fbInfo, null, pFb), "vkCreateFramebuffer(boundDepth)");
            this.framebuffer = pFb.get(0);
        }
    }

    private void destroyTarget() {
        if (this.framebuffer != VK10.VK_NULL_HANDLE) {
            long fb = this.framebuffer;
            VkDevice dev = this.ctx.device();
            this.framebuffer = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        if (this.depthImage != null) {
            this.depthImage.close();
            this.depthImage = null;
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        destroyTarget();
        if (this.irisPipe != null) {
            this.irisPipe.close();
            this.irisPipe = null;
        }
        this.vanillaPipe.close();
        VkDevice dev = this.ctx.device();
        long rp = this.renderPass;
        this.ctx.deferDestroy(() -> VK10.vkDestroyRenderPass(dev, rp, null));
        this.chunkPosBuffer.close();
        this.uniformBuffer.close();
    }
}

package me.cortex.voxy.client.core.vk.render;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanConst;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTexture;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import me.cortex.voxy.client.VoxyClient;
import me.cortex.voxy.client.config.VoxyConfig;
import me.cortex.voxy.client.core.NormalRenderPipeline;
import me.cortex.voxy.client.core.RenderProperties;
import me.cortex.voxy.client.core.VoxyRenderSystem;
import me.cortex.voxy.client.core.diag.VkDiagDumper;
import me.cortex.voxy.client.core.model.ModelBakerySubsystem;
import me.cortex.voxy.client.core.rendering.RenderDistanceTracker;
import me.cortex.voxy.client.core.rendering.building.RenderGenerationService;
import me.cortex.voxy.client.core.rendering.hierachical.AsyncNodeManager;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkImage;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.client.core.vk.compute.VkBufferOps;
import me.cortex.voxy.client.core.vk.compute.VkHiZBuffer;
import me.cortex.voxy.client.core.vk.compute.VkHierarchicalTraverser;
import me.cortex.voxy.client.core.vk.compute.VkMdicCompute;
import me.cortex.voxy.client.core.vk.compute.VkNodeCleaner;
import me.cortex.voxy.client.core.vk.compute.VkShaderSource;
import me.cortex.voxy.client.iris.IrisVoxyRenderPipelineData;
import me.cortex.voxy.client.mixin.iris.IrisRenderingPipelineAccessor;
import me.cortex.voxy.common.Logger;
import me.cortex.voxy.common.thread.ServiceManager;
import me.cortex.voxy.common.util.MemoryBuffer;
import me.cortex.voxy.common.world.WorldEngine;
import me.cortex.voxy.commonImpl.VoxyCommon;
import net.caffeinemc.mods.sodium.client.util.FogParameters;
import net.irisshaders.iris.pipeline.IrisRenderingPipeline;
import net.irisshaders.iris.shaderpack.materialmap.WorldRenderingSettings;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix4f;
import org.joml.Matrix4fc;
import org.joml.Vector3f;
import org.joml.Vector3i;
import org.joml.Vector4f;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VK12;
import org.lwjgl.vulkan.VkAttachmentDescription;
import org.lwjgl.vulkan.VkAttachmentReference;
import org.lwjgl.vulkan.VkClearValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkFramebufferCreateInfo;
import org.lwjgl.vulkan.VkImageViewCreateInfo;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderPassBeginInfo;
import org.lwjgl.vulkan.VkRenderPassCreateInfo;
import org.lwjgl.vulkan.VkSubpassDependency;
import org.lwjgl.vulkan.VkSubpassDescription;
import org.lwjgl.vulkan.VkViewport;

import java.nio.LongBuffer;
import java.util.Arrays;
import java.util.List;

/**
 * Marco 3 native Vulkan 1.2 LOD render system (vanilla pipeline, no Iris shaderpacks yet).
 * Reuses Voxy's CPU WorldEngine, RenderGenerationService, ModelBakerySubsystem, AsyncNodeManager,
 * and RenderDistanceTracker while running 100% of GPU compute, indirect draw, and composite on Vulkan.
 */
public final class VkVoxyRenderSystem {
    private static final int MAX_NODE_COUNT = 1 << 20;
    private static final int MAX_SECTION_COUNT = 1 << 18;
    private static final int MAX_TOP_NODES = 200_000;
    private static final int MAX_RENDER_QUEUE = 1 << 18;

    private record CapturedFrame(
            Matrix4f vanillaProjection,
            Matrix4f modelView,
            FogParameters fogParameters,
            RenderTarget target,
            double cameraX,
            double cameraY,
            double cameraZ
    ) {
    }

    private final VkContext ctx;
    private final WorldEngine worldIn;
    private final RenderProperties properties;

    private final ModelBakerySubsystem modelService;
    private final RenderGenerationService renderGen;
    private final VkSectionGeometryData geometryData;
    private final AsyncNodeManager nodeManager;
    private final RenderDistanceTracker renderDistanceTracker;

    // Vulkan compute subsystems
    private final VkBufferOps bufferOps;
    private final VkHiZBuffer hiZBuffer;
    private final VkHierarchicalTraverser traverser;
    private final VkNodeCleaner nodeCleaner;
    private final VkMdicCompute mdicCompute;
    private final VkComputePipeline markVisiblePipe;
    private final VkSharedIndexBuffer sharedIndexBuffer;
    private final VkBoundRenderer boundRenderer;
    private final VkSampler linearSampler;
    private final VkSampler nearestSampler;
    private final VkDiagDumper diagDumper;

    // GPU-driven traversal & MDIC buffers
    private final VkBuffer nodeBuffer;
    private final VkBuffer topNodeIds;
    private final VkBuffer queueMetaBuffer;
    private final VkBuffer scratchQueueA;
    private final VkBuffer scratchQueueB;
    private final VkBuffer requestQueue;
    private final VkBuffer renderQueue;
    private final VkBuffer renderTracker;
    private final VkBuffer mdicVisibilityBuffer;
    private final VkBuffer drawCmdBuffer;
    private final VkBuffer drawCountBuffer;
    private final VkBuffer positionScratchBuffer;
    private final VkBuffer translucentDistBuffer;

    // Uniform buffers
    private final VkBuffer travUniformBuffer;
    private final VkBuffer mdicUniformBuffer;
    private final VkBuffer compositeUniformBuffer;

    // Top-level node tracking
    private int topNodeCount = 0;
    private final Int2IntOpenHashMap topNode2Idx = new Int2IntOpenHashMap();
    private final int[] idx2TopNode = new int[MAX_TOP_NODES];
    private boolean topNodesDirty = false;

    // Offscreen LOD RenderPasses & targets (opaque temporal -> Hi-Z -> raster cull -> temporal -> SSAO -> translucent)
    private final long lodRenderPass;
    private final long lodCullRenderPass;
    private final long lodTemporalRenderPass;
    private final long lodTranslucentRenderPass;
    private final VkGraphicsPipeline setupDepthPipe;
    private final VkGraphicsPipeline opaquePipe;
    private final @Nullable VkGraphicsPipeline cullRasterPipe;
    private final VkGraphicsPipeline translucentPipe;
    private final VkSSAO ssao;
    private @Nullable VkImage lodColor;
    private @Nullable VkImage lodSsaoColor;
    private @Nullable VkImage lodDepth;
    private long lodFramebuffer = VK10.VK_NULL_HANDLE;
    private long lodCullFramebuffer = VK10.VK_NULL_HANDLE;
    private long lodTemporalFramebuffer = VK10.VK_NULL_HANDLE;
    private long lodTranslucentFramebuffer = VK10.VK_NULL_HANDLE;
    private int lodWidth = 0;
    private int lodHeight = 0;
    private boolean hasPreviousDraws = false;
    private int prevSectionCount = 0;

    // Composite RenderPass & pipeline (dynamically matches MC mainRenderTarget formats)
    private long compositeRenderPass = VK10.VK_NULL_HANDLE;
    private int compositeColorFormat = VK10.VK_FORMAT_UNDEFINED;
    private int compositeDepthFormat = VK10.VK_FORMAT_UNDEFINED;
    private @Nullable VkGraphicsPipeline compositePipe;
    private long compositeFramebuffer = VK10.VK_NULL_HANDLE;
    private long cachedMcColorView = VK10.VK_NULL_HANDLE;
    private long cachedMcDepthView = VK10.VK_NULL_HANDLE;
    private int cachedMcW = 0;
    private int cachedMcH = 0;

    // Depth-only VkImageView cache for sampling MC's depth/stencil VkImage safely
    private long cachedDepthSampleImage = VK10.VK_NULL_HANDLE;
    private long cachedDepthSampleView = VK10.VK_NULL_HANDLE;

    private final NormalRenderPipeline.FogMode fogMode;
    private @Nullable CapturedFrame capturedFrame;
    private int frameId = 1;
    private int renderedFrameCounter = 0;
    private volatile boolean shutDown = false;

    // Iris 1.12.4 Vulkan shaderpack integration (Marco 4)
    private @Nullable VkIrisPipeline irisPipeline;
    private @Nullable IrisVoxyRenderPipelineData activeIrisData;
    private @Nullable IrisUtil.CapturedViewportParameters irisViewportParams;
    private final Matrix4f irisProjection = new Matrix4f();
    private final Matrix4f irisModelView = new Matrix4f();
    private final Matrix4f irisViewProjection = new Matrix4f();
    private float irisNearPlane = 16.0f;
    private float irisFarPlane = 3000.0f * 16.0f;
    private int irisRenderedFrames = 0;

    public VkVoxyRenderSystem(WorldEngine world, ServiceManager sm) {
        world.acquireRef();
        this.ctx = VkContext.get();
        this.worldIn = world;
        this.properties = RenderProperties.getRenderProperties();
        this.fogMode = VoxyConfig.CONFIG.getFogMode();
        this.topNode2Idx.defaultReturnValue(-1);

        Logger.info("[Voxy/Vulkan] Creating VkVoxyRenderSystem (zeroToOne=" + this.properties.isZero2One()
                + ", reverseZ=" + this.properties.isReverseZ() + ")");

        try {
            long geometryCapacity = computeGeometryBufferSize();
            this.geometryData = new VkSectionGeometryData(this.ctx, MAX_SECTION_COUNT, geometryCapacity);
            this.modelService = new ModelBakerySubsystem(world.getMapper());
            this.renderGen = new RenderGenerationService(world, this.modelService, sm, false);
            this.nodeManager = new AsyncNodeManager(MAX_NODE_COUNT, this.geometryData, this.renderGen);

            this.bufferOps = new VkBufferOps(this.ctx);
            this.hiZBuffer = new VkHiZBuffer(this.ctx, this.properties.isReverseZ());
            this.traverser = new VkHierarchicalTraverser(this.ctx, this.properties.isReverseZ());
            this.nodeCleaner = new VkNodeCleaner(this.ctx);
            this.mdicCompute = new VkMdicCompute(this.ctx, this.bufferOps);
            this.sharedIndexBuffer = new VkSharedIndexBuffer(this.ctx);
            this.boundRenderer = new VkBoundRenderer(this.ctx, this.properties);
            this.linearSampler = VkSampler.createLinearClamp(this.ctx);
            this.nearestSampler = VkSampler.createNearestClamp(this.ctx);
            this.diagDumper = new VkDiagDumper(this.ctx);

            String markSrc = VkShaderSource.of("voxy:vk/mdic/mark_visible.comp").build();
            this.markVisiblePipe = VkComputePipeline.builder(this.ctx, "vk/mdic/mark_visible.comp", markSrc)
                    .uniformBuffer(0)
                    .storageBuffer(1)
                    .storageBuffer(2)
                    .build();

            // Allocate GPU-driven buffers
            this.nodeBuffer = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_NODE_COUNT * 16L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.topNodeIds = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_TOP_NODES * 4L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.queueMetaBuffer = VkBuffer.createDeviceLocal(this.ctx, VkHierarchicalTraverser.MAX_ITERATIONS * 16L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK10.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
            this.scratchQueueA = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_TOP_NODES * 4L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.scratchQueueB = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_TOP_NODES * 4L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.requestQueue = VkBuffer.createDeviceLocal(this.ctx, VkHierarchicalTraverser.MAX_REQUEST_QUEUE_SIZE * 8L + 8L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.renderQueue = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_RENDER_QUEUE * 4L + 4L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.renderTracker = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_NODE_COUNT * 4L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.mdicVisibilityBuffer = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_SECTION_COUNT * 4L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.drawCmdBuffer = VkBuffer.createDeviceLocal(this.ctx,
                    (long) (VkMdicCompute.TEMPORAL_OFFSET + VkMdicCompute.TEMPORAL_DRAW_COUNT) * 20L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK10.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
            this.drawCountBuffer = VkBuffer.createDeviceLocal(this.ctx, 64L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK10.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
            this.positionScratchBuffer = VkBuffer.createDeviceLocal(this.ctx, (long) MAX_RENDER_QUEUE * 8L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.translucentDistBuffer = VkBuffer.createDeviceLocal(this.ctx,
                    (long) (VkMdicCompute.TRANSLUCENT_WRITE_BASE + VkMdicCompute.TRANSLUCENT_DRAW_COUNT) * 4L,
                    VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

            this.travUniformBuffer = VkBuffer.createDeviceLocal(this.ctx, 512L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            this.mdicUniformBuffer = VkBuffer.createDeviceLocal(this.ctx, 256L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            this.compositeUniformBuffer = VkBuffer.createDeviceLocal(this.ctx, 256L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

            // Initialize GPU buffers cleanly
            VkCommandBuffer initCmd = this.ctx.commandBuffer();
            this.nodeBuffer.cmdFill(initCmd, 0L, VK10.VK_WHOLE_SIZE, -1);
            this.renderTracker.cmdFill(initCmd, 0L, VK10.VK_WHOLE_SIZE, -1);
            this.mdicVisibilityBuffer.cmdZero(initCmd);
            this.requestQueue.cmdZero(initCmd);
            this.renderQueue.cmdZero(initCmd);
            this.drawCountBuffer.cmdZero(initCmd);
            VkSync.transferWriteToComputeRead(initCmd);

            // Create offscreen LOD RenderPasses (RGBA8_UNORM + D32_SFLOAT), SSAO, and terrain graphics pipelines
            this.lodRenderPass = createLodRenderPass();
            this.lodCullRenderPass = createLodCullRenderPass();
            this.lodTemporalRenderPass = createLodTemporalRenderPass();
            this.lodTranslucentRenderPass = createLodTranslucentRenderPass();
            this.ssao = VkSSAO.create(this.ctx, this.properties, VoxyConfig.CONFIG.getSSAOMode());
            ClientLevel level = Minecraft.getInstance().level;
            var cl = level != null ? level.cardinalLighting() : null;
            float upTint = cl != null ? cl.up() : 1.0f;
            float downTint = cl != null ? cl.down() : 0.5f;
            float zTint = cl != null ? cl.north() : 0.8f;
            float xTint = cl != null ? cl.east() : 0.6f;

            String vertSrc = VkShaderSource.of("voxy:vk/mdic/quads.vert")
                    .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                    .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                    .define("NO_SHADE_FACE_TINT", Float.toString(upTint))
                    .define("UP_FACE_TINT", Float.toString(upTint))
                    .define("DOWN_FACE_TINT", Float.toString(downTint))
                    .define("Z_AXIS_FACE_TINT", Float.toString(zTint))
                    .define("X_AXIS_FACE_TINT", Float.toString(xTint))
                    .build();

            String opaqueFragSrc = VkShaderSource.of("voxy:vk/mdic/quads.frag")
                    .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                    .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                    .build();

            String translucentFragSrc = VkShaderSource.of("voxy:vk/mdic/quads.frag")
                    .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                    .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                    .define("TRANSLUCENT")
                    .build();

            int depthCompare = this.properties.isReverseZ() ? VK10.VK_COMPARE_OP_GREATER_OR_EQUAL : VK10.VK_COMPARE_OP_LESS_OR_EQUAL;

            String setupVertSrc = VkShaderSource.of("voxy:vk/post/composite.vert").build();
            String setupDepthFragSrc = VkShaderSource.of("voxy:vk/post/setup_depth.frag")
                    .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                    .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                    .build();

            this.setupDepthPipe = VkGraphicsPipeline.builder(this.ctx, "vk/post/setup_depth", setupVertSrc, setupDepthFragSrc, this.lodRenderPass)
                    .combinedImageSampler(0, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .cullMode(VK10.VK_CULL_MODE_NONE)
                    .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                    .depth(true, true, VK10.VK_COMPARE_OP_ALWAYS)
                    .blend(false)
                    .colorWrite(false)
                    .build();

            // Voxy disables backface culling (MDICSectionRenderer uses glDisable(GL_CULL_FACE); cmdgen handles face culling)
            this.opaquePipe = VkGraphicsPipeline.builder(this.ctx, "vk/mdic/quads_opaque", vertSrc, opaqueFragSrc, this.lodRenderPass)
                    .uniformBuffer(0, VK10.VK_SHADER_STAGE_VERTEX_BIT | VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .storageBuffer(1, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(2, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(3, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(4, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .combinedImageSampler(5, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .combinedImageSampler(6, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .combinedImageSampler(8, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .cullMode(VK10.VK_CULL_MODE_NONE)
                    .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                    .depth(true, true, depthCompare)
                    .blend(false)
                    .build();

            // Hardware raster AABB occlusion culler (requires fragmentStoresAndAtomics; falls back to markVisiblePipe if unavailable)
            if (this.ctx.capabilities().fragmentStoresAndAtomics) {
                String cullVertSrc = VkShaderSource.of("voxy:vk/mdic/cull_raster.vert")
                        .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                        .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                        .build();
                String cullFragSrc = VkShaderSource.of("voxy:vk/mdic/cull_raster.frag").build();
                this.cullRasterPipe = VkGraphicsPipeline.builder(this.ctx, "vk/mdic/cull_raster", cullVertSrc, cullFragSrc, this.lodCullRenderPass)
                        .uniformBuffer(0, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                        .storageBuffer(1, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                        .storageBuffer(2, VK10.VK_SHADER_STAGE_VERTEX_BIT | VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                        .storageBuffer(3, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                        .cullMode(VK10.VK_CULL_MODE_NONE)
                        .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                        .depth(true, false, depthCompare)
                        .depthOnly()
                        .build();
            } else {
                this.cullRasterPipe = null;
                Logger.warn("[Voxy/Vulkan] fragmentStoresAndAtomics unavailable; using compute markVisible fallback");
            }

            this.translucentPipe = VkGraphicsPipeline.builder(this.ctx, "vk/mdic/quads_translucent", vertSrc, translucentFragSrc, this.lodTranslucentRenderPass)
                    .uniformBuffer(0, VK10.VK_SHADER_STAGE_VERTEX_BIT | VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .storageBuffer(1, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(2, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(3, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .storageBuffer(4, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .combinedImageSampler(5, VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .combinedImageSampler(6, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .combinedImageSampler(8, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .cullMode(VK10.VK_CULL_MODE_NONE)
                    .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                    .depth(true, true, depthCompare)
                    .blend(true)
                    .build();

            this.nodeManager.setTLNAddRemoveCallbacks(this::addTLN, this::remTLN);

            if (IrisUtil.irisShaderPackEnabled()) {
                applyIrisBlockStateMapping();
            }

            world.setDirtyCallback(this.nodeManager::worldEvent);
            Arrays.stream(world.getMapper().getBiomeEntries()).forEach(this.modelService::addBiome);
            world.getMapper().setBiomeCallback(this.modelService::addBiome);
            this.nodeManager.start();

            int minSec = level != null ? (level.getMinSectionY() >> 5) : -2;
            int maxSec = level != null ? ((level.getMaxSectionY() - 1) >> 5) : 7;
            if (VoxyCommon.IS_MINE_IN_ABYSS) {
                minSec = -8;
                maxSec = 7;
            }
            this.renderDistanceTracker = new RenderDistanceTracker(
                    40,
                    minSec,
                    maxSec,
                    this.nodeManager::addTopLevel,
                    this.nodeManager::removeTopLevel
            );
            this.setRenderDistance(VoxyConfig.CONFIG.sectionRenderDistance);

            Logger.info("[Voxy/Vulkan] VkVoxyRenderSystem created (geometryCapacity=" + (geometryCapacity / (1024L * 1024L)) + " MiB)");
        } catch (RuntimeException e) {
            world.releaseRef();
            throw e;
        }
    }

    private static long computeGeometryBufferSize() {
        String override = System.getProperty("voxy.geometryBufferSizeOverrideMB", "");
        if (!override.isEmpty()) {
            return Long.parseLong(override) * 1024L * 1024L;
        }
        return 1024L * 1024L * 1024L; // 1 GiB clean default in VRAM
    }

    public void setRenderDistance(float sectionRenderDistance) {
        this.renderDistanceTracker.setRenderDistance((int) Math.ceil(sectionRenderDistance));
    }

    private void addTLN(int nodeId) {
        if (this.topNode2Idx.containsKey(nodeId)) {
            return;
        }
        int idx = this.topNodeCount++;
        if (idx >= MAX_TOP_NODES) {
            this.topNodeCount--;
            return;
        }
        this.topNode2Idx.put(nodeId, idx);
        this.idx2TopNode[idx] = nodeId;
        this.topNodesDirty = true;
    }

    private void remTLN(int nodeId) {
        int idx = this.topNode2Idx.remove(nodeId);
        if (idx == -1) {
            return;
        }
        int lastIdx = --this.topNodeCount;
        if (idx != lastIdx) {
            int movedNode = this.idx2TopNode[lastIdx];
            this.idx2TopNode[idx] = movedNode;
            this.topNode2Idx.put(movedNode, idx);
        }
        this.topNodesDirty = true;
    }

    public RenderProperties getProperties() {
        return this.properties;
    }

    public VkBoundRenderer boundRenderer() {
        return this.boundRenderer;
    }

    public WorldEngine getEngine() {
        return this.worldIn;
    }

    public Matrix4f getIrisProjection() {
        return this.irisProjection;
    }

    public Matrix4f getIrisModelView() {
        return this.irisModelView;
    }

    public Matrix4f getIrisViewProjection() {
        return this.irisViewProjection;
    }

    public float getIrisNearPlane() {
        return this.irisNearPlane;
    }

    public float getIrisFarPlane() {
        return this.irisFarPlane;
    }

    public long getIrisOpaqueDepthView() {
        return this.irisPipeline != null ? this.irisPipeline.opaqueDepthSampleView() : 0L;
    }

    public long getIrisTranslucentDepthView() {
        return this.irisPipeline != null ? this.irisPipeline.translucentDepthSampleView() : 0L;
    }

    private void applyIrisBlockStateMapping() {
        var map = WorldRenderingSettings.INSTANCE.getBlockStateIds();
        this.modelService.factory.setCustomBlockStateMapping(map);
        Logger.info("[Voxy/Vulkan/Iris] Applied blockState customId mapping (entries=" + (map != null ? map.size() : 0) + ")");
    }

    public void setupIrisViewport(IrisUtil.CapturedViewportParameters params, @Nullable IrisVoxyRenderPipelineData pipeData) {
        if (this.shutDown || params == null) {
            return;
        }
        this.irisViewportParams = params;
        float far = 3000.0f * 16.0f;
        if (pipeData != null && pipeData.useDynamicFarPlane) {
            far = (VoxyConfig.CONFIG.sectionRenderDistance * 32.0f + 2.0f) * (float) Math.sqrt(3.0) * 16.0f;
        }
        float near = VoxyRenderSystem.getVanillaRenderDistance() <= 32.0f ? 8.0f : 16.0f;
        if (VoxyClient.disableSodiumChunkRender()) {
            near = 0.1f;
        }
        Matrix4f voxyProj = computeVoxyProjection(params.matrices().projection(), near, far);
        this.irisNearPlane = near;
        this.irisFarPlane = far;
        this.irisProjection.set(voxyProj);
        this.irisModelView.set(params.matrices().modelView());
        this.irisViewProjection.set(voxyProj).mul(params.matrices().modelView());
    }

    public void renderIrisFrame(IrisRenderingPipeline ipipe, IrisVoxyRenderPipelineData pipeData) {
        IrisUtil.CapturedViewportParameters vpParams = this.irisViewportParams;
        CapturedFrame fallbackFrame = this.capturedFrame;
        this.irisViewportParams = null;
        this.capturedFrame = null;
        IrisUtil.USED_IRIS_VIEWPORT = false;

        if (this.shutDown || pipeData == null) {
            return;
        }
        if (this.ctx.isInRenderPass()) {
            Logger.warn("[Voxy/Vulkan/Iris] Skipping Iris LOD frame: still inside an active VulkanRenderPass");
            return;
        }
        if (vpParams == null && fallbackFrame == null) {
            return;
        }

        // Recreate VkIrisPipeline whenever shaderpack reloads or changes
        if (this.activeIrisData != pipeData || this.irisPipeline == null) {
            if (this.irisPipeline != null) {
                this.irisPipeline.close();
                this.irisPipeline = null;
            }
            this.activeIrisData = null;
            try {
                applyIrisBlockStateMapping();
                this.irisPipeline = new VkIrisPipeline(this.ctx, this.properties, pipeData);
                this.activeIrisData = pipeData;
                this.hasPreviousDraws = false;
                this.prevSectionCount = 0;
            } catch (Exception e) {
                Logger.error("[Voxy/Vulkan/Iris] Failed to create VkIrisPipeline, disabling Iris shaders", e);
                IrisUtil.disableIrisShaders();
                return;
            }
        }

        GpuTexture irisDepthTex = ((IrisRenderingPipelineAccessor) ipipe).getRenderTargets().getDepthTexture();
        if (!(irisDepthTex instanceof VulkanGpuTexture vkIrisDepthTex)) {
            return;
        }
        VulkanGpuTextureView[] opaqueTargets = pipeData.resolveVkOpaqueDrawTargets();
        VulkanGpuTextureView[] translucentTargets = pipeData.resolveVkTranslucentDrawTargets();
        if (opaqueTargets == null || opaqueTargets.length == 0 || translucentTargets == null || translucentTargets.length == 0) {
            return;
        }

        int srcWidth = vkIrisDepthTex.getWidth(0);
        int srcHeight = vkIrisDepthTex.getHeight(0);
        int width = vpParams != null ? vpParams.width() : fallbackFrame.target().width;
        int height = vpParams != null ? vpParams.height() : fallbackFrame.target().height;
        if (pipeData.resolutionScale != null && pipeData.resolutionScale.length >= 2) {
            width = Math.max(1, (int) (width * pipeData.resolutionScale[0]));
            height = Math.max(1, (int) (height * pipeData.resolutionScale[1]));
        }
        width = Math.min(width, opaqueTargets[0].getWidth(0));
        height = Math.min(height, opaqueTargets[0].getHeight(0));
        if (width <= 0 || height <= 0 || srcWidth <= 0 || srcHeight <= 0) {
            return;
        }

        Matrix4fc vanillaProj = vpParams != null ? vpParams.matrices().projection() : fallbackFrame.vanillaProjection();
        Matrix4fc modelView = vpParams != null ? vpParams.matrices().modelView() : fallbackFrame.modelView();
        double camX = vpParams != null ? vpParams.x() : fallbackFrame.cameraX();
        double camY = vpParams != null ? vpParams.y() : fallbackFrame.cameraY();
        double camZ = vpParams != null ? vpParams.z() : fallbackFrame.cameraZ();

        if (VoxyCommon.IS_MINE_IN_ABYSS) {
            int sector = (((int) Math.floor(camX) >> 4) + 512) >> 10;
            camX -= sector << 14;
            camY += (16 + (256 - 32 - sector * 30)) * 16;
        }

        // Keep Iris projection synchronized even if setupIrisViewport wasn't triggered on first frame
        float far = pipeData.useDynamicFarPlane
                ? (VoxyConfig.CONFIG.sectionRenderDistance * 32.0f + 2.0f) * (float) Math.sqrt(3.0) * 16.0f
                : 3000.0f * 16.0f;
        float near = VoxyRenderSystem.getVanillaRenderDistance() <= 32.0f ? 8.0f : 16.0f;
        if (VoxyClient.disableSodiumChunkRender()) {
            near = 0.1f;
        }
        Matrix4f voxyProj = computeVoxyProjection(vanillaProj, near, far);
        Matrix4f voxyMVP = new Matrix4f(voxyProj).mul(modelView);
        Matrix4f vanillaMVP = new Matrix4f(vanillaProj).mul(modelView);
        this.irisNearPlane = near;
        this.irisFarPlane = far;
        this.irisProjection.set(voxyProj);
        this.irisModelView.set(modelView);
        this.irisViewProjection.set(voxyMVP);

        int sx = Mth.floor(camX) >> 5;
        int sy = Mth.floor(camY) >> 5;
        int sz = Mth.floor(camZ) >> 5;
        Vector3i section = new Vector3i(sx, sy, sz);
        Vector3f innerTrans = new Vector3f(
                (float) (camX - (sx << 5)),
                (float) (camY - (sy << 5)),
                (float) (camZ - (sz << 5))
        );

        // Advance frame counter & tick async streams / CPU trackers
        this.frameId = (this.frameId + (this.hasPreviousDraws ? 1 : 2)) & 0x7FFFFFFF;
        if (this.frameId <= 1) this.frameId = 2;

        this.ctx.tick();
        this.renderDistanceTracker.setCenterAndProcess(camX, camZ);
        this.modelService.tick();

        VkCommandBuffer cmd = this.ctx.commandBuffer();
        VkModelStore vkModelStore = this.modelService.getStore().vkStore();
        cmd = vkModelStore.flushAtlasUploads(cmd);

        boolean resized = this.irisPipeline.ensureDepthTargets(width, height);
        if (resized) {
            this.hasPreviousDraws = false;
            this.frameId = (this.frameId + 2) & 0x7FFFFFFF;
            if (this.frameId <= 1) this.frameId = 2;
        }

        // Prevent overwriting UBOs/SSBOs while previous in-flight frame shaders are still reading them (WAR)
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );

        // Upload both MDIC UBO and Iris shaderpack UBO before Pass 1
        uploadMdicUniform(voxyMVP, section, innerTrans);
        this.irisPipeline.uploadShaderpackUniforms();
        cmd = this.ctx.commandBuffer();
        this.ctx.uploadStream().commit(cmd, false);
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
        );

        // Execute any deferred Iris target clears before writing into colortex*
        this.irisPipeline.flushIrisDeferredClears();
        cmd = this.ctx.commandBuffer();

        long depthSampleView = getOrCreateDepthSampleView(vkIrisDepthTex);
        VkSync.imageBarrier(
                cmd,
                vkIrisDepthTex.vkImage(),
                VulkanConst.formatAspectMask(vkIrisDepthTex.getFormat()),
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_GENERAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
        );

        // Render vanilla chunk-volume depth bounds (with TAA) before Pass 1 so LOD fragments inside loaded chunks are discarded
        cmd = this.boundRenderer.render(
                cmd, this.sharedIndexBuffer, voxyMVP, camX, camY, camZ, width, height,
                pipeData, this.irisPipeline.shaderUniformBuffer()
        );
        long depthBoundView = this.boundRenderer.depthView();

        boolean diagBurst = this.diagDumper.beginFrame(width, height);
        if (diagBurst) {
            this.diagDumper.captureTexture(cmd, "depth_bound", depthBoundView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler, true);
            this.diagDumper.captureTexture(cmd, "iris_depthtex0", depthSampleView, VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, true);
            this.diagDumper.captureTexture(cmd, "colortex0_before", opaqueTargets[0].vkImageView(), VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, false);
        }

        long lightmapView = ((VulkanGpuTextureView) Minecraft.getInstance().gameRenderer.levelLightmap()).vkImageView();
        float scaleX = pipeData.useViewportDims ? ((float) width / srcWidth) : 1.0f;
        float scaleY = pipeData.useViewportDims ? ((float) height / srcHeight) : 1.0f;

        // 1. Opaque Pass 1: mask vanilla depth/stencil + draw previous-frame opaque LODs directly into Iris MRT
        this.irisPipeline.beginOpaquePass1(
                cmd, opaqueTargets, depthSampleView, depthBoundView, this.nearestSampler, scaleX, scaleY,
                this.hasPreviousDraws, this.prevSectionCount,
                this.sharedIndexBuffer, this.mdicUniformBuffer, this.geometryData.getGeometryBuffer(),
                vkModelStore, this.positionScratchBuffer, this.drawCmdBuffer, this.drawCountBuffer,
                lightmapView, width, height
        );

        // 2. Build Hi-Z pyramid from vxDepthTexOpaque (contains vanilla + Pass 1 LOD depths)
        this.hiZBuffer.buildFromDepthView(cmd, this.irisPipeline.opaqueDepthSampleView(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, width, height);

        // Ensure Pass 1 indirect/vertex reads finish before tickVulkan and MDIC overwrite geometry/draw/position buffers (WAR)
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );

        // Apply async node/geometry updates AFTER Pass 1 finishes reading previous-frame geometry
        cmd = this.nodeManager.tickVulkan(this.ctx, cmd, this.bufferOps, this.nodeCleaner, this.nodeBuffer, this.renderTracker, this.frameId);

        int currentSections = 0;
        if (this.topNodeCount > 0) {
            if (this.topNodesDirty) {
                long bytes = (long) this.topNodeCount * 4L;
                long dst = this.ctx.uploadStream().upload(this.topNodeIds, 0L, bytes);
                for (int i = 0; i < this.topNodeCount; i++) {
                    MemoryUtil.memPutInt(dst + i * 4L, this.idx2TopNode[i]);
                }
                this.topNodesDirty = false;
            }

            uploadTraversalUniform(voxyMVP, section, innerTrans, width, height);
            uploadQueueMeta();
            cmd = this.ctx.commandBuffer();
            this.renderQueue.cmdFill(cmd, 0L, 4L, 0);
            this.ctx.uploadStream().commit(cmd, true);

            this.traverser.dispatchAllLevels(
                    cmd,
                    this.hiZBuffer.fullView(),
                    this.hiZBuffer.sampler(),
                    this.travUniformBuffer,
                    this.requestQueue,
                    this.renderQueue,
                    this.nodeBuffer,
                    this.queueMetaBuffer,
                    this.topNodeIds,
                    this.scratchQueueA,
                    this.scratchQueueB,
                    this.renderTracker,
                    pipeData,
                    this.irisPipeline.shaderUniformBuffer()
            );

            VkSync.computeWriteToTransferRead(cmd);
            this.ctx.downloadStream().download(cmd, this.requestQueue, 0L, this.requestQueue.size(), this::handleRequestReadback);
            VkSync.memoryBarrier(
                    cmd,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
            this.requestQueue.cmdFill(cmd, 0L, 4L, 0);

            VkSync.computeWriteToComputeReadWrite(cmd);
            this.mdicCompute.dispatchPrep(cmd, this.mdicUniformBuffer, this.drawCountBuffer, this.renderQueue);

            if (this.irisPipeline.hasHardwareCull()) {
                this.irisPipeline.runHardwareCull(
                        cmd, this.sharedIndexBuffer, this.mdicUniformBuffer,
                        this.geometryData.getMetadataBuffer(), this.mdicVisibilityBuffer,
                        this.renderQueue, this.drawCountBuffer, width, height
                );
                VkSync.memoryBarrier(
                        cmd,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                        KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                        KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                        KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_READ_BIT_KHR
                                | KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
                );
            } else {
                this.irisPipeline.transitionDepthOpaqueBackToAttachment(cmd);
                this.markVisiblePipe.beginDispatch(cmd)
                        .uniformBuffer(0, this.mdicUniformBuffer, 0L, VK10.VK_WHOLE_SIZE)
                        .storageBuffer(1, this.renderQueue)
                        .storageBuffer(2, this.mdicVisibilityBuffer)
                        .dispatchIndirect(this.drawCountBuffer, 0L);
                VkSync.computeWriteToComputeReadWrite(cmd);
            }

            this.mdicCompute.dispatchCmdGenAndTranslucents(
                    cmd,
                    this.mdicUniformBuffer,
                    this.drawCmdBuffer,
                    this.drawCountBuffer,
                    this.geometryData.getMetadataBuffer(),
                    this.mdicVisibilityBuffer,
                    this.renderQueue,
                    this.positionScratchBuffer,
                    this.translucentDistBuffer
            );
            VkSync.computeWriteToIndirectAndGraphicsRead(cmd);

            currentSections = this.geometryData.getSectionCount();
            this.hasPreviousDraws = currentSections > 0;
            this.prevSectionCount = currentSections;
        } else {
            this.irisPipeline.transitionDepthOpaqueBackToAttachment(cmd);
            this.hasPreviousDraws = false;
            this.prevSectionCount = 0;
        }

        // 3. Opaque Pass 2 + shaderDepthHackFix + copy depthOpaque -> depthTrans (depthOpaque left in GENERAL)
        this.irisPipeline.runOpaquePass2AndCopyDepth(
                cmd, currentSections, this.sharedIndexBuffer, this.mdicUniformBuffer,
                this.geometryData.getGeometryBuffer(), vkModelStore, this.positionScratchBuffer,
                this.drawCmdBuffer, this.drawCountBuffer, lightmapView, depthBoundView, this.nearestSampler, width, height
        );

        if (diagBurst) {
            this.diagDumper.captureTexture(cmd, "colortex0_after_opaque", opaqueTargets[0].vkImageView(), VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, false);
            if (opaqueTargets.length > 1) {
                this.diagDumper.captureTexture(cmd, "colortex6_after_opaque", opaqueTargets[1].vkImageView(), VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, false);
            }
            this.diagDumper.captureTexture(cmd, "vx_depth_opaque", this.irisPipeline.opaqueDepthSampleView(), VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, true);
        }

        // 4. Translucent Pass into Iris translucentDrawBuffers + depthTrans (depthTrans left in GENERAL)
        this.irisPipeline.runTranslucentPass(
                cmd, translucentTargets, currentSections, this.sharedIndexBuffer, this.mdicUniformBuffer,
                this.geometryData.getGeometryBuffer(), vkModelStore, this.positionScratchBuffer,
                this.drawCmdBuffer, this.drawCountBuffer, lightmapView, depthBoundView, this.nearestSampler, width, height
        );

        if (diagBurst) {
            this.diagDumper.captureTexture(cmd, "colortex0_after_trans", translucentTargets[0].vkImageView(), VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, false);
            this.diagDumper.captureTexture(cmd, "vx_depth_trans", this.irisPipeline.translucentDepthSampleView(), VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, true);
            this.diagDumper.captureTelemetryBuffers(cmd, this.drawCountBuffer, this.renderQueue);
        }

        // 5. Optional vanilla depth reprojection (when excludeLodsFromVanillaDepth == false)
        this.irisPipeline.runOptionalVanillaDepthReprojection(
                cmd, irisDepthTex, this.nearestSampler, voxyMVP, vanillaMVP, srcWidth, srcHeight
        );

        // 6. Full barrier so Iris deferred/composite/copyPreTranslucentDepth see all Voxy color, depth, and compute outputs
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_MEMORY_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR
        );

        if (diagBurst) {
            this.diagDumper.finishFrameAndFlush(
                    this.frameId, width, height, camX, camY, camZ,
                    this.boundRenderer.chunkCount(), this.boundRenderer.copyBoundChunksSnapshot(),
                    this.topNodeCount, this.prevSectionCount, currentSections,
                    near, far, this.properties
            );
        }

        this.renderedFrameCounter++;
        int irisFrame = ++this.irisRenderedFrames;
        if (irisFrame == 1 || irisFrame == 120) {
            Logger.info("[Voxy/Vulkan/Iris] Iris LOD frame #" + irisFrame + " (" + width + "x" + height
                    + ", opaqueMRT=" + opaqueTargets.length + ", transMRT=" + translucentTargets.length
                    + ", topNodes=" + this.topNodeCount + ", sections=" + currentSections
                    + ", boundChunks=" + this.boundRenderer.chunkCount() + ")");
        }
    }

    /**
     * Called from MixinDefaultChunkRenderer during CUTOUT (inside Sodium's active RenderPass).
     * Only captures matrices/camera/target; zero Vulkan commands are recorded here.
     */
    public void captureFrame(
            Matrix4fc vanillaProjection,
            Matrix4fc modelView,
            FogParameters fogParameters,
            RenderTarget target,
            double cameraX,
            double cameraY,
            double cameraZ
    ) {
        if (this.shutDown || target == null) {
            return;
        }
        this.capturedFrame = new CapturedFrame(
                new Matrix4f(vanillaProjection),
                new Matrix4f(modelView),
                fogParameters,
                target,
                cameraX,
                cameraY,
                cameraZ
        );
    }

    /**
     * Called from MixinLevelRenderer right after the main RenderPass closes (outside any RenderPass).
     */
    public void renderCapturedFrame() {
        CapturedFrame frame = this.capturedFrame;
        this.capturedFrame = null;
        if (this.shutDown || frame == null) {
            return;
        }
        if (this.ctx.isInRenderPass()) {
            Logger.warn("[Voxy/Vulkan] Skipping frame: still inside an active VulkanRenderPass");
            return;
        }

        RenderTarget target = frame.target();
        int width = target.width;
        int height = target.height;
        if (width <= 0 || height <= 0) {
            return;
        }

        if (!(target.getColorTextureView() instanceof VulkanGpuTextureView mcColorView)
                || !(target.getDepthTextureView() instanceof VulkanGpuTextureView mcDepthView)) {
            return;
        }

        // Advance frame counter & tick async streams / CPU trackers
        this.frameId = (this.frameId + (this.hasPreviousDraws ? 1 : 2)) & 0x7FFFFFFF;
        if (this.frameId <= 1) this.frameId = 2;

        this.ctx.tick();
        this.renderDistanceTracker.setCenterAndProcess(frame.cameraX(), frame.cameraZ());
        this.modelService.tick();

        VkCommandBuffer cmd = this.ctx.commandBuffer();

        // Flush pending model atlas texture uploads
        VkModelStore vkModelStore = this.modelService.getStore().vkStore();
        cmd = vkModelStore.flushAtlasUploads(cmd);

        // Compute Voxy projection (extended far plane, Reverse-Z [0,1])
        double camX = frame.cameraX();
        double camY = frame.cameraY();
        double camZ = frame.cameraZ();
        if (VoxyCommon.IS_MINE_IN_ABYSS) {
            int sector = (((int) Math.floor(camX) >> 4) + 512) >> 10;
            camX -= sector << 14;
            camY += (16 + (256 - 32 - sector * 30)) * 16;
        }

        float far = 3000.0f * 16.0f;
        float near = VoxyRenderSystem.getVanillaRenderDistance() <= 32.0f ? 8.0f : 16.0f;
        Matrix4f voxyProj = computeVoxyProjection(frame.vanillaProjection(), near, far);
        Matrix4f voxyMVP = new Matrix4f(voxyProj).mul(frame.modelView());
        Matrix4f vanillaMVP = new Matrix4f(frame.vanillaProjection()).mul(frame.modelView());

        int sx = Mth.floor(camX) >> 5;
        int sy = Mth.floor(camY) >> 5;
        int sz = Mth.floor(camZ) >> 5;
        Vector3i section = new Vector3i(sx, sy, sz);
        Vector3f innerTrans = new Vector3f(
                (float) (camX - (sx << 5)),
                (float) (camY - (sy << 5)),
                (float) (camZ - (sz << 5))
        );

        // Ensure offscreen targets before Pass 1 (may reset hasPreviousDraws on resize)
        boolean resized = (this.lodWidth != width || this.lodHeight != height || this.lodFramebuffer == VK10.VK_NULL_HANDLE);
        ensureLodTargets(width, height);
        if (resized) {
            this.hasPreviousDraws = false;
            this.frameId = (this.frameId + 2) & 0x7FFFFFFF;
            if (this.frameId <= 1) this.frameId = 2;
        }

        // Prevent overwriting UBOs/SSBOs while previous in-flight frame shaders are still reading them (WAR)
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );

        // Upload MDIC UBO for this frame's camera BEFORE Pass 1 temporal reprojection
        uploadMdicUniform(voxyMVP, section, innerTrans);
        cmd = this.ctx.commandBuffer();
        this.ctx.uploadStream().commit(cmd, false);
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
        );

        VulkanGpuTexture mcDepthTex = mcDepthView.texture();
        long depthSampleView = getOrCreateDepthSampleView(mcDepthTex);
        VkSync.imageBarrier(
                cmd,
                mcDepthTex.vkImage(),
                VulkanConst.formatAspectMask(mcDepthTex.getFormat()),
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_GENERAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
        );

        // Render vanilla chunk-volume depth bounds before Pass 1 so LOD fragments inside loaded chunks are discarded
        cmd = this.boundRenderer.render(
                cmd, this.sharedIndexBuffer, voxyMVP, camX, camY, camZ, width, height, null, null
        );
        long depthBoundView = this.boundRenderer.depthView();

        boolean diagBurst = this.diagDumper.beginFrame(width, height);
        if (diagBurst) {
            this.diagDumper.captureTexture(cmd, "depth_bound", depthBoundView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler, true);
            this.diagDumper.captureTexture(cmd, "mc_depthtex", depthSampleView, VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler, true);
        }

        long lightmapView = ((VulkanGpuTextureView) Minecraft.getInstance().gameRenderer.levelLightmap()).vkImageView();

        // 1. Pass 1: Clear lodColor/lodDepth, mask vanilla terrain depth -> NEAR, and draw previous-frame visible opaque LODs
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkClearValue.Buffer clears = VkClearValue.calloc(2, stack);
            clears.get(0).color().float32(0, 0.0f).float32(1, 0.0f).float32(2, 0.0f).float32(3, 0.0f);
            clears.get(1).depthStencil().depth(this.properties.clearDepth()).stencil(0);

            VkRenderPassBeginInfo rpBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.lodRenderPass)
                    .framebuffer(this.lodFramebuffer)
                    .pClearValues(clears);
            rpBegin.renderArea().offset().set(0, 0);
            rpBegin.renderArea().extent().set(width, height);

            VK10.vkCmdBeginRenderPass(cmd, rpBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, width, height);

            // Mask out pixels already covered by Minecraft vanilla terrain (sets lodDepth = NEAR)
            this.setupDepthPipe.beginBind(cmd)
                    .combinedImageSampler(0, depthSampleView, VK10.VK_IMAGE_LAYOUT_GENERAL, this.nearestSampler)
                    .bind();
            VK10.vkCmdDraw(cmd, 3, 1, 0, 0);

            if (this.hasPreviousDraws && this.prevSectionCount > 0) {
                this.sharedIndexBuffer.bind(cmd);
                this.opaquePipe.beginBind(cmd)
                        .uniformBuffer(0, this.mdicUniformBuffer)
                        .storageBuffer(1, this.geometryData.getGeometryBuffer())
                        .storageBuffer(2, vkModelStore.modelBuffer())
                        .storageBuffer(3, vkModelStore.modelColourBuffer())
                        .storageBuffer(4, this.positionScratchBuffer)
                        .combinedImageSampler(5, lightmapView, VK10.VK_IMAGE_LAYOUT_GENERAL, this.linearSampler)
                        .combinedImageSampler(6, vkModelStore.atlas().view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vkModelStore.blockSampler())
                        .combinedImageSampler(8, depthBoundView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler)
                        .bind();
                int maxOpaque = Math.min((int) (this.prevSectionCount * 4.4f + 128), VkMdicCompute.OPAQUE_DRAW_COUNT);
                VK12.vkCmdDrawIndexedIndirectCount(
                        cmd,
                        this.drawCmdBuffer.handle(),
                        0L,
                        this.drawCountBuffer.handle(),
                        12L,
                        maxOpaque,
                        20
                );
            }

            VK10.vkCmdEndRenderPass(cmd);
        }

        // 2. Build Hi-Z pyramid from lodDepth (contains BOTH vanilla terrain AND visible LOD mountains/hills!)
        this.hiZBuffer.buildFromDepthView(cmd, this.lodDepth.view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, width, height);

        // Ensure Pass 1 indirect/vertex reads finish before tickVulkan and MDIC overwrite geometry/draw/position buffers (WAR)
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );

        // Apply async node/geometry updates AFTER Pass 1 finishes reading previous-frame geometry
        cmd = this.nodeManager.tickVulkan(this.ctx, cmd, this.bufferOps, this.nodeCleaner, this.nodeBuffer, this.renderTracker, this.frameId);

        if (this.topNodeCount == 0) {
            this.hasPreviousDraws = false;
            this.prevSectionCount = 0;
            this.ctx.uploadStream().commit(cmd, true);
            return;
        }

        // Upload top-level node IDs if changed
        if (this.topNodesDirty) {
            long bytes = (long) this.topNodeCount * 4L;
            long dst = this.ctx.uploadStream().upload(this.topNodeIds, 0L, bytes);
            for (int i = 0; i < this.topNodeCount; i++) {
                MemoryUtil.memPutInt(dst + i * 4L, this.idx2TopNode[i]);
            }
            this.topNodesDirty = false;
        }

        // 3. Upload traversal UBO + queue metadata and run hierarchical occlusion traversal across all 5 LOD levels
        uploadTraversalUniform(voxyMVP, section, innerTrans, width, height);
        uploadQueueMeta();
        cmd = this.ctx.commandBuffer();
        this.renderQueue.cmdFill(cmd, 0L, 4L, 0);
        this.ctx.uploadStream().commit(cmd, true);

        this.traverser.dispatchAllLevels(
                cmd,
                this.hiZBuffer.fullView(),
                this.hiZBuffer.sampler(),
                this.travUniformBuffer,
                this.requestQueue,
                this.renderQueue,
                this.nodeBuffer,
                this.queueMetaBuffer,
                this.topNodeIds,
                this.scratchQueueA,
                this.scratchQueueB,
                this.renderTracker
        );

        // Read back node/mesh requests asynchronously and clear request counter
        VkSync.computeWriteToTransferRead(cmd);
        this.ctx.downloadStream().download(cmd, this.requestQueue, 0L, this.requestQueue.size(), this::handleRequestReadback);
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );
        this.requestQueue.cmdFill(cmd, 0L, 4L, 0);

        // 4. MDIC prep -> Hardware Raster AABB Occlusion Cull -> cmdgen -> prefixsum -> buildtranslucents
        VkSync.computeWriteToComputeReadWrite(cmd);
        this.mdicCompute.dispatchPrep(cmd, this.mdicUniformBuffer, this.drawCountBuffer, this.renderQueue);

        // Transition lodDepth (SHADER_READ_ONLY_OPTIMAL -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL) for cull & Pass 2
        VkSync.imageBarrier(
                cmd,
                this.lodDepth.image(),
                VK10.VK_IMAGE_ASPECT_DEPTH_BIT,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
        );

        if (this.cullRasterPipe != null) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkRenderPassBeginInfo cullBegin = VkRenderPassBeginInfo.calloc(stack)
                        .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                        .renderPass(this.lodCullRenderPass)
                        .framebuffer(this.lodCullFramebuffer);
                cullBegin.renderArea().offset().set(0, 0);
                cullBegin.renderArea().extent().set(width, height);

                VK10.vkCmdBeginRenderPass(cmd, cullBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
                setViewportAndScissor(stack, cmd, width, height);
                this.sharedIndexBuffer.bindCube(cmd);
                this.cullRasterPipe.beginBind(cmd)
                        .uniformBuffer(0, this.mdicUniformBuffer)
                        .storageBuffer(1, this.geometryData.getMetadataBuffer())
                        .storageBuffer(2, this.mdicVisibilityBuffer)
                        .storageBuffer(3, this.renderQueue)
                        .bind();
                VK10.vkCmdDrawIndexedIndirect(cmd, this.drawCountBuffer.handle(), 24L, 1, 20);
                VK10.vkCmdEndRenderPass(cmd);
            }
            VkSync.memoryBarrier(
                    cmd,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
            );
        } else {
            this.markVisiblePipe.beginDispatch(cmd)
                    .uniformBuffer(0, this.mdicUniformBuffer, 0L, VK10.VK_WHOLE_SIZE)
                    .storageBuffer(1, this.renderQueue)
                    .storageBuffer(2, this.mdicVisibilityBuffer)
                    .dispatchIndirect(this.drawCountBuffer, 0L);
            VkSync.computeWriteToComputeReadWrite(cmd);
        }

        this.mdicCompute.dispatchCmdGenAndTranslucents(
                cmd,
                this.mdicUniformBuffer,
                this.drawCmdBuffer,
                this.drawCountBuffer,
                this.geometryData.getMetadataBuffer(),
                this.mdicVisibilityBuffer,
                this.renderQueue,
                this.positionScratchBuffer,
                this.translucentDistBuffer
        );
        VkSync.computeWriteToIndirectAndGraphicsRead(cmd);

        int currentSections = this.geometryData.getSectionCount();
        this.hasPreviousDraws = currentSections > 0;
        this.prevSectionCount = currentSections;

        // Ensure hardware cull depth reads complete before Pass 2 writes lodDepth/lodColor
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

        // 5a. Pass 2: Draw ONLY newly-visible temporal opaque sections into lodColor/lodDepth (LOAD)
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkRenderPassBeginInfo tempBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.lodTemporalRenderPass)
                    .framebuffer(this.lodTemporalFramebuffer);
            tempBegin.renderArea().offset().set(0, 0);
            tempBegin.renderArea().extent().set(width, height);

            VK10.vkCmdBeginRenderPass(cmd, tempBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, width, height);

            if (currentSections > 0) {
                this.sharedIndexBuffer.bind(cmd);
                this.opaquePipe.beginBind(cmd)
                        .uniformBuffer(0, this.mdicUniformBuffer)
                        .storageBuffer(1, this.geometryData.getGeometryBuffer())
                        .storageBuffer(2, vkModelStore.modelBuffer())
                        .storageBuffer(3, vkModelStore.modelColourBuffer())
                        .storageBuffer(4, this.positionScratchBuffer)
                        .combinedImageSampler(5, lightmapView, VK10.VK_IMAGE_LAYOUT_GENERAL, this.linearSampler)
                        .combinedImageSampler(6, vkModelStore.atlas().view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vkModelStore.blockSampler())
                        .combinedImageSampler(8, depthBoundView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler)
                        .bind();
                int maxTemporal = Math.min((int) (currentSections * 4.4f + 128), VkMdicCompute.TEMPORAL_DRAW_COUNT);
                VK12.vkCmdDrawIndexedIndirectCount(
                        cmd,
                        this.drawCmdBuffer.handle(),
                        (long) VkMdicCompute.TEMPORAL_OFFSET * 20L,
                        this.drawCountBuffer.handle(),
                        20L,
                        maxTemporal,
                        20
                );
            }

            VK10.vkCmdEndRenderPass(cmd);
        }

        // 5b. Compute SSAO on opaque LODs (lodColor + lodDepth + mcDepth -> lodSsaoColor with alpha=1.0)
        VkSync.imageBarrier(
                cmd,
                this.lodSsaoColor.image(),
                VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_UNDEFINED, VK10.VK_IMAGE_LAYOUT_GENERAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
        );
        cmd = this.ssao.dispatch(
                cmd,
                voxyProj,
                frame.modelView(),
                frame.vanillaProjection(),
                voxyMVP,
                this.lodSsaoColor,
                this.lodColor,
                this.lodDepth,
                depthSampleView,
                this.nearestSampler,
                this.linearSampler,
                width,
                height
        );

        // Transition lodSsaoColor (GENERAL -> COLOR_ATTACHMENT_OPTIMAL) and lodDepth (SHADER_READ_ONLY -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        VkSync.imageBarrier(
                cmd,
                this.lodSsaoColor.image(),
                VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_GENERAL, VK10.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
        );
        VkSync.imageBarrier(
                cmd,
                this.lodDepth.image(),
                VK10.VK_IMAGE_ASPECT_DEPTH_BIT,
                0, 1, 0, 1,
                VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
        );

        // 5c. Translucent LOD RenderPass on top of SSAO-shaded lodSsaoColor
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkRenderPassBeginInfo transBegin = VkRenderPassBeginInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                    .renderPass(this.lodTranslucentRenderPass)
                    .framebuffer(this.lodTranslucentFramebuffer);
            transBegin.renderArea().offset().set(0, 0);
            transBegin.renderArea().extent().set(width, height);

            VK10.vkCmdBeginRenderPass(cmd, transBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
            setViewportAndScissor(stack, cmd, width, height);
            this.sharedIndexBuffer.bind(cmd);

            if (currentSections > 0) {
                this.translucentPipe.beginBind(cmd)
                        .uniformBuffer(0, this.mdicUniformBuffer)
                        .storageBuffer(1, this.geometryData.getGeometryBuffer())
                        .storageBuffer(2, vkModelStore.modelBuffer())
                        .storageBuffer(3, vkModelStore.modelColourBuffer())
                        .storageBuffer(4, this.positionScratchBuffer)
                        .combinedImageSampler(5, lightmapView, VK10.VK_IMAGE_LAYOUT_GENERAL, this.linearSampler)
                        .combinedImageSampler(6, vkModelStore.atlas().view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, vkModelStore.blockSampler())
                        .combinedImageSampler(8, depthBoundView, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler)
                        .bind();
                int maxTranslucent = Math.min(currentSections, VkMdicCompute.TRANSLUCENT_DRAW_COUNT);
                VK12.vkCmdDrawIndexedIndirectCount(
                        cmd,
                        this.drawCmdBuffer.handle(),
                        (long) VkMdicCompute.TRANSLUCENT_OFFSET * 20L,
                        this.drawCountBuffer.handle(),
                        16L,
                        maxTranslucent,
                        20
                );
            }

            VK10.vkCmdEndRenderPass(cmd);
        }

        // 6. Composite LOD color + reprojected depth onto MC's mainRenderTarget
        boolean fogCoversAll = frame.fogParameters().environmentalEnd() < VoxyRenderSystem.getVanillaRenderDistance();
        if (!fogCoversAll) {
            uploadCompositeUniform(voxyMVP, vanillaMVP, frame.fogParameters());
            cmd = this.ctx.commandBuffer();
            this.ctx.uploadStream().commit(cmd, false);

            VkSync.memoryBarrier(
                    cmd,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
            );

            ensureCompositePipelineAndFramebuffer(mcColorView, mcDepthView, width, height);

            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkRenderPassBeginInfo compBegin = VkRenderPassBeginInfo.calloc(stack)
                        .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO)
                        .renderPass(this.compositeRenderPass)
                        .framebuffer(this.compositeFramebuffer);
                compBegin.renderArea().offset().set(0, 0);
                compBegin.renderArea().extent().set(width, height);

                VK10.vkCmdBeginRenderPass(cmd, compBegin, VK10.VK_SUBPASS_CONTENTS_INLINE);
                setViewportAndScissor(stack, cmd, width, height);

                this.compositePipe.beginBind(cmd)
                        .uniformBuffer(0, this.compositeUniformBuffer)
                        .combinedImageSampler(1, this.lodSsaoColor.view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler)
                        .combinedImageSampler(2, this.lodDepth.view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler)
                        .bind();
                VK10.vkCmdDraw(cmd, 3, 1, 0, 0);
                VK10.vkCmdEndRenderPass(cmd);
            }

            VkSync.memoryBarrier(
                    cmd,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR
                            | KHRSynchronization2.VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR
                            | KHRSynchronization2.VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_MEMORY_READ_BIT_KHR | KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR
            );
        }

        if (diagBurst) {
            this.diagDumper.captureTexture(cmd, "lod_color", this.lodSsaoColor.view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler, false);
            this.diagDumper.captureTexture(cmd, "lod_depth", this.lodDepth.view(), VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, this.nearestSampler, true);
            this.diagDumper.captureTelemetryBuffers(cmd, this.drawCountBuffer, this.renderQueue);
            this.diagDumper.finishFrameAndFlush(
                    this.frameId, width, height, camX, camY, camZ,
                    this.boundRenderer.chunkCount(), this.boundRenderer.copyBoundChunksSnapshot(),
                    this.topNodeCount, this.prevSectionCount, currentSections,
                    near, far, this.properties
            );
        }

        if (++this.renderedFrameCounter == 1) {
            Logger.info("[Voxy/Vulkan] First Vulkan LOD frame submitted cleanly (" + width + "x" + height
                    + ", topNodes=" + this.topNodeCount + ", sections=" + this.geometryData.getSectionCount() + ")");
        }
    }

    private Matrix4f computeVoxyProjection(Matrix4fc base, float nearPlane, float farPlane) {
        var rawMCProj = Minecraft.getInstance().gameRenderer.gameRenderState().levelRenderState.cameraRenderState.projectionMatrix;
        var extraProjection = rawMCProj.invert(new Matrix4f()).mul(base);

        float near = nearPlane;
        float far = farPlane;
        if (this.properties.isReverseZ()) {
            near = farPlane;
            far = nearPlane;
        }
        return extraProjection.mulLocal(
                new Matrix4f(rawMCProj)
                        .m22((this.properties.isZero2One() ? far : (far + near)) / (near - far))
                        .m32((this.properties.isZero2One() ? far : (far + far)) * near / (near - far))
        );
    }

    private void uploadTraversalUniform(Matrix4f voxyMVP, Vector3i section, Vector3f innerTrans, int width, int height) {
        long ptr = this.ctx.uploadStream().upload(this.travUniformBuffer, 0L, 256L);
        voxyMVP.getToAddress(ptr); ptr += 64L;
        section.getToAddress(ptr); ptr += 12L;
        MemoryUtil.memPutInt(ptr, this.hiZBuffer.packedSize()); ptr += 4L;
        innerTrans.getToAddress(ptr); ptr += 12L;
        float subDiv = VoxyConfig.CONFIG.subDivisionSize;
        MemoryUtil.memPutFloat(ptr, (subDiv * subDiv) / (float) (width * height)); ptr += 4L;

        Vector4f plane = new Vector4f();
        for (int i = 0; i < 6; i++) {
            voxyMVP.frustumPlane(i, plane);
            plane.getToAddress(ptr);
            ptr += 16L;
        }

        MemoryUtil.memPutInt(ptr, MAX_RENDER_QUEUE - 1); ptr += 4L;
        MemoryUtil.memPutInt(ptr, this.frameId); ptr += 4L;
        // Match OpenGL HierarchicalOcclusionTraverser request pacing (up to 50/frame until 4000 queued tasks)
        double targetCount = 4000.0;
        double iFillness = Math.max(0.0, (targetCount - this.renderGen.getTaskCount()) / targetCount);
        iFillness *= iFillness;
        int requestSize = (int) Math.ceil(iFillness * VkHierarchicalTraverser.MAX_REQUEST_QUEUE_SIZE);
        MemoryUtil.memPutInt(ptr, Math.max(0, Math.min(VkHierarchicalTraverser.MAX_REQUEST_QUEUE_SIZE, requestSize))); ptr += 4L;
        float rdBlocks = VoxyConfig.CONFIG.sectionRenderDistance * 32.0f * 16.0f;
        MemoryUtil.memPutFloat(ptr, rdBlocks * rdBlocks);
    }

    private void uploadQueueMeta() {
        int firstGroups = (this.topNodeCount + (1 << VkHierarchicalTraverser.LOCAL_WORK_SIZE_BITS) - 1)
                >> VkHierarchicalTraverser.LOCAL_WORK_SIZE_BITS;
        long ptr = this.ctx.uploadStream().upload(this.queueMetaBuffer, 0L, VkHierarchicalTraverser.MAX_ITERATIONS * 16L);
        MemoryUtil.memPutInt(ptr + 0, firstGroups);
        MemoryUtil.memPutInt(ptr + 4, 1);
        MemoryUtil.memPutInt(ptr + 8, 1);
        MemoryUtil.memPutInt(ptr + 12, this.topNodeCount);
        for (int i = 1; i < VkHierarchicalTraverser.MAX_ITERATIONS; i++) {
            long off = i * 16L;
            MemoryUtil.memPutInt(ptr + off + 0, 0);
            MemoryUtil.memPutInt(ptr + off + 4, 1);
            MemoryUtil.memPutInt(ptr + off + 8, 1);
            MemoryUtil.memPutInt(ptr + off + 12, 0);
        }
    }

    private void uploadMdicUniform(Matrix4f voxyMVP, Vector3i section, Vector3f innerTrans) {
        long ptr = this.ctx.uploadStream().upload(this.mdicUniformBuffer, 0L, 128L);
        Matrix4f shifted = new Matrix4f(voxyMVP).translate(-innerTrans.x, -innerTrans.y, -innerTrans.z);
        shifted.getToAddress(ptr); ptr += 64L;
        section.getToAddress(ptr); ptr += 12L;
        MemoryUtil.memPutInt(ptr, this.frameId & 0x7FFFFFFF); ptr += 4L;
        innerTrans.getToAddress(ptr);
    }

    private void uploadCompositeUniform(Matrix4f voxyMVP, Matrix4f vanillaMVP, FogParameters fog) {
        long ptr = this.ctx.uploadStream().upload(this.compositeUniformBuffer, 0L, 176L);
        new Matrix4f(voxyMVP).invert().getToAddress(ptr); ptr += 64L;
        vanillaMVP.getToAddress(ptr); ptr += 64L;

        // endParams (vec4) + fogColour (vec4)
        float start = fog.environmentalStart();
        float end = fog.environmentalEnd();
        if (this.fogMode.hasFog && Math.abs(end - start) > 1.0f) {
            float invDelta = 1.0f / (end - start);
            float endDist = Math.max(VoxyRenderSystem.getVanillaRenderDistance(), 20.0f * 16.0f) * (float) Math.sqrt(3.0);
            float startDelta = -start * invDelta;
            MemoryUtil.memPutFloat(ptr + 0, invDelta);
            MemoryUtil.memPutFloat(ptr + 4, startDelta);
            MemoryUtil.memPutFloat(ptr + 8, Math.clamp(endDist * invDelta + startDelta, 0.0f, 1.0f));
            MemoryUtil.memPutFloat(ptr + 12, 0.0f);
            MemoryUtil.memPutFloat(ptr + 16, fog.red());
            MemoryUtil.memPutFloat(ptr + 20, fog.green());
            MemoryUtil.memPutFloat(ptr + 24, fog.blue());
            MemoryUtil.memPutFloat(ptr + 28, fog.alpha());
        } else {
            for (int i = 0; i < 8; i++) {
                MemoryUtil.memPutFloat(ptr + i * 4L, 0.0f);
            }
        }
        ptr += 32L;

        // fadeParams (vec4)
        if (this.fogMode.hasFade) {
            int mode = 1;
            float rd = VoxyConfig.CONFIG.sectionRenderDistance * 16.0f * 32.0f - 32.0f;
            float vanillaRd = VoxyRenderSystem.getVanillaRenderDistance();
            float fStart = Math.max(vanillaRd, rd * 0.9f);
            float fEnd = Math.max(vanillaRd, rd);
            float scale = fEnd > fStart ? 1.0f / (fEnd - fStart) : 0.0f;
            MemoryUtil.memPutFloat(ptr + 0, mode);
            MemoryUtil.memPutFloat(ptr + 4, -fStart * scale);
            MemoryUtil.memPutFloat(ptr + 8, scale);
            MemoryUtil.memPutFloat(ptr + 12, 0.0f);
        } else {
            for (int i = 0; i < 4; i++) {
                MemoryUtil.memPutFloat(ptr + i * 4L, 0.0f);
            }
        }
    }

    private void handleRequestReadback(long ptr) {
        if (this.shutDown) return;
        int count = MemoryUtil.memGetInt(ptr);
        if (count <= 0 || count > 50_000) {
            return;
        }
        int maxAllowed = VkHierarchicalTraverser.MAX_REQUEST_QUEUE_SIZE;
        if (count > maxAllowed) {
            count = maxAllowed;
        }
        MemoryBuffer copy = new MemoryBuffer(count * 8L + 8L).cpyFrom(ptr);
        MemoryUtil.memPutInt(copy.address, count);
        this.nodeManager.submitRequestBatch(copy);
    }

    private long createLodRenderPass() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(2, stack);
            atts.get(0)
                    .format(VK10.VK_FORMAT_R8G8B8A8_UNORM)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_CLEAR)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            atts.get(1)
                    .format(VK10.VK_FORMAT_D32_SFLOAT)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_CLEAR)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            VkAttachmentReference.Buffer colorRef = VkAttachmentReference.calloc(1, stack);
            colorRef.get(0).attachment(0).layout(VK10.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                    .attachment(1)
                    .layout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
            subpass.get(0)
                    .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                    .colorAttachmentCount(1)
                    .pColorAttachments(colorRef)
                    .pDepthStencilAttachment(depthRef);

            VkSubpassDependency.Buffer deps = VkSubpassDependency.calloc(1, stack);
            deps.get(0)
                    .srcSubpass(0)
                    .dstSubpass(VK10.VK_SUBPASS_EXTERNAL)
                    .srcStageMask(VK10.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK10.VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                    .srcAccessMask(VK10.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK10.VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                    .dstStageMask(VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK10.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT)
                    .dstAccessMask(VK10.VK_ACCESS_SHADER_READ_BIT | VK10.VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK10.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);

            VkRenderPassCreateInfo info = VkRenderPassCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                    .pAttachments(atts)
                    .pSubpasses(subpass)
                    .pDependencies(deps);

            LongBuffer pRp = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), info, null, pRp), "vkCreateRenderPass(lod)");
            return pRp.get(0);
        }
    }

    private long createLodCullRenderPass() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(1, stack);
            atts.get(0)
                    .format(VK10.VK_FORMAT_D32_SFLOAT)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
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
            VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), info, null, pRp), "vkCreateRenderPass(lodCull)");
            return pRp.get(0);
        }
    }

    private long createLodTemporalRenderPass() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(2, stack);
            atts.get(0)
                    .format(VK10.VK_FORMAT_R8G8B8A8_UNORM)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            atts.get(1)
                    .format(VK10.VK_FORMAT_D32_SFLOAT)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            VkAttachmentReference.Buffer colorRef = VkAttachmentReference.calloc(1, stack);
            colorRef.get(0).attachment(0).layout(VK10.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                    .attachment(1)
                    .layout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
            subpass.get(0)
                    .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                    .colorAttachmentCount(1)
                    .pColorAttachments(colorRef)
                    .pDepthStencilAttachment(depthRef);

            VkSubpassDependency.Buffer deps = VkSubpassDependency.calloc(1, stack);
            deps.get(0)
                    .srcSubpass(0)
                    .dstSubpass(VK10.VK_SUBPASS_EXTERNAL)
                    .srcStageMask(VK10.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK10.VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                    .srcAccessMask(VK10.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK10.VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                    .dstStageMask(VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK10.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT)
                    .dstAccessMask(VK10.VK_ACCESS_SHADER_READ_BIT | VK10.VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK10.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);

            VkRenderPassCreateInfo info = VkRenderPassCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                    .pAttachments(atts)
                    .pSubpasses(subpass)
                    .pDependencies(deps);

            LongBuffer pRp = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), info, null, pRp), "vkCreateRenderPass(lodTemporal)");
            return pRp.get(0);
        }
    }

    private long createLodTranslucentRenderPass() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(2, stack);
            atts.get(0)
                    .format(VK10.VK_FORMAT_R8G8B8A8_UNORM)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            atts.get(1)
                    .format(VK10.VK_FORMAT_D32_SFLOAT)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                    .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                    .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                    .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .finalLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            VkAttachmentReference.Buffer colorRef = VkAttachmentReference.calloc(1, stack);
            colorRef.get(0).attachment(0).layout(VK10.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                    .attachment(1)
                    .layout(VK10.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

            VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
            subpass.get(0)
                    .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                    .colorAttachmentCount(1)
                    .pColorAttachments(colorRef)
                    .pDepthStencilAttachment(depthRef);

            VkSubpassDependency.Buffer deps = VkSubpassDependency.calloc(1, stack);
            deps.get(0)
                    .srcSubpass(0)
                    .dstSubpass(VK10.VK_SUBPASS_EXTERNAL)
                    .srcStageMask(VK10.VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK10.VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
                    .srcAccessMask(VK10.VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK10.VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                    .dstStageMask(VK10.VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                    .dstAccessMask(VK10.VK_ACCESS_SHADER_READ_BIT);

            VkRenderPassCreateInfo info = VkRenderPassCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                    .pAttachments(atts)
                    .pSubpasses(subpass)
                    .pDependencies(deps);

            LongBuffer pRp = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), info, null, pRp), "vkCreateRenderPass(lodTranslucent)");
            return pRp.get(0);
        }
    }

    private void ensureLodTargets(int width, int height) {
        if (this.lodWidth == width && this.lodHeight == height
                && this.lodFramebuffer != VK10.VK_NULL_HANDLE
                && this.lodTranslucentFramebuffer != VK10.VK_NULL_HANDLE) {
            return;
        }
        destroyLodTargets();

        this.lodWidth = width;
        this.lodHeight = height;
        this.lodColor = new VkImage(
                this.ctx,
                VK10.VK_FORMAT_R8G8B8A8_UNORM,
                VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                width, height, 1, 1,
                VK10.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
        );
        this.lodSsaoColor = new VkImage(
                this.ctx,
                VK10.VK_FORMAT_R8G8B8A8_UNORM,
                VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                width, height, 1, 1,
                VK10.VK_IMAGE_USAGE_STORAGE_BIT | VK10.VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
        );
        this.lodDepth = new VkImage(
                this.ctx,
                VK10.VK_FORMAT_D32_SFLOAT,
                VK10.VK_IMAGE_ASPECT_DEPTH_BIT,
                width, height, 1, 1,
                VK10.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkFramebufferCreateInfo fbInfo = VkFramebufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                    .renderPass(this.lodRenderPass)
                    .pAttachments(stack.longs(this.lodColor.view(), this.lodDepth.view()))
                    .width(width)
                    .height(height)
                    .layers(1);
            LongBuffer pFb = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), fbInfo, null, pFb), "vkCreateFramebuffer(lod)");
            this.lodFramebuffer = pFb.get(0);

            VkFramebufferCreateInfo cfbInfo = VkFramebufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                    .renderPass(this.lodCullRenderPass)
                    .pAttachments(stack.longs(this.lodDepth.view()))
                    .width(width)
                    .height(height)
                    .layers(1);
            VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), cfbInfo, null, pFb), "vkCreateFramebuffer(lodCull)");
            this.lodCullFramebuffer = pFb.get(0);

            VkFramebufferCreateInfo tempFbInfo = VkFramebufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                    .renderPass(this.lodTemporalRenderPass)
                    .pAttachments(stack.longs(this.lodColor.view(), this.lodDepth.view()))
                    .width(width)
                    .height(height)
                    .layers(1);
            VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), tempFbInfo, null, pFb), "vkCreateFramebuffer(lodTemporal)");
            this.lodTemporalFramebuffer = pFb.get(0);

            VkFramebufferCreateInfo tfbInfo = VkFramebufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                    .renderPass(this.lodTranslucentRenderPass)
                    .pAttachments(stack.longs(this.lodSsaoColor.view(), this.lodDepth.view()))
                    .width(width)
                    .height(height)
                    .layers(1);
            VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), tfbInfo, null, pFb), "vkCreateFramebuffer(lodTranslucent)");
            this.lodTranslucentFramebuffer = pFb.get(0);
        }
    }

    private void destroyLodTargets() {
        if (this.lodFramebuffer != VK10.VK_NULL_HANDLE) {
            long fb = this.lodFramebuffer;
            VkDevice dev = this.ctx.device();
            this.lodFramebuffer = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        if (this.lodCullFramebuffer != VK10.VK_NULL_HANDLE) {
            long cfb = this.lodCullFramebuffer;
            VkDevice dev = this.ctx.device();
            this.lodCullFramebuffer = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, cfb, null));
        }
        if (this.lodTemporalFramebuffer != VK10.VK_NULL_HANDLE) {
            long tempFb = this.lodTemporalFramebuffer;
            VkDevice dev = this.ctx.device();
            this.lodTemporalFramebuffer = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, tempFb, null));
        }
        if (this.lodTranslucentFramebuffer != VK10.VK_NULL_HANDLE) {
            long tfb = this.lodTranslucentFramebuffer;
            VkDevice dev = this.ctx.device();
            this.lodTranslucentFramebuffer = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, tfb, null));
        }
        if (this.lodColor != null) {
            this.lodColor.close();
            this.lodColor = null;
        }
        if (this.lodSsaoColor != null) {
            this.lodSsaoColor.close();
            this.lodSsaoColor = null;
        }
        if (this.lodDepth != null) {
            this.lodDepth.close();
            this.lodDepth = null;
        }
    }

    private void ensureCompositePipelineAndFramebuffer(VulkanGpuTextureView mcColorView, VulkanGpuTextureView mcDepthView, int w, int h) {
        int colorFmt = VulkanConst.toVk(mcColorView.texture().getFormat());
        int depthFmt = VulkanConst.toVk(mcDepthView.texture().getFormat());

        if (this.compositeRenderPass == VK10.VK_NULL_HANDLE || this.compositeColorFormat != colorFmt || this.compositeDepthFormat != depthFmt) {
            destroyCompositePipelineAndPass();
            this.compositeColorFormat = colorFmt;
            this.compositeDepthFormat = depthFmt;

            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkAttachmentDescription.Buffer atts = VkAttachmentDescription.calloc(2, stack);
                atts.get(0)
                        .format(colorFmt)
                        .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                        .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                        .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                        .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                        .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_DONT_CARE)
                        .initialLayout(VK10.VK_IMAGE_LAYOUT_GENERAL)
                        .finalLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);
                atts.get(1)
                        .format(depthFmt)
                        .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                        .loadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                        .storeOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                        .stencilLoadOp(VK10.VK_ATTACHMENT_LOAD_OP_LOAD)
                        .stencilStoreOp(VK10.VK_ATTACHMENT_STORE_OP_STORE)
                        .initialLayout(VK10.VK_IMAGE_LAYOUT_GENERAL)
                        .finalLayout(VK10.VK_IMAGE_LAYOUT_GENERAL);

                VkAttachmentReference.Buffer colorRef = VkAttachmentReference.calloc(1, stack);
                colorRef.get(0).attachment(0).layout(VK10.VK_IMAGE_LAYOUT_GENERAL);
                VkAttachmentReference depthRef = VkAttachmentReference.calloc(stack)
                        .attachment(1)
                        .layout(VK10.VK_IMAGE_LAYOUT_GENERAL);

                VkSubpassDescription.Buffer subpass = VkSubpassDescription.calloc(1, stack);
                subpass.get(0)
                        .pipelineBindPoint(VK10.VK_PIPELINE_BIND_POINT_GRAPHICS)
                        .colorAttachmentCount(1)
                        .pColorAttachments(colorRef)
                        .pDepthStencilAttachment(depthRef);

                VkRenderPassCreateInfo rpInfo = VkRenderPassCreateInfo.calloc(stack)
                        .sType(VK10.VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO)
                        .pAttachments(atts)
                        .pSubpasses(subpass);

                LongBuffer pRp = stack.mallocLong(1);
                VkContext.checkVk(VK10.vkCreateRenderPass(this.ctx.device(), rpInfo, null, pRp), "vkCreateRenderPass(composite)");
                this.compositeRenderPass = pRp.get(0);
            }

            String compVert = VkShaderSource.of("voxy:vk/post/composite.vert").build();
            String compFrag = VkShaderSource.of("voxy:vk/post/composite.frag")
                    .defineIf("USE_ZERO_ONE_DEPTH", this.properties.isZero2One())
                    .defineIf("USE_REVERSE_Z", this.properties.isReverseZ())
                    .defineIf("HAS_FOG", this.fogMode.hasFog)
                    .defineIf("HAS_FADE", this.fogMode.hasFade)
                    .build();

            int depthCompare = this.properties.isReverseZ() ? VK10.VK_COMPARE_OP_GREATER_OR_EQUAL : VK10.VK_COMPARE_OP_LESS_OR_EQUAL;
            this.compositePipe = VkGraphicsPipeline.builder(this.ctx, "vk/post/composite", compVert, compFrag, this.compositeRenderPass)
                    .uniformBuffer(0, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .combinedImageSampler(1, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .combinedImageSampler(2, VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .cullMode(VK10.VK_CULL_MODE_NONE)
                    .frontFace(VK10.VK_FRONT_FACE_CLOCKWISE)
                    .depth(true, true, depthCompare)
                    .blend(true)
                    .build();
        }

        long cv = mcColorView.vkImageView();
        long dv = mcDepthView.vkImageView();
        if (this.compositeFramebuffer == VK10.VK_NULL_HANDLE
                || this.cachedMcColorView != cv
                || this.cachedMcDepthView != dv
                || this.cachedMcW != w
                || this.cachedMcH != h) {
            if (this.compositeFramebuffer != VK10.VK_NULL_HANDLE) {
                long oldFb = this.compositeFramebuffer;
                VkDevice dev = this.ctx.device();
                this.compositeFramebuffer = VK10.VK_NULL_HANDLE;
                this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, oldFb, null));
            }
            this.cachedMcColorView = cv;
            this.cachedMcDepthView = dv;
            this.cachedMcW = w;
            this.cachedMcH = h;

            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkFramebufferCreateInfo fbInfo = VkFramebufferCreateInfo.calloc(stack)
                        .sType(VK10.VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO)
                        .renderPass(this.compositeRenderPass)
                        .pAttachments(stack.longs(cv, dv))
                        .width(w)
                        .height(h)
                        .layers(1);
                LongBuffer pFb = stack.mallocLong(1);
                VkContext.checkVk(VK10.vkCreateFramebuffer(this.ctx.device(), fbInfo, null, pFb), "vkCreateFramebuffer(composite)");
                this.compositeFramebuffer = pFb.get(0);
            }
        }
    }

    private void destroyCompositePipelineAndPass() {
        if (this.compositeFramebuffer != VK10.VK_NULL_HANDLE) {
            long fb = this.compositeFramebuffer;
            VkDevice dev = this.ctx.device();
            this.compositeFramebuffer = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyFramebuffer(dev, fb, null));
        }
        if (this.compositePipe != null) {
            this.compositePipe.close();
            this.compositePipe = null;
        }
        if (this.compositeRenderPass != VK10.VK_NULL_HANDLE) {
            long rp = this.compositeRenderPass;
            VkDevice dev = this.ctx.device();
            this.compositeRenderPass = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyRenderPass(dev, rp, null));
        }
    }

    private long getOrCreateDepthSampleView(VulkanGpuTexture depthTex) {
        long img = depthTex.vkImage();
        if (this.cachedDepthSampleImage == img && this.cachedDepthSampleView != VK10.VK_NULL_HANDLE) {
            return this.cachedDepthSampleView;
        }
        if (this.cachedDepthSampleView != VK10.VK_NULL_HANDLE) {
            long old = this.cachedDepthSampleView;
            VkDevice dev = this.ctx.device();
            this.cachedDepthSampleView = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyImageView(dev, old, null));
        }
        this.cachedDepthSampleImage = img;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO)
                    .image(img)
                    .viewType(VK10.VK_IMAGE_VIEW_TYPE_2D)
                    .format(VulkanConst.toVk(depthTex.getFormat()));
            viewInfo.subresourceRange()
                    .aspectMask(VK10.VK_IMAGE_ASPECT_DEPTH_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            LongBuffer pView = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateImageView(this.ctx.device(), viewInfo, null, pView), "vkCreateImageView(mcDepthSample)");
            this.cachedDepthSampleView = pView.get(0);
            return this.cachedDepthSampleView;
        }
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

    public void addDebugInfo(List<String> debug) {
        debug.add(this.irisPipeline != null ? "Voxy Backend: Vulkan 1.2 + Iris (Marco 4)" : "Voxy Backend: Vulkan 1.2");
        debug.add("VK TLN/Sec/Frames: " + this.topNodeCount + " / " + this.geometryData.getSectionCount() + " / " + this.renderedFrameCounter);
        if (this.irisPipeline == null) {
            this.ssao.addDebugInfo(debug);
        }
        this.modelService.addDebugData(debug);
        this.nodeManager.addDebug(debug);
        this.renderGen.addDebugData(debug);
    }

    public void shutdown() {
        if (this.shutDown) return;
        this.shutDown = true;
        Logger.info("[Voxy/Vulkan] Shutting down VkVoxyRenderSystem");

        this.worldIn.setDirtyCallback(null);
        this.worldIn.getMapper().setBiomeCallback(null);

        this.renderGen.shutdown();
        this.nodeManager.stop();
        this.modelService.shutdown();

        if (this.irisPipeline != null) {
            this.irisPipeline.close();
            this.irisPipeline = null;
            this.activeIrisData = null;
        }
        this.boundRenderer.close();

        destroyCompositePipelineAndPass();
        destroyLodTargets();
        if (this.cachedDepthSampleView != VK10.VK_NULL_HANDLE) {
            long old = this.cachedDepthSampleView;
            VkDevice dev = this.ctx.device();
            this.cachedDepthSampleView = VK10.VK_NULL_HANDLE;
            this.ctx.deferDestroy(() -> VK10.vkDestroyImageView(dev, old, null));
        }

        this.ssao.close();
        this.setupDepthPipe.close();
        this.opaquePipe.close();
        if (this.cullRasterPipe != null) {
            this.cullRasterPipe.close();
        }
        this.translucentPipe.close();
        VkDevice dev = this.ctx.device();
        long rp = this.lodRenderPass;
        long crp = this.lodCullRenderPass;
        long temprp = this.lodTemporalRenderPass;
        long trp = this.lodTranslucentRenderPass;
        this.ctx.deferDestroy(() -> {
            VK10.vkDestroyRenderPass(dev, trp, null);
            VK10.vkDestroyRenderPass(dev, temprp, null);
            VK10.vkDestroyRenderPass(dev, crp, null);
            VK10.vkDestroyRenderPass(dev, rp, null);
        });

        this.markVisiblePipe.close();
        this.sharedIndexBuffer.close();
        this.diagDumper.close();
        this.linearSampler.close();
        this.nearestSampler.close();

        this.nodeBuffer.close();
        this.topNodeIds.close();
        this.queueMetaBuffer.close();
        this.scratchQueueA.close();
        this.scratchQueueB.close();
        this.requestQueue.close();
        this.renderQueue.close();
        this.renderTracker.close();
        this.mdicVisibilityBuffer.close();
        this.drawCmdBuffer.close();
        this.drawCountBuffer.close();
        this.positionScratchBuffer.close();
        this.translucentDistBuffer.close();
        this.travUniformBuffer.close();
        this.mdicUniformBuffer.close();
        this.compositeUniformBuffer.close();

        this.mdicCompute.close();
        this.nodeCleaner.close();
        this.traverser.close();
        this.hiZBuffer.close();
        this.bufferOps.close();
        this.geometryData.free();

        this.worldIn.releaseRef();
        Logger.info("[Voxy/Vulkan] VkVoxyRenderSystem shutdown complete");
    }
}

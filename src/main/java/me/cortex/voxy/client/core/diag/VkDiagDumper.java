package me.cortex.voxy.client.core.diag;

import me.cortex.voxy.client.core.RenderProperties;
import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkComputePipeline;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.client.core.vk.compute.VkShaderSource;
import me.cortex.voxy.common.Logger;
import net.minecraft.client.Minecraft;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Vulkan Stage 2 burst dumper. Uses a tiny compute shader (voxy:vk/diag/dump_tex.comp)
 * to read any SAMPLED_BIT image (any depth or color format, including HDR float targets)
 * directly into a temporary host-readback VkBuffer, then flushes once at the end of the burst frame.
 */
public final class VkDiagDumper implements AutoCloseable {
    private static final int MAX_SLICES = 10;
    private static final long TELEMETRY_TAIL_BYTES = 256L;
    private static final String TELEMETRY_HEADER =
            "burstIdx,frameId,backend,shaderPack,width,height,camX,camY,camZ,yaw,pitch," +
            "boundChunks,topNodes,prevSections,currentSections,renderQueueCount," +
            "cullInstances,pass1OpaqueDraws,pass2TemporalDraws,translucentDraws," +
            "nearPlane,farPlane,reverseZ,zeroToOne";
    private static final String DEPTH_STATS_HEADER =
            "burstIdx,name,width,height,min,max,mean,eq0Pct,eq1Pct,midPct,nanCount";

    private record SliceCapture(String name, long byteOffset, int width, int height, boolean isDepth) {
    }

    private final VkContext ctx;
    private @Nullable VkComputePipeline dumpPipe;
    private @Nullable VkBuffer staging;
    private long stagingCapacity = 0L;

    private final List<SliceCapture> activeSlices = new ArrayList<>();
    private int activeBurstIdx = -1;
    private int activeScale = 2;
    private int activeDstW = 0;
    private int activeDstH = 0;
    private long activeSliceStride = 0L;
    private long activeTelemetryOffset = 0L;
    private boolean buffersCaptured = false;

    private @Nullable long[] prevBoundChunkKeys;
    private boolean closed = false;

    public VkDiagDumper(VkContext ctx) {
        this.ctx = ctx;
    }

    /**
     * Releases temporary staging VRAM once Stage 2 finishes (during Cooldown 2 / Idle).
     */
    public void releaseStagingIfIdle() {
        if (VoxyDiagnosticCapture.stage() != VoxyDiagnosticCapture.Stage.STAGE2_BURST && this.staging != null) {
            this.staging.close();
            this.staging = null;
            this.stagingCapacity = 0L;
            this.prevBoundChunkKeys = null;
        }
    }

    public boolean beginFrame(int srcWidth, int srcHeight) {
        if (this.closed || !VoxyDiagnosticCapture.isBurstFrameActive()) {
            releaseStagingIfIdle();
            return false;
        }
        ensurePipeline();

        this.activeBurstIdx = VoxyDiagnosticCapture.currentBurstIndex();
        this.activeScale = (this.activeBurstIdx == 0) ? 1 : 2;
        this.activeDstW = Math.max(1, srcWidth / this.activeScale);
        this.activeDstH = Math.max(1, srcHeight / this.activeScale);
        this.activeSliceStride = ((long) this.activeDstW * this.activeDstH * 4L + 255L) & ~255L;
        long needed = this.activeSliceStride * MAX_SLICES + TELEMETRY_TAIL_BYTES;
        this.activeTelemetryOffset = this.activeSliceStride * MAX_SLICES;

        if (this.staging == null || this.stagingCapacity < needed) {
            if (this.staging != null) {
                this.staging.close();
            }
            this.staging = VkBuffer.createHostReadback(this.ctx, needed, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            this.stagingCapacity = needed;
        }

        this.activeSlices.clear();
        this.buffersCaptured = false;
        return true;
    }

    public void captureTexture(
            VkCommandBuffer cmd,
            String name,
            long imageView,
            int imageLayout,
            VkSampler nearestSampler,
            boolean isDepth
    ) {
        if (this.staging == null || this.dumpPipe == null || imageView == VK10.VK_NULL_HANDLE) {
            return;
        }
        if (this.activeSlices.size() >= MAX_SLICES) {
            return;
        }

        long offset = this.activeSlices.size() * this.activeSliceStride;
        this.activeSlices.add(new SliceCapture(name, offset, this.activeDstW, this.activeDstH, isDepth));

        // Wait for all prior graphics/compute/transfer writes before compute shader samples the texture
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer pc = stack.malloc(16);
            pc.putInt(0, this.activeDstW);
            pc.putInt(4, this.activeDstH);
            pc.putInt(8, this.activeScale);
            pc.putInt(12, isDepth ? 1 : 0);

            int gx = (this.activeDstW + 15) / 16;
            int gy = (this.activeDstH + 15) / 16;
            this.dumpPipe.beginDispatch(cmd)
                    .combinedImageSampler(0, imageView, imageLayout, nearestSampler)
                    .storageBuffer(1, this.staging, offset, this.activeSliceStride)
                    .pushConstants(pc)
                    .dispatch(gx, gy, 1);
        }

        // Ensure compute read finishes before subsequent graphics passes overwrite the image
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR | KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_MEMORY_READ_BIT_KHR | KHRSynchronization2.VK_ACCESS_2_MEMORY_WRITE_BIT_KHR
        );
    }

    public void captureTelemetryBuffers(VkCommandBuffer cmd, VkBuffer drawCountBuffer, VkBuffer renderQueue) {
        if (this.staging == null) {
            return;
        }
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR
        );

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCopy.Buffer r1 = VkBufferCopy.calloc(1, stack);
            r1.get(0).srcOffset(0L).dstOffset(this.activeTelemetryOffset).size(64L);
            VK10.vkCmdCopyBuffer(cmd, drawCountBuffer.handle(), this.staging.handle(), r1);

            VkBufferCopy.Buffer r2 = VkBufferCopy.calloc(1, stack);
            r2.get(0).srcOffset(0L).dstOffset(this.activeTelemetryOffset + 64L).size(4L);
            VK10.vkCmdCopyBuffer(cmd, renderQueue.handle(), this.staging.handle(), r2);
        }
        this.buffersCaptured = true;
    }

    public void finishFrameAndFlush(
            int frameId,
            int srcWidth,
            int srcHeight,
            double camX,
            double camY,
            double camZ,
            int boundChunks,
            long[] boundChunkKeys,
            int topNodes,
            int prevSections,
            int currentSections,
            float nearPlane,
            float farPlane,
            RenderProperties properties
    ) {
        if (this.staging == null || this.activeBurstIdx < 0) {
            return;
        }

        VkCommandBuffer cmd = this.ctx.commandBuffer();
        VkSync.memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT_KHR | KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_HOST_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_HOST_READ_BIT_KHR
        );

        // Single synchronous flush at the end of the burst frame so all captured slices are ready on CPU
        this.ctx.submitAndWait();
        this.staging.invalidate(0L, VK10.VK_WHOLE_SIZE);

        long baseAddr = this.staging.mappedAddress();
        final int burstIdx = this.activeBurstIdx;
        final Path outDir = VoxyDiagnosticCapture.burstDir();

        // Read telemetry ints from drawCountBuffer (layout from VkMdicCompute):
        //   offset 12: pass1/opaque draw count
        //   offset 16: translucent draw count
        //   offset 20: pass2/temporal draw count
        //   offset 28: cull indirect instanceCount (at drawCountBuffer + 24 + 4)
        int opaqueDraws = -1;
        int transDraws = -1;
        int temporalDraws = -1;
        int cullInstances = -1;
        int renderQueueCount = -1;
        if (this.buffersCaptured) {
            long tAddr = baseAddr + this.activeTelemetryOffset;
            opaqueDraws = MemoryUtil.memGetInt(tAddr + 12L);
            transDraws = MemoryUtil.memGetInt(tAddr + 16L);
            temporalDraws = MemoryUtil.memGetInt(tAddr + 20L);
            cullInstances = MemoryUtil.memGetInt(tAddr + 28L);
            renderQueueCount = MemoryUtil.memGetInt(tAddr + 64L);
        }

        Minecraft mc = Minecraft.getInstance();
        float yaw = mc != null && mc.gameRenderer != null ? mc.gameRenderer.mainCamera().yRot() : 0.0f;
        float pitch = mc != null && mc.gameRenderer != null ? mc.gameRenderer.mainCamera().xRot() : 0.0f;

        String telemetryRow = String.format(
                Locale.ROOT,
                "%d,%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%b,%b",
                burstIdx, frameId,
                VoxyDiagnosticCapture.backendName(),
                VoxyDiagnosticCapture.shaderPackName(),
                srcWidth, srcHeight,
                camX, camY, camZ, yaw, pitch,
                boundChunks, topNodes, prevSections, currentSections, renderQueueCount,
                cullInstances, opaqueDraws, temporalDraws, transDraws,
                nearPlane, farPlane, properties.isReverseZ(), properties.isZero2One()
        );

        // Copy slices out of staging memory so staging can be reused on the next burst frame
        record RawSlice(String name, int w, int h, boolean isDepth, int[] intPixels, float[] floatDepth) {
        }
        List<RawSlice> copiedSlices = new ArrayList<>(this.activeSlices.size());
        for (SliceCapture sc : this.activeSlices) {
            int count = sc.width * sc.height;
            long addr = baseAddr + sc.byteOffset;
            if (sc.isDepth) {
                float[] depth = new float[count];
                for (int i = 0; i < count; i++) {
                    depth[i] = MemoryUtil.memGetFloat(addr + (long) i * 4L);
                }
                copiedSlices.add(new RawSlice(sc.name, sc.width, sc.height, true, null, depth));
            } else {
                int[] rgba = new int[count];
                for (int i = 0; i < count; i++) {
                    rgba[i] = MemoryUtil.memGetInt(addr + (long) i * 4L);
                }
                copiedSlices.add(new RawSlice(sc.name, sc.width, sc.height, false, rgba, null));
            }
        }

        final long[] prevKeys = this.prevBoundChunkKeys;
        final long[] currKeys = boundChunkKeys != null ? boundChunkKeys.clone() : new long[0];
        this.prevBoundChunkKeys = currKeys;

        VoxyDiagnosticCapture.submitIoTask(() -> {
            VoxyDiagnosticCapture.appendCsvLine("telemetry.csv", TELEMETRY_HEADER, telemetryRow);
            writeBoundChunkDiff(outDir, burstIdx, prevKeys, currKeys);
            for (RawSlice s : copiedSlices) {
                Path png = outDir.resolve("f" + burstIdx + "_" + s.name + ".png");
                if (s.isDepth) {
                    Path raw = (burstIdx == 0) ? outDir.resolve("f0_" + s.name + ".f32") : null;
                    DiagImageWriter.DepthStats st = DiagImageWriter.writeDepthPngAndStats(png, raw, s.w, s.h, s.floatDepth, false);
                    VoxyDiagnosticCapture.appendCsvLine("depth_stats.csv", DEPTH_STATS_HEADER, st.toCsvRow(burstIdx, s.name, s.w, s.h));
                } else {
                    DiagImageWriter.writeRgbaPng(png, s.w, s.h, s.intPixels, false);
                }
            }
        });

        this.activeSlices.clear();
        VoxyDiagnosticCapture.markBurstFrameCaptured(burstIdx);
    }

    private static void writeBoundChunkDiff(Path outDir, int burstIdx, @Nullable long[] prev, long[] curr) {
        try {
            if (prev == null) {
                StringBuilder sb = new StringBuilder();
                sb.append("frame=").append(burstIdx).append(" count=").append(curr.length).append(" (baseline)\n");
                Files.writeString(outDir.resolve("bound_chunks_diff.txt"), sb.toString(), StandardCharsets.UTF_8);
                return;
            }
            if (Arrays.equals(prev, curr)) {
                Files.writeString(
                        outDir.resolve("bound_chunks_diff.txt"),
                        "frame=" + burstIdx + " count=" + curr.length + " IDENTICAL\n",
                        StandardCharsets.UTF_8,
                        java.nio.file.StandardOpenOption.CREATE,
                        java.nio.file.StandardOpenOption.APPEND
                );
                return;
            }
            Set<Long> prevSet = new HashSet<>(prev.length * 2);
            for (long v : prev) prevSet.add(v);
            Set<Long> currSet = new HashSet<>(curr.length * 2);
            for (long v : curr) currSet.add(v);

            int added = 0;
            int removed = 0;
            for (long v : currSet) if (!prevSet.contains(v)) added++;
            for (long v : prevSet) if (!currSet.contains(v)) removed++;

            String line = "frame=" + burstIdx + " count=" + curr.length
                    + " CHANGED (added=" + added + ", removed=" + removed + ")\n";
            Files.writeString(
                    outDir.resolve("bound_chunks_diff.txt"),
                    line,
                    StandardCharsets.UTF_8,
                    java.nio.file.StandardOpenOption.CREATE,
                    java.nio.file.StandardOpenOption.APPEND
            );
        } catch (Exception e) {
            Logger.error("[Voxy/Diag] Failed writing bound_chunks_diff.txt", e);
        }
    }

    private void ensurePipeline() {
        if (this.dumpPipe == null) {
            String src = VkShaderSource.of("voxy:vk/diag/dump_tex.comp").build();
            this.dumpPipe = VkComputePipeline.builder(this.ctx, "vk/diag/dump_tex.comp", src)
                    .combinedImageSampler(0)
                    .storageBuffer(1)
                    .pushConstants(16)
                    .build();
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        if (this.staging != null) {
            this.staging.close();
            this.staging = null;
        }
        if (this.dumpPipe != null) {
            this.dumpPipe.close();
            this.dumpPipe = null;
        }
    }
}

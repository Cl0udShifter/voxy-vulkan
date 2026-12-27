package me.cortex.voxy.client.core.vk.compute;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkImage;
import me.cortex.voxy.client.core.vk.VkSync;
import me.cortex.voxy.common.Logger;
import me.cortex.voxy.common.world.WorldEngine;
import org.joml.Matrix4f;
import org.joml.Vector4f;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.system.MemoryStack;

import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Marco 2 end-to-end GPU verification suite: compiles and runs all Voxy Vulkan compute pipelines
 * (prefixSum, scatter, memcpy, Hi-Z Reverse-Z pyramid, hierarchical occlusion traversal,
 * node cleaner, and MDIC prep/cmdgen/buildtranslucents) on real GPU hardware.
 */
public final class VkComputeSelfTest {
    private VkComputeSelfTest() {
    }

    public static boolean run(VkContext ctx) {
        long startNs = System.nanoTime();
        try (
                VkBufferOps ops = new VkBufferOps(ctx);
                VkHiZBuffer hiz = new VkHiZBuffer(ctx, true);
                VkHierarchicalTraverser traverser = new VkHierarchicalTraverser(ctx, true);
                VkNodeCleaner cleaner = new VkNodeCleaner(ctx);
                VkMdicCompute mdic = new VkMdicCompute(ctx, ops)
        ) {
            testBufferOps(ctx, ops);
            testHiZReverseZ(ctx, hiz);
            int traversedMeshes = testHierarchicalTraversal(ctx, hiz, traverser);
            int[] mdicCounts = testMdicCompute(ctx, mdic);
            testNodeCleaner(ctx, cleaner);

            long elapsedMs = (System.nanoTime() - startNs) / 1_000_000L;
            Logger.info("[Voxy/Vulkan] Marco 2 compute suite PASSED ("
                    + "prefixSum=1024/1024, scatter+memcpy=ok, HiZ(revZ)=ok, "
                    + "traversal=" + traversedMeshes + "/4 meshes, "
                    + "mdic(opaque=" + mdicCounts[0] + ", translucent=" + mdicCounts[1] + "), "
                    + "cleaner=ok, elapsed=" + elapsedMs + "ms)");
            return true;
        } catch (Throwable t) {
            Logger.error("[Voxy/Vulkan] Marco 2 compute suite FAILED", t);
            return false;
        }
    }

    private static void testBufferOps(VkContext ctx, VkBufferOps ops) {
        // 1. Subgroup exclusive prefix sum over 1024 uints
        final int n = 1024;
        try (VkBuffer buf = VkBuffer.createDeviceLocal(ctx, n * 4L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
            long addr = ctx.uploadStream().upload(buf, 0L, n * 4L);
            for (int i = 0; i < n; i++) {
                MemoryUtil.memPutInt(addr + i * 4L, i + 1);
            }
            VkCommandBuffer cmd = ctx.commandBuffer();
            ctx.uploadStream().commit(cmd, true);
            ops.dispatchPrefixSum1024(cmd, buf);
            VkSync.computeWriteToTransferRead(cmd);
            AtomicInteger ok = new AtomicInteger(0);
            ctx.downloadStream().download(cmd, buf, 0L, n * 4L, ptr -> {
                int running = 0;
                for (int i = 0; i < n; i++) {
                    int actual = MemoryUtil.memGetInt(ptr + i * 4L);
                    if (actual != running) {
                        throw new IllegalStateException("PrefixSum mismatch at [" + i + "]: expected " + running + ", got " + actual);
                    }
                    running += (i + 1);
                }
                ok.set(n);
            });
            ctx.downloadStream().flushAndWait();
            ctx.tick();
            if (ok.get() != n) throw new IllegalStateException("PrefixSum callback did not run");
        }

        // 2. Scatter (uvec4 to 2 buffers) + Memcpy (uvec2 range copy)
        try (
                VkBuffer inScatter = VkBuffer.createDeviceLocal(ctx, 80L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer out1 = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer out2 = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer header = VkBuffer.createDeviceLocal(ctx, 16L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer copyDst = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
        ) {
            long sp = ctx.uploadStream().upload(inScatter, 0L, 80L);
            // Chunk of 4 locations: [0 -> buf1[1], 1 -> buf2[2], 2 -> buf1[0], 3 -> buf2[0]]
            MemoryUtil.memPutInt(sp + 0, 1);
            MemoryUtil.memPutInt(sp + 4, (1 << 31) | 2);
            MemoryUtil.memPutInt(sp + 8, 0);
            MemoryUtil.memPutInt(sp + 12, (1 << 31) | 0);
            // 4 uvec4 payloads
            MemoryUtil.memPutInt(sp + 16, 0xAA01);
            MemoryUtil.memPutInt(sp + 32, 0xBB02);
            MemoryUtil.memPutInt(sp + 48, 0xCC03);
            MemoryUtil.memPutInt(sp + 64, 0xDD04);

            long hp = ctx.uploadStream().upload(header, 0L, 16L);
            // Copy 4 uvec2s (32 bytes = 2 uvec4s) from out1[0..3] to copyDst[2..5]
            MemoryUtil.memPutInt(hp + 0, 0);
            MemoryUtil.memPutInt(hp + 4, 2);
            MemoryUtil.memPutInt(hp + 8, 4);
            MemoryUtil.memPutInt(hp + 12, 0);

            VkCommandBuffer cmd = ctx.commandBuffer();
            out1.cmdZero(cmd);
            out2.cmdZero(cmd);
            copyDst.cmdZero(cmd);
            ctx.uploadStream().commit(cmd, true);

            ops.dispatchScatter(cmd, inScatter, out1, out2, 4);
            VkSync.computeWriteToComputeReadWrite(cmd);
            ops.dispatchMemcpy(cmd, header, out1, copyDst, 1);
            VkSync.computeWriteToTransferRead(cmd);

            AtomicInteger checked = new AtomicInteger(0);
            ctx.downloadStream().download(cmd, copyDst, 0L, 64L, ptr -> {
                // out1[0] was 0xCC03, out1[1] was 0xAA01; copied to uvec2 offset 2 (byte 16)
                int v0 = MemoryUtil.memGetInt(ptr + 16);
                int v1 = MemoryUtil.memGetInt(ptr + 32);
                if (v0 != 0xCC03 || v1 != 0xAA01) {
                    throw new IllegalStateException("Scatter+Memcpy mismatch: got " + Integer.toHexString(v0) + ", " + Integer.toHexString(v1));
                }
                checked.incrementAndGet();
            });
            ctx.downloadStream().download(cmd, out2, 0L, 64L, ptr -> {
                int v0 = MemoryUtil.memGetInt(ptr + 0);
                int v2 = MemoryUtil.memGetInt(ptr + 32);
                if (v0 != 0xDD04 || v2 != 0xBB02) {
                    throw new IllegalStateException("Scatter out2 mismatch: got " + Integer.toHexString(v0) + ", " + Integer.toHexString(v2));
                }
                checked.incrementAndGet();
            });
            ctx.downloadStream().flushAndWait();
            ctx.tick();
            if (checked.get() != 2) throw new IllegalStateException("Scatter/Memcpy callbacks did not complete");
        }
    }

    private static void testHiZReverseZ(VkContext ctx, VkHiZBuffer hiz) {
        final int w = 256;
        final int h = 128;
        final long byteSize = (long) w * h * 4L;

        try (
                VkBuffer staging = VkBuffer.createHostUpload(ctx, byteSize, 0);
                VkImage srcDepth = new VkImage(
                        ctx,
                        VK10.VK_FORMAT_R32_SFLOAT,
                        VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                        w, h, 1, 1,
                        VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                );
                VkBuffer topMipReadback = VkBuffer.createHostReadback(ctx, 4L, 0)
        ) {
            long ptr = staging.mappedAddress();
            for (int i = 0; i < w * h; i++) {
                MemoryUtil.memPutFloat(ptr + i * 4L, 0.9f);
            }
            // Place a single "far" texel (0.1 in Reverse-Z) at (173, 91)
            MemoryUtil.memPutFloat(ptr + (91 * w + 173) * 4L, 0.1f);
            staging.flush(0L, VK10.VK_WHOLE_SIZE);

            VkCommandBuffer cmd = ctx.commandBuffer();
            srcDepth.transition(
                    cmd,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );

            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkBufferImageCopy.Buffer region = VkBufferImageCopy.calloc(1, stack);
                region.get(0).imageSubresource()
                        .aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT)
                        .mipLevel(0).baseArrayLayer(0).layerCount(1);
                region.get(0).imageExtent().set(w, h, 1);
                VK10.vkCmdCopyBufferToImage(cmd, staging.handle(), srcDepth.image(), VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
            }

            srcDepth.transition(
                    cmd,
                    VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
            );

            hiz.buildFromDepthView(cmd, srcDepth.view(), w, h);

            // Copy top mip (1x1) back to CPU and verify Reverse-Z min reduction preserved 0.1f
            int topMip = hiz.levels() - 1;
            VkSync.imageBarrier(
                    cmd,
                    hiz.image().image(),
                    VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                    topMip, 1, 0, 1,
                    VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR
            );
            hiz.image().setTrackedLayout(VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            hiz.image().cmdCopyToBuffer(cmd, topMipReadback, 0L, topMip);
            VkSync.transferWriteToHostRead(cmd);

            // Restore top mip layout so hiz image stays uniformly in SHADER_READ_ONLY_OPTIMAL for next test
            VkSync.imageBarrier(
                    cmd,
                    hiz.image().image(),
                    VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                    topMip, 1, 0, 1,
                    VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
            );
            hiz.image().setTrackedLayout(VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

            ctx.submitAndWait();
            topMipReadback.invalidate(0L, VK10.VK_WHOLE_SIZE);
            float topVal = MemoryUtil.memGetFloat(topMipReadback.mappedAddress());
            if (Math.abs(topVal - 0.1f) > 1e-4f) {
                throw new IllegalStateException("Hi-Z Reverse-Z top mip mismatch: expected 0.1, got " + topVal);
            }
            ctx.tick();
        }
    }

    private static int testHierarchicalTraversal(VkContext ctx, VkHiZBuffer hiz, VkHierarchicalTraverser traverser) {
        // Build a synthetic Reverse-Z projection looking down -Z, with Hi-Z cleared to 0.0 (far plane)
        final int w = 64, h = 64;
        try (
                VkBuffer clearSrc = VkBuffer.createHostUpload(ctx, (long) w * h * 4L, 0);
                VkImage zeroDepth = new VkImage(
                        ctx, VK10.VK_FORMAT_R32_SFLOAT, VK10.VK_IMAGE_ASPECT_COLOR_BIT,
                        w, h, 1, 1, VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK10.VK_IMAGE_USAGE_SAMPLED_BIT
                );
                VkBuffer sceneUniform = VkBuffer.createDeviceLocal(ctx, 512L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
                VkBuffer requestQueue = VkBuffer.createDeviceLocal(ctx, 1024L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer renderQueue = VkBuffer.createDeviceLocal(ctx, 1024L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer nodeData = VkBuffer.createDeviceLocal(ctx, 16 * 16L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer queueMeta = VkBuffer.createDeviceLocal(ctx, VkHierarchicalTraverser.MAX_ITERATIONS * 16L,
                        VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK10.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
                VkBuffer topNodeIds = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer scratchA = VkBuffer.createDeviceLocal(ctx, 256L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer scratchB = VkBuffer.createDeviceLocal(ctx, 256L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer renderTracker = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
        ) {
            MemoryUtil.memSet(clearSrc.mappedAddress(), 0, (long) w * h * 4L);
            clearSrc.flush(0L, VK10.VK_WHOLE_SIZE);

            // Reverse-Z [0,1] projection looking down -Z
            Matrix4f proj = new Matrix4f().setPerspective((float) Math.toRadians(70.0), 1.0f, 1000.0f, 0.1f, true);
            Matrix4f mvp = new Matrix4f(proj);

            long up = ctx.uploadStream().upload(sceneUniform, 0L, 256L);
            mvp.getToAddress(up); up += 64;
            // camSecPos (ivec3) + packedHizSize (uint)
            MemoryUtil.memPutInt(up + 0, 0);
            MemoryUtil.memPutInt(up + 4, 0);
            MemoryUtil.memPutInt(up + 8, 0);
            MemoryUtil.memPutInt(up + 12, (w << 16) | h);
            up += 16;
            // camSubSecPos (vec3) + minSSS (float)
            MemoryUtil.memPutFloat(up + 0, 0f);
            MemoryUtil.memPutFloat(up + 4, 0f);
            MemoryUtil.memPutFloat(up + 8, 0f);
            MemoryUtil.memPutFloat(up + 12, 0.001f); // low threshold -> forces descent from LOD 1 to LOD 0
            up += 16;
            // Frustum planes[6]
            Vector4f plane = new Vector4f();
            for (int i = 0; i < 6; i++) {
                mvp.frustumPlane(i, plane);
                plane.getToAddress(up);
                up += 16;
            }
            // renderQueueMaxSize, frameId, requestQueueSize, renderDistance
            MemoryUtil.memPutInt(up + 0, 128);
            MemoryUtil.memPutInt(up + 4, 7);
            MemoryUtil.memPutInt(up + 8, 16);
            MemoryUtil.memPutFloat(up + 12, -1.0f);

            // Node 0: LOD 1 at (0, 0, -2) -> world z in [-128, -64], right in front of camera; 4 children at ptr=1, mesh=NULL_MESH
            long np = ctx.uploadStream().upload(nodeData, 0L, 5 * 16L);
            writePackedNode(np + 0, WorldEngine.getWorldSectionId(1, 0, 0, -2), 0xFFFFFF, 1, ((4 - 1) << 2));
            // Children 1..4: LOD 0 with meshIds 101, 102, 103, 104
            writePackedNode(np + 16, WorldEngine.getWorldSectionId(0, 0, 0, -4), 101, 0xFFFFFF, 0);
            writePackedNode(np + 32, WorldEngine.getWorldSectionId(0, 1, 0, -4), 102, 0xFFFFFF, 0);
            writePackedNode(np + 48, WorldEngine.getWorldSectionId(0, 0, 0, -3), 103, 0xFFFFFF, 0);
            writePackedNode(np + 64, WorldEngine.getWorldSectionId(0, 1, 0, -3), 104, 0xFFFFFF, 0);

            long tp = ctx.uploadStream().upload(topNodeIds, 0L, 4L);
            MemoryUtil.memPutInt(tp, 0);

            long mp = ctx.uploadStream().upload(queueMeta, 0L, VkHierarchicalTraverser.MAX_ITERATIONS * 16L);
            for (int i = 0; i < VkHierarchicalTraverser.MAX_ITERATIONS; i++) {
                MemoryUtil.memPutInt(mp + i * 16L + 0, i == 0 ? 1 : 0);
                MemoryUtil.memPutInt(mp + i * 16L + 4, 1);
                MemoryUtil.memPutInt(mp + i * 16L + 8, 1);
                MemoryUtil.memPutInt(mp + i * 16L + 12, i == 0 ? 1 : 0);
            }

            VkCommandBuffer cmd = ctx.commandBuffer();
            requestQueue.cmdZero(cmd);
            renderQueue.cmdZero(cmd);
            renderTracker.cmdZero(cmd);

            zeroDepth.transition(
                    cmd, VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT_KHR, 0L,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
            try (MemoryStack stack = MemoryStack.stackPush()) {
                VkBufferImageCopy.Buffer region = VkBufferImageCopy.calloc(1, stack);
                region.get(0).imageSubresource().aspectMask(VK10.VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0).baseArrayLayer(0).layerCount(1);
                region.get(0).imageExtent().set(w, h, 1);
                VK10.vkCmdCopyBufferToImage(cmd, clearSrc.handle(), zeroDepth.image(), VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
            }
            zeroDepth.transition(
                    cmd, VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR, KHRSynchronization2.VK_ACCESS_2_SHADER_SAMPLED_READ_BIT_KHR
            );
            hiz.buildFromDepthView(cmd, zeroDepth.view(), w, h);

            ctx.uploadStream().commit(cmd, true);

            traverser.dispatchAllLevels(
                    cmd,
                    hiz.fullView(), hiz.sampler(),
                    sceneUniform, requestQueue, renderQueue, nodeData,
                    queueMeta, topNodeIds, scratchA, scratchB, renderTracker
            );

            VkSync.computeWriteToTransferRead(cmd);
            AtomicInteger foundCount = new AtomicInteger(-1);
            ctx.downloadStream().download(cmd, renderQueue, 0L, 32L, ptr -> {
                int count = MemoryUtil.memGetInt(ptr);
                Set<Integer> meshes = new HashSet<>();
                for (int i = 0; i < Math.min(count, 7); i++) {
                    meshes.add(MemoryUtil.memGetInt(ptr + 4L + i * 4L));
                }
                if (count != 4 || !meshes.equals(Set.of(101, 102, 103, 104))) {
                    throw new IllegalStateException("Traversal renderQueue mismatch: count=" + count + ", meshes=" + meshes);
                }
                foundCount.set(count);
            });
            ctx.downloadStream().flushAndWait();
            ctx.tick();
            return foundCount.get();
        }
    }

    private static void writePackedNode(long addr, long sectionPosKey, int meshPtr, int childPtr, int flags) {
        int posHi = (int) (sectionPosKey >>> 32);
        int posLo = (int) sectionPosKey;
        int z = (meshPtr & 0xFFFFFF) | ((flags & 0xFF) << 24);
        int w = (childPtr & 0xFFFFFF) | (((flags >>> 8) & 0xFF) << 24);
        MemoryUtil.memPutInt(addr + 0, posHi);
        MemoryUtil.memPutInt(addr + 4, posLo);
        MemoryUtil.memPutInt(addr + 8, z);
        MemoryUtil.memPutInt(addr + 12, w);
    }

    private static int[] testMdicCompute(VkContext ctx, VkMdicCompute mdic) {
        // Test 2 visible sections: section 0 has 10 translucent + 20 double-sided + 30 down quads;
        // section 1 has 5 translucent + 15 south quads.
        final long drawBufSize = (VkMdicCompute.TEMPORAL_OFFSET + 64L) * 20L;
        final long distBufSize = (VkMdicCompute.TRANSLUCENT_WRITE_BASE + 64L) * 4L;

        try (
                VkBuffer sceneUniform = VkBuffer.createDeviceLocal(ctx, 256L, VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
                VkBuffer drawCmdBuf = VkBuffer.createDeviceLocal(ctx, drawBufSize,
                        VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK10.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
                VkBuffer drawCountBuf = VkBuffer.createDeviceLocal(ctx, 64L,
                        VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK10.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
                VkBuffer sectionMetaBuf = VkBuffer.createDeviceLocal(ctx, 128L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer visibilityBuf = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer indirectLookupBuf = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer positionScratchBuf = VkBuffer.createDeviceLocal(ctx, 64L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer translucentDistBuf = VkBuffer.createDeviceLocal(ctx, distBufSize, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
        ) {
            // SceneUniform: MVP (64B) + baseSectionPos(0,0,0) + frameId=5 + cameraSubPos(0,0,0)
            long up = ctx.uploadStream().upload(sceneUniform, 0L, 96L);
            new Matrix4f().identity().getToAddress(up);
            MemoryUtil.memPutInt(up + 64, 0);
            MemoryUtil.memPutInt(up + 68, 0);
            MemoryUtil.memPutInt(up + 72, 0);
            MemoryUtil.memPutInt(up + 76, 5); // frameId
            MemoryUtil.memPutFloat(up + 80, 0f);
            MemoryUtil.memPutFloat(up + 84, 0f);
            MemoryUtil.memPutFloat(up + 88, 0f);

            // indirectLookup: sectionCount=2, [0, 1]
            long lp = ctx.uploadStream().upload(indirectLookupBuf, 0L, 12L);
            MemoryUtil.memPutInt(lp + 0, 2);
            MemoryUtil.memPutInt(lp + 4, 0);
            MemoryUtil.memPutInt(lp + 8, 1);

            // visibility: both visible in frameId=5
            long vp = ctx.uploadStream().upload(visibilityBuf, 0L, 8L);
            MemoryUtil.memPutInt(vp + 0, 5 | 0x80000000);
            MemoryUtil.memPutInt(vp + 4, 5 | 0x80000000);

            // SectionMeta (32 bytes each: uvec4 a {posHi, posLo, aabb, quadStart}, uvec4 b {translucent|doubleSided<<16, down|up<<16, north|south<<16, west|east<<16})
            long mp = ctx.uploadStream().upload(sectionMetaBuf, 0L, 64L);
            long k0 = WorldEngine.getWorldSectionId(0, 0, 1, 0); // relative.y = +1 > -1 -> down visible!
            MemoryUtil.memPutInt(mp + 0, (int) (k0 >>> 32));
            MemoryUtil.memPutInt(mp + 4, (int) k0);
            MemoryUtil.memPutInt(mp + 8, 0);
            MemoryUtil.memPutInt(mp + 12, 100); // quadStart=100
            MemoryUtil.memPutInt(mp + 16, 10 | (20 << 16)); // 10 translucent, 20 double-sided
            MemoryUtil.memPutInt(mp + 20, 30);              // 30 down
            MemoryUtil.memPutInt(mp + 24, 0);
            MemoryUtil.memPutInt(mp + 28, 0);

            long k1 = WorldEngine.getWorldSectionId(0, 0, 0, -2); // relative.z = -2 < 1 -> south visible!
            MemoryUtil.memPutInt(mp + 32, (int) (k1 >>> 32));
            MemoryUtil.memPutInt(mp + 36, (int) k1);
            MemoryUtil.memPutInt(mp + 40, 0);
            MemoryUtil.memPutInt(mp + 44, 500); // quadStart=500
            MemoryUtil.memPutInt(mp + 48, 5);          // 5 translucent
            MemoryUtil.memPutInt(mp + 52, 0);
            MemoryUtil.memPutInt(mp + 56, 15 << 16);   // 15 south
            MemoryUtil.memPutInt(mp + 60, 0);

            VkCommandBuffer cmd = ctx.commandBuffer();
            drawCountBuf.cmdZero(cmd);
            ctx.uploadStream().commit(cmd, true);

            mdic.dispatchPrep(cmd, sceneUniform, drawCountBuf, indirectLookupBuf);
            mdic.dispatchCmdGenAndTranslucents(
                    cmd, sceneUniform, drawCmdBuf, drawCountBuf,
                    sectionMetaBuf, visibilityBuf, indirectLookupBuf,
                    positionScratchBuf, translucentDistBuf
            );

            VkSync.computeWriteToTransferRead(cmd);
            int[] resultCounts = new int[2];
            ctx.downloadStream().download(cmd, drawCountBuf, 0L, 24L, ptr -> {
                int opaqueCount = MemoryUtil.memGetInt(ptr + 12);
                int translucentCount = MemoryUtil.memGetInt(ptr + 16);
                // Expected: 3 opaque draws (20 double-sided, 30 down, 15 south) and 2 translucent draws (10, 5)
                if (opaqueCount != 3 || translucentCount != 2) {
                    throw new IllegalStateException("MDIC draw count mismatch: expected opaque=3, translucent=2, got opaque="
                            + opaqueCount + ", translucent=" + translucentCount);
                }
                resultCounts[0] = opaqueCount;
                resultCounts[1] = translucentCount;
            });
            ctx.downloadStream().download(cmd, drawCmdBuf, VkMdicCompute.TRANSLUCENT_OFFSET * 20L, 40L, ptr -> {
                // Section 1 is at dist=2 (further), Section 0 is at dist=1 (closer) -> back-to-front order: section 1 (5 quads -> 30 indices), then section 0 (10 quads -> 60 indices)!
                int firstIdxCount = MemoryUtil.memGetInt(ptr + 0);
                int secondIdxCount = MemoryUtil.memGetInt(ptr + 20);
                if (firstIdxCount != 30 || secondIdxCount != 60) {
                    throw new IllegalStateException("MDIC translucent sort mismatch: expected [30, 60], got ["
                            + firstIdxCount + ", " + secondIdxCount + "]");
                }
            });
            ctx.downloadStream().flushAndWait();
            ctx.tick();
            return resultCounts;
        }
    }

    private static void testNodeCleaner(VkContext ctx, VkNodeCleaner cleaner) {
        final int nodeCount = 512;
        try (
                VkBuffer visibilityBuf = VkBuffer.createDeviceLocal(ctx, nodeCount * 4L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer nodeDataBuf = VkBuffer.createDeviceLocal(ctx, nodeCount * 16L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer idListBuf = VkBuffer.createDeviceLocal(ctx, 16L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                VkBuffer outputBuf = VkBuffer.createDeviceLocal(ctx, VkNodeCleaner.OUTPUT_COUNT * 12L, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
        ) {
            long lp = ctx.uploadStream().upload(idListBuf, 0L, 8L);
            MemoryUtil.memPutInt(lp + 0, (1 << 31) | 5); // set node 5 visibility to setTo (10)
            MemoryUtil.memPutInt(lp + 4, (1 << 31) | 6); // set node 6 visibility to setTo (10)

            long np = ctx.uploadStream().upload(nodeDataBuf, 5 * 16L, 32L);
            writePackedNode(np + 0, WorldEngine.getWorldSectionId(0, 3, 0, 3), 42, 0xFFFFFF, 0);
            writePackedNode(np + 16, WorldEngine.getWorldSectionId(0, 4, 0, 4), 43, 0xFFFFFF, 0);

            VkCommandBuffer cmd = ctx.commandBuffer();
            visibilityBuf.cmdFill(cmd, 0L, VK10.VK_WHOLE_SIZE, -1);
            nodeDataBuf.cmdFill(cmd, 0L, VK10.VK_WHOLE_SIZE, -1);
            outputBuf.cmdFill(cmd, 0L, VkNodeCleaner.OUTPUT_COUNT * 4L, nodeCount - 2);
            VkSync.transferWriteToComputeRead(cmd);
            ctx.uploadStream().commit(cmd, true);

            cleaner.dispatchBatchSet(cmd, visibilityBuf, idListBuf, 2, 10);
            VkSync.computeWriteToComputeReadWrite(cmd);
            cleaner.dispatchSortAndTransform(cmd, visibilityBuf, nodeDataBuf, outputBuf, nodeCount, 100);
            VkSync.computeWriteToTransferRead(cmd);

            AtomicInteger verified = new AtomicInteger(0);
            ctx.downloadStream().download(cmd, visibilityBuf, 5 * 4L, 8L, ptr -> {
                // Result transformer should have bumped node 5 and node 6 visibility to visibilityCounter + 60 = 160
                int v5 = MemoryUtil.memGetInt(ptr + 0);
                int v6 = MemoryUtil.memGetInt(ptr + 4);
                if (v5 != 160 || v6 != 160) {
                    throw new IllegalStateException("NodeCleaner visibility bump mismatch: expected [160, 160], got [" + v5 + ", " + v6 + "]");
                }
                verified.set(2);
            });
            ctx.downloadStream().flushAndWait();
            ctx.tick();
            if (verified.get() != 2) throw new IllegalStateException("NodeCleaner callback did not run");
        }
    }
}

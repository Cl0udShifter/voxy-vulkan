package me.cortex.voxy.client.core.diag;

import me.cortex.voxy.client.core.RenderProperties;
import me.cortex.voxy.client.core.rendering.Viewport;
import me.cortex.voxy.common.Logger;
import net.minecraft.client.Minecraft;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL45C;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.Locale;

/**
 * OpenGL Stage 2 burst dumper matching VkDiagDumper's exact output filenames and CSV schema
 * so OpenGL and Vulkan frames can be diffed 1:1.
 */
public final class GlDiagDumper {
    private static final String TELEMETRY_HEADER =
            "burstIdx,frameId,backend,shaderPack,width,height,camX,camY,camZ,yaw,pitch," +
            "boundChunks,topNodes,prevSections,currentSections,renderQueueCount," +
            "cullInstances,pass1OpaqueDraws,pass2TemporalDraws,translucentDraws," +
            "nearPlane,farPlane,reverseZ,zeroToOne";
    private static final String DEPTH_STATS_HEADER =
            "burstIdx,name,width,height,min,max,mean,eq0Pct,eq1Pct,midPct,nanCount";

    private GlDiagDumper() {
    }

    public static void captureDepthTexture(String name, int glTexId) {
        if (!VoxyDiagnosticCapture.isBurstFrameActive() || glTexId <= 0) {
            return;
        }
        int burstIdx = VoxyDiagnosticCapture.currentBurstIndex();
        int w = GL45C.glGetTextureLevelParameteri(glTexId, 0, GL11.GL_TEXTURE_WIDTH);
        int h = GL45C.glGetTextureLevelParameteri(glTexId, 0, GL11.GL_TEXTURE_HEIGHT);
        if (w <= 0 || h <= 0) {
            return;
        }
        int total = w * h;
        FloatBuffer buf = MemoryUtil.memAllocFloat(total);
        try {
            GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 1);
            GL45C.glGetTextureImage(glTexId, 0, GL11.GL_DEPTH_COMPONENT, GL11.GL_FLOAT, buf);
            int scale = (burstIdx == 0) ? 1 : 2;
            int dw = Math.max(1, w / scale);
            int dh = Math.max(1, h / scale);
            float[] sampled = new float[dw * dh];
            for (int y = 0; y < dh; y++) {
                int sy = Math.min(h - 1, y * scale);
                for (int x = 0; x < dw; x++) {
                    int sx = Math.min(w - 1, x * scale);
                    sampled[y * dw + x] = buf.get(sy * w + sx);
                }
            }
            Path outDir = VoxyDiagnosticCapture.burstDir();
            VoxyDiagnosticCapture.submitIoTask(() -> {
                Path png = outDir.resolve("f" + burstIdx + "_" + name + ".png");
                Path raw = (burstIdx == 0) ? outDir.resolve("f0_" + name + ".f32") : null;
                // OpenGL textures have row 0 at bottom -> flipY = true
                DiagImageWriter.DepthStats st = DiagImageWriter.writeDepthPngAndStats(png, raw, dw, dh, sampled, true);
                VoxyDiagnosticCapture.appendCsvLine("depth_stats.csv", DEPTH_STATS_HEADER, st.toCsvRow(burstIdx, name, dw, dh));
            });
        } catch (Throwable t) {
            Logger.error("[Voxy/Diag/GL] Failed capturing depth texture " + name, t);
        } finally {
            MemoryUtil.memFree(buf);
        }
    }

    public static void captureColorTexture(String name, int glTexId) {
        if (!VoxyDiagnosticCapture.isBurstFrameActive() || glTexId <= 0) {
            return;
        }
        int burstIdx = VoxyDiagnosticCapture.currentBurstIndex();
        int w = GL45C.glGetTextureLevelParameteri(glTexId, 0, GL11.GL_TEXTURE_WIDTH);
        int h = GL45C.glGetTextureLevelParameteri(glTexId, 0, GL11.GL_TEXTURE_HEIGHT);
        if (w <= 0 || h <= 0) {
            return;
        }
        int total = w * h;
        ByteBuffer buf = MemoryUtil.memAlloc(total * 4);
        try {
            GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 1);
            GL45C.glGetTextureImage(glTexId, 0, GL11.GL_RGBA, GL11.GL_UNSIGNED_BYTE, buf);
            int scale = (burstIdx == 0) ? 1 : 2;
            int dw = Math.max(1, w / scale);
            int dh = Math.max(1, h / scale);
            int[] sampled = new int[dw * dh];
            for (int y = 0; y < dh; y++) {
                int sy = Math.min(h - 1, y * scale);
                for (int x = 0; x < dw; x++) {
                    int sx = Math.min(w - 1, x * scale);
                    int off = (sy * w + sx) * 4;
                    int r = buf.get(off) & 0xFF;
                    int g = buf.get(off + 1) & 0xFF;
                    int b = buf.get(off + 2) & 0xFF;
                    int a = buf.get(off + 3) & 0xFF;
                    sampled[y * dw + x] = (a << 24) | (b << 16) | (g << 8) | r;
                }
            }
            Path outDir = VoxyDiagnosticCapture.burstDir();
            VoxyDiagnosticCapture.submitIoTask(() ->
                    DiagImageWriter.writeRgbaPng(outDir.resolve("f" + burstIdx + "_" + name + ".png"), dw, dh, sampled, true)
            );
        } catch (Throwable t) {
            Logger.error("[Voxy/Diag/GL] Failed capturing color texture " + name, t);
        } finally {
            MemoryUtil.memFree(buf);
        }
    }

    public static void finishFrameTelemetry(Viewport<?> viewport, RenderProperties properties) {
        if (!VoxyDiagnosticCapture.isBurstFrameActive() || viewport == null) {
            return;
        }
        int burstIdx = VoxyDiagnosticCapture.currentBurstIndex();
        Minecraft mc = Minecraft.getInstance();
        float yaw = mc != null && mc.gameRenderer != null ? mc.gameRenderer.mainCamera().yRot() : 0.0f;
        float pitch = mc != null && mc.gameRenderer != null ? mc.gameRenderer.mainCamera().xRot() : 0.0f;

        String row = String.format(
                Locale.ROOT,
                "%d,%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.3f,%.3f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%b,%b",
                burstIdx, viewport.frameId,
                VoxyDiagnosticCapture.backendName(),
                VoxyDiagnosticCapture.shaderPackName(),
                viewport.width, viewport.height,
                viewport.cameraX, viewport.cameraY, viewport.cameraZ, yaw, pitch,
                -1, -1, -1, -1, -1,
                -1, -1, -1, -1,
                viewport.nearPlane, viewport.farPlane, properties.isReverseZ(), properties.isZero2One()
        );
        VoxyDiagnosticCapture.submitIoTask(() ->
                VoxyDiagnosticCapture.appendCsvLine("telemetry.csv", TELEMETRY_HEADER, row)
        );
        VoxyDiagnosticCapture.markBurstFrameCaptured(burstIdx);
    }
}

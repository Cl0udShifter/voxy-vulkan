package me.cortex.voxy.client.core.diag;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.blaze3d.platform.NativeImage;
import me.cortex.voxy.client.core.GraphicsBackend;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.common.Logger;
import net.irisshaders.iris.Iris;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.Component;

import java.io.BufferedOutputStream;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Locale;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Single-hotkey (F9) 3-stage non-interfering diagnostic capture state machine:
 *   Stage 1: 5-second H.264 MP4 video clip (async Screenshot -> ffmpeg pipe)
 *   Cooldown 1: drain video & screenshot readbacks (8 clean frames)
 *   Stage 2: 8 consecutive frames of internal GPU buffers + CSV telemetry + final screens
 *   Cooldown 2: drain PNG writers & release staging buffers (8 clean frames)
 *   Stage 3: 1 clean RenderDoc .rdc capture via in-application API (if librenderdoc.so is loaded)
 */
public final class VoxyDiagnosticCapture {
    public enum Stage {
        IDLE,
        STAGE1_VIDEO,
        COOLDOWN_1,
        STAGE2_BURST,
        COOLDOWN_2,
        STAGE3_RENDERDOC_ARM,
        STAGE3_RENDERDOC_WAIT
    }

    public static final int BURST_FRAME_COUNT = 8;
    private static final long VIDEO_DURATION_MS = 5_000L;
    private static final long VIDEO_FRAME_INTERVAL_NS = 33_333_333L; // ~30 FPS
    private static final int COOLDOWN_FRAMES = 8;
    private static final int RENDERDOC_WAIT_FRAMES = 6;
    private static final byte[] POISON_PILL = new byte[0];

    private static volatile Stage stage = Stage.IDLE;
    private static boolean f9WasDown = false;

    private static Path sessionDir;
    private static Path burstDir;
    private static Path renderdocDir;
    private static String backendName = "unknown";
    private static String shaderPackName = "none";

    // Stage 1 (Video) state
    private static long videoStartMs = 0L;
    private static long lastVideoSampleNs = 0L;
    private static int videoWidth = 0;
    private static int videoHeight = 0;
    private static int videoScale = 2;
    private static int videoFramesQueued = 0;
    private static final AtomicInteger pendingVideoScreenshots = new AtomicInteger(0);
    private static BlockingQueue<byte[]> videoQueue;
    private static Thread ffmpegThread;
    private static volatile boolean ffmpegOk = false;
    private static volatile String ffmpegError = null;
    private static BufferedWriter videoCsv;

    // Stage 2 (Burst) state
    private static volatile int burstIndex = 0;
    private static volatile boolean burstCapturedThisFrame = false;
    private static int burstFramesElapsed = 0;
    private static final AtomicInteger pendingIoTasks = new AtomicInteger(0);
    private static ExecutorService ioExecutor;

    // Cooldown & Stage 3 (RenderDoc) state
    private static int cooldownRemaining = 0;
    private static boolean renderdocTriggered = false;
    private static int renderdocCapturesBefore = 0;
    private static int renderdocWaitRemaining = 0;

    private VoxyDiagnosticCapture() {
    }

    public static Stage stage() {
        return stage;
    }

    public static boolean isBurstFrameActive() {
        return stage == Stage.STAGE2_BURST && !burstCapturedThisFrame && burstIndex < BURST_FRAME_COUNT;
    }

    public static int currentBurstIndex() {
        return burstIndex;
    }

    public static Path burstDir() {
        return burstDir;
    }

    public static String backendName() {
        return backendName;
    }

    public static String shaderPackName() {
        return shaderPackName;
    }

    public static void submitIoTask(Runnable task) {
        ExecutorService exec = ioExecutor;
        if (exec == null || exec.isShutdown()) {
            task.run();
            return;
        }
        pendingIoTasks.incrementAndGet();
        exec.submit(() -> {
            try {
                task.run();
            } catch (Throwable t) {
                Logger.error("[Voxy/Diag] IO task failed", t);
            } finally {
                pendingIoTasks.decrementAndGet();
            }
        });
    }

    public static synchronized void appendCsvLine(String fileName, String header, String line) {
        if (burstDir == null) {
            return;
        }
        Path p = burstDir.resolve(fileName);
        try {
            Files.createDirectories(burstDir);
            boolean exists = Files.exists(p);
            if (!exists) {
                Files.writeString(p, header + "\n" + line + "\n", StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            } else {
                Files.writeString(p, line + "\n", StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            }
        } catch (IOException e) {
            Logger.error("[Voxy/Diag] Failed appending CSV " + p, e);
        }
    }

    public static void markBurstFrameCaptured(int capturedIdx) {
        if (stage == Stage.STAGE2_BURST && capturedIdx == burstIndex) {
            burstCapturedThisFrame = true;
        }
    }

    /**
     * Called at the very start of Minecraft.renderFrame(boolean), BEFORE gameRenderer.render().
     * Used exclusively to arm Stage 3 (RenderDoc) cleanly on a frame with zero diagnostic work.
     */
    public static void onFrameStart() {
        if (stage == Stage.STAGE3_RENDERDOC_ARM) {
            try {
                Files.createDirectories(renderdocDir);
            } catch (IOException ignored) {
            }
            if (RenderDocBridge.isAvailable()) {
                renderdocCapturesBefore = RenderDocBridge.getNumCaptures();
                renderdocTriggered = RenderDocBridge.triggerCapture(renderdocDir.resolve("voxy"));
                chat("[Voxy Diag] [3/3] RenderDoc acionado neste frame...");
            } else {
                renderdocTriggered = false;
                chat("[Voxy Diag] [3/3] RenderDoc nao esta anexado ao processo (pulei .rdc).");
            }
            renderdocWaitRemaining = RENDERDOC_WAIT_FRAMES;
            stage = Stage.STAGE3_RENDERDOC_WAIT;
        }
    }

    /**
     * Called at the end of Minecraft.renderFrame(boolean), right AFTER gameRenderer.render()
     * and BEFORE swapchain present.
     */
    public static void onFrameEnd(Minecraft mc) {
        pollHotkey(mc);

        switch (stage) {
            case IDLE -> {
                // Zero overhead
            }
            case STAGE1_VIDEO -> tickStage1Video(mc);
            case COOLDOWN_1 -> tickCooldown1();
            case STAGE2_BURST -> tickStage2Burst(mc);
            case COOLDOWN_2 -> tickCooldown2();
            case STAGE3_RENDERDOC_ARM -> {
                // Handled in onFrameStart() on the next frame
            }
            case STAGE3_RENDERDOC_WAIT -> tickStage3RenderDocWait();
        }
    }

    private static void pollHotkey(Minecraft mc) {
        if (mc == null || mc.getWindow() == null || mc.level == null) {
            f9WasDown = false;
            return;
        }
        if (!mc.mouseHandler.isMouseGrabbed()) {
            f9WasDown = false;
            return;
        }
        boolean down = InputConstants.isKeyDown(InputConstants.KEY_F9);
        if (down && !f9WasDown) {
            if (stage == Stage.IDLE) {
                startCaptureSession(mc);
            } else {
                abortSession("Cancelado pelo usuario (F9).");
            }
        }
        f9WasDown = down;
    }

    private static void startCaptureSession(Minecraft mc) {
        backendName = GraphicsBackend.isVulkan() ? "vulkan" : "opengl";
        shaderPackName = detectShaderPackName();

        String stamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss"));
        sessionDir = mc.gameDirectory.toPath().resolve("voxy_diag").resolve(stamp + "_" + backendName);
        burstDir = sessionDir.resolve("burst");
        renderdocDir = sessionDir.resolve("renderdoc");

        try {
            Files.createDirectories(burstDir);
            Files.createDirectories(renderdocDir);
        } catch (IOException e) {
            Logger.error("[Voxy/Diag] Could not create output dir " + sessionDir, e);
            chat("[Voxy Diag] Erro ao criar pasta de diagnostico: " + e.getMessage());
            return;
        }

        ioExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "Voxy-Diag-IO");
            t.setDaemon(true);
            return t;
        });

        Logger.info("[Voxy/Diag] Starting 3-stage capture session in " + sessionDir
                + " (backend=" + backendName + ", shader=" + shaderPackName + ")");
        chat("[Voxy Diag] Iniciando captura 3-em-1 (" + backendName + " / " + shaderPackName + ")");
        chat("[Voxy Diag] [1/3] Gravando video (5s) - mova a camera/ande para mostrar o bug...");

        startStage1Video(mc);
    }

    private static void startStage1Video(Minecraft mc) {
        RenderTarget main = mc.gameRenderer.mainRenderTarget();
        int mw = main.width;
        int mh = main.height;
        videoScale = (mw % 4 == 0 && mh % 4 == 0 && mw >= 1280) ? 2 : 1;
        videoWidth = (mw / videoScale) & ~1;
        videoHeight = (mh / videoScale) & ~1;
        videoFramesQueued = 0;
        pendingVideoScreenshots.set(0);
        videoStartMs = System.currentTimeMillis();
        lastVideoSampleNs = 0L;
        ffmpegOk = false;
        ffmpegError = null;

        try {
            videoCsv = Files.newBufferedWriter(sessionDir.resolve("video_frames.csv"), StandardCharsets.UTF_8);
            videoCsv.write("frameIdx,elapsedMs,camX,camY,camZ,yaw,pitch\n");
        } catch (IOException e) {
            Logger.error("[Voxy/Diag] Failed opening video_frames.csv", e);
        }

        videoQueue = new ArrayBlockingQueue<>(12);
        Path mp4Path = sessionDir.resolve("clip.mp4");
        int w = videoWidth;
        int h = videoHeight;
        ffmpegThread = new Thread(() -> runFfmpegLoop(mp4Path, w, h), "Voxy-Diag-FFmpeg");
        ffmpegThread.setDaemon(true);
        ffmpegThread.start();

        stage = Stage.STAGE1_VIDEO;
    }

    private static void runFfmpegLoop(Path mp4Path, int w, int h) {
        Process proc = null;
        try {
            ProcessBuilder pb = new ProcessBuilder(
                    "ffmpeg", "-y",
                    "-f", "rawvideo",
                    "-pix_fmt", "rgba",
                    "-s", w + "x" + h,
                    "-r", "30",
                    "-i", "-",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-preset", "ultrafast",
                    "-crf", "20",
                    mp4Path.toAbsolutePath().toString()
            );
            pb.redirectError(sessionDir.resolve("ffmpeg.log").toFile());
            proc = pb.start();
            try (OutputStream out = new BufferedOutputStream(proc.getOutputStream(), 1 << 20)) {
                while (true) {
                    byte[] frame = videoQueue.take();
                    if (frame == POISON_PILL) {
                        break;
                    }
                    out.write(frame);
                }
                out.flush();
            }
            int code = proc.waitFor();
            ffmpegOk = (code == 0);
            if (!ffmpegOk) {
                ffmpegError = "ffmpeg exit code " + code;
            }
        } catch (Throwable t) {
            ffmpegError = t.getMessage();
            Logger.error("[Voxy/Diag] ffmpeg video writer failed", t);
            if (proc != null) {
                proc.destroyForcibly();
            }
        }
    }

    private static void tickStage1Video(Minecraft mc) {
        long nowMs = System.currentTimeMillis();
        long elapsedMs = nowMs - videoStartMs;
        if (elapsedMs >= VIDEO_DURATION_MS) {
            if (pendingVideoScreenshots.get() == 0) {
                finishStage1Video();
            }
            return;
        }

        long nowNs = System.nanoTime();
        if (nowNs - lastVideoSampleNs < VIDEO_FRAME_INTERVAL_NS) {
            return;
        }
        if (pendingVideoScreenshots.get() >= 3) {
            return;
        }
        lastVideoSampleNs = nowNs;

        RenderTarget main = mc.gameRenderer.mainRenderTarget();
        if (main == null || main.width / videoScale < videoWidth || main.height / videoScale < videoHeight) {
            return;
        }

        final int fIdx = videoFramesQueued;
        final double camX = mc.gameRenderer.mainCamera().position().x;
        final double camY = mc.gameRenderer.mainCamera().position().y;
        final double camZ = mc.gameRenderer.mainCamera().position().z;
        final float yaw = mc.gameRenderer.mainCamera().yRot();
        final float pitch = mc.gameRenderer.mainCamera().xRot();

        pendingVideoScreenshots.incrementAndGet();
        try {
            net.minecraft.client.Screenshot.takeScreenshot(main, videoScale, nativeImage -> {
                try {
                    enqueueVideoFrame(nativeImage, fIdx, elapsedMs, camX, camY, camZ, yaw, pitch);
                } finally {
                    nativeImage.close();
                    pendingVideoScreenshots.decrementAndGet();
                }
            });
            videoFramesQueued++;
        } catch (Throwable t) {
            pendingVideoScreenshots.decrementAndGet();
            Logger.error("[Voxy/Diag] Failed scheduling video frame", t);
        }
    }

    private static void enqueueVideoFrame(NativeImage img, int fIdx, long elapsedMs,
                                          double camX, double camY, double camZ, float yaw, float pitch) {
        if (videoQueue == null || ffmpegThread == null || !ffmpegThread.isAlive()) {
            return;
        }
        int iw = img.getWidth();
        int ih = img.getHeight();
        int w = videoWidth;
        int h = videoHeight;
        if (iw < w || ih < h) {
            return;
        }
        ByteBuffer src = img.getPixelBytes();
        byte[] dst = new byte[w * h * 4];
        if (iw == w && ih == h) {
            src.position(0);
            src.get(dst, 0, dst.length);
        } else {
            for (int y = 0; y < h; y++) {
                src.position(y * iw * 4);
                src.get(dst, y * w * 4, w * 4);
            }
        }
        if (videoQueue.offer(dst) && videoCsv != null) {
            try {
                videoCsv.write(String.format(Locale.ROOT, "%d,%d,%.4f,%.4f,%.4f,%.3f,%.3f\n",
                        fIdx, elapsedMs, camX, camY, camZ, yaw, pitch));
            } catch (IOException ignored) {
            }
        }
    }

    private static void finishStage1Video() {
        if (videoQueue != null) {
            try {
                videoQueue.put(POISON_PILL);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
        if (videoCsv != null) {
            try {
                videoCsv.close();
            } catch (IOException ignored) {
            }
            videoCsv = null;
        }
        cooldownRemaining = COOLDOWN_FRAMES;
        stage = Stage.COOLDOWN_1;
    }

    private static void tickCooldown1() {
        if (ffmpegThread != null && ffmpegThread.isAlive()) {
            return;
        }
        if (pendingVideoScreenshots.get() > 0) {
            return;
        }
        if (--cooldownRemaining > 0) {
            return;
        }
        ffmpegThread = null;
        videoQueue = null;
        if (ffmpegOk) {
            chat("[Voxy Diag] [1/3] Video salvo (" + videoFramesQueued + " frames).");
        } else {
            chat("[Voxy Diag] [1/3] Aviso no video: " + (ffmpegError != null ? ffmpegError : "sem frames"));
        }

        // Start Stage 2: 8-frame internal GPU buffer + telemetry burst
        burstIndex = 0;
        burstCapturedThisFrame = false;
        burstFramesElapsed = 0;
        chat("[Voxy Diag] [2/3] Capturando " + BURST_FRAME_COUNT + " frames consecutivos de buffers internos + CSV...");
        stage = Stage.STAGE2_BURST;
    }

    private static void tickStage2Burst(Minecraft mc) {
        burstFramesElapsed++;
        if (burstCapturedThisFrame) {
            final int capturedIdx = burstIndex;
            // Capture the matching final rendered screen for this exact burst frame
            RenderTarget main = mc.gameRenderer.mainRenderTarget();
            if (main != null) {
                int scale = (capturedIdx == 0) ? 1 : ((main.width % 2 == 0 && main.height % 2 == 0) ? 2 : 1);
                pendingIoTasks.incrementAndGet();
                try {
                    net.minecraft.client.Screenshot.takeScreenshot(main, scale, nativeImage -> {
                        submitIoTask(() -> {
                            try {
                                nativeImage.writeToFile(burstDir.resolve("f" + capturedIdx + "_final_screen.png"));
                            } catch (IOException e) {
                                Logger.error("[Voxy/Diag] Failed saving final screen f" + capturedIdx, e);
                            } finally {
                                nativeImage.close();
                            }
                        });
                        pendingIoTasks.decrementAndGet();
                    });
                } catch (Throwable t) {
                    pendingIoTasks.decrementAndGet();
                }
            }

            burstIndex++;
            burstCapturedThisFrame = false;
        }

        if (burstIndex >= BURST_FRAME_COUNT || burstFramesElapsed > 90) {
            cooldownRemaining = COOLDOWN_FRAMES;
            stage = Stage.COOLDOWN_2;
        }
    }

    private static void tickCooldown2() {
        if (pendingIoTasks.get() > 0) {
            return;
        }
        if (--cooldownRemaining > 0) {
            return;
        }
        chat("[Voxy Diag] [2/3] Burst de " + burstIndex + " frames salvo.");
        stage = Stage.STAGE3_RENDERDOC_ARM;
    }

    private static void tickStage3RenderDocWait() {
        if (--renderdocWaitRemaining > 0) {
            return;
        }
        int capturesAfter = RenderDocBridge.isAvailable() ? RenderDocBridge.getNumCaptures() : 0;
        boolean rdcSaved = renderdocTriggered && capturesAfter > renderdocCapturesBefore;

        writeSummary(rdcSaved, capturesAfter);
        shutdownExecutor();

        chat("[Voxy Diag] Captura 3-em-1 concluida! Pasta: voxy_diag/" + sessionDir.getFileName());
        Logger.info("[Voxy/Diag] Session complete: " + sessionDir
                + " (videoOk=" + ffmpegOk + ", burstFrames=" + burstIndex + ", renderdocSaved=" + rdcSaved + ")");
        stage = Stage.IDLE;
    }

    private static void writeSummary(boolean rdcSaved, int totalRdcCaptures) {
        StringBuilder sb = new StringBuilder();
        sb.append("session_dir=").append(sessionDir.toAbsolutePath()).append("\n");
        sb.append("backend=").append(backendName).append("\n");
        sb.append("shaderpack=").append(shaderPackName).append("\n");
        sb.append("stage1_video_ok=").append(ffmpegOk).append("\n");
        sb.append("stage1_video_frames=").append(videoFramesQueued).append("\n");
        sb.append("stage1_video_error=").append(ffmpegError != null ? ffmpegError : "none").append("\n");
        sb.append("stage2_burst_frames=").append(burstIndex).append("\n");
        sb.append("stage3_renderdoc_available=").append(RenderDocBridge.isAvailable()).append("\n");
        sb.append("stage3_renderdoc_triggered=").append(renderdocTriggered).append("\n");
        sb.append("stage3_renderdoc_saved=").append(rdcSaved).append("\n");
        sb.append("stage3_renderdoc_total_captures=").append(totalRdcCaptures).append("\n");
        try {
            Files.writeString(sessionDir.resolve("summary.txt"), sb.toString(), StandardCharsets.UTF_8);
        } catch (IOException ignored) {
        }
    }

    private static void abortSession(String reason) {
        Logger.warn("[Voxy/Diag] Aborting capture session: " + reason);
        if (videoQueue != null) {
            videoQueue.clear();
            videoQueue.offer(POISON_PILL);
        }
        if (videoCsv != null) {
            try {
                videoCsv.close();
            } catch (IOException ignored) {
            }
            videoCsv = null;
        }
        shutdownExecutor();
        stage = Stage.IDLE;
        chat("[Voxy Diag] " + reason);
    }

    private static void shutdownExecutor() {
        ExecutorService exec = ioExecutor;
        ioExecutor = null;
        if (exec != null) {
            exec.shutdown();
            try {
                exec.awaitTermination(5, TimeUnit.SECONDS);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private static String detectShaderPackName() {
        try {
            if (IrisUtil.IRIS_INSTALLED && IrisUtil.irisShaderPackEnabled()) {
                return Iris.getIrisConfig().getShaderPackName().orElse("enabled");
            }
        } catch (Throwable ignored) {
        }
        return "none";
    }

    private static void chat(String msg) {
        Logger.info(msg);
        Minecraft mc = Minecraft.getInstance();
        if (mc != null && mc.gui != null) {
            mc.gui.chatListener().handleSystemMessage(Component.literal(msg), false);
        }
    }
}

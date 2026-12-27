package me.cortex.voxy.client.core.diag;

import me.cortex.voxy.common.Logger;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.JNI;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.system.linux.DynamicLinkLoader;

import java.nio.ByteBuffer;
import java.nio.file.Path;

/**
 * Optional Linux in-application RenderDoc bridge using RenderDoc API 1.1.2 (supported by RenderDoc 1.1.2 - 1.47+).
 * Does nothing if librenderdoc.so is not loaded in the process.
 */
public final class RenderDocBridge {
    private static final int E_RENDERDOC_API_VERSION_1_1_2 = 10102;
    private static final int RTLD_NOW = 0x00002;
    private static final int RTLD_NOLOAD = 0x00004;

    // 64-bit function pointer byte offsets in RENDERDOC_API_1_1_2 (identical up to 1.7.0)
    private static final long OFF_SET_CAPTURE_FILE_PATH_TEMPLATE = 11L * 8L;
    private static final long OFF_GET_NUM_CAPTURES = 13L * 8L;
    private static final long OFF_TRIGGER_CAPTURE = 15L * 8L;

    private static boolean initialized = false;
    private static long apiStructPtr = 0L;
    private static long fnSetCaptureFilePathTemplate = 0L;
    private static long fnGetNumCaptures = 0L;
    private static long fnTriggerCapture = 0L;

    private RenderDocBridge() {
    }

    private static synchronized void ensureInitialized() {
        if (initialized) {
            return;
        }
        initialized = true;
        try {
            long handle = DynamicLinkLoader.dlopen("librenderdoc.so", RTLD_NOW | RTLD_NOLOAD);
            if (handle == 0L) {
                handle = DynamicLinkLoader.dlopen("librenderdoc.so.1", RTLD_NOW | RTLD_NOLOAD);
            }
            if (handle == 0L) {
                handle = DynamicLinkLoader.dlopen((ByteBuffer) null, RTLD_NOW);
            }
            if (handle == 0L) {
                return;
            }
            long getApiFn = DynamicLinkLoader.dlsym(handle, "RENDERDOC_GetAPI");
            if (getApiFn == 0L) {
                return;
            }
            try (MemoryStack stack = MemoryStack.stackPush()) {
                PointerBuffer outApi = stack.callocPointer(1);
                int ok = JNI.invokePI(E_RENDERDOC_API_VERSION_1_1_2, MemoryUtil.memAddress(outApi), getApiFn);
                if (ok == 1 && outApi.get(0) != 0L) {
                    apiStructPtr = outApi.get(0);
                    fnSetCaptureFilePathTemplate = MemoryUtil.memGetAddress(apiStructPtr + OFF_SET_CAPTURE_FILE_PATH_TEMPLATE);
                    fnGetNumCaptures = MemoryUtil.memGetAddress(apiStructPtr + OFF_GET_NUM_CAPTURES);
                    fnTriggerCapture = MemoryUtil.memGetAddress(apiStructPtr + OFF_TRIGGER_CAPTURE);
                    Logger.info("[Voxy/Diag] RenderDoc in-app API attached successfully.");
                }
            }
        } catch (Throwable t) {
            Logger.warn("[Voxy/Diag] RenderDoc probe failed: " + t.getMessage());
            apiStructPtr = 0L;
        }
    }

    public static boolean isAvailable() {
        ensureInitialized();
        return apiStructPtr != 0L && fnTriggerCapture != 0L;
    }

    public static int getNumCaptures() {
        ensureInitialized();
        if (fnGetNumCaptures == 0L) {
            return 0;
        }
        return JNI.invokeI(fnGetNumCaptures);
    }

    public static boolean triggerCapture(Path templatePrefix) {
        ensureInitialized();
        if (apiStructPtr == 0L || fnTriggerCapture == 0L) {
            return false;
        }
        if (fnSetCaptureFilePathTemplate != 0L && templatePrefix != null) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                ByteBuffer utf8 = stack.UTF8(templatePrefix.toAbsolutePath().toString());
                JNI.invokePV(MemoryUtil.memAddress(utf8), fnSetCaptureFilePathTemplate);
            }
        }
        JNI.invokeV(fnTriggerCapture);
        return true;
    }
}

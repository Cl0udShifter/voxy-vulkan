package me.cortex.voxy.client.core;

import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.backend.api.GpuDeviceBackend;
import com.mojang.renderpearl.backend.opengl.GlDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import com.mojang.renderpearl.frontend.FrontendGpuDevice;
import me.cortex.voxy.client.mixin.minecraft.GpuDeviceAccessor;
import org.jetbrains.annotations.Nullable;

public enum GraphicsBackend {
    UNKNOWN,
    OPENGL,
    VULKAN;

    private static volatile GraphicsBackend active = UNKNOWN;
    private static volatile @Nullable GpuDeviceBackend activeBackend;

    public static GraphicsBackend detect(@Nullable GpuDevice device) {
        if (device instanceof FrontendGpuDevice frontend) {
            GpuDeviceBackend backend = ((GpuDeviceAccessor) frontend).voxy$getBackend();
            activeBackend = backend;
            if (backend instanceof GlDevice) {
                active = OPENGL;
            } else if (backend instanceof VulkanDevice) {
                active = VULKAN;
            } else {
                active = UNKNOWN;
            }
        } else {
            activeBackend = null;
            active = UNKNOWN;
        }
        return active;
    }

    public static GraphicsBackend current() {
        return active;
    }

    public static @Nullable GpuDeviceBackend backend() {
        return activeBackend;
    }

    public static boolean isOpenGL() {
        return active == OPENGL;
    }

    public static boolean isVulkan() {
        return active == VULKAN;
    }
}

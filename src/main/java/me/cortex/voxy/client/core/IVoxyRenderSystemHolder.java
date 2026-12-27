package me.cortex.voxy.client.core;

import me.cortex.voxy.client.core.vk.render.VkVoxyRenderSystem;
import net.minecraft.client.Minecraft;
import net.minecraft.world.level.Level;
import org.jetbrains.annotations.Nullable;

public interface IVoxyRenderSystemHolder {
    VoxyRenderSystem voxy$getRenderSystem();
    default @Nullable VkVoxyRenderSystem voxy$getVulkanRenderSystem() {
        return null;
    }
    void voxy$shutdownRenderer();
    void voxy$createRenderer();
    //void voxy$reloadRenderer();
    void voxy$setWorld(Level level);

    static VoxyRenderSystem getNullable() {
        var lr = getNullableHolder();
        if (lr == null) return null;
        return lr.voxy$getRenderSystem();
    }

    static @Nullable VkVoxyRenderSystem getNullableVulkan() {
        var lr = getNullableHolder();
        if (lr == null) return null;
        return lr.voxy$getVulkanRenderSystem();
    }

    static IVoxyRenderSystemHolder getNullableHolder() {
        return  (IVoxyRenderSystemHolder)Minecraft.getInstance().levelRenderer;
    }
}

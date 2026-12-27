package me.cortex.voxy.client.mixin.minecraft.vulkan;

import com.mojang.renderpearl.backend.vulkan.VulkanDevice;
import me.cortex.voxy.client.core.vk.VkContext;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(value = VulkanDevice.class, remap = false)
public class MixinVulkanDevice {
    @Inject(method = "close", at = @At("HEAD"))
    private void voxy$shutdownVkContext(CallbackInfo ci) {
        VkContext.shutdownIfInitialized();
    }
}

package me.cortex.voxy.client.mixin.minecraft.session;

import com.llamalad7.mixinextras.injector.wrapoperation.Operation;
import com.llamalad7.mixinextras.injector.wrapoperation.WrapOperation;
import com.mojang.renderpearl.api.device.BackendCreationException;
import com.mojang.renderpearl.api.device.GpuBackend;
import com.mojang.renderpearl.api.device.GpuDebugOptions;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.backend.vulkan.VulkanBackend;
import me.cortex.voxy.client.ClientSessionEvents;
import me.cortex.voxy.common.Logger;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Minecraft.class)
public class MixinMinecraft {
    @WrapOperation(method = "<init>", at = @At(value = "INVOKE", target = "Lcom/mojang/renderpearl/api/device/GpuBackend;createDevice(Ljava/lang/String;ILcom/mojang/renderpearl/api/device/GpuDebugOptions;)Lcom/mojang/renderpearl/api/device/GpuDevice;"))
    private static GpuDevice voxy$enableVulkanValidationFlag(GpuBackend instance, String appName, int version, GpuDebugOptions debugOptions, Operation<GpuDevice> original) throws BackendCreationException {
        if (instance instanceof VulkanBackend && Boolean.getBoolean("voxy.vkValidation")) {
            Logger.info("[Voxy/Vulkan] Enabling RenderPearl Vulkan validation layers via -Dvoxy.vkValidation=true");
            debugOptions = new GpuDebugOptions(
                    Math.max(debugOptions.logLevel(), 3),
                    true,
                    true,
                    true,
                    debugOptions.shaderDebug(),
                    debugOptions.strictValidation()
            );
        }
        return original.call(instance, appName, version, debugOptions);
    }

    @Inject(method = "disconnect(Lnet/minecraft/client/gui/screens/Screen;ZZ)V", at = @At("TAIL"))
    private void voxy$injectWorldClose(CallbackInfo ci) {
        if (ClientSessionEvents.inSession) {
            ClientSessionEvents.sessionEnd();
        }
    }
}

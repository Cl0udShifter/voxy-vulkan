package me.cortex.voxy.client.mixin.minecraft.vulkan;

import com.mojang.renderpearl.backend.vulkan.VulkanFeatureSets;
import com.mojang.renderpearl.backend.vulkan.init.FeatureSet;
import me.cortex.voxy.client.core.vk.VulkanFeatureRegistry;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.Set;

@Mixin(value = VulkanFeatureSets.class, remap = false)
public class MixinVulkanFeatureSets {
    @Inject(method = "optionalFeatureSets", at = @At("RETURN"))
    private static void voxy$addOptionalVulkanFeatures(CallbackInfoReturnable<Set<FeatureSet>> cir) {
        Set<FeatureSet> features = cir.getReturnValue();
        features.add(VulkanFeatureRegistry.VOXY_DRAW_INDIRECT_COUNT);
        features.add(VulkanFeatureRegistry.VOXY_SHADER_INT64);
        features.add(VulkanFeatureRegistry.VOXY_FRAGMENT_STORES_AND_ATOMICS);
    }
}

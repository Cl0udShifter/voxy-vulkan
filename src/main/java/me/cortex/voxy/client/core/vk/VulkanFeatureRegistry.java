package me.cortex.voxy.client.core.vk;

import com.mojang.renderpearl.backend.vulkan.VulkanFeatureSets;
import com.mojang.renderpearl.backend.vulkan.init.FeatureSet;
import com.mojang.renderpearl.backend.vulkan.init.VulkanFeature;

import java.util.Set;

public final class VulkanFeatureRegistry {
    public static final FeatureSet VOXY_DRAW_INDIRECT_COUNT = new FeatureSet(
            "Voxy DrawIndirectCount",
            Set.of(),
            Set.of(new VulkanFeature(VulkanFeatureSets.VK12_FEATURES_STRUCT, "drawIndirectCount"))
    );

    public static final FeatureSet VOXY_SHADER_INT64 = new FeatureSet(
            "Voxy ShaderInt64",
            Set.of(),
            Set.of(new VulkanFeature(VulkanFeatureSets.VK10_FEATURES_STRUCT, "shaderInt64"))
    );

    public static final FeatureSet VOXY_FRAGMENT_STORES_AND_ATOMICS = new FeatureSet(
            "Voxy FragmentStoresAndAtomics",
            Set.of(),
            Set.of(new VulkanFeature(VulkanFeatureSets.VK10_FEATURES_STRUCT, "fragmentStoresAndAtomics"))
    );

    private VulkanFeatureRegistry() {
    }
}

package me.cortex.voxy.client.mixin.minecraft.vulkan;

import com.mojang.renderpearl.backend.vulkan.VulkanCommandEncoder;
import com.mojang.renderpearl.backend.vulkan.VulkanRenderPass;
import org.jetbrains.annotations.Nullable;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;
import org.spongepowered.asm.mixin.gen.Invoker;

@Mixin(value = VulkanCommandEncoder.class, remap = false)
public interface VulkanCommandEncoderAccessor {
    @Invoker("commandBuffer")
    VkCommandBuffer voxy$commandBuffer();

    @Accessor("currentSubmitIndex")
    long voxy$getCurrentSubmitIndex();

    @Accessor("completedSubmitIndex")
    long voxy$getCompletedSubmitIndex();

    @Accessor("currentRenderPass")
    @Nullable VulkanRenderPass voxy$getCurrentRenderPass();
}

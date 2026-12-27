package me.cortex.voxy.client.core.vk;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRSynchronization2;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier2;
import org.lwjgl.vulkan.VkMemoryBarrier2;

public final class VkSync {
    private VkSync() {
    }

    public static void memoryBarrier(
            VkCommandBuffer cmd,
            long srcStage, long srcAccess,
            long dstStage, long dstAccess
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkMemoryBarrier2.Buffer barrier = VkMemoryBarrier2.calloc(1, stack);
            barrier.get(0)
                    .sType(KHRSynchronization2.VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(srcStage)
                    .srcAccessMask(srcAccess)
                    .dstStageMask(dstStage)
                    .dstAccessMask(dstAccess);

            VkDependencyInfo dep = VkDependencyInfo.calloc(stack)
                    .sType(KHRSynchronization2.VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pMemoryBarriers(barrier);

            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cmd, dep);
        }
    }

    public static void bufferBarrier(
            VkCommandBuffer cmd,
            long vkBuffer, long offset, long size,
            long srcStage, long srcAccess,
            long dstStage, long dstAccess
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferMemoryBarrier2.Buffer barrier = VkBufferMemoryBarrier2.calloc(1, stack);
            barrier.get(0)
                    .sType(KHRSynchronization2.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(srcStage)
                    .srcAccessMask(srcAccess)
                    .dstStageMask(dstStage)
                    .dstAccessMask(dstAccess)
                    .srcQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                    .buffer(vkBuffer)
                    .offset(offset)
                    .size(size);

            VkDependencyInfo dep = VkDependencyInfo.calloc(stack)
                    .sType(KHRSynchronization2.VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pBufferMemoryBarriers(barrier);

            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cmd, dep);
        }
    }

    public static void imageBarrier(
            VkCommandBuffer cmd,
            long vkImage, int aspectMask,
            int baseMip, int levelCount,
            int baseLayer, int layerCount,
            int oldLayout, int newLayout,
            long srcStage, long srcAccess,
            long dstStage, long dstAccess
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageMemoryBarrier2.Buffer barrier = VkImageMemoryBarrier2.calloc(1, stack);
            barrier.get(0)
                    .sType(KHRSynchronization2.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2_KHR)
                    .srcStageMask(srcStage)
                    .srcAccessMask(srcAccess)
                    .dstStageMask(dstStage)
                    .dstAccessMask(dstAccess)
                    .oldLayout(oldLayout)
                    .newLayout(newLayout)
                    .srcQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK10.VK_QUEUE_FAMILY_IGNORED)
                    .image(vkImage);
            barrier.get(0).subresourceRange()
                    .aspectMask(aspectMask)
                    .baseMipLevel(baseMip)
                    .levelCount(levelCount)
                    .baseArrayLayer(baseLayer)
                    .layerCount(layerCount);

            VkDependencyInfo dep = VkDependencyInfo.calloc(stack)
                    .sType(KHRSynchronization2.VK_STRUCTURE_TYPE_DEPENDENCY_INFO_KHR)
                    .pImageMemoryBarriers(barrier);

            KHRSynchronization2.vkCmdPipelineBarrier2KHR(cmd, dep);
        }
    }

    public static void transferWriteToComputeRead(VkCommandBuffer cmd) {
        memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR | KHRSynchronization2.VK_PIPELINE_STAGE_2_CLEAR_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_UNIFORM_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR
        );
    }

    public static void computeWriteToComputeReadWrite(VkCommandBuffer cmd) {
        memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR | KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR
        );
    }

    public static void computeWriteToTransferRead(VkCommandBuffer cmd) {
        memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_READ_BIT_KHR
        );
    }

    public static void transferWriteToHostRead(VkCommandBuffer cmd) {
        memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COPY_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_HOST_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_HOST_READ_BIT_KHR
        );
    }

    public static void computeWriteToIndirectAndGraphicsRead(VkCommandBuffer cmd) {
        memoryBarrier(
                cmd,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                KHRSynchronization2.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                        | KHRSynchronization2.VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR,
                KHRSynchronization2.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT_KHR
                        | KHRSynchronization2.VK_ACCESS_2_SHADER_READ_BIT_KHR
        );
    }
}

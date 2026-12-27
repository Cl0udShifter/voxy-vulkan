package me.cortex.voxy.client.core.vk;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VK11;
import org.lwjgl.vulkan.VkDescriptorPoolCreateInfo;
import org.lwjgl.vulkan.VkDescriptorPoolSize;
import org.lwjgl.vulkan.VkDescriptorSetAllocateInfo;

import java.nio.LongBuffer;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * Per-submit transient descriptor allocator supporting SSBOs, UBOs, storage images, and samplers.
 * Pools are never reset until the GPU submit that used them has completed.
 */
public final class VkDescriptorAllocator implements AutoCloseable {
    private static final int MAX_SETS_PER_POOL = 512;

    private record InFlightPool(long pool, long submitIndex) {
    }

    private final VkContext ctx;
    private final Deque<Long> freePools = new ArrayDeque<>();
    private final Deque<InFlightPool> inFlightPools = new ArrayDeque<>();
    private final List<Long> allPools = new ArrayList<>();

    private long activePool = VK10.VK_NULL_HANDLE;
    private long activeSubmitIndex = -1L;
    private boolean closed;

    public VkDescriptorAllocator(VkContext ctx) {
        this.ctx = ctx;
    }

    public void reclaimCompleted() {
        long completed = this.ctx.completedSubmitIndex();
        while (!this.inFlightPools.isEmpty() && this.inFlightPools.peekFirst().submitIndex <= completed) {
            InFlightPool done = this.inFlightPools.removeFirst();
            VkContext.checkVk(VK10.vkResetDescriptorPool(this.ctx.device(), done.pool, 0), "vkResetDescriptorPool");
            this.freePools.addLast(done.pool);
        }
    }

    public long allocate(long descriptorSetLayout) {
        if (this.closed) {
            throw new IllegalStateException("VkDescriptorAllocator already closed");
        }

        long currentSubmit = this.ctx.currentSubmitIndex();
        if (this.activePool != VK10.VK_NULL_HANDLE && this.activeSubmitIndex != currentSubmit) {
            this.inFlightPools.addLast(new InFlightPool(this.activePool, this.activeSubmitIndex));
            this.activePool = VK10.VK_NULL_HANDLE;
        }

        this.reclaimCompleted();

        if (this.activePool == VK10.VK_NULL_HANDLE) {
            this.activePool = acquirePool();
            this.activeSubmitIndex = currentSubmit;
        }

        long set = tryAllocate(this.activePool, descriptorSetLayout);
        if (set == VK10.VK_NULL_HANDLE) {
            // Current pool full: retire it for this submit and grab a fresh pool
            this.inFlightPools.addLast(new InFlightPool(this.activePool, this.activeSubmitIndex));
            this.activePool = acquirePool();
            this.activeSubmitIndex = currentSubmit;
            set = tryAllocate(this.activePool, descriptorSetLayout);
            if (set == VK10.VK_NULL_HANDLE) {
                throw new IllegalStateException("[Voxy/Vulkan] Failed to allocate descriptor set even from fresh pool");
            }
        }
        return set;
    }

    private long tryAllocate(long pool, long layout) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorSetAllocateInfo allocInfo = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
                    .descriptorPool(pool)
                    .pSetLayouts(stack.longs(layout));

            LongBuffer pSet = stack.mallocLong(1);
            int res = VK10.vkAllocateDescriptorSets(this.ctx.device(), allocInfo, pSet);
            if (res == VK10.VK_SUCCESS) {
                return pSet.get(0);
            }
            if (res == VK11.VK_ERROR_OUT_OF_POOL_MEMORY || res == VK10.VK_ERROR_FRAGMENTED_POOL) {
                return VK10.VK_NULL_HANDLE;
            }
            VkContext.checkVk(res, "vkAllocateDescriptorSets");
            return VK10.VK_NULL_HANDLE;
        }
    }

    private long acquirePool() {
        if (!this.freePools.isEmpty()) {
            return this.freePools.removeFirst();
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorPoolSize.Buffer sizes = VkDescriptorPoolSize.calloc(6, stack);
            sizes.get(0).type(VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(2048);
            sizes.get(1).type(VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(1024);
            sizes.get(2).type(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(1024);
            sizes.get(3).type(VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(512);
            sizes.get(4).type(VK10.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).descriptorCount(512);
            sizes.get(5).type(VK10.VK_DESCRIPTOR_TYPE_SAMPLER).descriptorCount(256);

            VkDescriptorPoolCreateInfo info = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO)
                    .maxSets(MAX_SETS_PER_POOL)
                    .pPoolSizes(sizes);

            LongBuffer pPool = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateDescriptorPool(this.ctx.device(), info, null, pPool), "vkCreateDescriptorPool");
            long handle = pPool.get(0);
            this.allPools.add(handle);
            return handle;
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        for (long pool : this.allPools) {
            VK10.vkDestroyDescriptorPool(this.ctx.device(), pool, null);
        }
        this.allPools.clear();
        this.freePools.clear();
        this.inFlightPools.clear();
        this.activePool = VK10.VK_NULL_HANDLE;
    }
}

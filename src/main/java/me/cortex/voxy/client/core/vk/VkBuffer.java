package me.cortex.voxy.client.core.vk;

import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.util.vma.Vma;
import org.lwjgl.util.vma.VmaAllocationCreateInfo;
import org.lwjgl.util.vma.VmaAllocationInfo;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.IntBuffer;
import java.nio.LongBuffer;

public final class VkBuffer implements AutoCloseable {
    private final VkContext ctx;
    private final long buffer;
    private final long allocation;
    private final long size;
    private final long mappedAddress;
    private final boolean hostCoherent;
    private boolean closed;

    private VkBuffer(VkContext ctx, long size, int usageFlags, int vmaUsage, int vmaFlags, int requiredMemoryFlags, boolean map) {
        if (size <= 0) {
            throw new IllegalArgumentException("VkBuffer size must be > 0, got " + size);
        }
        this.ctx = ctx;
        this.size = size;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(size)
                    .usage(usageFlags)
                    .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE);

            VmaAllocationCreateInfo allocCreate = VmaAllocationCreateInfo.calloc(stack)
                    .usage(vmaUsage)
                    .flags(vmaFlags)
                    .requiredFlags(requiredMemoryFlags);

            LongBuffer pBuf = stack.mallocLong(1);
            PointerBuffer pAlloc = stack.mallocPointer(1);
            VmaAllocationInfo allocInfo = VmaAllocationInfo.calloc(stack);

            VkContext.checkVk(
                    Vma.vmaCreateBuffer(ctx.vma(), bufInfo, allocCreate, pBuf, pAlloc, allocInfo),
                    "vmaCreateBuffer(size=" + size + ")"
            );

            this.buffer = pBuf.get(0);
            this.allocation = pAlloc.get(0);

            IntBuffer pMemFlags = stack.mallocInt(1);
            Vma.vmaGetAllocationMemoryProperties(ctx.vma(), this.allocation, pMemFlags);
            this.hostCoherent = (pMemFlags.get(0) & VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

            if (map) {
                long ptr = allocInfo.pMappedData();
                if (ptr == 0L) {
                    PointerBuffer ppData = stack.mallocPointer(1);
                    VkContext.checkVk(Vma.vmaMapMemory(ctx.vma(), this.allocation, ppData), "vmaMapMemory");
                    ptr = ppData.get(0);
                }
                this.mappedAddress = ptr;
            } else {
                this.mappedAddress = 0L;
            }
        }
    }

    public static VkBuffer createDeviceLocal(VkContext ctx, long size, int usageFlags) {
        return new VkBuffer(
                ctx,
                size,
                usageFlags | VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK10.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Vma.VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                0,
                0,
                false
        );
    }

    public static VkBuffer createHostUpload(VkContext ctx, long size, int usageFlags) {
        return new VkBuffer(
                ctx,
                size,
                usageFlags | VK10.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                Vma.VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                Vma.VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | Vma.VMA_ALLOCATION_CREATE_MAPPED_BIT,
                VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                true
        );
    }

    public static VkBuffer createHostReadback(VkContext ctx, long size, int usageFlags) {
        return new VkBuffer(
                ctx,
                size,
                usageFlags | VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                Vma.VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                Vma.VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | Vma.VMA_ALLOCATION_CREATE_MAPPED_BIT,
                VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                true
        );
    }

    public long handle() {
        if (this.closed) {
            throw new IllegalStateException("VkBuffer already closed");
        }
        return this.buffer;
    }

    public long size() {
        return this.size;
    }

    public long mappedAddress() {
        if (this.closed) {
            throw new IllegalStateException("VkBuffer already closed");
        }
        if (this.mappedAddress == 0L) {
            throw new IllegalStateException("VkBuffer is not host-mapped");
        }
        return this.mappedAddress;
    }

    public boolean isHostCoherent() {
        return this.hostCoherent;
    }

    public void flush(long offset, long length) {
        if (!this.hostCoherent) {
            Vma.vmaFlushAllocation(this.ctx.vma(), this.allocation, offset, length);
        }
    }

    public void invalidate(long offset, long length) {
        if (!this.hostCoherent) {
            Vma.vmaInvalidateAllocation(this.ctx.vma(), this.allocation, offset, length);
        }
    }

    public void cmdFill(VkCommandBuffer cmd, long offset, long length, int value) {
        VK10.vkCmdFillBuffer(cmd, this.handle(), offset, length, value);
    }

    public void cmdZero(VkCommandBuffer cmd) {
        VK10.vkCmdFillBuffer(cmd, this.handle(), 0L, VK10.VK_WHOLE_SIZE, 0);
    }

    public void cmdCopyFrom(VkCommandBuffer cmd, VkBuffer src, long srcOffset, long dstOffset, long length) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCopy.Buffer region = VkBufferCopy.calloc(1, stack);
            region.get(0)
                    .srcOffset(srcOffset)
                    .dstOffset(dstOffset)
                    .size(length);
            VK10.vkCmdCopyBuffer(cmd, src.handle(), this.handle(), region);
        }
    }

    @Override
    public void close() {
        if (this.closed) {
            return;
        }
        this.closed = true;
        long vma = this.ctx.vma();
        long buf = this.buffer;
        long alloc = this.allocation;
        this.ctx.deferDestroy(() -> Vma.vmaDestroyBuffer(vma, buf, alloc));
    }
}

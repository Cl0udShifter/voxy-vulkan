package me.cortex.voxy.client.core.vk;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * Host-visible persistent-mapped staging ring buffer for CPU -> GPU buffer uploads.
 */
public final class VkUploadStream implements AutoCloseable {
    private static final long ALIGNMENT = 16L;

    private record PendingCopy(VkBuffer target, long srcOffset, long dstOffset, long size) {
    }

    private record InFlightRange(long endOffset, long submitIndex) {
    }

    private final VkContext ctx;
    private final VkBuffer staging;
    private final long capacity;

    private long writePos = 0L;
    private long readPos = 0L;
    private boolean full = false;

    private final List<PendingCopy> pendingCopies = new ArrayList<>();
    private final Deque<InFlightRange> inFlight = new ArrayDeque<>();
    private boolean closed;

    public VkUploadStream(VkContext ctx, long capacity) {
        this.ctx = ctx;
        this.capacity = alignUp(capacity);
        this.staging = VkBuffer.createHostUpload(ctx, this.capacity, 0);
    }

    public long upload(VkBuffer target, long dstOffset, long size) {
        if (this.closed) {
            throw new IllegalStateException("VkUploadStream already closed");
        }
        if (size <= 0) {
            throw new IllegalArgumentException("Upload size must be > 0");
        }
        if (size > this.capacity) {
            throw new IllegalArgumentException("Upload size " + size + " exceeds staging capacity " + this.capacity);
        }

        long alignedSize = alignUp(size);
        long offset = reserve(alignedSize);
        this.pendingCopies.add(new PendingCopy(target, offset, dstOffset, size));
        return this.staging.mappedAddress() + offset;
    }

    private long reserve(long alignedSize) {
        this.tick();

        if (!this.full) {
            if (this.writePos >= this.readPos) {
                if (this.capacity - this.writePos >= alignedSize) {
                    long offset = this.writePos;
                    this.writePos = (this.writePos + alignedSize) % this.capacity;
                    if (this.writePos == this.readPos) {
                        this.full = true;
                    }
                    return offset;
                }
                if (this.readPos >= alignedSize) {
                    this.writePos = alignedSize % this.capacity;
                    if (this.writePos == this.readPos) {
                        this.full = true;
                    }
                    return 0L;
                }
            } else {
                if (this.readPos - this.writePos >= alignedSize) {
                    long offset = this.writePos;
                    this.writePos += alignedSize;
                    if (this.writePos == this.readPos) {
                        this.full = true;
                    }
                    return offset;
                }
            }
        }

        // Ring is full: flush pending copies, submit and wait for GPU to catch up
        if (!this.pendingCopies.isEmpty()) {
            this.commit(this.ctx.commandBuffer(), false);
        }
        this.ctx.submitAndWait();
        this.tick();

        if (this.inFlight.isEmpty()) {
            this.writePos = 0L;
            this.readPos = 0L;
            this.full = false;
        }
        return reserveAfterWait(alignedSize);
    }

    private long reserveAfterWait(long alignedSize) {
        if (this.capacity - this.writePos >= alignedSize) {
            long offset = this.writePos;
            this.writePos = (this.writePos + alignedSize) % this.capacity;
            if (this.writePos == this.readPos) {
                this.full = true;
            }
            return offset;
        }
        throw new IllegalStateException("[Voxy/Vulkan] Upload staging ring exhausted after GPU wait");
    }

    public boolean hasPending() {
        return !this.pendingCopies.isEmpty();
    }

    public void commit(VkCommandBuffer cmd, boolean insertComputeBarrier) {
        if (this.pendingCopies.isEmpty()) {
            return;
        }

        this.staging.flush(0L, VK10.VK_WHOLE_SIZE);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCopy.Buffer region = VkBufferCopy.calloc(1, stack);
            for (PendingCopy copy : this.pendingCopies) {
                region.get(0)
                        .srcOffset(copy.srcOffset)
                        .dstOffset(copy.dstOffset)
                        .size(copy.size);
                VK10.vkCmdCopyBuffer(cmd, this.staging.handle(), copy.target.handle(), region);
            }
        }

        this.pendingCopies.clear();
        this.inFlight.addLast(new InFlightRange(this.writePos, this.ctx.currentSubmitIndex()));

        if (insertComputeBarrier) {
            VkSync.transferWriteToComputeRead(cmd);
        }
    }

    public void tick() {
        long completed = this.ctx.completedSubmitIndex();
        while (!this.inFlight.isEmpty() && this.inFlight.peekFirst().submitIndex <= completed) {
            InFlightRange done = this.inFlight.removeFirst();
            this.readPos = done.endOffset;
            this.full = false;
        }
        if (this.inFlight.isEmpty() && this.pendingCopies.isEmpty()) {
            this.writePos = 0L;
            this.readPos = 0L;
            this.full = false;
        }
    }

    private static long alignUp(long value) {
        return (value + (ALIGNMENT - 1L)) & ~(ALIGNMENT - 1L);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.pendingCopies.clear();
        this.inFlight.clear();
        this.staging.close();
    }
}

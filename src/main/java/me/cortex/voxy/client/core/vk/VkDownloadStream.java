package me.cortex.voxy.client.core.vk;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.function.LongConsumer;

/**
 * Host-visible persistent-mapped ring buffer for asynchronous GPU -> CPU readbacks.
 */
public final class VkDownloadStream implements AutoCloseable {
    private static final long ALIGNMENT = 16L;

    private record PendingReadback(long offset, long endOffset, long size, long submitIndex, LongConsumer callback) {
    }

    private final VkContext ctx;
    private final VkBuffer staging;
    private final long capacity;

    private long writePos = 0L;
    private long readPos = 0L;
    private boolean full = false;

    private final Deque<PendingReadback> pending = new ArrayDeque<>();
    private boolean closed;

    public VkDownloadStream(VkContext ctx, long capacity) {
        this.ctx = ctx;
        this.capacity = alignUp(capacity);
        this.staging = VkBuffer.createHostReadback(ctx, this.capacity, 0);
    }

    public void download(VkCommandBuffer cmd, VkBuffer src, long srcOffset, long size, LongConsumer callback) {
        if (this.closed) {
            throw new IllegalStateException("VkDownloadStream already closed");
        }
        if (size <= 0) {
            throw new IllegalArgumentException("Download size must be > 0");
        }
        if (size > this.capacity) {
            throw new IllegalArgumentException("Download size " + size + " exceeds readback capacity " + this.capacity);
        }

        long alignedSize = alignUp(size);
        long dstOffset = reserve(alignedSize);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCopy.Buffer region = VkBufferCopy.calloc(1, stack);
            region.get(0)
                    .srcOffset(srcOffset)
                    .dstOffset(dstOffset)
                    .size(size);
            VK10.vkCmdCopyBuffer(cmd, src.handle(), this.staging.handle(), region);
        }

        VkSync.transferWriteToHostRead(cmd);
        this.pending.addLast(new PendingReadback(dstOffset, this.writePos, size, this.ctx.currentSubmitIndex(), callback));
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

        this.flushAndWait();
        if (this.capacity - this.writePos >= alignedSize) {
            long offset = this.writePos;
            this.writePos = (this.writePos + alignedSize) % this.capacity;
            if (this.writePos == this.readPos) {
                this.full = true;
            }
            return offset;
        }
        throw new IllegalStateException("[Voxy/Vulkan] Download readback ring exhausted after GPU wait");
    }

    public void tick() {
        long completed = this.ctx.completedSubmitIndex();
        boolean invalidated = false;
        while (!this.pending.isEmpty() && this.pending.peekFirst().submitIndex <= completed) {
            if (!invalidated) {
                this.staging.invalidate(0L, VK10.VK_WHOLE_SIZE);
                invalidated = true;
            }
            PendingReadback item = this.pending.removeFirst();
            this.readPos = item.endOffset;
            this.full = false;
            item.callback.accept(this.staging.mappedAddress() + item.offset);
        }
        if (this.pending.isEmpty()) {
            this.writePos = 0L;
            this.readPos = 0L;
            this.full = false;
        }
    }

    public void flushAndWait() {
        if (this.pending.isEmpty()) {
            return;
        }
        this.ctx.submitAndWait();
        this.tick();
    }

    private static long alignUp(long value) {
        return (value + (ALIGNMENT - 1L)) & ~(ALIGNMENT - 1L);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        this.pending.clear();
        this.staging.close();
    }
}

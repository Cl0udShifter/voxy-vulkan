package me.cortex.voxy.client.core.vk;

import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.util.vma.Vma;
import org.lwjgl.util.vma.VmaAllocationCreateInfo;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkImageCreateInfo;
import org.lwjgl.vulkan.VkImageViewCreateInfo;

import java.nio.LongBuffer;

public final class VkImage implements AutoCloseable {
    private final VkContext ctx;
    private final long image;
    private final long allocation;
    private final long view;
    private final int format;
    private final int aspectMask;
    private final int width;
    private final int height;
    private final int mipLevels;
    private final int arrayLayers;
    private int currentLayout = VK10.VK_IMAGE_LAYOUT_UNDEFINED;
    private boolean closed;

    public VkImage(
            VkContext ctx,
            int format,
            int aspectMask,
            int width,
            int height,
            int mipLevels,
            int arrayLayers,
            int usageFlags
    ) {
        this.ctx = ctx;
        this.format = format;
        this.aspectMask = aspectMask;
        this.width = width;
        this.height = height;
        this.mipLevels = mipLevels;
        this.arrayLayers = arrayLayers;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageCreateInfo imgInfo = VkImageCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO)
                    .imageType(VK10.VK_IMAGE_TYPE_2D)
                    .format(format)
                    .mipLevels(mipLevels)
                    .arrayLayers(arrayLayers)
                    .samples(VK10.VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK10.VK_IMAGE_TILING_OPTIMAL)
                    .usage(usageFlags)
                    .sharingMode(VK10.VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK10.VK_IMAGE_LAYOUT_UNDEFINED);
            imgInfo.extent().set(width, height, 1);

            VmaAllocationCreateInfo allocInfo = VmaAllocationCreateInfo.calloc(stack)
                    .usage(Vma.VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

            LongBuffer pImg = stack.mallocLong(1);
            PointerBuffer pAlloc = stack.mallocPointer(1);
            VkContext.checkVk(
                    Vma.vmaCreateImage(ctx.vma(), imgInfo, allocInfo, pImg, pAlloc, null),
                    "vmaCreateImage(" + width + "x" + height + ", mips=" + mipLevels + ")"
            );
            this.image = pImg.get(0);
            this.allocation = pAlloc.get(0);

            this.view = createViewHandle(0, mipLevels, 0, arrayLayers);
        }
    }

    private long createViewHandle(int baseMip, int levelCount, int baseLayer, int layerCount) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            int viewType = layerCount > 1 ? VK10.VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK10.VK_IMAGE_VIEW_TYPE_2D;
            VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO)
                    .image(this.image)
                    .viewType(viewType)
                    .format(this.format);
            viewInfo.subresourceRange()
                    .aspectMask(this.aspectMask)
                    .baseMipLevel(baseMip)
                    .levelCount(levelCount)
                    .baseArrayLayer(baseLayer)
                    .layerCount(layerCount);

            LongBuffer pView = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateImageView(this.ctx.device(), viewInfo, null, pView), "vkCreateImageView");
            return pView.get(0);
        }
    }

    public long createMipView(int mipLevel) {
        return createViewHandle(mipLevel, 1, 0, this.arrayLayers);
    }

    public long image() {
        if (this.closed) throw new IllegalStateException("VkImage already closed");
        return this.image;
    }

    public long view() {
        if (this.closed) throw new IllegalStateException("VkImage already closed");
        return this.view;
    }

    public int format() {
        return this.format;
    }

    public int aspectMask() {
        return this.aspectMask;
    }

    public int width() {
        return this.width;
    }

    public int height() {
        return this.height;
    }

    public int mipLevels() {
        return this.mipLevels;
    }

    public int currentLayout() {
        return this.currentLayout;
    }

    public void setTrackedLayout(int layout) {
        this.currentLayout = layout;
    }

    public void transition(
            VkCommandBuffer cmd,
            int newLayout,
            long srcStage, long srcAccess,
            long dstStage, long dstAccess
    ) {
        VkSync.imageBarrier(
                cmd,
                this.image(),
                this.aspectMask,
                0, this.mipLevels,
                0, this.arrayLayers,
                this.currentLayout, newLayout,
                srcStage, srcAccess,
                dstStage, dstAccess
        );
        this.currentLayout = newLayout;
    }

    public void cmdCopyToBuffer(VkCommandBuffer cmd, VkBuffer dst, long dstOffset, int mipLevel) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            int mipW = Math.max(1, this.width >> mipLevel);
            int mipH = Math.max(1, this.height >> mipLevel);
            VkBufferImageCopy.Buffer region = VkBufferImageCopy.calloc(1, stack);
            region.get(0)
                    .bufferOffset(dstOffset)
                    .bufferRowLength(0)
                    .bufferImageHeight(0);
            region.get(0).imageSubresource()
                    .aspectMask(this.aspectMask)
                    .mipLevel(mipLevel)
                    .baseArrayLayer(0)
                    .layerCount(this.arrayLayers);
            region.get(0).imageOffset().set(0, 0, 0);
            region.get(0).imageExtent().set(mipW, mipH, 1);

            VK10.vkCmdCopyImageToBuffer(cmd, this.image(), this.currentLayout, dst.handle(), region);
        }
    }

    @Override
    public void close() {
        if (this.closed) {
            return;
        }
        this.closed = true;
        VkDevice dev = this.ctx.device();
        long vma = this.ctx.vma();
        long img = this.image;
        long alloc = this.allocation;
        long imgView = this.view;
        this.ctx.deferDestroy(() -> {
            VK10.vkDestroyImageView(dev, imgView, null);
            Vma.vmaDestroyImage(vma, img, alloc);
        });
    }
}

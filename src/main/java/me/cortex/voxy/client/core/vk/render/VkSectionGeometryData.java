package me.cortex.voxy.client.core.vk.render;

import me.cortex.voxy.client.core.rendering.section.geometry.BasicSectionGeometryData;
import me.cortex.voxy.client.core.rendering.section.geometry.IGeometryData;
import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.common.Logger;
import org.lwjgl.vulkan.VK10;

/**
 * Vulkan counterpart of BasicSectionGeometryData: device-local section metadata SSBO
 * and device-local quad geometry SSBO allocated via VMA.
 */
public final class VkSectionGeometryData implements IGeometryData {
    private final VkBuffer sectionMetadataBuffer;
    private final VkBuffer geometryBuffer;
    private final int maxSectionCount;
    private int currentSectionCount;

    public VkSectionGeometryData(VkContext ctx, int maxSectionCount, long geometryCapacity) {
        if ((geometryCapacity % 8L) != 0L) {
            throw new IllegalArgumentException("Geometry capacity must be multiple of 8 bytes");
        }
        this.maxSectionCount = maxSectionCount;
        long start = System.currentTimeMillis();
        Logger.info("[Voxy/Vulkan] Allocating " + (geometryCapacity / (1024L * 1024L)) + " MiB geometry SSBO + "
                + ((long) maxSectionCount * BasicSectionGeometryData.SECTION_METADATA_SIZE / (1024L * 1024L)) + " MiB metadata SSBO");
        this.sectionMetadataBuffer = VkBuffer.createDeviceLocal(
                ctx,
                (long) maxSectionCount * BasicSectionGeometryData.SECTION_METADATA_SIZE,
                VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        );
        this.geometryBuffer = VkBuffer.createDeviceLocal(
                ctx,
                geometryCapacity,
                VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
        );
        Logger.info("[Voxy/Vulkan] Allocated geometry buffers in " + (System.currentTimeMillis() - start) + "ms");
    }

    public VkBuffer getGeometryBuffer() {
        return this.geometryBuffer;
    }

    public VkBuffer getMetadataBuffer() {
        return this.sectionMetadataBuffer;
    }

    @Override
    public int getSectionCount() {
        return this.currentSectionCount;
    }

    public void setSectionCount(int count) {
        this.currentSectionCount = count;
    }

    public int getMaxSectionCount() {
        return this.maxSectionCount;
    }

    public long getGeometryCapacityBytes() {
        return this.geometryBuffer.size();
    }

    @Override
    public long getMaxCapacity() {
        return this.geometryBuffer.size();
    }

    @Override
    public void free() {
        this.sectionMetadataBuffer.close();
        this.geometryBuffer.close();
    }
}

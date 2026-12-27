package me.cortex.voxy.client.core.vk;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkDescriptorBufferInfo;
import org.lwjgl.vulkan.VkDescriptorImageInfo;
import org.lwjgl.vulkan.VkDescriptorSetLayoutBinding;
import org.lwjgl.vulkan.VkDescriptorSetLayoutCreateInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;

public final class VkComputePipeline implements AutoCloseable {
    public record BindingSpec(int binding, int descriptorType) {
    }

    private final VkContext ctx;
    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long pipeline;
    private final int pushConstantSize;
    private boolean closed;

    private VkComputePipeline(VkContext ctx, String name, String glslSource, List<BindingSpec> bindings, int pushConstantSize) {
        this.ctx = ctx;
        this.pushConstantSize = pushConstantSize;

        long shaderModule = ctx.shaderCompiler().createShaderModule(name, glslSource, VkShaderCompiler.Stage.COMPUTE);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorSetLayoutBinding.Buffer layoutBindings = VkDescriptorSetLayoutBinding.calloc(bindings.size(), stack);
            for (int i = 0; i < bindings.size(); i++) {
                BindingSpec spec = bindings.get(i);
                layoutBindings.get(i)
                        .binding(spec.binding)
                        .descriptorType(spec.descriptorType)
                        .descriptorCount(1)
                        .stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT);
            }

            VkDescriptorSetLayoutCreateInfo dslInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
                    .pBindings(layoutBindings);

            LongBuffer pDsl = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreateDescriptorSetLayout(ctx.device(), dslInfo, null, pDsl), "vkCreateDescriptorSetLayout(" + name + ")");
            this.descriptorSetLayout = pDsl.get(0);

            VkPipelineLayoutCreateInfo plInfo = VkPipelineLayoutCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO)
                    .pSetLayouts(stack.longs(this.descriptorSetLayout));

            if (pushConstantSize > 0) {
                VkPushConstantRange.Buffer pcRange = VkPushConstantRange.calloc(1, stack);
                pcRange.get(0)
                        .stageFlags(VK10.VK_SHADER_STAGE_COMPUTE_BIT)
                        .offset(0)
                        .size(pushConstantSize);
                plInfo.pPushConstantRanges(pcRange);
            }

            LongBuffer pPl = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreatePipelineLayout(ctx.device(), plInfo, null, pPl), "vkCreatePipelineLayout(" + name + ")");
            this.pipelineLayout = pPl.get(0);

            VkPipelineShaderStageCreateInfo stageInfo = VkPipelineShaderStageCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
                    .stage(VK10.VK_SHADER_STAGE_COMPUTE_BIT)
                    .module(shaderModule)
                    .pName(stack.UTF8("main"));

            VkComputePipelineCreateInfo.Buffer cpInfo = VkComputePipelineCreateInfo.calloc(1, stack);
            cpInfo.get(0)
                    .sType(VK10.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO)
                    .stage(stageInfo)
                    .layout(this.pipelineLayout);

            LongBuffer pPipe = stack.mallocLong(1);
            VkContext.checkVk(
                    VK10.vkCreateComputePipelines(ctx.device(), ctx.pipelineCache(), cpInfo, null, pPipe),
                    "vkCreateComputePipelines(" + name + ")"
            );
            this.pipeline = pPipe.get(0);
        } finally {
            VK10.vkDestroyShaderModule(ctx.device(), shaderModule, null);
        }
    }

    public static Builder builder(VkContext ctx, String name, String glslSource) {
        return new Builder(ctx, name, glslSource);
    }

    public Dispatch beginDispatch(VkCommandBuffer cmd) {
        if (this.closed) {
            throw new IllegalStateException("VkComputePipeline already closed");
        }
        return new Dispatch(this, cmd);
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        VkDevice dev = this.ctx.device();
        long pipe = this.pipeline;
        long pl = this.pipelineLayout;
        long dsl = this.descriptorSetLayout;
        this.ctx.deferDestroy(() -> {
            VK10.vkDestroyPipeline(dev, pipe, null);
            VK10.vkDestroyPipelineLayout(dev, pl, null);
            VK10.vkDestroyDescriptorSetLayout(dev, dsl, null);
        });
    }

    public static final class Builder {
        private final VkContext ctx;
        private final String name;
        private final String glslSource;
        private final List<BindingSpec> bindings = new ArrayList<>();
        private int pushConstantSize = 0;

        private Builder(VkContext ctx, String name, String glslSource) {
            this.ctx = ctx;
            this.name = name;
            this.glslSource = glslSource;
        }

        public Builder storageBuffer(int binding) {
            this.bindings.add(new BindingSpec(binding, VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
            return this;
        }

        public Builder uniformBuffer(int binding) {
            this.bindings.add(new BindingSpec(binding, VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
            return this;
        }

        public Builder combinedImageSampler(int binding) {
            this.bindings.add(new BindingSpec(binding, VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER));
            return this;
        }

        public Builder storageImage(int binding) {
            this.bindings.add(new BindingSpec(binding, VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
            return this;
        }

        public Builder pushConstants(int sizeBytes) {
            this.pushConstantSize = sizeBytes;
            return this;
        }

        public VkComputePipeline build() {
            return new VkComputePipeline(this.ctx, this.name, this.glslSource, this.bindings, this.pushConstantSize);
        }
    }

    public static final class Dispatch {
        private record BufferBind(int binding, int type, long buffer, long offset, long range) {
        }

        private record ImageBind(int binding, int type, long imageView, int layout, long sampler) {
        }

        private final VkComputePipeline owner;
        private final VkCommandBuffer cmd;
        private final List<BufferBind> bufferBinds = new ArrayList<>();
        private final List<ImageBind> imageBinds = new ArrayList<>();
        private ByteBuffer pushData;

        private Dispatch(VkComputePipeline owner, VkCommandBuffer cmd) {
            this.owner = owner;
            this.cmd = cmd;
        }

        public Dispatch storageBuffer(int binding, VkBuffer buffer) {
            return storageBuffer(binding, buffer, 0L, VK10.VK_WHOLE_SIZE);
        }

        public Dispatch storageBuffer(int binding, VkBuffer buffer, long offset, long range) {
            this.bufferBinds.add(new BufferBind(binding, VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffer.handle(), offset, range));
            return this;
        }

        public Dispatch uniformBuffer(int binding, VkBuffer buffer, long offset, long range) {
            this.bufferBinds.add(new BufferBind(binding, VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, buffer.handle(), offset, range));
            return this;
        }

        public Dispatch storageImage(int binding, long imageView, int layout) {
            this.imageBinds.add(new ImageBind(binding, VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, imageView, layout, VK10.VK_NULL_HANDLE));
            return this;
        }

        public Dispatch combinedImageSampler(int binding, long imageView, int layout, VkSampler sampler) {
            this.imageBinds.add(new ImageBind(binding, VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, imageView, layout, sampler.handle()));
            return this;
        }

        public Dispatch pushConstants(ByteBuffer data) {
            this.pushData = data;
            return this;
        }

        private void bindState() {
            long set = this.owner.ctx.descriptorAllocator().allocate(this.owner.descriptorSetLayout);
            int totalWrites = this.bufferBinds.size() + this.imageBinds.size();

            try (MemoryStack stack = MemoryStack.stackPush()) {
                if (totalWrites > 0) {
                    VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(totalWrites, stack);
                    VkDescriptorBufferInfo.Buffer bufInfos = this.bufferBinds.isEmpty() ? null : VkDescriptorBufferInfo.calloc(this.bufferBinds.size(), stack);
                    VkDescriptorImageInfo.Buffer imgInfos = this.imageBinds.isEmpty() ? null : VkDescriptorImageInfo.calloc(this.imageBinds.size(), stack);

                    int w = 0;
                    for (int i = 0; i < this.bufferBinds.size(); i++) {
                        BufferBind b = this.bufferBinds.get(i);
                        bufInfos.get(i).buffer(b.buffer).offset(b.offset).range(b.range);
                        VkDescriptorBufferInfo.Buffer slice = bufInfos.slice(i, 1);
                        writes.get(w++)
                                .sType(VK10.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                                .dstSet(set)
                                .dstBinding(b.binding)
                                .descriptorCount(1)
                                .descriptorType(b.type)
                                .pBufferInfo(slice);
                    }
                    for (int i = 0; i < this.imageBinds.size(); i++) {
                        ImageBind im = this.imageBinds.get(i);
                        imgInfos.get(i).imageView(im.imageView).imageLayout(im.layout).sampler(im.sampler);
                        VkDescriptorImageInfo.Buffer slice = imgInfos.slice(i, 1);
                        writes.get(w++)
                                .sType(VK10.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                                .dstSet(set)
                                .dstBinding(im.binding)
                                .descriptorCount(1)
                                .descriptorType(im.type)
                                .pImageInfo(slice);
                    }

                    VK10.vkUpdateDescriptorSets(this.owner.ctx.device(), writes, null);
                }

                VK10.vkCmdBindPipeline(this.cmd, VK10.VK_PIPELINE_BIND_POINT_COMPUTE, this.owner.pipeline);
                VK10.vkCmdBindDescriptorSets(
                        this.cmd,
                        VK10.VK_PIPELINE_BIND_POINT_COMPUTE,
                        this.owner.pipelineLayout,
                        0,
                        stack.longs(set),
                        null
                );

                if (this.pushData != null && this.owner.pushConstantSize > 0) {
                    VK10.vkCmdPushConstants(
                            this.cmd,
                            this.owner.pipelineLayout,
                            VK10.VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            this.pushData
                    );
                }
            }
        }

        public void dispatch(int groupCountX, int groupCountY, int groupCountZ) {
            bindState();
            VK10.vkCmdDispatch(this.cmd, groupCountX, groupCountY, groupCountZ);
        }

        public void dispatchIndirect(VkBuffer indirectBuffer, long offset) {
            bindState();
            VK10.vkCmdDispatchIndirect(this.cmd, indirectBuffer.handle(), offset);
        }
    }
}

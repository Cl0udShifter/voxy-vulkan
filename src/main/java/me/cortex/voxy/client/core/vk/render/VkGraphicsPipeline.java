package me.cortex.voxy.client.core.vk.render;

import me.cortex.voxy.client.core.vk.VkBuffer;
import me.cortex.voxy.client.core.vk.VkContext;
import me.cortex.voxy.client.core.vk.VkSampler;
import me.cortex.voxy.client.core.vk.VkShaderCompiler;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDescriptorBufferInfo;
import org.lwjgl.vulkan.VkDescriptorImageInfo;
import org.lwjgl.vulkan.VkDescriptorSetLayoutBinding;
import org.lwjgl.vulkan.VkDescriptorSetLayoutCreateInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkGraphicsPipelineCreateInfo;
import org.lwjgl.vulkan.VkPipelineColorBlendAttachmentState;
import org.lwjgl.vulkan.VkPipelineColorBlendStateCreateInfo;
import org.lwjgl.vulkan.VkPipelineDepthStencilStateCreateInfo;
import org.lwjgl.vulkan.VkPipelineDynamicStateCreateInfo;
import org.lwjgl.vulkan.VkPipelineInputAssemblyStateCreateInfo;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineMultisampleStateCreateInfo;
import org.lwjgl.vulkan.VkPipelineRasterizationStateCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPipelineVertexInputStateCreateInfo;
import org.lwjgl.vulkan.VkPipelineViewportStateCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;

/**
 * Vertex-less (SSBO-pull) Vulkan 1.2 graphics pipeline with dynamic viewport/scissor
 * and transient per-draw descriptor sets.
 */
public final class VkGraphicsPipeline implements AutoCloseable {
    public record BindingSpec(int binding, int descriptorType, int stageFlags) {
    }

    public record ColorBlendSpec(
            boolean blendEnable,
            int srcColor,
            int dstColor,
            int srcAlpha,
            int dstAlpha,
            int writeMask
    ) {
        public static final int ALL_CHANNELS = VK10.VK_COLOR_COMPONENT_R_BIT | VK10.VK_COLOR_COMPONENT_G_BIT
                | VK10.VK_COLOR_COMPONENT_B_BIT | VK10.VK_COLOR_COMPONENT_A_BIT;

        public static ColorBlendSpec disabled(boolean write) {
            return new ColorBlendSpec(false, VK10.VK_BLEND_FACTOR_ONE, VK10.VK_BLEND_FACTOR_ZERO,
                    VK10.VK_BLEND_FACTOR_ONE, VK10.VK_BLEND_FACTOR_ZERO, write ? ALL_CHANNELS : 0);
        }

        public static ColorBlendSpec alphaBlend() {
            return new ColorBlendSpec(true,
                    VK10.VK_BLEND_FACTOR_SRC_ALPHA, VK10.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    VK10.VK_BLEND_FACTOR_ONE, VK10.VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                    ALL_CHANNELS);
        }
    }

    public record StencilSpec(
            boolean enable,
            int compareOp,
            int failOp,
            int passOp,
            int depthFailOp,
            int compareMask,
            int writeMask,
            int reference
    ) {
        public static final StencilSpec OFF = new StencilSpec(
                false, VK10.VK_COMPARE_OP_ALWAYS, VK10.VK_STENCIL_OP_KEEP, VK10.VK_STENCIL_OP_KEEP,
                VK10.VK_STENCIL_OP_KEEP, 0xFF, 0xFF, 0
        );
    }

    private final VkContext ctx;
    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long pipeline;
    private final int pushConstantSize;
    private final int pushConstantStages;
    private boolean closed;

    private VkGraphicsPipeline(
            VkContext ctx,
            String name,
            String vertSource,
            String fragSource,
            long renderPass,
            List<BindingSpec> bindings,
            int pushConstantSize,
            int pushConstantStages,
            int cullMode,
            int frontFace,
            boolean depthTest,
            boolean depthWrite,
            int depthCompareOp,
            StencilSpec stencil,
            List<ColorBlendSpec> colorAttachments
    ) {
        this.ctx = ctx;
        this.pushConstantSize = pushConstantSize;
        this.pushConstantStages = pushConstantStages;

        long vertMod = ctx.shaderCompiler().createShaderModule(name + ".vert", vertSource, VkShaderCompiler.Stage.VERTEX);
        long fragMod = ctx.shaderCompiler().createShaderModule(name + ".frag", fragSource, VkShaderCompiler.Stage.FRAGMENT);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorSetLayoutBinding.Buffer layoutBindings = VkDescriptorSetLayoutBinding.calloc(bindings.size(), stack);
            for (int i = 0; i < bindings.size(); i++) {
                BindingSpec spec = bindings.get(i);
                layoutBindings.get(i)
                        .binding(spec.binding)
                        .descriptorType(spec.descriptorType)
                        .descriptorCount(1)
                        .stageFlags(spec.stageFlags);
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
                pcRange.get(0).stageFlags(pushConstantStages).offset(0).size(pushConstantSize);
                plInfo.pPushConstantRanges(pcRange);
            }
            LongBuffer pPl = stack.mallocLong(1);
            VkContext.checkVk(VK10.vkCreatePipelineLayout(ctx.device(), plInfo, null, pPl), "vkCreatePipelineLayout(" + name + ")");
            this.pipelineLayout = pPl.get(0);

            VkPipelineShaderStageCreateInfo.Buffer stages = VkPipelineShaderStageCreateInfo.calloc(2, stack);
            stages.get(0)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
                    .stage(VK10.VK_SHADER_STAGE_VERTEX_BIT)
                    .module(vertMod)
                    .pName(stack.UTF8("main"));
            stages.get(1)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
                    .stage(VK10.VK_SHADER_STAGE_FRAGMENT_BIT)
                    .module(fragMod)
                    .pName(stack.UTF8("main"));

            VkPipelineVertexInputStateCreateInfo vertexInput = VkPipelineVertexInputStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);

            VkPipelineInputAssemblyStateCreateInfo inputAssembly = VkPipelineInputAssemblyStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO)
                    .topology(VK10.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);

            VkPipelineViewportStateCreateInfo viewportState = VkPipelineViewportStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)
                    .viewportCount(1)
                    .scissorCount(1);

            VkPipelineRasterizationStateCreateInfo raster = VkPipelineRasterizationStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO)
                    .polygonMode(VK10.VK_POLYGON_MODE_FILL)
                    .cullMode(cullMode)
                    .frontFace(frontFace)
                    .lineWidth(1.0f);

            VkPipelineMultisampleStateCreateInfo multisample = VkPipelineMultisampleStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO)
                    .rasterizationSamples(VK10.VK_SAMPLE_COUNT_1_BIT);

            VkPipelineDepthStencilStateCreateInfo depthStencil = VkPipelineDepthStencilStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO)
                    .depthTestEnable(depthTest)
                    .depthWriteEnable(depthWrite)
                    .depthCompareOp(depthCompareOp)
                    .stencilTestEnable(stencil.enable());
            if (stencil.enable()) {
                depthStencil.front()
                        .failOp(stencil.failOp())
                        .passOp(stencil.passOp())
                        .depthFailOp(stencil.depthFailOp())
                        .compareOp(stencil.compareOp())
                        .compareMask(stencil.compareMask())
                        .writeMask(stencil.writeMask())
                        .reference(stencil.reference());
                depthStencil.back()
                        .failOp(stencil.failOp())
                        .passOp(stencil.passOp())
                        .depthFailOp(stencil.depthFailOp())
                        .compareOp(stencil.compareOp())
                        .compareMask(stencil.compareMask())
                        .writeMask(stencil.writeMask())
                        .reference(stencil.reference());
            }

            VkPipelineColorBlendStateCreateInfo colorBlend = VkPipelineColorBlendStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
            if (!colorAttachments.isEmpty()) {
                VkPipelineColorBlendAttachmentState.Buffer colorBlendAtt = VkPipelineColorBlendAttachmentState.calloc(colorAttachments.size(), stack);
                for (int i = 0; i < colorAttachments.size(); i++) {
                    ColorBlendSpec spec = colorAttachments.get(i);
                    colorBlendAtt.get(i)
                            .colorWriteMask(spec.writeMask())
                            .blendEnable(spec.blendEnable())
                            .srcColorBlendFactor(spec.srcColor())
                            .dstColorBlendFactor(spec.dstColor())
                            .colorBlendOp(VK10.VK_BLEND_OP_ADD)
                            .srcAlphaBlendFactor(spec.srcAlpha())
                            .dstAlphaBlendFactor(spec.dstAlpha())
                            .alphaBlendOp(VK10.VK_BLEND_OP_ADD);
                }
                colorBlend.pAttachments(colorBlendAtt);
            }

            VkPipelineDynamicStateCreateInfo dynamicState = VkPipelineDynamicStateCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO)
                    .pDynamicStates(stack.ints(VK10.VK_DYNAMIC_STATE_VIEWPORT, VK10.VK_DYNAMIC_STATE_SCISSOR));

            VkGraphicsPipelineCreateInfo.Buffer gpInfo = VkGraphicsPipelineCreateInfo.calloc(1, stack);
            gpInfo.get(0)
                    .sType(VK10.VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO)
                    .pStages(stages)
                    .pVertexInputState(vertexInput)
                    .pInputAssemblyState(inputAssembly)
                    .pViewportState(viewportState)
                    .pRasterizationState(raster)
                    .pMultisampleState(multisample)
                    .pDepthStencilState(depthStencil)
                    .pColorBlendState(colorBlend)
                    .pDynamicState(dynamicState)
                    .layout(this.pipelineLayout)
                    .renderPass(renderPass)
                    .subpass(0);

            LongBuffer pPipe = stack.mallocLong(1);
            VkContext.checkVk(
                    VK10.vkCreateGraphicsPipelines(ctx.device(), ctx.pipelineCache(), gpInfo, null, pPipe),
                    "vkCreateGraphicsPipelines(" + name + ")"
            );
            this.pipeline = pPipe.get(0);
        } finally {
            VK10.vkDestroyShaderModule(ctx.device(), vertMod, null);
            VK10.vkDestroyShaderModule(ctx.device(), fragMod, null);
        }
    }

    public static Builder builder(VkContext ctx, String name, String vertSource, String fragSource, long renderPass) {
        return new Builder(ctx, name, vertSource, fragSource, renderPass);
    }

    public Binder beginBind(VkCommandBuffer cmd) {
        if (this.closed) throw new IllegalStateException("VkGraphicsPipeline already closed");
        return new Binder(this, cmd);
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
        private final String vertSource;
        private final String fragSource;
        private final long renderPass;
        private final List<BindingSpec> bindings = new ArrayList<>();
        private int pushConstantSize = 0;
        private int pushConstantStages = VK10.VK_SHADER_STAGE_ALL_GRAPHICS;
        private int cullMode = VK10.VK_CULL_MODE_BACK_BIT;
        private int frontFace = VK10.VK_FRONT_FACE_CLOCKWISE;
        private boolean depthTest = true;
        private boolean depthWrite = true;
        private int depthCompareOp = VK10.VK_COMPARE_OP_GREATER_OR_EQUAL;
        private StencilSpec stencil = StencilSpec.OFF;
        private boolean blendEnable = false;
        private boolean colorWrite = true;
        private boolean hasColorAttachment = true;
        private List<ColorBlendSpec> customColorAttachments = null;

        private Builder(VkContext ctx, String name, String vertSource, String fragSource, long renderPass) {
            this.ctx = ctx;
            this.name = name;
            this.vertSource = vertSource;
            this.fragSource = fragSource;
            this.renderPass = renderPass;
        }

        public Builder uniformBuffer(int binding, int stages) {
            this.bindings.add(new BindingSpec(binding, VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, stages));
            return this;
        }

        public Builder storageBuffer(int binding, int stages) {
            this.bindings.add(new BindingSpec(binding, VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stages));
            return this;
        }

        public Builder combinedImageSampler(int binding, int stages) {
            this.bindings.add(new BindingSpec(binding, VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, stages));
            return this;
        }

        public Builder pushConstants(int size, int stages) {
            this.pushConstantSize = size;
            this.pushConstantStages = stages;
            return this;
        }

        public Builder cullMode(int mode) {
            this.cullMode = mode;
            return this;
        }

        public Builder frontFace(int face) {
            this.frontFace = face;
            return this;
        }

        public Builder depth(boolean test, boolean write, int compareOp) {
            this.depthTest = test;
            this.depthWrite = write;
            this.depthCompareOp = compareOp;
            return this;
        }

        public Builder stencil(StencilSpec spec) {
            this.stencil = spec;
            return this;
        }

        public Builder blend(boolean enable) {
            this.blendEnable = enable;
            return this;
        }

        public Builder colorWrite(boolean enable) {
            this.colorWrite = enable;
            return this;
        }

        public Builder colorAttachments(List<ColorBlendSpec> attachments) {
            this.customColorAttachments = attachments;
            this.hasColorAttachment = !attachments.isEmpty();
            return this;
        }

        public Builder depthOnly() {
            this.hasColorAttachment = false;
            this.colorWrite = false;
            this.blendEnable = false;
            this.customColorAttachments = List.of();
            return this;
        }

        public VkGraphicsPipeline build() {
            List<ColorBlendSpec> atts;
            if (this.customColorAttachments != null) {
                atts = this.customColorAttachments;
            } else if (!this.hasColorAttachment) {
                atts = List.of();
            } else if (this.blendEnable) {
                atts = List.of(ColorBlendSpec.alphaBlend());
            } else {
                atts = List.of(ColorBlendSpec.disabled(this.colorWrite));
            }
            return new VkGraphicsPipeline(
                    this.ctx, this.name, this.vertSource, this.fragSource, this.renderPass,
                    this.bindings, this.pushConstantSize, this.pushConstantStages,
                    this.cullMode, this.frontFace, this.depthTest, this.depthWrite, this.depthCompareOp,
                    this.stencil, atts
            );
        }
    }

    public static final class Binder {
        private record BufBind(int binding, int type, long buffer, long offset, long range) {
        }

        private record ImgBind(int binding, long view, int layout, long sampler) {
        }

        private final VkGraphicsPipeline owner;
        private final VkCommandBuffer cmd;
        private final List<BufBind> bufs = new ArrayList<>();
        private final List<ImgBind> imgs = new ArrayList<>();
        private ByteBuffer pushData;

        private Binder(VkGraphicsPipeline owner, VkCommandBuffer cmd) {
            this.owner = owner;
            this.cmd = cmd;
        }

        public Binder uniformBuffer(int binding, VkBuffer buf) {
            this.bufs.add(new BufBind(binding, VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, buf.handle(), 0L, VK10.VK_WHOLE_SIZE));
            return this;
        }

        public Binder storageBuffer(int binding, VkBuffer buf) {
            this.bufs.add(new BufBind(binding, VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buf.handle(), 0L, VK10.VK_WHOLE_SIZE));
            return this;
        }

        public Binder storageBuffer(int binding, long vkBufferHandle, long offset, long range) {
            this.bufs.add(new BufBind(binding, VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, vkBufferHandle, offset, range));
            return this;
        }

        public Binder pushConstants(ByteBuffer data) {
            this.pushData = data;
            return this;
        }

        public Binder combinedImageSampler(int binding, long view, int layout, VkSampler sampler) {
            this.imgs.add(new ImgBind(binding, view, layout, sampler.handle()));
            return this;
        }

        public Binder combinedImageSampler(int binding, long view, int layout, long samplerHandle) {
            this.imgs.add(new ImgBind(binding, view, layout, samplerHandle));
            return this;
        }

        public void bind() {
            long set = this.owner.ctx.descriptorAllocator().allocate(this.owner.descriptorSetLayout);
            int total = this.bufs.size() + this.imgs.size();
            try (MemoryStack stack = MemoryStack.stackPush()) {
                if (total > 0) {
                    VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(total, stack);
                    VkDescriptorBufferInfo.Buffer bInfos = this.bufs.isEmpty() ? null : VkDescriptorBufferInfo.calloc(this.bufs.size(), stack);
                    VkDescriptorImageInfo.Buffer iInfos = this.imgs.isEmpty() ? null : VkDescriptorImageInfo.calloc(this.imgs.size(), stack);

                    int w = 0;
                    for (int i = 0; i < this.bufs.size(); i++) {
                        BufBind b = this.bufs.get(i);
                        bInfos.get(i).buffer(b.buffer).offset(b.offset).range(b.range);
                        writes.get(w++)
                                .sType(VK10.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                                .dstSet(set)
                                .dstBinding(b.binding)
                                .descriptorCount(1)
                                .descriptorType(b.type)
                                .pBufferInfo(bInfos.slice(i, 1));
                    }
                    for (int i = 0; i < this.imgs.size(); i++) {
                        ImgBind im = this.imgs.get(i);
                        iInfos.get(i).imageView(im.view).imageLayout(im.layout).sampler(im.sampler);
                        writes.get(w++)
                                .sType(VK10.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                                .dstSet(set)
                                .dstBinding(im.binding)
                                .descriptorCount(1)
                                .descriptorType(VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
                                .pImageInfo(iInfos.slice(i, 1));
                    }
                    VK10.vkUpdateDescriptorSets(this.owner.ctx.device(), writes, null);
                }

                VK10.vkCmdBindPipeline(this.cmd, VK10.VK_PIPELINE_BIND_POINT_GRAPHICS, this.owner.pipeline);
                VK10.vkCmdBindDescriptorSets(
                        this.cmd,
                        VK10.VK_PIPELINE_BIND_POINT_GRAPHICS,
                        this.owner.pipelineLayout,
                        0,
                        stack.longs(set),
                        null
                );
                if (this.pushData != null && this.owner.pushConstantSize > 0) {
                    VK10.vkCmdPushConstants(this.cmd, this.owner.pipelineLayout, this.owner.pushConstantStages, 0, this.pushData);
                }
            }
        }
    }
}

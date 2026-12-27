package me.cortex.voxy.client.iris;

import me.cortex.voxy.client.core.GraphicsBackend;
import me.cortex.voxy.client.core.IVoxyRenderSystemHolder;
import me.cortex.voxy.client.core.vk.render.VkIrisPipeline;
import net.irisshaders.iris.backend.IrisImage;
import net.irisshaders.iris.gl.sampler.GlSampler;
import net.irisshaders.iris.gl.sampler.SamplerHolder;
import net.irisshaders.iris.gl.texture.TextureType;
import net.irisshaders.iris.pipeline.IrisRenderingPipeline;

import java.nio.ByteBuffer;
import java.util.function.LongSupplier;

public class VoxySamplers {
    private static IrisImage wrapDynamicView(LongSupplier viewSupplier) {
        return new IrisImage() {
            @Override
            public TextureType getType() {
                return TextureType.TEXTURE_2D;
            }

            @Override
            public int getWidth() {
                return 0;
            }

            @Override
            public int getHeight() {
                return 0;
            }

            @Override
            public int getDepth() {
                return 1;
            }

            @Override
            public long getView() {
                return viewSupplier.getAsLong();
            }

            @Override
            public void upload(ByteBuffer data) {
            }

            @Override
            public void clear() {
            }

            @Override
            public void close() {
            }
        };
    }

    public static void addSamplers(IrisRenderingPipeline pipeline, SamplerHolder samplers) {
        var patchData = ((IGetVoxyPatchData)pipeline).voxy$getPatchData();
        if (patchData != null) {
            String[] opaqueNames = new String[]{"vxDepthTexOpaque"};
            String[] translucentNames = new String[]{"vxDepthTexTrans"};

            IrisImage opaqueDepthImage;
            IrisImage translucentDepthImage;

            if (GraphicsBackend.isVulkan()) {
                opaqueDepthImage = wrapDynamicView(() -> {
                    var vk = IVoxyRenderSystemHolder.getNullableVulkan();
                    long view = vk != null ? vk.getIrisOpaqueDepthView() : 0L;
                    return view != 0L ? view : VkIrisPipeline.getFallbackDepthView();
                });

                translucentDepthImage = wrapDynamicView(() -> {
                    var vk = IVoxyRenderSystemHolder.getNullableVulkan();
                    long view = vk != null ? vk.getIrisTranslucentDepthView() : 0L;
                    return view != 0L ? view : VkIrisPipeline.getFallbackDepthView();
                });
            } else {
                opaqueDepthImage = wrapDynamicView(() -> {
                    var pipeData = ((IGetIrisVoxyPipelineData)pipeline).voxy$getPipelineData();
                    if (pipeData == null || pipeData.thePipeline == null) {
                        return 0L;
                    }
                    var dt = pipeData.thePipeline.fb.getDepthTex();
                    return dt == null ? 0L : dt.id;
                });

                translucentDepthImage = wrapDynamicView(() -> {
                    var pipeData = ((IGetIrisVoxyPipelineData)pipeline).voxy$getPipelineData();
                    if (pipeData == null || pipeData.thePipeline == null) {
                        return 0L;
                    }
                    var dt = pipeData.thePipeline.fbTranslucent.getDepthTex();
                    return dt == null ? 0L : dt.id;
                });
            }

            samplers.addTextureSampler(
                    new SamplerHolder.TextureBinding("vxDepthTexOpaque", null, () -> GlSampler.NEAREST, null, () -> opaqueDepthImage),
                    false,
                    opaqueNames
            );

            samplers.addTextureSampler(
                    new SamplerHolder.TextureBinding("vxDepthTexTrans", null, () -> GlSampler.NEAREST, null, () -> translucentDepthImage),
                    false,
                    translucentNames
            );
        }
    }
}

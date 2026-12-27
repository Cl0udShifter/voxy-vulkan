package me.cortex.voxy.client.iris;

import net.irisshaders.iris.backend.IrisImage;
import net.irisshaders.iris.gl.sampler.GlSampler;
import net.irisshaders.iris.gl.sampler.SamplerHolder;
import net.irisshaders.iris.gl.texture.TextureType;
import net.irisshaders.iris.pipeline.IrisRenderingPipeline;

import java.nio.ByteBuffer;
import java.util.function.IntSupplier;

public class VoxySamplers {
    private static IrisImage wrapDynamicGlTexture(IntSupplier idSupplier) {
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
                return idSupplier.getAsInt();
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

            IrisImage opaqueDepthImage = wrapDynamicGlTexture(() -> {
                var pipeData = ((IGetIrisVoxyPipelineData)pipeline).voxy$getPipelineData();
                if (pipeData == null || pipeData.thePipeline == null) {
                    return 0;
                }
                var dt = pipeData.thePipeline.fb.getDepthTex();
                return dt == null ? 0 : dt.id;
            });

            IrisImage translucentDepthImage = wrapDynamicGlTexture(() -> {
                var pipeData = ((IGetIrisVoxyPipelineData)pipeline).voxy$getPipelineData();
                if (pipeData == null || pipeData.thePipeline == null) {
                    return 0;
                }
                var dt = pipeData.thePipeline.fbTranslucent.getDepthTex();
                return dt == null ? 0 : dt.id;
            });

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

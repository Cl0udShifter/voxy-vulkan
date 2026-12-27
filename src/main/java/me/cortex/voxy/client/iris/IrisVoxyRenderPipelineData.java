package me.cortex.voxy.client.iris;

import com.google.common.collect.ImmutableSet;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.opengl.GlBuffer;
import com.mojang.renderpearl.backend.opengl.GlTextureView;
import com.mojang.renderpearl.backend.vulkan.VulkanGpuTextureView;
import it.unimi.dsi.fastutil.ints.Int2ObjectLinkedOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectFunction;
import kroppeb.stareval.function.FunctionReturn;
import kroppeb.stareval.function.Type;
import me.cortex.voxy.client.core.GraphicsBackend;
import me.cortex.voxy.client.core.IrisVoxyRenderPipeline;
import me.cortex.voxy.client.core.rendering.util.LightMapHelper;
import me.cortex.voxy.client.mixin.iris.IrisRenderingPipelineAccessor;
import me.cortex.voxy.common.Logger;
import net.irisshaders.iris.backend.IrisImage;
import net.irisshaders.iris.gl.buffer.ShaderStorageBufferHolder;
import net.irisshaders.iris.gl.image.ImageHolder;
import net.irisshaders.iris.gl.sampler.GlSampler;
import net.irisshaders.iris.gl.sampler.SamplerHolder;
import net.irisshaders.iris.gl.texture.InternalTextureFormat;
import net.irisshaders.iris.gl.uniform.UniformType;
import net.irisshaders.iris.pipeline.IrisRenderingPipeline;
import net.irisshaders.iris.targets.RenderTarget;
import net.irisshaders.iris.targets.RenderTargets;
import net.irisshaders.iris.targets.WorldRenderTargets;
import net.irisshaders.iris.uniforms.custom.CustomUniforms;
import net.irisshaders.iris.uniforms.custom.cached.*;
import org.joml.*;
import org.lwjgl.system.MemoryUtil;

import java.util.*;
import java.util.function.IntConsumer;
import java.util.function.IntSupplier;
import java.util.function.LongConsumer;
import java.util.function.Supplier;
import java.util.stream.Collectors;

import static org.lwjgl.opengl.ARBDirectStateAccess.glBindTextureUnit;
import static org.lwjgl.opengl.ARBUniformBufferObject.glBindBufferBase;
import static org.lwjgl.opengl.GL33C.glBindSampler;
import static org.lwjgl.opengl.GL43C.GL_SHADER_STORAGE_BUFFER;

public class IrisVoxyRenderPipelineData {
    public IrisVoxyRenderPipeline thePipeline;
    public final int[] opaqueDrawTargets;
    public final int[] translucentDrawTargets;
    private final Supplier<int[]> opaqueDrawTargetsSupplier;
    private final Supplier<int[]> translucentDrawTargetsSupplier;
    private final Supplier<VulkanGpuTextureView[]> vkOpaqueDrawTargetsSupplier;
    private final Supplier<VulkanGpuTextureView[]> vkTranslucentDrawTargetsSupplier;
    private final String opaquePatch;
    private final String translucentPatch;
    private final StructLayout uniforms;
    private final Runnable blendingSetup;
    public final Int2ObjectMap<IrisShaderPatch.BlendState> blendStates;
    private final ImageSet imageSet;
    private final SSBOSet ssboSet;
    private final VkImageSet vkImageSet;
    private final VkSSBOSet vkSsboSet;
    public final boolean renderToVanillaDepth;
    public final float[] resolutionScale;
    public final String TAA;
    public final boolean useViewportDims;
    public final boolean deferTranslucency;
    public final boolean skipShaderDepthHackFix;
    public final boolean useDynamicFarPlane;

    private IrisVoxyRenderPipelineData(
            IrisShaderPatch patch,
            Supplier<int[]> opaqueDrawTargetsSupplier,
            Supplier<int[]> translucentDrawTargetsSupplier,
            Supplier<VulkanGpuTextureView[]> vkOpaqueDrawTargetsSupplier,
            Supplier<VulkanGpuTextureView[]> vkTranslucentDrawTargetsSupplier,
            StructLayout uniformSet,
            Runnable blendingSetup,
            ImageSet imageSet,
            SSBOSet ssboSet,
            VkImageSet vkImageSet,
            VkSSBOSet vkSsboSet
    ) {
        this.opaqueDrawTargetsSupplier = opaqueDrawTargetsSupplier;
        this.translucentDrawTargetsSupplier = translucentDrawTargetsSupplier;
        this.vkOpaqueDrawTargetsSupplier = vkOpaqueDrawTargetsSupplier;
        this.vkTranslucentDrawTargetsSupplier = vkTranslucentDrawTargetsSupplier;
        this.opaqueDrawTargets = opaqueDrawTargetsSupplier != null ? opaqueDrawTargetsSupplier.get() : null;
        this.translucentDrawTargets = translucentDrawTargetsSupplier != null ? translucentDrawTargetsSupplier.get() : null;
        this.opaquePatch = patch.getPatchOpaqueSource();
        this.translucentPatch = patch.getPatchTranslucentSource();
        this.uniforms = uniformSet;
        this.blendingSetup = blendingSetup;
        this.blendStates = patch.getBlending();
        this.imageSet = imageSet;
        this.ssboSet = ssboSet;
        this.vkImageSet = vkImageSet;
        this.vkSsboSet = vkSsboSet;
        this.renderToVanillaDepth = patch.emitToVanillaDepth();
        this.TAA = patch.getTAAShift();
        this.resolutionScale = patch.getRenderScale();
        this.useViewportDims = patch.useViewportDims();
        this.deferTranslucency = patch.deferedTranslucentRendering();
        this.skipShaderDepthHackFix = patch.skipShaderDepthHackFix();
        this.useDynamicFarPlane = patch.useDynamicFarPlane();
    }

    public SSBOSet getSsboSet() {
        return this.ssboSet;
    }

    public ImageSet getImageSet() {
        return this.imageSet;
    }

    public VkImageSet getVkImageSet() {
        return this.vkImageSet;
    }

    public VkSSBOSet getVkSsboSet() {
        return this.vkSsboSet;
    }

    public int getSamplerCount() {
        if (this.vkImageSet != null) {
            return this.vkImageSet.entries().size();
        }
        return this.imageSet == null ? 0 : this.imageSet.count();
    }

    public int[] resolveOpaqueDrawTargets() {
        return this.opaqueDrawTargetsSupplier.get();
    }

    public int[] resolveTranslucentDrawTargets() {
        return this.translucentDrawTargetsSupplier.get();
    }

    public VulkanGpuTextureView[] resolveVkOpaqueDrawTargets() {
        return this.vkOpaqueDrawTargetsSupplier.get();
    }

    public VulkanGpuTextureView[] resolveVkTranslucentDrawTargets() {
        return this.vkTranslucentDrawTargetsSupplier.get();
    }

    public StructLayout getUniforms() {
        return this.uniforms;
    }
    public Runnable getBlender() {
        return this.blendingSetup;
    }
    public String opaqueFragPatch() {
        return this.opaquePatch;
    }
    public String translucentFragPatch() {
        return this.translucentPatch;
    }


    public static IrisVoxyRenderPipelineData buildPipeline(IrisRenderingPipeline ipipe, IrisShaderPatch patch, CustomUniforms cu, ShaderStorageBufferHolder ssboHolder) {
        var uniforms = createUniformLayoutStructAndUpdater(createUniformSet(cu, patch));
        var renderTargets = ((IrisRenderingPipelineAccessor)ipipe).getRenderTargets();
        var flippedAfterPrepare = ipipe.getFlippedAfterPrepare();
        var opaqueTargets = patch.getOpqaueTargets();
        var translucentTargets = patch.getTranslucentTargets();

        if (GraphicsBackend.isVulkan()) {
            var vkImageSet = createVkImageSet(ipipe, patch);
            var vkSsboSet = createVkSSBOLayouts(patch.getSSBOs(), ssboHolder);
            Supplier<VulkanGpuTextureView[]> vkOpaqueSupplier = () -> getVkDrawBuffers(opaqueTargets, flippedAfterPrepare, renderTargets);
            Supplier<VulkanGpuTextureView[]> vkTranslucentSupplier = () -> getVkDrawBuffers(translucentTargets, flippedAfterPrepare, renderTargets);
            return new IrisVoxyRenderPipelineData(
                    patch, null, null, vkOpaqueSupplier, vkTranslucentSupplier,
                    uniforms, null, null, null, vkImageSet, vkSsboSet
            );
        }

        var imageSet = createImageSet(ipipe, patch);
        var ssboSet = createSSBOLayouts(patch.getSSBOs(), ssboHolder);
        Supplier<int[]> opaqueDrawTargetsSupplier = () -> getDrawBuffers(opaqueTargets, flippedAfterPrepare, renderTargets);
        Supplier<int[]> translucentDrawTargetsSupplier = () -> getDrawBuffers(translucentTargets, flippedAfterPrepare, renderTargets);

        //TODO: need to transform the string patch with the uniform decleration aswell as sampler declerations
        return new IrisVoxyRenderPipelineData(
                patch, opaqueDrawTargetsSupplier, translucentDrawTargetsSupplier, null, null,
                uniforms, patch.createBlendSetup(), imageSet, ssboSet, null, null
        );
    }

    private static VulkanGpuTextureView[] getVkDrawBuffers(int[] targets, ImmutableSet<Integer> stageWritesToAlt, RenderTargets rt) {
        VulkanGpuTextureView[] views = new VulkanGpuTextureView[targets.length];
        for (int i = 0; i < targets.length; i++) {
            RenderTarget target = rt.getOrCreate(targets[i]);
            GpuTextureView view = target.getTextureView(stageWritesToAlt.contains(targets[i]), false);
            if (!(view instanceof VulkanGpuTextureView vkView)) {
                throw new IllegalStateException("Expected VulkanGpuTextureView for Iris RenderTarget " + targets[i] + ", got " + view);
            }
            views[i] = vkView;
        }
        return views;
    }

    private static int unwrapGlTextureId(GpuTextureView view) {
        if (view == null) {
            return 0;
        }
        if (view instanceof GlTextureView glView) {
            return glView.glId();
        }
        if (view.texture() instanceof com.mojang.renderpearl.backend.opengl.GlTexture glTex) {
            return glTex.glId();
        }
        throw new IllegalStateException("Unsupported GpuTextureView backend for Voxy: " + view.getClass().getName());
    }

    private static int[] getDrawBuffers(int[] targets, ImmutableSet<Integer> stageWritesToAlt, RenderTargets rt) {
        int[] targetTextures = new int[targets.length];
        for(int i = 0; i < targets.length; i++) {
            RenderTarget target = rt.getOrCreate(targets[i]);
            GpuTextureView view = target.getTextureView(stageWritesToAlt.contains(targets[i]), false);
            targetTextures[i] = unwrapGlTextureId(view);
        }
        return targetTextures;
    }


    private static String convertToGlslType(UniformType type) {
        return switch (type) {
            case INT -> "int";
            case FLOAT -> "float";
            case MAT3 -> "mat3";
            case MAT4 -> "mat4";
            case VEC2 -> "vec2";
            case VEC2I -> "ivec2";
            case VEC3 -> "vec3";
            case VEC3I -> "ivec3";
            case VEC4 -> "vec4";
            case VEC4I -> "ivec4";
        };
    }

    public boolean shouldDeferTranslucency() {
        return false;
    }

    public record StructLayout(int size, String layout, LongConsumer updater) {}
    private static StructLayout createUniformLayoutStructAndUpdater(List<UniformWritingHolder> uniforms) {
        if (uniforms.size() == 0) {
            return null;
        }

        List<UniformWritingHolder>[] ordering = new List[]{new ArrayList<>(), new ArrayList<>(), new ArrayList<>(), new ArrayList<>()};

        //Creates an optimial struct layout for the uniforms
        for (var uniform : uniforms) {
            int order = getUniformOrdering(uniform.type);
            ordering[order].add(uniform);
        }

        //Emit the ordering, note this is not optimial, but good enough, e.g. if have even number of align 2, emit that after align 4
        int pos = 0;
        Int2ObjectLinkedOpenHashMap<UniformWritingHolder> layout = new Int2ObjectLinkedOpenHashMap<>();
        for (var uniform : ordering[0]) {//Emit exact align 4
            layout.put(pos, uniform); pos += getSizeAndAlignment(uniform.type)>>5;
        }
        if (!ordering[1].isEmpty() && (ordering[1].size()&1)==0) {
            //Emit all the align 2 as there is an even number of them
            for (var uniform : ordering[1]) {
                layout.put(pos, uniform); pos += getSizeAndAlignment(uniform.type)>>5;
            }
            ordering[1].clear();
        }
        //Emit align 3
        for (var uniform : ordering[2]) {//Emit size odd, alignment must be 4
            layout.put(pos, uniform); pos += getSizeAndAlignment(uniform.type)>>5;
            //We must get a size 1 to pad to align 4
            if (!ordering[3].isEmpty()) {//Size 1
                uniform = ordering[3].removeFirst();
                layout.put(pos, uniform); pos += getSizeAndAlignment(uniform.type)>>5;
            } else {//Padding must be injected
                pos += 1;
            }
        }

        //Emit align 2
        for (var uniform : ordering[1]) {
            layout.put(pos, uniform); pos += getSizeAndAlignment(uniform.type)>>5;
        }

        //Emit align 1
        for (var uniform : ordering[3]) {
            layout.put(pos, uniform); pos += getSizeAndAlignment(uniform.type)>>5;
        }

        if (layout.size()!=uniforms.size()) {
            throw new IllegalStateException();
        }

        //We have our ordering and aligned offsets, generate an updater aswell as the layout

        String structLayout;
        {
            StringBuilder struct = new StringBuilder("{\n");
            for (var pair : layout.int2ObjectEntrySet()) {
                struct.append("\t").append(convertToGlslType(pair.getValue().type)).append(" ").append(pair.getValue().name).append(";\n");
            }
            struct.append("}");
            structLayout = struct.toString();
        }

        LongConsumer updater;
        {
            LongConsumer[] updaters = new LongConsumer[uniforms.size()];
            int i = 0;
            for (var pair : layout.int2ObjectEntrySet()) {
                updaters[i++] = pair.getValue().writingFactory.get(pair.getIntKey()*4L);
            }

            updater = ptr -> {
                for (var u : updaters) {
                    u.accept(ptr);
                }
            };//Writes all the uniforms to the locations
        }
        return new StructLayout(pos*4, structLayout, updater);//*4 since each slot is 4 bytes
    }

    private static LongConsumer createWriter(long offset, FunctionReturn ret, CachedUniform uniform) {
        if (uniform instanceof BooleanCachedUniform bcu) {
            return ptr->{ptr += offset;
                bcu.writeTo(ret);
                MemoryUtil.memPutInt(ptr, ret.booleanReturn?1:0);
            };
        } else if (uniform instanceof FloatCachedUniform fcu) {
            return ptr->{ptr += offset;
                fcu.writeTo(ret);
                MemoryUtil.memPutFloat(ptr, ret.floatReturn);
            };
        } else if (uniform instanceof IntCachedUniform icu) {
            return ptr->{ptr += offset;
                icu.writeTo(ret);
                MemoryUtil.memPutInt(ptr, ret.intReturn);
            };
        } else if (uniform instanceof Float2VectorCachedUniform v2fcu) {
            return ptr->{ptr += offset;
                v2fcu.writeTo(ret);
                ((Vector2f)ret.objectReturn).getToAddress(ptr);
            };
        } else if (uniform instanceof Float3VectorCachedUniform v3fcu) {
            return ptr->{ptr += offset;
                v3fcu.writeTo(ret);
                ((Vector3f)ret.objectReturn).getToAddress(ptr);
            };
        } else if (uniform instanceof Float4VectorCachedUniform v4fcu) {
            return ptr->{ptr += offset;
                v4fcu.writeTo(ret);
                ((Vector4f)ret.objectReturn).getToAddress(ptr);
            };
        } else if (uniform instanceof Int2VectorCachedUniform v2icu) {
            return ptr->{ptr += offset;
                v2icu.writeTo(ret);
                ((Vector2i)ret.objectReturn).getToAddress(ptr);
            };
        } else if (uniform instanceof Int3VectorCachedUniform v3icu) {
            return ptr->{ptr += offset;
                v3icu.writeTo(ret);
                ((Vector3i)ret.objectReturn).getToAddress(ptr);
            };
        } else if (uniform instanceof Float3MatrixCachedUniform f3mcu) {
            return ptr->{ptr += offset;
                f3mcu.writeTo(ret);
                Matrix3f mat = (Matrix3f) ret.objectReturn;
                MemoryUtil.memPutFloat(ptr, mat.m00);
                MemoryUtil.memPutFloat(ptr + 4, mat.m01);
                MemoryUtil.memPutFloat(ptr + 8, mat.m02);
                MemoryUtil.memPutFloat(ptr + 16, mat.m10);
                MemoryUtil.memPutFloat(ptr + 20, mat.m11);
                MemoryUtil.memPutFloat(ptr + 24, mat.m12);
                MemoryUtil.memPutFloat(ptr + 32, mat.m20);
                MemoryUtil.memPutFloat(ptr + 36, mat.m21);
                MemoryUtil.memPutFloat(ptr + 40, mat.m22);
            };
        } else if (uniform instanceof Float4MatrixCachedUniform f4mcu) {
            return ptr->{ptr += offset;
                f4mcu.writeTo(ret);
                ((Matrix4f)ret.objectReturn).getToAddress(ptr);
            };
        } else {
            throw new IllegalStateException("Unknown uniform type " + uniform.getClass().getName());
        }
    }


    private static int P(int size, int align) {
        return size<<5|align;
    }
    private static int getSizeAndAlignment(UniformType type) {
        return switch (type) {
            case INT, FLOAT -> P(1,1);//Size, Alignment
            case MAT3 -> P(4+4+3,4);//is funky as each row is a vec3 padded to a vec4
            case MAT4 -> P(4*4,4);
            case VEC2, VEC2I -> P(2,2);
            case VEC3, VEC3I -> P(3,4);
            case VEC4, VEC4I -> P(4,4);
        };
    }
    private static int getUniformOrdering(UniformType type) {
        return switch (type) {
            case MAT4, VEC4, VEC4I -> 0;
            case VEC2, VEC2I -> 1;
            case VEC3, VEC3I, MAT3 -> 2;
            case INT, FLOAT -> 3;
        };
    }

    private record UniformWritingHolder(String name, UniformType type, Long2ObjectFunction<LongConsumer> writingFactory) {

    }
    private static List<UniformWritingHolder> createUniformSet(CustomUniforms cu, IrisShaderPatch patch) {
        List<UniformWritingHolder> uniforms = new ArrayList<>();
        Set<String> requestedUniforms = new LinkedHashSet<>(List.of(patch.getUniformList()));
        Set<String> seenUniforms = new HashSet<>();

        FunctionReturn cachedReturn = new FunctionReturn();
        for (CachedUniform cached : cu.frameUniforms()) {
            String name = cached.getName();
            if (requestedUniforms.contains(name) && seenUniforms.add(name)) {
                uniforms.add(new UniformWritingHolder(
                        name,
                        Type.convert(cached.getType()),
                        offset -> createWriter(offset, cachedReturn, cached)
                ));
            }
        }

        if (uniforms.size() != requestedUniforms.size()) {
            Set<String> uniformsUnseen = new HashSet<>(requestedUniforms);
            for (var uniform : uniforms) {
                uniformsUnseen.remove(uniform.name);
            }

            Logger.error("The following uniforms could not be found: [" + uniformsUnseen.stream().sorted(String::compareToIgnoreCase).collect(Collectors.joining(","))+"]");
        }
        return uniforms;
    }

    private record TextureWSampler(String name, IntSupplier texture, IntSupplier sampler) { }
    public record ImageSet(String layout, IntConsumer bindingFunction, int count) {

    }

    private static int resolveGlSamplerId(GlSampler sampler, boolean hardwareShadow) {
        if (sampler == null) {
            return -1;
        }
        if (!hardwareShadow) {
            return sampler.getId();
        }
        var desc = sampler.description();
        GlSampler hwSampler;
        if (desc.mipmapped()) {
            hwSampler = desc.linear() ? GlSampler.MIPPED_LINEAR_HW : GlSampler.MIPPED_NEAREST_HW;
        } else {
            hwSampler = desc.linear() ? GlSampler.LINEAR_HW : GlSampler.NEAREST_HW;
        }
        return hwSampler.getId();
    }
    private static ImageSet createImageSet(IrisRenderingPipeline ipipe, IrisShaderPatch patch) {
        var samplerDataSet = patch.getSamplerSet();
        if (samplerDataSet == null) return null;
        Set<String> samplerNameSet = new LinkedHashSet<>(samplerDataSet.keySet());
        if (samplerNameSet.isEmpty()) return null;
        Set<TextureWSampler> samplerSet = new LinkedHashSet<>();

        //Built up the external samplers list
        Map<String, IntSupplier> externalTextures = new HashMap<>();
        externalTextures.put("lightmap", LightMapHelper::getLightmapTextureId);


        SamplerHolder samplerBuilder = new SamplerHolder() {
            @Override
            public boolean hasSampler(String s) {
                return samplerNameSet.contains(s);
            }

            public boolean hasSampler(String... names) {
                for (var name : names) {
                    if (samplerNameSet.contains(name)) return true;
                }
                return false;
            }

            private String name(String... names) {
                for (var name : names) {
                    if (samplerNameSet.contains(name)) return name;
                }
                return null;
            }

            @Override
            public boolean addTextureSampler(TextureBinding binding, boolean isDefault, String... names) {
                if (!this.hasSampler(names)) return false;
                String matchedName = this.name(names);
                String samplerType = samplerDataSet.get(matchedName);
                boolean isShadowSampler = samplerType != null && samplerType.endsWith("Shadow");
                IntSupplier textureSupplier;
                if (binding.image() != null) {
                    textureSupplier = () -> {
                        var img = binding.image().get();
                        return img == null ? 0 : java.lang.Math.toIntExact(img.getView());
                    };
                } else {
                    textureSupplier = () -> unwrapGlTextureId(binding.texture().get());
                }
                IntSupplier samplerSupplier = () -> {
                    if (!isShadowSampler && binding.nativeSampler() != null) {
                        var ns = binding.nativeSampler().get();
                        if (ns instanceof com.mojang.renderpearl.backend.opengl.GlSampler glSampler) {
                            return glSampler.getId();
                        }
                    }
                    return resolveGlSamplerId(binding.sampler().get(), isShadowSampler);
                };
                samplerSet.add(new TextureWSampler(matchedName, textureSupplier, samplerSupplier));
                return true;
            }

            @Override
            public void addExternalSampler(int texture, String... names) {
                if (!this.hasSampler(names)) return;
                var name = this.name(names);
                var ex = externalTextures.get(name);
                if (ex != null) {
                    samplerSet.add(new TextureWSampler(name, ex, () -> 0));//unbind any sampler and use the externalTextureSupplier
                } else {
                    samplerSet.add(new TextureWSampler(name, () -> texture, () -> -1));
                }
            }
        };

        //Unsupported
        ImageHolder imageBuilder = new ImageHolder() {
            @Override
            public boolean hasImage(String s) {
                return false;
            }

            @Override
            public void addTextureImage(Supplier<GpuTextureView> texture, InternalTextureFormat internalTextureFormat, String s) {

            }

            @Override
            public void addImage(Supplier<IrisImage> image, InternalTextureFormat internalTextureFormat, String s) {

            }
        };

        ipipe.addGbufferOrShadowSamplers(samplerBuilder, imageBuilder, ipipe::getFlippedAfterPrepare, false, true, true, false, WorldRenderTargets.Phase.OPAQUE);

        //samplerSet contains our samplers
        if (samplerSet.size() != samplerNameSet.size()) {
            Logger.error("Did not find all requested samplers. Found [" + samplerSet.stream().map(a->a.name).collect(Collectors.joining(", ")) + "] expected " + samplerNameSet);
        }

        //TODO: generate a layout (defines) for all the samplers with the correct types

        StringBuilder builder = new StringBuilder();
        TextureWSampler[] samplers = new TextureWSampler[samplerSet.size()];
        int i = 0;
        for (var entry : samplerSet) {
            samplers[i]=entry;

            String samplerType = samplerDataSet.get(entry.name);
            builder.append("layout(binding=(BASE_SAMPLER_BINDING_INDEX+").append(i).append(")) uniform ").append(samplerType).append(" ").append(entry.name).append(";\n");
            i++;
        }


        IntConsumer bindingFunction = base->{
            for (int j = 0; j < samplers.length; j++) {
                int unit = j+base;
                var ts = samplers[j];
                glBindTextureUnit(unit, ts.texture.getAsInt());
                int sampler = ts.sampler.getAsInt();
                if (sampler != -1) {
                    glBindSampler(unit, sampler);
                } else {
                    glBindSampler(unit, 0);
                }
            }
        };
        return new ImageSet(builder.toString(), bindingFunction, samplers.length);
    }

    public record SSBOSet(String layout, IntConsumer bindingFunction){}
    private record SSBOBinding(int irisIndex, int bindingOffset) {}
    private static SSBOSet createSSBOLayouts(Int2ObjectMap<String> ssbos, ShaderStorageBufferHolder ssboStore) {
        if (ssboStore == null) return null;//If there is no store, there cannot be any ssbos
        if (ssbos.isEmpty()) return null;
        String header = "";
        if (ssbos.containsKey(-1)) header = ssbos.remove(-1);
        StringBuilder builder = new StringBuilder(header);
        builder.append("\n");
        SSBOBinding[] bindings = new SSBOBinding[ssbos.size()];
        int i = 0;
        for (var entry : ssbos.int2ObjectEntrySet()) {
            var val = entry.getValue();
            bindings[i] = new SSBOBinding(entry.getIntKey(), i);
            builder.append("layout(binding = (BUFFER_BINDING_INDEX_BASE+").append(i).append(")) restrict buffer IrisBufferBinding").append(i);
            builder.append(" ").append(val).append(";\n");
            i++;
        }
        IntConsumer bindingFunction = base->{
            for (var binding : bindings) {
                var ssbo = ssboStore.getBuffer(binding.irisIndex);
                if (ssbo != null && ssbo.buffer() instanceof GlBuffer glBuffer) {
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, base+binding.bindingOffset, glBuffer.handle());
                }
            }
        };
        return new SSBOSet(builder.toString(), bindingFunction);
    }

    public record VkSamplerEntry(
            String name,
            String samplerType,
            boolean isShadow,
            Supplier<GpuTextureView> textureSupplier,
            Supplier<IrisImage> imageSupplier,
            Supplier<GlSampler> irisSamplerSupplier,
            Supplier<GpuSampler> nativeSamplerSupplier,
            boolean isLightmap
    ) {}

    public record VkImageSet(String layout, List<VkSamplerEntry> entries) {}

    public record VkSSBOEntry(int irisIndex, int bindingOffset) {}

    public record VkSSBOSet(String layout, List<VkSSBOEntry> entries, ShaderStorageBufferHolder holder) {}

    private static VkImageSet createVkImageSet(IrisRenderingPipeline ipipe, IrisShaderPatch patch) {
        var samplerDataSet = patch.getSamplerSet();
        if (samplerDataSet == null) return null;
        Set<String> samplerNameSet = new LinkedHashSet<>(samplerDataSet.keySet());
        if (samplerNameSet.isEmpty()) return null;

        Map<String, VkSamplerEntry> found = new LinkedHashMap<>();

        SamplerHolder samplerBuilder = new SamplerHolder() {
            @Override
            public boolean hasSampler(String s) {
                return samplerNameSet.contains(s);
            }

            private String matchName(String... names) {
                for (var name : names) {
                    if (samplerNameSet.contains(name)) return name;
                }
                return null;
            }

            @Override
            public boolean addTextureSampler(TextureBinding binding, boolean isDefault, String... names) {
                String matchedName = matchName(names);
                if (matchedName == null) return false;
                if (found.containsKey(matchedName)) return true;
                String samplerType = samplerDataSet.get(matchedName);
                boolean isShadow = samplerType != null && samplerType.endsWith("Shadow");
                found.put(matchedName, new VkSamplerEntry(
                        matchedName,
                        samplerType,
                        isShadow,
                        binding.texture(),
                        binding.image(),
                        binding.sampler(),
                        binding.nativeSampler(),
                        false
                ));
                return true;
            }

            @Override
            public void addExternalSampler(int texture, String... names) {
                String matchedName = matchName(names);
                if (matchedName == null || found.containsKey(matchedName)) return;
                String samplerType = samplerDataSet.get(matchedName);
                found.put(matchedName, new VkSamplerEntry(
                        matchedName,
                        samplerType,
                        false,
                        null,
                        null,
                        () -> GlSampler.LINEAR,
                        null,
                        "lightmap".equals(matchedName)
                ));
            }
        };

        ImageHolder imageBuilder = new ImageHolder() {
            @Override
            public boolean hasImage(String s) {
                return false;
            }

            @Override
            public void addTextureImage(Supplier<GpuTextureView> texture, InternalTextureFormat internalTextureFormat, String s) {
            }

            @Override
            public void addImage(Supplier<IrisImage> image, InternalTextureFormat internalTextureFormat, String s) {
            }
        };

        ipipe.addGbufferOrShadowSamplers(samplerBuilder, imageBuilder, ipipe::getFlippedAfterPrepare, false, true, true, false, WorldRenderTargets.Phase.OPAQUE);

        if (found.size() != samplerNameSet.size()) {
            Logger.error("[Voxy/Vulkan] Did not find all requested Iris samplers. Found ["
                    + String.join(", ", found.keySet()) + "] expected " + samplerNameSet);
        }

        StringBuilder builder = new StringBuilder();
        List<VkSamplerEntry> entries = new ArrayList<>(found.size());
        int i = 0;
        for (var entry : found.values()) {
            entries.add(entry);
            builder.append("layout(set = 0, binding = (BASE_SAMPLER_BINDING_INDEX + ")
                    .append(i)
                    .append(")) uniform ")
                    .append(entry.samplerType())
                    .append(" ")
                    .append(entry.name())
                    .append(";\n");
            i++;
        }
        return new VkImageSet(builder.toString(), entries);
    }

    private static VkSSBOSet createVkSSBOLayouts(Int2ObjectMap<String> ssbos, ShaderStorageBufferHolder ssboStore) {
        if (ssboStore == null || ssbos == null || ssbos.isEmpty()) return null;
        String header = "";
        if (ssbos.containsKey(-1)) header = ssbos.remove(-1);
        StringBuilder builder = new StringBuilder(header);
        builder.append("\n");
        List<VkSSBOEntry> entries = new ArrayList<>(ssbos.size());
        int i = 0;
        for (var entry : ssbos.int2ObjectEntrySet()) {
            entries.add(new VkSSBOEntry(entry.getIntKey(), i));
            builder.append("layout(set = 0, binding = (BUFFER_BINDING_INDEX_BASE + ")
                    .append(i)
                    .append(")) restrict buffer IrisBufferBinding")
                    .append(i)
                    .append(" ")
                    .append(entry.getValue())
                    .append(";\n");
            i++;
        }
        return new VkSSBOSet(builder.toString(), entries, ssboStore);
    }
}

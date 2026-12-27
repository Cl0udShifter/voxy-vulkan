package me.cortex.voxy.client.mixin.minecraft;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.textures.FilterMode;
import me.cortex.voxy.client.VoxyClientInstance;
import me.cortex.voxy.client.config.VoxyConfig;
import me.cortex.voxy.client.core.GraphicsBackend;
import me.cortex.voxy.client.core.IVoxyRenderSystemHolder;
import me.cortex.voxy.client.core.VoxyRenderSystem;
import me.cortex.voxy.client.core.util.IrisUtil;
import me.cortex.voxy.client.core.vk.render.VkVoxyRenderSystem;
import me.cortex.voxy.common.Logger;
import me.cortex.voxy.common.world.WorldEngine;
import me.cortex.voxy.commonImpl.VoxyCommon;
import me.cortex.voxy.commonImpl.WorldIdentifier;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.LevelTargetBundle;
import net.minecraft.client.renderer.RenderPassLayouts;
import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import net.minecraft.world.level.Level;
import org.jetbrains.annotations.Nullable;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;

@Mixin(LevelRenderer.class)
public abstract class MixinLevelRenderer implements IVoxyRenderSystemHolder {
    @Shadow @Final private LevelTargetBundle targets;
    @Shadow protected abstract void executeClassicTransparency(
            ChunkSectionsToRender sectionsToRender,
            ChunkSectionsToRender.ImprovedFogTextures improvedFogTextures,
            FeatureRenderDispatcher.PreparedFrame preparedFrame,
            RenderPass renderPass,
            boolean hasWaterMask
    );

    @Unique @Nullable private WorldIdentifier identifier;
    @Unique private @Nullable VoxyRenderSystem renderer;
    @Unique private @Nullable VkVoxyRenderSystem vkRenderer;

    @Override
    public VoxyRenderSystem voxy$getRenderSystem() {
        return this.renderer;
    }

    @Override
    public @Nullable VkVoxyRenderSystem voxy$getVulkanRenderSystem() {
        return this.vkRenderer;
    }

    @Inject(method = "close", at = @At("HEAD"))
    private void voxy$injectClose(CallbackInfo ci) {
        this.voxy$shutdownRenderer();
    }

    @Redirect(
            method = "lambda$addMainPass$0",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/LevelRenderer;executeClassicTransparency(Lnet/minecraft/client/renderer/chunk/ChunkSectionsToRender;Lnet/minecraft/client/renderer/chunk/ChunkSectionsToRender$ImprovedFogTextures;Lnet/minecraft/client/renderer/feature/FeatureRenderDispatcher$PreparedFrame;Lcom/mojang/renderpearl/api/commands/RenderPass;Z)V"
            )
    )
    private void voxy$renderVulkanBeforeClassicTransparency(
            LevelRenderer instance,
            ChunkSectionsToRender sectionsToRender,
            ChunkSectionsToRender.ImprovedFogTextures improvedFogTextures,
            FeatureRenderDispatcher.PreparedFrame preparedFrame,
            RenderPass renderPass,
            boolean hasWaterMask
    ) {
        if (this.vkRenderer != null && !IrisUtil.irisShaderPackEnabled()) {
            // Close the solid+sky RenderPass early (FrontendRenderPass.close() is idempotent),
            // render Voxy LODs onto main BEFORE vanilla water, clouds, and weather,
            // then reopen a LOAD pass for classic transparency.
            renderPass.close();
            this.vkRenderer.renderCapturedFrame();

            RenderTarget main = this.targets.main.get();
            try (RenderPass transPass = RenderSystem.getDevice().createCommandEncoder().createRenderPass(
                    () -> "VoxyPostClassicTransparency",
                    RenderPassLayouts.COLOR_DEPTH,
                    main.getColorTextureView(),
                    Optional.empty(),
                    main.getDepthTextureView(),
                    OptionalDouble.empty()
            )) {
                RenderSystem.bindDefaultUniforms(transPass);
                transPass.setUniform(
                        "WaterMaskSampler",
                        this.targets.waterMask.get().getColorTextureView(),
                        RenderSystem.getSamplerCache().getClampToEdge(FilterMode.NEAREST)
                );
                this.executeClassicTransparency(sectionsToRender, improvedFogTextures, preparedFrame, transPass, hasWaterMask);
            }
            return;
        }
        this.executeClassicTransparency(sectionsToRender, improvedFogTextures, preparedFrame, renderPass, hasWaterMask);
    }

    @Inject(
            method = "lambda$addMainPass$0",
            at = @At(value = "INVOKE", target = "Lcom/mojang/renderpearl/api/commands/RenderPass;close()V", ordinal = 0, shift = At.Shift.AFTER)
    )
    private void voxy$renderVulkanAfterMainPass(
            GpuBufferSlice fogBuffer,
            FeatureRenderDispatcher.PreparedFrame preparedFrame,
            boolean useOit,
            ChunkSectionsToRender sectionsToRender,
            boolean hasAlwaysOnTop,
            boolean renderBlockOutline,
            CallbackInfo ci
    ) {
        // Used when useOit == true (executeClassicTransparency was skipped; executeOit runs next)
        if (this.vkRenderer != null && !IrisUtil.irisShaderPackEnabled()) {
            this.vkRenderer.renderCapturedFrame();
        }
    }

    @Override
    public void voxy$shutdownRenderer() {
        if (this.renderer != null) {
            this.renderer.shutdown();
            this.renderer = null;
        }
        if (this.vkRenderer != null) {
            this.vkRenderer.shutdown();
            this.vkRenderer = null;
        }
    }

    @Override
    public void voxy$setWorld(Level level) {
        WorldIdentifier identifier = level==null?null:WorldIdentifier.of(level);
        if (Objects.equals(this.identifier, identifier)) return;
        this.voxy$shutdownRenderer();
        this.identifier = identifier;
    }

    @Override
    public void voxy$createRenderer() {
        if (this.renderer != null || this.vkRenderer != null) throw new IllegalStateException("Cannot have multiple renderers");
        if (!VoxyConfig.CONFIG.enabled) {
            Logger.info("Not creating renderer due to disabled");
            return;
        }
        if (!VoxyConfig.CONFIG.isRenderingEnabled()) {
            Logger.info("Not creating renderer due to disabled rendering");
            return;
        }
        if (this.identifier == null) {
            Logger.info("Not creating renderer due to null identifier");
            return;
        }
        var instance = (VoxyClientInstance)VoxyCommon.getInstance();
        if (instance == null) {
            //This is now legal (e.g. when the instance is disabled)
            Logger.info("Not creating renderer due to null instance");
            return;
        }
        WorldEngine world = this.identifier.getOrCreateEngine(true);
        if (world == null) {
            Logger.warn("Not creating renderer due to null engine");
            return;
        }
        this.voxy$createEngineDirect(world);
    }

    @Unique
    private void voxy$createEngineDirect(WorldEngine world) {
        var instance = world.instanceIn;
        if (instance == null) throw new IllegalStateException();//in theory this could be null if is like in a test suit or something
        if (GraphicsBackend.isVulkan()) {
            this.vkRenderer = new VkVoxyRenderSystem(world, instance.getServiceManager());
            instance.updateDedicatedThreads();
            return;
        }
        try {
            this.renderer = new VoxyRenderSystem(world, instance.getServiceManager());
        } catch (RuntimeException e) {
            if (IrisUtil.irisShaderPackEnabled()) {
                IrisUtil.disableIrisShaders();
            } else {
                throw e;
            }
        }
        instance.updateDedicatedThreads();
    }
}

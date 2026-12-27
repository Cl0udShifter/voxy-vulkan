package me.cortex.voxy.client.core.vk;

import me.cortex.voxy.common.Logger;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;

public final class VkShaderCompiler implements AutoCloseable {
    public enum Stage {
        VERTEX(Shaderc.shaderc_glsl_vertex_shader, VK10.VK_SHADER_STAGE_VERTEX_BIT),
        FRAGMENT(Shaderc.shaderc_glsl_fragment_shader, VK10.VK_SHADER_STAGE_FRAGMENT_BIT),
        COMPUTE(Shaderc.shaderc_glsl_compute_shader, VK10.VK_SHADER_STAGE_COMPUTE_BIT);

        public final int shadercKind;
        public final int vkStageBit;

        Stage(int shadercKind, int vkStageBit) {
            this.shadercKind = shadercKind;
            this.vkStageBit = vkStageBit;
        }
    }

    private final VkContext ctx;
    private final long compiler;
    private final long options;
    private boolean closed;

    public VkShaderCompiler(VkContext ctx) {
        this.ctx = ctx;
        this.compiler = Shaderc.shaderc_compiler_initialize();
        if (this.compiler == 0L) {
            throw new IllegalStateException("[Voxy/Vulkan] Failed to initialize shaderc compiler");
        }
        this.options = Shaderc.shaderc_compile_options_initialize();
        if (this.options == 0L) {
            Shaderc.shaderc_compiler_release(this.compiler);
            throw new IllegalStateException("[Voxy/Vulkan] Failed to initialize shaderc compile options");
        }
        Shaderc.shaderc_compile_options_set_target_env(
                this.options,
                Shaderc.shaderc_target_env_vulkan,
                Shaderc.shaderc_env_version_vulkan_1_2
        );
        Shaderc.shaderc_compile_options_set_target_spirv(this.options, Shaderc.shaderc_spirv_version_1_5);
        Shaderc.shaderc_compile_options_set_optimization_level(this.options, Shaderc.shaderc_optimization_level_performance);
    }

    public ByteBuffer compileToSpirv(String name, String glslSource, Stage stage) {
        if (this.closed) {
            throw new IllegalStateException("VkShaderCompiler already closed");
        }
        ByteBuffer srcBuf = MemoryUtil.memUTF8(glslSource, false);
        long result;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            result = Shaderc.shaderc_compile_into_spv(
                    this.compiler,
                    srcBuf,
                    stage.shadercKind,
                    stack.UTF8(name),
                    stack.UTF8("main"),
                    this.options
            );
        } finally {
            MemoryUtil.memFree(srcBuf);
        }
        if (result == 0L) {
            throw new IllegalStateException("[Voxy/Vulkan] shaderc_compile_into_spv returned null for " + name);
        }
        try {
            int status = Shaderc.shaderc_result_get_compilation_status(result);
            if (status != Shaderc.shaderc_compilation_status_success) {
                String err = Shaderc.shaderc_result_get_error_message(result);
                Logger.error("[Voxy/Vulkan] Shader compilation failed (" + name + "):\n" + err);
                try {
                    Files.writeString(Path.of("VOXY_VK_SHADER_DUMP.txt"), "// " + name + "\n" + glslSource);
                } catch (IOException ignored) {
                }
                throw new IllegalStateException("Shader compilation failed for " + name + ": " + err);
            }
            long warnings = Shaderc.shaderc_result_get_num_warnings(result);
            if (warnings > 0) {
                Logger.warn("[Voxy/Vulkan] Shader warnings (" + name + "): " + Shaderc.shaderc_result_get_error_message(result));
            }
            ByteBuffer src = Shaderc.shaderc_result_get_bytes(result);
            if (src == null || src.remaining() == 0) {
                throw new IllegalStateException("Empty SPIR-V output for " + name);
            }
            ByteBuffer copy = MemoryUtil.memAlloc(src.remaining());
            copy.put(src).flip();
            return copy;
        } finally {
            Shaderc.shaderc_result_release(result);
        }
    }

    public long createShaderModule(String name, String glslSource, Stage stage) {
        ByteBuffer spirv = compileToSpirv(name, glslSource, stage);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkShaderModuleCreateInfo info = VkShaderModuleCreateInfo.calloc(stack)
                    .sType(VK10.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
                    .pCode(spirv);
            LongBuffer pModule = stack.mallocLong(1);
            VkContext.checkVk(
                    VK10.vkCreateShaderModule(this.ctx.device(), info, null, pModule),
                    "vkCreateShaderModule(" + name + ")"
            );
            return pModule.get(0);
        } finally {
            MemoryUtil.memFree(spirv);
        }
    }

    @Override
    public void close() {
        if (this.closed) return;
        this.closed = true;
        Shaderc.shaderc_compile_options_release(this.options);
        Shaderc.shaderc_compiler_release(this.compiler);
    }
}

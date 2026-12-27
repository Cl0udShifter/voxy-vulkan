package me.cortex.voxy.client.core.vk.compute;

import me.cortex.voxy.client.core.gl.shader.ShaderLoader;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Loads Voxy GLSL shaders (supporting #import <ns:path>) and injects preprocessor defines
 * in a clean Vulkan GLSL 460 header suitable for Shaderc SPIR-V compilation.
 */
public final class VkShaderSource {
    private final String resourceId;
    private final Map<String, String> defines = new LinkedHashMap<>();
    private final Map<String, String> replacements = new LinkedHashMap<>();

    private VkShaderSource(String resourceId) {
        this.resourceId = resourceId;
    }

    public static VkShaderSource of(String resourceId) {
        return new VkShaderSource(resourceId);
    }

    public VkShaderSource define(String name) {
        this.defines.put(name, "");
        return this;
    }

    public VkShaderSource define(String name, int value) {
        this.defines.put(name, Integer.toString(value));
        return this;
    }

    public VkShaderSource define(String name, String value) {
        this.defines.put(name, value);
        return this;
    }

    public VkShaderSource defineIf(String name, boolean condition) {
        if (condition) {
            this.defines.put(name, "");
        }
        return this;
    }

    public VkShaderSource defineIf(String name, boolean condition, int value) {
        if (condition) {
            this.defines.put(name, Integer.toString(value));
        }
        return this;
    }

    public VkShaderSource replace(String target, String replacement) {
        this.replacements.put(target, replacement);
        return this;
    }

    public String build() {
        String raw = ShaderLoader.parse(this.resourceId);
        // ShaderLoader.parse always prepends "#version 460 core\n"
        int firstNewline = raw.indexOf('\n');
        String header = firstNewline >= 0 ? raw.substring(0, firstNewline + 1) : "#version 460 core\n";
        String body = firstNewline >= 0 ? raw.substring(firstNewline + 1) : raw;

        StringBuilder sb = new StringBuilder(raw.length() + this.defines.size() * 32);
        sb.append(header);

        // Preserve any #extension lines at the very top of the shader (GLSL requires #extension before non-preprocessor tokens)
        StringBuilder extLines = new StringBuilder();
        StringBuilder restBody = new StringBuilder();
        for (String line : body.split("\n", -1)) {
            String trimmed = line.trim();
            if (trimmed.startsWith("#extension")) {
                extLines.append(line).append('\n');
            } else {
                restBody.append(line).append('\n');
            }
        }
        sb.append(extLines);
        sb.append("#define VOXY_VULKAN 1\n");
        for (var entry : this.defines.entrySet()) {
            if (entry.getValue().isEmpty()) {
                sb.append("#define ").append(entry.getKey()).append('\n');
            } else {
                sb.append("#define ").append(entry.getKey()).append(' ').append(entry.getValue()).append('\n');
            }
        }
        sb.append(restBody);
        String out = sb.toString();
        for (var entry : this.replacements.entrySet()) {
            out = out.replace(entry.getKey(), entry.getValue());
        }
        return out;
    }
}

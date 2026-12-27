#version 460 core

#define BLOCK_MODEL_TEXTURE_BINDING 6
#ifdef PATCHED_SHADER
#define MODEL_BUFFER_BINDING 2
#import <voxy:lod/block_model.glsl>
#endif
#import <voxy:vk/mdic/bindings.glsl>
#import <voxy:lod/lighting.glsl>
#import <voxy:util/depthutils.glsl>

layout(set = 0, binding = 8) uniform sampler2D depthBoundTex;

layout(location = 0) in flat uvec4 interData;
layout(location = 1) in vec2 uv;

#ifndef PATCHED_SHADER
layout(location = 0) out vec4 outColour;
#endif

vec4 uint2vec4RGBA(uint colour) {
    return vec4((uvec4(colour) >> uvec4(24u, 16u, 8u, 0u)) & uvec4(0xFFu)) / 255.0;
}

uint tintingState() {
    return (interData.x >> 2u) & 3u;
}

bool useDiscard() {
    return (interData.x & 1u) == 1u;
}

uint getFace() {
    return (interData.x >> 4u) & 7u;
}

uint getModelId() {
    return interData.x >> 16u;
}

vec2 getBaseUV() {
    uint face = getFace();
    uint modelId = getModelId();
    vec2 modelUV = vec2(modelId & 0xFFu, (modelId >> 8u) & 0xFFu) * (1.0 / 256.0);
    return modelUV + (vec2(face >> 1u, face & 1u) * (1.0 / (vec2(3.0, 2.0) * 256.0)));
}

bool isTintedFromTexture(vec2 texUv) {
    vec4 colour = textureLod(blockModelAtlas, texUv, 0.0);
    uint alpha = uint(colour.a * 255.0);
    return (alpha & 1u) == 1u;
}

vec4 computeTint(vec2 texUv) {
    uint tintingFunction = tintingState();
    bool tint = tintingFunction == 2u;
    if (tintingFunction == 1u) {
        tint = isTintedFromTexture(texUv);
    }
    return mix(vec4(1.0), uint2vec4RGBA(interData.z).yzwx, bvec4(tint));
}

#ifdef PATCHED_SHADER
struct VoxyFragmentParameters {
    vec4 sampledColour;
    vec2 tile;
    vec2 uv;
    uint face;
    uint modelId;
    vec2 lightMap;
    vec4 tinting;
    uint customId;
};

void voxy_emitFragment(VoxyFragmentParameters parameters);
#else
vec4 computeColour(vec2 texturePos, vec4 colour) {
    return (colour * computeTint(texturePos) * uint2vec4RGBA(interData.y))
            + vec4(0.0, 0.0, 0.0, float(interData.w & 0xFFu) / 255.0);
}
#endif

void main() {
    vec2 tile;
    vec2 uv2 = modf(uv, tile) * (1.0 / (vec2(3.0, 2.0) * 256.0));
    vec2 texPos = uv2 + getBaseUV();

    vec2 uvSmol = uv * (1.0 / (vec2(3.0, 2.0) * 256.0));
    vec2 dx = dFdx(uvSmol);
    vec2 dy = dFdy(uvSmol);
    vec4 colour = textureGrad(blockModelAtlas, texPos, dx, dy);

    #ifndef PATCHED_SHADER_ALLOW_DERIVATIVES
    if (gl_HelperInvocation) {
        return;
    }
    #endif

    if (any(notEqual(clamp(tile, vec2(0.0), vec2((interData.x >> 8u) & 0xFu, (interData.x >> 12u) & 0xFu)), tile))) {
        discard;
    }

    // Discard LOD fragments inside loaded vanilla chunk sections (matches OpenGL BoundRenderer)
    if (DEPTH_SCALAR_COMPARE(gl_FragCoord.z, texelFetch(depthBoundTex, ivec2(gl_FragCoord.xy), 0).r)) {
        discard;
    }

    #ifndef TRANSLUCENT
    colour.a = 1.0;
    if (useDiscard() && (textureLod(blockModelAtlas, texPos, 0.0).a <= 0.1)) {
        discard;
    }
    #else
    if (textureLod(blockModelAtlas, texPos, 0.0).a == 0.0) {
        discard;
    }
    #endif

    #ifndef PATCHED_SHADER
    outColour = computeColour(texPos, colour);
    #else
    uint modelId = getModelId();
    BlockModel model = modelData[modelId];
    vec4 tint = computeTint(texPos);
    uint face = getFace();
    face ^= uint((face & 1u) != uint(gl_FrontFacing != ((face >> 1u) != 0u)));
    voxy_emitFragment(VoxyFragmentParameters(colour, tile, texPos, face, modelId, getLightmapUv(interData.y), tint, model.customId));
    #endif
}

// Undefine depth macros before shaderpack fragment code is appended
#import <voxy:util/depthutils.glsl>

#version 460 core

#import <voxy:util/depthutils.glsl>

layout(set = 0, binding = 0, std140) uniform CompositeUniform {
    mat4 invVoxyProjMat;
    mat4 vanillaProjMat;
    vec4 endParams;
    vec4 fogColour;
    vec4 fadeParams;
};

layout(set = 0, binding = 1) uniform sampler2D voxyColourTex;
layout(set = 0, binding = 2) uniform sampler2D voxyDepthTex;

layout(location = 0) in vec2 UV;
layout(location = 0) out vec4 outColour;

vec3 rev3d(vec3 clip) {
    vec4 view = invVoxyProjMat * vec4(SCREEN2NDC(clip), 1.0);
    return view.xyz / view.w;
}

float projDepth(vec3 pos) {
    vec4 clip = vanillaProjMat * vec4(pos, 1.0);
    return clip.z / clip.w;
}

void main() {
    float depth = texture(voxyDepthTex, UV).r;
    if (depth == 0.0 || depth == 1.0) {
        discard;
    }

    vec4 colour = texture(voxyColourTex, UV);
    if (colour.a == 0.0) {
        discard;
    }

    vec3 point = rev3d(vec3(UV, depth));
    float outDepth = projDepth(point);
    outDepth = REDUCTION2(NDC_FAR + CLOSER_SIGN * (2.0 / float((1 << 24) - 1)), outDepth);
    outDepth = clamp(NDC2SCREEN_DEPTH(outDepth), 0.0, 1.0);
    gl_FragDepth = outDepth;

    #ifdef HAS_FOG
    if (fogColour.a > 0.0) {
        float fogLerp = clamp(fma(length(point), endParams.x, endParams.y), 0.0, endParams.z);
        colour.rgb = mix(colour.rgb, fogColour.rgb, fogLerp * fogColour.a);
    }
    #endif

    #ifdef HAS_FADE
    if (fadeParams.x > 0.0) {
        float len = fadeParams.x > 1.5 ? length(point) : length(point.xz);
        colour.a *= 1.0 - clamp(fma(len, fadeParams.z, fadeParams.y), 0.0, 1.0);
    }
    #endif

    outColour = colour;
}

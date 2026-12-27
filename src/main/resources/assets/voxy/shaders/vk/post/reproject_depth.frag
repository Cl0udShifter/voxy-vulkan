#version 460 core

#import <voxy:util/depthutils.glsl>

layout(set = 0, binding = 0, std140) uniform ReprojectDepthUniform {
    mat4 invProjMat;
    mat4 projMat;
};

layout(set = 0, binding = 1) uniform sampler2D depthTex;

layout(location = 0) in vec2 UV;

vec3 rev3d(vec3 clip) {
    vec4 view = invProjMat * vec4(SCREEN2NDC(clip), 1.0);
    return view.xyz / view.w;
}

float projDepth(vec3 pos) {
    vec4 view = projMat * vec4(pos, 1.0);
    return view.z / view.w;
}

void main() {
    float depth = texture(depthTex, UV).r;
    if (depth == 0.0 || depth == 1.0) {
        discard;
    }

    vec3 point = rev3d(vec3(UV, depth));
    depth = projDepth(point);
    depth = REDUCTION2(NDC_FAR + CLOSER_SIGN * (2.0 / ((1 << 24) - 1)), depth);
    depth = NDC2SCREEN_DEPTH(depth);
    gl_FragDepth = depth;
}

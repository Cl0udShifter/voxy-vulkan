#version 460 core

#import <voxy:util/depthutils.glsl>

layout(set = 0, binding = 0) uniform sampler2D mcDepthTex;

#ifdef USE_SCALE_FACTOR
layout(push_constant) uniform ScalePC {
    vec2 scaleFactor;
};
#endif

layout(location = 0) in vec2 UV;

void main() {
    #ifdef USE_SCALE_FACTOR
    float d = texture(mcDepthTex, UV * scaleFactor).r;
    #else
    float d = texture(mcDepthTex, UV).r;
    #endif
    if (d == FAR) {
        discard;
    }
    gl_FragDepth = NEAR;
}

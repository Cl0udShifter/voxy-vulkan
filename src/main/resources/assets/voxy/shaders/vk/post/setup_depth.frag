#version 460 core

#import <voxy:util/depthutils.glsl>

layout(set = 0, binding = 0) uniform sampler2D mcDepthTex;

layout(location = 0) in vec2 UV;

void main() {
    float d = texture(mcDepthTex, UV).r;
    if (d == FAR) {
        discard;
    }
    gl_FragDepth = NEAR;
}

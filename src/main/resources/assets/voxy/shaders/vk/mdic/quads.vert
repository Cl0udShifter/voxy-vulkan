#version 460 core
#extension GL_ARB_gpu_shader_int64 : enable

#ifdef GL_ARB_gpu_shader_int64
#define QUAD_DATA_USE_64_BIT
#endif

#define QUAD_BUFFER_BINDING 1
#define MODEL_BUFFER_BINDING 2
#define MODEL_COLOUR_BUFFER_BINDING 3
#define POSITION_SCRATCH_BINDING 4
#ifndef PATCHED_SHADER
#define LIGHTING_SAMPLER_BINDING 5
#endif

#import <voxy:lod/quad_format.glsl>
#import <voxy:lod/block_model.glsl>
#import <voxy:vk/mdic/bindings.glsl>
#import <voxy:lod/quad_util.glsl>

layout(location = 0) out flat uvec4 interData;
layout(location = 1) out vec2 uv;

vec2 taaShift();

void main() {
    taaOffset = taaShift();

    QuadData quad;
    uvec2 pos = positionBuffer[gl_BaseInstance];
    setupQuad(quad, quadData[uint(gl_VertexIndex) >> 2u], pos, (gl_VertexIndex & 3) == 1);

    uint cornerId = uint(gl_VertexIndex) & 3u;
    gl_Position = getQuadCornerPos(quad, cornerId);
    uv = getCornerUV(quad, cornerId);
    interData = quad.attributeData;
}

#ifndef TAA_PATCH
vec2 taaShift() { return vec2(0.0); }
#endif

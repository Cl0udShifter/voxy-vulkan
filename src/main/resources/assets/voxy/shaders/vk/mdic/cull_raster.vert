#version 460 core
#extension GL_ARB_gpu_shader_int64 : enable

#define VISIBILITY_ACCESS
#define SECTION_METADATA_BUFFER_BINDING 1
#define VISIBILITY_BUFFER_BINDING 2
#define INDIRECT_SECTION_LOOKUP_BINDING 3

#import <voxy:lod/section.glsl>
#import <voxy:vk/mdic/bindings.glsl>
#import <voxy:util/depthutils.glsl>

layout(location = 0) flat out uint outId;
layout(location = 1) flat out uint outValue;

vec2 taaShift();

void main() {
    uint sid = indirectLookup[gl_InstanceIndex];
    SectionMeta section = sectionData[sid];

    uint detail = extractDetail(section);
    ivec3 ipos = extractPosition(section);
    ivec3 aabbOffset = extractAABBOffset(section);
    ivec3 size = extractAABBSize(section);

    ivec3 pos = (((ipos << detail) - baseSectionPos) << 5);

    const float EXPANSION = 1.0;
    vec3 offset = vec3(aabbOffset) - EXPANSION;
    offset += vec3(gl_VertexIndex & 1, (gl_VertexIndex >> 2) & 1, (gl_VertexIndex >> 1) & 1) * (vec3(size) + 2.0 * EXPANSION);

    gl_Position = MVP * vec4(vec3(pos) + offset * float(1u << detail), 1.0);
    gl_Position.xy += taaShift() * gl_Position.w;
    gl_Position.z += (CLOSER_SIGN * 0.000001) * gl_Position.w;

    outId = sid;
    uint previous = visibilityData[sid] & 0x7fffffffu;
    bool wasVisibleLastFrame = previous == (frameId - 1u);
    outValue = (frameId & 0x7fffffffu) | (uint(wasVisibleLastFrame) << 31u);
}

#ifndef TAA_PATCH
vec2 taaShift() { return vec2(0.0); }
#endif

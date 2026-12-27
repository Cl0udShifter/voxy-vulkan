#version 460 core

#import <voxy:util/depthutils.glsl>

layout(set = 0, binding = 0, std140) uniform SceneUniform {
    mat4 MVP;
    ivec4 cameraBlockPos;
    vec4 negInnerBlock;
};

layout(set = 0, binding = 1, std430) restrict readonly buffer ChunkPosBuffer {
    ivec2 chunkPos[];
};

ivec3 unpackPos(ivec2 pos) {
    return ivec3(pos.y >> 10, (pos.x << 12) >> 12, ((pos.y << 22) | int(uint(pos.x) >> 10u)) >> 10);
}

bool shouldRender(ivec3 icorner) {
    vec3 corner = vec3(mix(mix(ivec3(0), icorner - 1, greaterThan(icorner - 1, ivec3(0))), icorner + 17, lessThan(icorner + 17, ivec3(0)))) - negInnerBlock.xyz;
    bool visible = (corner.x * corner.x + corner.z * corner.z) < (negInnerBlock.w * negInnerBlock.w);
    visible = visible && abs(corner.y) < negInnerBlock.w;
    return visible;
}

#ifdef TAA
vec2 getTAA();
#endif

void main() {
    uint id = (uint(gl_InstanceIndex) << 5u) + (uint(gl_VertexIndex) >> 3u);

    ivec3 origin = unpackPos(chunkPos[id]) * 16;
    origin -= cameraBlockPos.xyz;

    if (!shouldRender(origin)) {
        gl_Position = vec4(-100.0, -100.0, -100.0, 0.0);
        return;
    }

    ivec3 cubeCornerI = ivec3(gl_VertexIndex & 1, (gl_VertexIndex >> 2) & 1, (gl_VertexIndex >> 1) & 1) * 16;
    gl_Position = MVP * vec4(vec3(cubeCornerI + origin), 1.0);
    gl_Position.z += CLOSER_SIGN * 0.0005;

    #ifdef TAA
    gl_Position.xy += getTAA() * gl_Position.w;
    #endif
}

#import <voxy:util/depthutils.glsl>

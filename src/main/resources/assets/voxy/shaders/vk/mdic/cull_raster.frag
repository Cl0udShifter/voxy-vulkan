#version 460 core

layout(set = 0, binding = 2, std430) restrict buffer VisibilityBuffer {
    uint visibilityData[];
};

layout(early_fragment_tests) in;

layout(location = 0) flat in uint inId;
layout(location = 1) flat in uint inValue;

void main() {
    visibilityData[inId] = inValue;
}

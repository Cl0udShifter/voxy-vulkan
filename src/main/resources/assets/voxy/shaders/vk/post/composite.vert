#version 460 core

layout(location = 0) out vec2 UV;

void main() {
    // Fullscreen triangle covering [-1, 1] x [-1, 1] with UVs in [0, 1]
    vec2 pos = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    UV = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}

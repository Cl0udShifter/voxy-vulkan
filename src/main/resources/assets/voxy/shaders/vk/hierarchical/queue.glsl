#define SENTINAL_OUT_OF_BOUNDS uint(-1)

layout(push_constant) uniform QueuePush {
    uint queueIdx;
} pc;

layout(set = 0, binding = NODE_QUEUE_META_BINDING, std430) restrict buffer NodeQueueMeta {
    uvec4 nodeQueueMetadata[MAX_ITERATIONS];
};

layout(set = 0, binding = NODE_QUEUE_SOURCE_BINDING, std430) restrict readonly buffer NodeQueueSource {
    uint nodeQueueSource[];
};

layout(set = 0, binding = NODE_QUEUE_SINK_BINDING, std430) restrict writeonly buffer NodeQueueSink {
    uint nodeQueueSink[];
};

uint getCurrentNode() {
    if (nodeQueueMetadata[pc.queueIdx].w <= gl_GlobalInvocationID.x) {
        return SENTINAL_OUT_OF_BOUNDS;
    }
    return nodeQueueSource[gl_GlobalInvocationID.x];
}

uint nodePushIndex = uint(-1);

void pushNodesInit(uint nodeCount) {
    uint index = atomicAdd(nodeQueueMetadata[pc.queueIdx + 1u].w, nodeCount);
    uint inc = ((index + LOCAL_SIZE) >> LOCAL_SIZE_BITS) - (index >> LOCAL_SIZE_BITS);
    if (inc != 0u) {
        atomicAdd(nodeQueueMetadata[pc.queueIdx + 1u].x, inc);
    }
    nodePushIndex = index;
}

void pushNode(uint nodeId) {
    nodeQueueSink[nodePushIndex++] = nodeId;
}

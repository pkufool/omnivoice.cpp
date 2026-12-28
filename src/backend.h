#pragma once

#include "ggml-cpu.h"
#include "ggml-cpp.h"

#include <stdexcept>
#include <string>

// Each graph stays on one device. Reject unsupported operations before dispatch.
inline void allocate_graph(ggml_backend_t backend, ggml_gallocr_t alloc, ggml_cgraph * graph) {
    if (!ggml_backend_is_cpu(backend)) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            // Half-precision accumulation can change token predictions across
            // the transformer layers even when the weights are unchanged.
            if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT) {
                ggml_prec_set_acc(node, GGML_PREC_F32);
            }
            // Keep F32 inputs for sensitive codec layers when supported.
            // Some CUDA and Vulkan kernels only allow setting the accumulator.
            if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32) {
                const auto original = ggml_prec_get_src(node, 1);
                ggml_prec_set_src(node, GGML_PREC_F32, 1);
                if (ggml_backend_supports_op(backend, node)) continue;
                ggml_prec_set_src(node, original, 1);
            }
            if (!ggml_backend_supports_op(backend, node)) {
                throw std::runtime_error(std::string(ggml_backend_name(backend)) +
                        " does not support " + ggml_op_desc(node) + " for this model. Try the CPU backend.");
            }
        }
    }
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, graph)) {
        throw std::runtime_error("cannot allocate graph buffers");
    }
}

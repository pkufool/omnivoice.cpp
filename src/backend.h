#pragma once

#include "ggml-cpu.h"
#include "ggml-cpp.h"

#include <stdexcept>
#include <string>

// Each graph stays on one device. Check support before the Metal encoder
// encounters a shape or operation it cannot dispatch.
inline void allocate_graph(ggml_backend_t backend, ggml_gallocr_t alloc, ggml_cgraph * graph) {
    if (!ggml_backend_is_cpu(backend)) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            // Metal normally rounds the operands of even F32 matrix products
            // to half. Preserve the converter's sensitive F32 encoder layers.
            if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32) {
                ggml_prec_set_src(node, GGML_PREC_F32, 1);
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

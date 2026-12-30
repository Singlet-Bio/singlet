// SPDX-License-Identifier: MIT
// singlet/gpu/reduce/nmf/graph.h
//
// FactorGraph multi-modal NMF — not implemented.
//
// The _bind_kernels.hpp nmf_graph_factorize binding is gated behind
// SINGLET_GPU_BUILD_NMF_GRAPH (not set by default). This stub header exists
// so existing #includes compile without error.
//

#pragma once

// Intentionally empty.
// If code reaches here expecting FactorGraph symbols, it must define
// SINGLET_GPU_BUILD_NMF_GRAPH and provide its own implementation.

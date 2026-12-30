// Small cuBLASLt bridge for SM120. CUDA 13 can consume the same FP8 storage
// in both directions. PyTorch 2.10's _scaled_mm requires packed transposes.
#include <cublasLt.h>
#include <memory>

#if CUBLAS_VER_MAJOR < 13
#error Point CUDA_HOME at the CUDA 13.3 toolkit for native FP8 layouts
#endif

namespace {
struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t algo{};

    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};
}

#define CHECK(call) do { const auto status = (call); if (status) return int(status); } while (0)

// A and B denote the right and left operands in PyTorch's row-major layout.
// Compute C^T = A^T B^T using column-major descriptors. All dimensions in elements.
extern "C" int create_plan(Plan** out, int m, int n, int k, bool trans_a, bool trans_b,
                           bool fp8, unsigned char nv4, const void* scales, size_t* workspace) {
    auto p = std::make_unique<Plan>();
    CHECK(cublasLtCreate(&p->handle));
    CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    auto ta = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    auto tb = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (nv4) {
        const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const auto ptr = CUBLASLT_POINTER_MODE_DEVICE;
        CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                              &mode, sizeof(mode)));
        CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                              &mode, sizeof(mode)));
        // The heuristic query requires bound scale pointers. The actual
        // addresses for both operands are set at every matmul call.
        CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                              &scales, sizeof(scales)));
        CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                              &scales, sizeof(scales)));
        CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_POINTER_MODE,
                                              &ptr, sizeof(ptr)));
    }
    const auto dtype = nv4 ? CUDA_R_4F_E2M1 : fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    CHECK(cublasLtMatrixLayoutCreate(&p->a, dtype, trans_a ? k : n,
                                     trans_a ? n : k, trans_a ? k : n));
    CHECK(cublasLtMatrixLayoutCreate(&p->b, dtype, trans_b ? m : k,
                                     trans_b ? k : m, trans_b ? m : k));
    CHECK(cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, n, m, n));
    CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    if (!fp8) {
        const size_t limit = 32u << 20;
        CHECK(cublasLtMatmulPreferenceSetAttribute(p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &limit, sizeof(limit)));
    }
    // Exact SM120 shapes benchmarked on cuBLASLt 13.6. Keep the stock
    // heuristic for all other shapes, libraries and precisions.
    int selected = 0;
    if (nv4 == 2 && m == 16384 && cublasLtGetVersion() == 130600) {
        if (k == 1792 && (n == 7680 || n == 5376)) selected = 2;
        if (n == 1792 && (k == 3840 || k == 5376)) selected = 2;
        if (n == 1792 && k == 7680) selected = 6;
    }
    cublasLtMatmulHeuristicResult_t candidates[8]{};
    int count = 0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(p->handle, p->op, p->a, p->b, p->c, p->c,
                                         p->pref, selected ? 8 : 1, candidates, &count));
    if (!count) return CUBLAS_STATUS_NOT_SUPPORTED;
    p->algo = candidates[selected < count && !candidates[selected].state ? selected : 0];
    *workspace = p->algo.workspaceSize;
    *out = p.release();
    return 0;
}

extern "C" void free_plan(Plan* plan) { delete plan; }

// Block scales use the cuBLASLt tile layout. The tensor-wide scales have
// already been multiplied into alpha on the same CUDA stream.
extern "C" int nv4_gemm(Plan* p, const void* a, const void* b, void* c, const void* sa,
                        const void* sb, const float* alpha, const float* beta,
                        void* workspace, cudaStream_t stream) {
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
    CHECK(cublasLtMatmul(p->handle, p->op, alpha, a, p->a, b, p->b, beta, c, p->c,
                         c, p->c, &p->algo.algo, workspace, p->algo.workspaceSize, stream));
    return 0;
}

extern "C" int fp8_gemm(Plan* p, const void* a, const void* b, void* c, const float* sa,
                        const float* sb, cudaStream_t stream) {
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
    const float alpha = 1.f, beta = 0.f;
    CHECK(cublasLtMatmul(p->handle, p->op, &alpha, a, p->a, b, p->b, &beta, c, p->c,
                         c, p->c, &p->algo.algo, nullptr, 0, stream));
    return 0;
}

// C is read directly. The epilogue computes D = alpha * (A @ B) + beta * C
// in column-major coordinates and never copies the residual into D first.
extern "C" int bf16_gemm(Plan* p, const void* a, const void* b, const void* c, void* d,
                         float alpha, float beta, void* workspace, cudaStream_t stream) {
    CHECK(cublasLtMatmul(p->handle, p->op, &alpha, a, p->a, b, p->b, &beta, c, p->c,
                         d, p->c, &p->algo.algo, workspace, p->algo.workspaceSize, stream));
    return 0;
}

// As in fp8_gemm, the scales reside on the GPU. The optional residual
// stays BF16 through the fused epilogue.
extern "C" int fp8_addmm(Plan* p, const void* a, const void* b, const void* c, void* d,
                         const float* sa, const float* sb, float alpha, float beta,
                         cudaStream_t stream) {
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
    CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
    CHECK(cublasLtMatmul(p->handle, p->op, &alpha, a, p->a, b, p->b, &beta, c, p->c,
                         d, p->c, &p->algo.algo, nullptr, 0, stream));
    return 0;
}

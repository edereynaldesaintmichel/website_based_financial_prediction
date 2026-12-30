// Reuse the existing bridge's Plan definition and descriptors. During
// calibration the caller holds its plan lock. No dispatch occurs here.
#include "fast_mm.cpp"

extern "C" int pick(Plan* p, int rank, int expected, size_t* workspace, int* id) {
    cublasLtMatmulHeuristicResult_t options[32]{};
    int count = 0;
    if (rank >= 0) {
        auto status = cublasLtMatmulAlgoGetHeuristic(
            p->handle, p->op, p->a, p->b, p->c, p->c, p->pref, 32, options, &count);
        if (status != CUBLAS_STATUS_SUCCESS || rank >= count || options[rank].state)
            return -1;
        if (expected >= 0) {
            size_t written;
            int current = -1;
            status = cublasLtMatmulAlgoConfigGetAttribute(
                &options[rank].algo, CUBLASLT_ALGO_CONFIG_ID, &current, sizeof(current), &written);
            if (status || current != expected || options[rank].workspaceSize != 0)
                return -1;
        }
        p->algo = options[rank];
    }
    size_t written;
    *id = -1;
    cublasLtMatmulAlgoConfigGetAttribute(
        &p->algo.algo, CUBLASLT_ALGO_CONFIG_ID, id, sizeof(*id), &written);
    *workspace = p->algo.workspaceSize;
    return 0;
}

extern "C" int version() {
    return cublasLtGetVersion();
}

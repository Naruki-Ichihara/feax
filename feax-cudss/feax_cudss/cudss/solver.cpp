// Generated from spineax by tools/sync_from_spineax.py; edit there or in spineax.
#include <cstdint>
#include <memory>
#include <vector>
#include <complex>
#include <type_traits>
#include "cuda_runtime_api.h"
#include "nanobind/nanobind.h"
#include "xla/ffi/api/ffi.h"
#include "cudss.h"
#include <mutex>
#include <map>
#include <atomic>
#include <cstdlib>
#include <list>
#include <string>

namespace ffi = xla::ffi;
namespace nb = nanobind;

// Helper function for data types ==============================================
template <ffi::DataType T> cudaDataType_t get_cudss_data_type();
template<> cudaDataType_t get_cudss_data_type<ffi::F32>() { return CUDA_R_32F; }
template<> cudaDataType_t get_cudss_data_type<ffi::F64>() { return CUDA_R_64F; }
template<> cudaDataType_t get_cudss_data_type<ffi::C64>() { return CUDA_C_32F; }
template<> cudaDataType_t get_cudss_data_type<ffi::C128>() { return CUDA_C_64F; }

template <ffi::DataType T>
struct get_native_data_type;
template<> struct get_native_data_type<ffi::F32> { using type = float; };
template<> struct get_native_data_type<ffi::F64> { using type = double; };
template<> struct get_native_data_type<ffi::C64> { using type = std::complex<float>; };
template<> struct get_native_data_type<ffi::C128> { using type = std::complex<double>; };

template <ffi::DataType T>
constexpr ffi::DataType real_data_type =
    (T == ffi::F64 || T == ffi::C128) ? ffi::F64 : ffi::F32;

#define CUDSS_TOKEN_CHECK(call, msg) \
    do { \
        cudssStatus_t s_ = (call); \
        if (s_ != CUDSS_STATUS_SUCCESS) { \
            return ffi::Error::Internal( \
                std::string("feax-cudss token: cuDSS call failed (status ") + \
                std::to_string(static_cast<int>(s_)) + "): " msg); \
        } \
    } while (0)

#define CUDA_TOKEN_CHECK(call)                                  \
  do {                                                          \
    cudaError_t err_ = (call);                                  \
    if (err_ != cudaSuccess) {                                  \
      return ffi::Error::Internal(                              \
          std::string("feax-cudss token: CUDA call failed: ") + \
          cudaGetErrorString(err_));                            \
    }                                                           \
  } while (0)

static ffi::Error validate_ffi_device(const int64_t device_id) {
    int current_device = -1;
    cudaError_t status = cudaGetDevice(&current_device);
    if (status != cudaSuccess) {
        return ffi::Error::Internal(
            std::string("feax-cudss token: cudaGetDevice failed: ") +
            cudaGetErrorString(status));
    }
    if (current_device != device_id) {
        return ffi::Error::Internal(
            "feax-cudss token: configured device does not match the FFI stream device");
    }
    return ffi::Error::Success();
}

// MG device set, as an i64 attribute: bit d set = device d takes part, and
// the FFI stream's device (device_id) leads the list (cudssCreateMg requires
// the calling device to be device_indices[0]). 0 = single-GPU.
static ffi::Error decode_mg_mask(const int64_t mg_mask, const int64_t device_id,
                                 std::vector<int>* out) {
    out->clear();
    if (mg_mask == 0) return ffi::Error::Success();
    if (mg_mask < 0 || !((mg_mask >> device_id) & 1)) {
        return ffi::Error::Internal(
            "feax-cudss token: invalid mg_mask (the FFI device must be one of the "
            "MG devices)");
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess) {
        return ffi::Error::Internal("feax-cudss token: cudaGetDeviceCount failed");
    }
    out->push_back(static_cast<int>(device_id));
    for (int d = 0; d < 63; ++d) {
        if (d == device_id || !((mg_mask >> d) & 1)) continue;
        if (d >= ndev) {
            return ffi::Error::Internal(
                "feax-cudss token: MG device " + std::to_string(d) +
                " does not exist (" + std::to_string(ndev) + " visible)");
        }
        out->push_back(d);
    }
    return ffi::Error::Success();
}

struct BatchFactorEntry {
    std::mutex operation_mu;
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t   data   = nullptr;
    cudssMatrix_t A = nullptr;
    cudssMatrix_t x_dummy = nullptr;
    cudssMatrix_t b_dummy = nullptr;
    cudaEvent_t done = nullptr;    // completion of this entry's last phase - keeps streams alive
    uint32_t fp[2] = {0, 0};       // structure fingerprint from analysis
    int64_t block_n = 0, block_nnz = 0, batch = 0;  // system N = batch*block_n
    size_t elem_size = 0;
    cudaDataType_t dtype = CUDA_R_64F;
    cudssMatrixType_t mtype = CUDSS_MTYPE_SYMMETRIC;
    cudssMatrixViewType_t mview = CUDSS_MVIEW_UPPER;
    int64_t device_id = 0;
    // Multi-GPU (cuDSS MG mode): the devices the factorization spans, the
    // FFI stream's device first. Empty = an ordinary single-GPU handle.
    std::vector<int> mg_devices;

    ~BatchFactorEntry() {
        int previous_device = -1;
        cudaGetDevice(&previous_device);
        cudaSetDevice(static_cast<int>(device_id));
        if (done) {
            cudaEventSynchronize(done);  // an in-progress phase must finish
            cudaEventDestroy(done);      // before the factors are freed below
        }
        if (A) cudssMatrixDestroy(A);
        if (b_dummy) cudssMatrixDestroy(b_dummy);
        if (x_dummy) cudssMatrixDestroy(x_dummy);
        if (data && handle) cudssDataDestroy(handle, data);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
        if (previous_device >= 0) cudaSetDevice(previous_device);
    }
};

// An id names ONE immutable numeric state, forever: analyze mints an id,
// every numeric phase renames its entry to a fresh id (rekey), and a call
// arriving with an id that is no longer resident — renamed away or LRU-
// evicted, the same thing from here — rebuilds the state it describes from
// its own operands (every phase call carries the full CSR data, zero-copy).
struct BatchTokenRegistry {
    std::mutex mu;
    std::map<int32_t, std::shared_ptr<BatchFactorEntry>> entries;
    std::list<int32_t> lru;  // front = most recently used
    std::atomic<int32_t> next_id{1};
    std::atomic<int64_t> rebuilds{0};

    static BatchTokenRegistry& instance() {
        static BatchTokenRegistry r;
        return r;
    }
    static size_t capacity() {
        const char* e = std::getenv("FEAX_CUDSS_FACTOR_CACHE");
        if (!e) e = std::getenv("SPINEAX_FACTOR_CACHE");
        if (e) { try { return std::stoul(e); } catch (...) {} }
        return 8;
    }
    // caller holds mu. The counter wraps (int32, ~2^31 mints); 0 and live
    // ids are skipped, so an id stays unique for as long as any plausible
    // token citing it survives.
    int32_t fresh_id_locked() {
        int32_t id;
        do { id = next_id.fetch_add(1); } while (id == 0 || entries.count(id));
        return id;
    }
    // Register under `id` (0 = mint fresh), evicting LRU overflow.
    int32_t insert(std::shared_ptr<BatchFactorEntry> entry, int32_t id = 0) {
        std::lock_guard<std::mutex> lk(mu);
        while (entries.size() >= capacity() && !lru.empty()) {
            int32_t old = lru.back();
            lru.pop_back();
            entries.erase(old);
        }
        if (id == 0) id = fresh_id_locked();
        entries[id] = std::move(entry);
        lru.push_front(id);
        return id;
    }
    // Rename a live entry: a numeric phase consumes its input state's name.
    int32_t rekey(int32_t old_id, const std::shared_ptr<BatchFactorEntry>& e) {
        std::lock_guard<std::mutex> lk(mu);
        entries.erase(old_id);
        lru.remove(old_id);
        int32_t id = fresh_id_locked();
        entries[id] = e;
        lru.push_front(id);
        return id;
    }
    bool release(int32_t id) {
        std::lock_guard<std::mutex> lk(mu);
        lru.remove(id);
        return entries.erase(id) > 0;
    }
    bool maps_to(int32_t id, const std::shared_ptr<BatchFactorEntry>& entry) {
        std::lock_guard<std::mutex> lk(mu);
        auto found = entries.find(id);
        return found != entries.end() && found->second == entry;
    }
    size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return entries.size();
    }
};

struct PhaseLease {
    std::shared_ptr<BatchFactorEntry> entry;
    std::unique_lock<std::mutex> operation_lk;
    int32_t token_id = 0;
};

template <ffi::DataType T>
static ffi::Error token_begin_phase(cudaStream_t stream,
                                    ffi::Buffer<ffi::S32>& token_buf,
                                    const int64_t device_id,
                                    PhaseLease* out) {
    if (auto err = validate_ffi_device(device_id); err.failure()) return err;
    int64_t count = token_buf.element_count();
    std::vector<int32_t> ids(count);
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(ids.data(), token_buf.typed_data(),
                                     count * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));
    for (int64_t i = 1; i < count; ++i) {
        if (ids[i] != ids[0]) {
            return ffi::Error::Internal(
                "feax-cudss token: batched token ids differ (" +
                std::to_string(ids[0]) + " vs " + std::to_string(ids[i]) +
                ") — stacked distinct single-system tokens cannot be batch-"
                "operated. Batch them at analysis time (vmap(analyze) or "
                "batch-shaped values) so they share one block-diagonal entry.");
        }
    }
    out->token_id = ids[0];
    while (true) {
        std::shared_ptr<BatchFactorEntry> e;
        auto& r = BatchTokenRegistry::instance();
        {
            std::lock_guard<std::mutex> lk(r.mu);
            auto it = r.entries.find(ids[0]);
            if (it != r.entries.end()) {
                r.lru.remove(ids[0]);
                r.lru.push_front(ids[0]);
                e = it->second;
            }
        }
        // Not resident (renamed away or evicted) is not an error: the caller
        // rebuilds from its own operands.
        if (!e) return ffi::Error::Success();

        std::unique_lock<std::mutex> operation_lk(e->operation_mu);
        // A numeric phase may have rekeyed this entry while this thread was
        // waiting. Retry the lookup so a diverged token rebuilds its own state.
        if (!r.maps_to(ids[0], e)) continue;
        if (e->device_id != device_id) {
            return ffi::Error::Internal(
                "feax-cudss token: payload device differs from its factorization");
        }
        if (e->dtype != get_cudss_data_type<T>()) {
            return ffi::Error::Internal(
                "feax-cudss token: dtype mismatch for token " +
                std::to_string(ids[0]));
        }
        if (count != 1 && count != e->batch) {
            return ffi::Error::Internal(
                "feax-cudss token: got " + std::to_string(count) +
                " token ids for an entry with batch size " +
                std::to_string(e->batch));
        }
        CUDA_TOKEN_CHECK(cudaStreamWaitEvent(stream, e->done, 0));
        if (e->mg_devices.empty()) {
            CUDSS_TOKEN_CHECK(cudssSetStream(e->handle, stream), "cudssSetStream");
        }
        out->entry = std::move(e);
        out->operation_lk = std::move(operation_lk);
        return ffi::Error::Success();
    }
}

template <ffi::DataType T>
static ffi::Error batch_token_repoint(
    BatchFactorEntry* e, cudaStream_t stream,
    ffi::Buffer<ffi::S32>& offsets_buf,     // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32>& columns_buf,     // (B*nnz,) expanded
    ffi::Buffer<ffi::U32>& fingerprint_buf, // uint32[2] structure checksum
    ffi::Buffer<T>& values_buf              // (B*nnz,) block values
) {
    const int64_t N = e->batch * e->block_n;
    const int64_t NNZ = e->batch * e->block_nnz;
    if ((int64_t)offsets_buf.element_count() != N + 1 ||
        (int64_t)columns_buf.element_count() != NNZ) {
        return ffi::Error::Internal(
            "feax-cudss token: structure size (" +
            std::to_string(offsets_buf.element_count()) + ", " +
            std::to_string(columns_buf.element_count()) +
            ") != expanded block system (" + std::to_string(N + 1) + ", " +
            std::to_string(NNZ) + ")");
    }
    if ((int64_t)values_buf.element_count() != NNZ) {
        return ffi::Error::Internal(
            "feax-cudss token: values size " +
            std::to_string(values_buf.element_count()) + " != batch*nnz = " +
            std::to_string(NNZ));
    }
    uint32_t fp[2] = {0, 0};
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(fp, fingerprint_buf.typed_data(),
                                     sizeof(fp), cudaMemcpyDeviceToHost,
                                     stream));
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));
    if (fp[0] != e->fp[0] || fp[1] != e->fp[1]) {
        return ffi::Error::Internal(
            "feax-cudss token: CSR structure fingerprint mismatch — the "
            "offsets/columns behind this token differ from the pattern that "
            "was analyzed. A FactorToken's structure is immutable (cuDSS's "
            "analysis and pivot order are tied to it); analyze the new "
            "pattern instead of editing the token's leaves.");
    }
    CUDSS_TOKEN_CHECK(cudssMatrixSetCsrPointers(e->A,
        offsets_buf.typed_data(), NULL, columns_buf.typed_data(),
        values_buf.typed_data()), "cudssMatrixSetCsrPointers");
    return ffi::Error::Success();
}

// One cuDSS phase on the entry. A single-GPU handle runs on the FFI stream.
// An MG handle runs on cuDSS's own per-device streams and returns only when
// the phase is done ("all phases in MG mode are synchronous"), so the FFI
// stream is drained first: the operands XLA produced on it must be ready.
static cudssStatus_t execute(BatchFactorEntry* e, cudaStream_t stream,
                             cudssPhase_t phase, cudssMatrix_t x,
                             cudssMatrix_t b) {
    if (e->mg_devices.empty()) {
        return cudssExecute(e->handle, phase, e->config, e->data, e->A, x, b);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return CUDSS_STATUS_EXECUTION_FAILED;
    }
    cudssStatus_t status =
        cudssExecute(e->handle, phase, e->config, e->data, e->A, x, b);
    // Drain every MG device before XLA reads the results.
    int previous_device = -1;
    cudaGetDevice(&previous_device);
    for (int d : e->mg_devices) {
        if (cudaSetDevice(d) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            status = CUDSS_STATUS_EXECUTION_FAILED;
        }
    }
    if (previous_device >= 0) cudaSetDevice(previous_device);
    return status;
}

// entry construction: cuDSS objects + block ANALYSIS ==========================
// The Python wrappers hand over the ALREADY-EXPANDED block-diagonal structure.
// Shared by analyze and by every phase's rebuild-on-miss path.
template <ffi::DataType T>
static ffi::Error create_entry(
    cudaStream_t stream,
    ffi::Buffer<T>& csr_values_buf,          // (B*nnz,) contiguous == block values
    ffi::Buffer<ffi::S32>& offsets_buf,      // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32>& columns_buf,      // (B*nnz,) expanded
    ffi::Buffer<ffi::U32>& fingerprint_buf,  // uint32[2] structure checksum
    const int64_t batch_size,
    const int64_t device_id,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t mg_mask,
    std::shared_ptr<BatchFactorEntry>* out
) {
    using nat = typename get_native_data_type<T>::type;
    if (auto err = validate_ffi_device(device_id); err.failure()) return err;

    auto e = std::make_shared<BatchFactorEntry>();
    CUDA_TOKEN_CHECK(cudaEventCreateWithFlags(&e->done, cudaEventDisableTiming));
    // The analyzed pattern's fingerprint: every later phase verifies its
    // structure content against this (see batch_token_repoint).
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(e->fp, fingerprint_buf.typed_data(),
                                     sizeof(e->fp), cudaMemcpyDeviceToHost,
                                     stream));
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));
    e->batch = batch_size;
    const int64_t N = offsets_buf.element_count() - 1;
    const int64_t NNZ = columns_buf.element_count();
    if (batch_size < 1 || N % batch_size != 0 || NNZ % batch_size != 0) {
        return ffi::Error::Internal(
            "feax-cudss token: expanded structure (" + std::to_string(N) +
            ", " + std::to_string(NNZ) + ") is not divisible by batch_size " +
            std::to_string(batch_size));
    }
    e->block_n = N / batch_size;
    e->block_nnz = NNZ / batch_size;
    if ((int64_t)csr_values_buf.element_count() != NNZ) {
        return ffi::Error::Internal(
            "feax-cudss token: values size " +
            std::to_string(csr_values_buf.element_count()) + " != batch*nnz = " +
            std::to_string(NNZ));
    }
    e->elem_size = sizeof(nat);
    e->dtype = get_cudss_data_type<T>();
    e->device_id = device_id;
    if (auto err = decode_mg_mask(mg_mask, device_id, &e->mg_devices);
        err.failure()) return err;

    switch (mtype_id) {
        case 0: e->mtype = CUDSS_MTYPE_GENERAL; break;
        case 1: e->mtype = CUDSS_MTYPE_SYMMETRIC; break;
        case 2: e->mtype = CUDSS_MTYPE_HERMITIAN; break;
        case 3: e->mtype = CUDSS_MTYPE_SPD; break;
        case 4: e->mtype = CUDSS_MTYPE_HPD; break;
        default: return ffi::Error::Internal(
            "feax-cudss token: invalid mtype_id (0 general, 1 symmetric, 2 hermitian, 3 spd, 4 hpd)");
    }
    switch (mview_id) {
        case 0: e->mview = CUDSS_MVIEW_FULL; break;
        case 1: e->mview = CUDSS_MVIEW_UPPER; break;
        case 2: e->mview = CUDSS_MVIEW_LOWER; break;
        default: return ffi::Error::Internal(
            "feax-cudss token: invalid mview_id (0 full, 1 upper, 2 lower)");
    }

    const bool mg = !e->mg_devices.empty();
    if (mg) {
        // MG mode: cuDSS runs every phase synchronously on per-device streams
        // of its own; mg_execute orders them after the FFI stream.
        int count = static_cast<int>(e->mg_devices.size());
        CUDSS_TOKEN_CHECK(cudssCreateMg(&e->handle, count, e->mg_devices.data()),
                          "cudssCreateMg");
        CUDSS_TOKEN_CHECK(cudssConfigCreate(&e->config), "cudssConfigCreate");
        // the config must name the same ordered devices (count first)
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_DEVICE_COUNT,
                                         &count, sizeof(count)),
                          "cudssConfigSet device count");
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_DEVICE_INDICES,
                                         e->mg_devices.data(),
                                         count * sizeof(int)),
                          "cudssConfigSet device indices");
    } else {
        CUDSS_TOKEN_CHECK(cudssCreate(&e->handle), "cudssCreate");
        CUDSS_TOKEN_CHECK(cudssSetStream(e->handle, stream), "cudssSetStream");
        CUDSS_TOKEN_CHECK(cudssConfigCreate(&e->config), "cudssConfigCreate");
    }
    int bits = static_cast<int>(emulation_bits);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT,
        &bits, sizeof(bits)), "cudssConfigSet emulation precision");
    auto downcast = static_cast<cudssDowncastFactorsMode_t>(downcast_id);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_DOWNCAST_FACTORS,
        &downcast, sizeof(downcast)), "cudssConfigSet factor precision");
    auto optimization = solve_only ? CUDSS_MEMORY_OPTIMIZATION_SOLVE_ONLY
                                   : CUDSS_MEMORY_OPTIMIZATION_DEFAULT;
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_MEMORY_OPTIMIZATION_SETTING,
        &optimization, sizeof(optimization)), "cudssConfigSet memory optimization");
    // Per-block inertia requires scalar pivots; cuDSS omits 2x2 off-diagonals.
    if ((mtype_id == 1 || mtype_id == 2) && reordering_id != 1 && reordering_id != 2) {
        auto pivot = CUDSS_PIVOT_DIAGONAL;
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_PIVOT_TYPE,
            &pivot, sizeof(pivot)), "cudssConfigSet pivot type");
    }
    if (reordering_id < 0 || reordering_id > CUDSS_REORDERING_ALG_NONE) {
        return ffi::Error::Internal(
            "feax-cudss token: invalid reordering_id (cudssReorderingAlg_t: "
            "0 default, 1 btf_colamd, 2 colamd, 3 amd, 4 nested_dissection, 5 none)");
    }
    if (mg && (reordering_id == CUDSS_REORDERING_ALG_BTF_COLAMD ||
               reordering_id == CUDSS_REORDERING_ALG_COLAMD)) {
        return ffi::Error::Internal(
            "feax-cudss token: cuDSS MG mode does not support the btf_colamd / "
            "colamd reorderings");
    }
    if (reordering_id) {
        auto alg = static_cast<cudssReorderingAlg_t>(reordering_id);
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_REORDERING_ALG,
                                         &alg, sizeof(alg)), "cudssConfigSet reordering");
    }
    if (memory_id != 0 && memory_id != 1) {
        return ffi::Error::Internal(
            "feax-cudss token: invalid memory_id (0 device, 1 hybrid host+device)");
    }
    if (memory_id) {
        int hybrid = 1;
        CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_HYBRID_MEMORY_MODE,
                                         &hybrid, sizeof(hybrid)), "cudssConfigSet hybrid memory");
    }
    CUDSS_TOKEN_CHECK(cudssDataCreate(e->handle, &e->data), "cudssDataCreate");

    // Point the descriptor at THIS call's buffers; every later phase repoints
    // at its own call's buffers before executing (zero-copy discipline).
    CUDSS_TOKEN_CHECK(cudssMatrixCreateCsr(&e->A, N, N, NNZ,
        const_cast<int32_t*>(offsets_buf.typed_data()), NULL,
        const_cast<int32_t*>(columns_buf.typed_data()),
        const_cast<nat*>(csr_values_buf.typed_data()),
        CUDA_R_32I, CUDA_R_32I, e->dtype,
        e->mtype, e->mview, CUDSS_BASE_ZERO), "cudssMatrixCreateCsr");

    // Placeholder dense descriptors: ANALYSIS/FACTORIZATION never dereference
    // x/b data, but the API requires the objects. The (stale after this call)
    // pointer is never read.
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&e->b_dummy, N, 1, N,
        const_cast<nat*>(csr_values_buf.typed_data()),
        e->dtype, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn b (dummy)");
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&e->x_dummy, N, 1, N,
        const_cast<nat*>(csr_values_buf.typed_data()),
        e->dtype, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn x (dummy)");

    CUDSS_TOKEN_CHECK(execute(e.get(), stream, CUDSS_PHASE_ANALYSIS,
        e->x_dummy, e->b_dummy), "cudssExecute analysis");
    *out = std::move(e);
    return ffi::Error::Success();
}

// Write `id` to every slot of the token result buffer (1 or B equal copies).
static ffi::Error token_write_id(cudaStream_t stream,
                                 ffi::ResultBuffer<ffi::S32>& token_buf,
                                 int32_t id) {
    std::vector<int32_t> ids(token_buf->element_count(), id);
    CUDA_TOKEN_CHECK(cudaMemcpyAsync(token_buf->typed_data(), ids.data(),
                                     ids.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    CUDA_TOKEN_CHECK(cudaStreamSynchronize(stream));  // ids is a stack local
    return ffi::Error::Success();
}

// analyze: fresh entry, ANALYSIS only =========================================
template <ffi::DataType T>
static ffi::Error PbatchTokenAnalyze(
    cudaStream_t stream,
    ffi::Buffer<T> csr_values_buf,
    ffi::Buffer<ffi::S32> offsets_buf,
    ffi::Buffer<ffi::S32> columns_buf,
    ffi::Buffer<ffi::U32> fingerprint_buf,
    ffi::ResultBuffer<ffi::S32> token_buf,  // int32[1]
    const int64_t batch_size,
    const int64_t device_id,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t mg_mask
) {
    std::shared_ptr<BatchFactorEntry> e;
    if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                   columns_buf, fingerprint_buf, batch_size,
                                   device_id, mtype_id, mview_id,
                                   reordering_id, memory_id, emulation_bits,
                                   downcast_id, solve_only, mg_mask, &e);
        err.failure()) return err;
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));
    int32_t id = BatchTokenRegistry::instance().insert(std::move(e));
    return token_write_id(stream, token_buf, id);
}

// factorize / refactorize: block numeric phase ================================
template <ffi::DataType T, bool kRefactorize>
static ffi::Error PbatchTokenNumeric(
    cudaStream_t stream,
    ffi::Buffer<ffi::S32> token_in,         // 1 or B equal ids
    ffi::Buffer<ffi::S32> offsets_buf,      // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32> columns_buf,      // (B*nnz,) expanded
    ffi::Buffer<ffi::U32> fingerprint_buf,  // uint32[2] structure checksum
    ffi::Buffer<T> csr_values_buf,          // (B*nnz,)
    ffi::ResultBuffer<ffi::S32> token_out,  // same count, FRESH id
    const int64_t device_id,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t mg_mask
) {
    auto& r = BatchTokenRegistry::instance();
    PhaseLease lease;
    if (auto err = token_begin_phase<T>(stream, token_in, device_id, &lease);
        err.failure()) return err;
    auto& e = lease.entry;

    const bool rebuilt = !e;
    if (rebuilt) {
        // Input state not resident: rebuild from this call's own buffers.
        // The old pivot order went with the old entry, so a refactorize
        // rebuild is a fresh full factorization too. The expanded structure
        // IS the system here, hence batch_size 1.
        if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                       columns_buf, fingerprint_buf, 1,
                                       device_id, mtype_id, mview_id,
                                       reordering_id, memory_id, emulation_bits,
                                       downcast_id, solve_only, mg_mask, &e);
            err.failure()) return err;
        r.rebuilds.fetch_add(1);
    } else {
        if (auto err = batch_token_repoint<T>(e.get(), stream, offsets_buf,
                                              columns_buf, fingerprint_buf,
                                              csr_values_buf); err.failure()) return err;
    }
    CUDSS_TOKEN_CHECK(execute(e.get(), stream,
        (kRefactorize && !rebuilt) ? CUDSS_PHASE_REFACTORIZATION
                                   : CUDSS_PHASE_FACTORIZATION,
        e->x_dummy, e->b_dummy),
        "cudssExecute factorization");
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));

    // A numeric phase consumes its input state's name: the entry moves to a
    // fresh id, so every id ever handed out names one immutable state.
    int32_t new_id = rebuilt ? r.insert(e) : r.rekey(lease.token_id, e);
    return token_write_id(stream, token_out, new_id);
}

// solve: block SOLVE (multi-RHS via the layout identity on the block system)
template <ffi::DataType T>
static ffi::Error PbatchTokenSolve(
    cudaStream_t stream,
    ffi::Buffer<ffi::S32> token_in,         // 1 or B equal ids
    ffi::Buffer<ffi::S32> offsets_buf,      // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32> columns_buf,      // (B*nnz,) expanded
    ffi::Buffer<ffi::U32> fingerprint_buf,  // uint32[2] structure checksum
    ffi::Buffer<T> csr_values_buf,          // (B*nnz,) — last-factorized values
    ffi::Buffer<T> b_values_buf,            // (B*n,) or (R, B*n) row-major
    ffi::ResultBuffer<T> out_values_buf,
    const int64_t device_id,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t solve_mode,
    const int64_t mg_mask
) {
    PhaseLease lease;
    if (auto err = token_begin_phase<T>(stream, token_in, device_id, &lease);
        err.failure()) return err;
    auto& e = lease.entry;

    if (!e) {
        // Not resident: rebuild the token's state — its values buffer is by
        // contract the values that produced its factors — and heal in place
        // under the caller's id, so later solves of this token hit.
        if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                       columns_buf, fingerprint_buf, 1,
                                       device_id, mtype_id, mview_id,
                                       reordering_id, memory_id, emulation_bits,
                                       downcast_id, solve_only, mg_mask, &e);
            err.failure()) return err;
        CUDSS_TOKEN_CHECK(execute(e.get(), stream, CUDSS_PHASE_FACTORIZATION,
            e->x_dummy, e->b_dummy),
            "cudssExecute factorization (rebuild)");
        auto& r = BatchTokenRegistry::instance();
        r.rebuilds.fetch_add(1);
        r.insert(e, lease.token_id);
    } else {
        // SOLVE never reads A's values (feax-cudss runs cuDSS-internal IR
        // permanently OFF; refinement is JAX-side in _refined_solve), but
        // repointing at this call's live buffers keeps every path
        // zero-copy-safe and fingerprint-checked.
        if (auto err = batch_token_repoint<T>(e.get(), stream, offsets_buf,
                                              columns_buf, fingerprint_buf,
                                              csr_values_buf); err.failure()) return err;
    }
    const int64_t N = e->batch * e->block_n;
    if (N == 0 || (int64_t)b_values_buf.element_count() % N != 0) {
        return ffi::Error::Internal(
            "feax-cudss token: rhs size " +
            std::to_string(b_values_buf.element_count()) +
            " is not a multiple of batch*n = " + std::to_string(N));
    }
    int64_t nrhs = b_values_buf.element_count() / N;

    // Set every solve under the entry lock; transformed tokens share factors.
    auto mode = static_cast<cudssSolveMode_t>(solve_mode);
    CUDSS_TOKEN_CHECK(cudssConfigSet(e->config, CUDSS_CONFIG_SOLVE_MODE,
        &mode, sizeof(mode)), "cudssConfigSet solve mode");

    cudssMatrix_t bmat = nullptr, xmat = nullptr;
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&bmat, N, nrhs, N,
        const_cast<typename get_native_data_type<T>::type*>(b_values_buf.typed_data()),
        e->dtype, CUDSS_LAYOUT_COL_MAJOR), "cudssMatrixCreateDn b (solve)");
    CUDSS_TOKEN_CHECK(cudssMatrixCreateDn(&xmat, N, nrhs, N,
        out_values_buf->typed_data(), e->dtype, CUDSS_LAYOUT_COL_MAJOR),
        "cudssMatrixCreateDn x (solve)");

    cudssStatus_t solve_status = execute(e.get(), stream, CUDSS_PHASE_SOLVE,
                                         xmat, bmat);
    cudssMatrixDestroy(bmat);
    cudssMatrixDestroy(xmat);
    if (solve_status != CUDSS_STATUS_SUCCESS) {
        return ffi::Error::Internal(
            "feax-cudss token: cuDSS solve failed (status " +
            std::to_string(static_cast<int>(solve_status)) + ")");
    }
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));
    return ffi::Error::Success();
}

// query: read every cuDSS data item from a factorized token ===================
static constexpr int64_t kNdPartitionTreeSize = (1 << 10) - 1;  // nd_nlevels=10 default

template <ffi::DataType T>
static ffi::Error PbatchTokenQuery(
    cudaStream_t stream,
    ffi::Buffer<ffi::S32> token_in,                    // 1 or B equal ids
    ffi::Buffer<ffi::S32> offsets_buf,                 // (B*n + 1,) expanded
    ffi::Buffer<ffi::S32> columns_buf,                 // (B*nnz,) expanded
    ffi::Buffer<ffi::U32> fingerprint_buf,             // uint32[2] structure checksum
    ffi::Buffer<T> csr_values_buf,                     // (B*nnz,) — last-factorized values
    ffi::ResultBuffer<ffi::S64> lu_nnz_buf,            // [1]
    ffi::ResultBuffer<ffi::S32> npivots_buf,           // [1]
    ffi::ResultBuffer<ffi::S32> inertia_buf,           // [2] cuDSS native (block-global)
    ffi::ResultBuffer<ffi::S32> perm_reorder_row_buf,  // [N]
    ffi::ResultBuffer<ffi::S32> perm_reorder_col_buf,  // [N]
    ffi::ResultBuffer<ffi::S32> perm_row_buf,          // [N] (reordering alg 1/2 only)
    ffi::ResultBuffer<ffi::S32> perm_col_buf,          // [N] (reordering alg 1/2 only)
    ffi::ResultBuffer<ffi::S32> perm_matching_buf,     // [N]
    ffi::ResultBuffer<T> diag_buf,                     // [N]
    ffi::ResultBuffer<real_data_type<T>> scale_row_buf, // [N]
    ffi::ResultBuffer<real_data_type<T>> scale_col_buf, // [N]
    ffi::ResultBuffer<ffi::S32> nd_partition_tree_buf, // [kNdPartitionTreeSize]
    ffi::ResultBuffer<ffi::S32> nsuperpanels_buf,      // [1]
    ffi::ResultBuffer<ffi::S64> schur_shape_buf,       // [2]
    const int64_t device_id,
    const int64_t mtype_id,
    const int64_t mview_id,
    const int64_t reordering_id,
    const int64_t memory_id,
    const int64_t emulation_bits,
    const int64_t downcast_id,
    const int64_t solve_only,
    const int64_t mg_mask
) {
    PhaseLease lease;
    if (auto err = token_begin_phase<T>(stream, token_in, device_id, &lease);
        err.failure()) return err;
    auto& e = lease.entry;

    if (!e) {
        // Same heal as solve: rebuild the token's factorized state from its
        // own buffers, in place under the caller's id.
        if (auto err = create_entry<T>(stream, csr_values_buf, offsets_buf,
                                       columns_buf, fingerprint_buf, 1,
                                       device_id, mtype_id, mview_id,
                                       reordering_id, memory_id, emulation_bits,
                                       downcast_id, solve_only, mg_mask, &e);
            err.failure()) return err;
        CUDSS_TOKEN_CHECK(execute(e.get(), stream, CUDSS_PHASE_FACTORIZATION,
            e->x_dummy, e->b_dummy),
            "cudssExecute factorization (rebuild)");
        auto& r = BatchTokenRegistry::instance();
        r.rebuilds.fetch_add(1);
        r.insert(e, lease.token_id);
    } else {
        // repoint = size + structure-fingerprint validation (query reads no
        // buffers itself, but should reject tampered tokens like every phase)
        if (auto err = batch_token_repoint<T>(e.get(), stream, offsets_buf,
                                              columns_buf, fingerprint_buf,
                                              csr_values_buf); err.failure()) return err;
    }

    const int64_t N = e->batch * e->block_n;
    // The output buffers are sized by the caller's static token metadata; a
    // mismatch (e.g. query of a vmap-minted batch token from inside vmap)
    // must fail loudly rather than overrun the buffers.
    if ((int64_t)diag_buf->element_count() != N) {
        return ffi::Error::Internal(
            "feax-cudss token: query output size " +
            std::to_string(diag_buf->element_count()) +
            " != block system dimension " + std::to_string(N) +
            " (query is an eager/outer-level operation — call it outside "
            "vmap with batch-shaped token metadata)");
    }
    size_t written = 0;

    // host-side scalars: dataGet to host, then H2D into the result buffer;
    // zero on failure so Python always gets well-defined values
    #define QUERY_HOST_SCALAR(PARAM, TYPE, COUNT, BUF) \
        do { \
            TYPE tmp_[COUNT] = {}; \
            if (cudssDataGet(e->handle, e->data, PARAM, tmp_, sizeof(tmp_), \
                             &written) != CUDSS_STATUS_SUCCESS) { \
                for (int i_ = 0; i_ < (COUNT); ++i_) tmp_[i_] = 0; \
            } \
            CUDA_TOKEN_CHECK(cudaMemcpy((BUF)->typed_data(), tmp_, sizeof(tmp_), \
                                        cudaMemcpyHostToDevice)); \
        } while (0)

    // device-side arrays: dataGet writes the device buffer directly
    #define QUERY_DEVICE_ARRAY(PARAM, BUF, BYTES) \
        do { \
            if (cudssDataGet(e->handle, e->data, PARAM, (BUF)->typed_data(), \
                             (BYTES), &written) != CUDSS_STATUS_SUCCESS) { \
                CUDA_TOKEN_CHECK(cudaMemset((BUF)->typed_data(), 0, (BYTES))); \
            } \
        } while (0)

    QUERY_HOST_SCALAR(CUDSS_DATA_LU_NNZ, int64_t, 1, lu_nnz_buf);
    QUERY_HOST_SCALAR(CUDSS_DATA_NPIVOTS, int32_t, 1, npivots_buf);
    QUERY_HOST_SCALAR(CUDSS_DATA_INERTIA, int32_t, 2, inertia_buf);
    QUERY_HOST_SCALAR(CUDSS_DATA_NSUPERPANELS, int32_t, 1, nsuperpanels_buf);
    QUERY_HOST_SCALAR(CUDSS_DATA_SCHUR_SHAPE, int64_t, 2, schur_shape_buf);

    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_REORDER_ROW, perm_reorder_row_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_REORDER_COL, perm_reorder_col_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_ROW, perm_row_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_COL, perm_col_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_PERM_MATCHING, perm_matching_buf, N * sizeof(int32_t));
    QUERY_DEVICE_ARRAY(CUDSS_DATA_DIAG, diag_buf, N * (int64_t)e->elem_size);
    QUERY_DEVICE_ARRAY(CUDSS_DATA_SCALE_ROW, scale_row_buf, scale_row_buf->size_bytes());
    QUERY_DEVICE_ARRAY(CUDSS_DATA_SCALE_COL, scale_col_buf, scale_col_buf->size_bytes());
    // cuDSS >= 0.8 removed CUDSS_DATA_ELIMINATION_TREE; the nested-dissection
    // partition tree is its successor and exposes the same reordering structure.
    QUERY_DEVICE_ARRAY(CUDSS_DATA_ND_PARTITION_TREE, nd_partition_tree_buf,
                       kNdPartitionTreeSize * sizeof(int32_t));

    #undef QUERY_HOST_SCALAR
    #undef QUERY_DEVICE_ARRAY
    CUDA_TOKEN_CHECK(cudaEventRecord(e->done, stream));
    return ffi::Error::Success();
}

// token FFI handler definitions ===============================================
#define DEFINE_PBATCH_TOKEN_FFI_HANDLERS(TypeName, DataType) \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenAnalyze##TypeName, PbatchTokenAnalyze<DataType>, \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Attr<int64_t>("batch_size") \
            .Attr<int64_t>("device_id") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("mg_mask")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenFactorize##TypeName, (PbatchTokenNumeric<DataType, false>), \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Attr<int64_t>("device_id") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("mg_mask")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenRefactorize##TypeName, (PbatchTokenNumeric<DataType, true>), \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Attr<int64_t>("device_id") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("mg_mask")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenSolve##TypeName, PbatchTokenSolve<DataType>, \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<DataType>>() \
            .Attr<int64_t>("device_id") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("solve_mode") \
            .Attr<int64_t>("mg_mask")); \
    \
    XLA_FFI_DEFINE_HANDLER(kPbatchTokenQuery##TypeName, PbatchTokenQuery<DataType>, \
        ffi::Ffi::Bind() \
            .Ctx<ffi::PlatformStream<cudaStream_t>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::S32>>() \
            .Arg<ffi::Buffer<ffi::U32>>() \
            .Arg<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<ffi::S64>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<DataType>>() \
            .Ret<ffi::Buffer<real_data_type<DataType>>>() \
            .Ret<ffi::Buffer<real_data_type<DataType>>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S32>>() \
            .Ret<ffi::Buffer<ffi::S64>>() \
            .Attr<int64_t>("device_id") \
            .Attr<int64_t>("mtype_id") \
            .Attr<int64_t>("mview_id") \
            .Attr<int64_t>("reordering_id") \
            .Attr<int64_t>("memory_id") \
            .Attr<int64_t>("emulation_bits") \
            .Attr<int64_t>("downcast_id") \
            .Attr<int64_t>("solve_only") \
            .Attr<int64_t>("mg_mask"));

DEFINE_PBATCH_TOKEN_FFI_HANDLERS(f32, ffi::F32);
DEFINE_PBATCH_TOKEN_FFI_HANDLERS(f64, ffi::F64);
DEFINE_PBATCH_TOKEN_FFI_HANDLERS(c64, ffi::C64);
DEFINE_PBATCH_TOKEN_FFI_HANDLERS(c128, ffi::C128);

#define EXPORT_PBATCH_TOKEN_HANDLERS(m, TypeName) \
    m.def("token_handlers_" #TypeName, []() { \
        nb::dict d; \
        d["analyze"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenAnalyze##TypeName)); \
        d["factorize"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenFactorize##TypeName)); \
        d["refactorize"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenRefactorize##TypeName)); \
        d["solve"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenSolve##TypeName)); \
        d["query"] = nb::capsule(reinterpret_cast<void*>(kPbatchTokenQuery##TypeName)); \
        return d; \
    });

void register_csr_transpose_handlers(nb::module_& m);

// generate all nanobind modules! :)
NB_MODULE(pbatch_solve, m) {

    EXPORT_PBATCH_TOKEN_HANDLERS(m, f32);
    EXPORT_PBATCH_TOKEN_HANDLERS(m, f64);
    EXPORT_PBATCH_TOKEN_HANDLERS(m, c64);
    EXPORT_PBATCH_TOKEN_HANDLERS(m, c128);
    register_csr_transpose_handlers(m);

    m.def("token_release", [](int32_t id) {
        return BatchTokenRegistry::instance().release(id);
    });
    m.def("token_registry_size", []() {
        return BatchTokenRegistry::instance().size();
    });
    m.def("token_cache_capacity", []() {
        return BatchTokenRegistry::instance().capacity();
    });
    m.def("token_rebuild_count", []() {
        return BatchTokenRegistry::instance().rebuilds.load();
    });
    m.def("nd_partition_tree_size", []() {
        return kNdPartitionTreeSize;
    });
}

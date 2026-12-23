// Benchmark only. The caller owns the FP32 buffers for this synchronous call.
// A frozen, read-only TorchScript module is shared across all request workers.
#include <ATen/Parallel.h>
#include <ATen/ops/from_blob.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/jit/serialization/import.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

using Module = torch::jit::Module;
#define OCR_API extern "C" __declspec(dllexport)

namespace {
    // No exceptions or allocator ownership cross the C ABI. The caller copies
    // this diagnostic before making another native call on the same thread.
    const char* error(const char* text) noexcept {
        thread_local char buffer[4096];
        std::snprintf(buffer, sizeof(buffer), "%s", text);
        return buffer;
    }

    int configure(int threads) {
        at::set_num_interop_threads(1);
        at::set_num_threads(threads);
        return at::get_num_threads();
    }
}

OCR_API const char* ocr_load(const char* path, int threads, Module** result) noexcept {
    try {
        static const int intra = configure(threads);
        if (intra != threads || at::get_num_interop_threads() != 1)
            return error("Unexpected LibTorch thread configuration");
        auto model = std::make_unique<Module>(torch::jit::load(path, c10::Device(c10::kCPU)));
        model->eval();
        *result = model.release();
        return nullptr;
    } catch (const std::exception& e) { return error(e.what()); }
    catch (...) { return error("Unknown TorchScript load error"); }
}

OCR_API const char* ocr_forward(Module* model,
    float* input, const int64_t* input_shape, int input_rank,
    float* output, const int64_t* output_shape, int output_rank, int output_count) noexcept {
    try {
        // Each CLR worker needs its own OpenMP initialization and inference guard.
        at::internal::lazy_init_num_threads();
        c10::InferenceMode inference;
        const auto x = at::from_blob(input, at::IntArrayRef(input_shape, input_rank),
                                     at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
        const auto y = model->forward({x}).toTensor();
        if (!y.is_cpu() || y.scalar_type() != at::kFloat || y.numel() != output_count ||
            !y.sizes().equals(at::IntArrayRef(output_shape, output_rank)))
            return error("TorchScript returned an unexpected tensor device, dtype or shape");
        // DB mutates its map, and the host expects caller-owned row-major output.
        const auto contiguous = y.contiguous();
        std::memcpy(output, contiguous.data_ptr<float>(), sizeof(float) * output_count);
        return nullptr;
    } catch (const std::exception& e) { return error(e.what()); }
    catch (...) { return error("Unknown TorchScript forward error"); }
}

OCR_API void ocr_release(Module* model) noexcept {
    delete model;
}

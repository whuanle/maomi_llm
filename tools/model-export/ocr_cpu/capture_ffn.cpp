// Capture teacher features for fitting a narrower OvisOCR3 FFN, llama.cpp b13304.
#include "mtmd-helper.h"
#include <array>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Capture {
    std::array<std::ofstream, 24> files;
    std::array<size_t, 24> rows{};
    bool failed = false;
};

static bool capture(ggml_tensor * t, bool ask, void * opaque) {
    auto & c = *static_cast<Capture *>(opaque);
    if (t->op != GGML_OP_MUL_MAT) return false;
    int layer = -1;
    std::string name = t->src[0]->name;
    if (sscanf(name.c_str(), "blk.%d.", &layer) != 1 || layer < 0 || layer >= 24 ||
        name != "blk." + std::to_string(layer) + ".ffn_down.weight") return false;
    if (ask) return true;
    auto * a = t->src[1];
    if (!ggml_is_contiguous(a) || a->type != GGML_TYPE_F32 || a->ne[0] != 3584) {
        c.failed = true;
        return false;
    }
    std::vector<char> buf(ggml_nbytes(a));
    ggml_backend_tensor_get(a, buf.data(), 0, buf.size());
    c.files[layer].write(buf.data(), buf.size());
    c.rows[layer] += ggml_nrows(a);
    c.failed = !c.files[layer];
    return !c.failed;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::cerr << "capture model.f16.gguf mmproj-f16.gguf calibration.tsv new-directory\n";
        return 1;
    }
    std::ifstream samples(argv[3]);
    if (!samples) return 1;
    Capture c;
    for (int i=0; i<24; ++i) {
        auto path = std::string(argv[4]) + "/" + std::to_string(i) + ".f32";
        if (std::ifstream(path)) return 2;
        c.files[i].open(path, std::ios::binary);
        if (!c.files[i]) return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &c;
    auto * ctx = llama_init_from_model(model, cp);
    auto vp = mtmd_context_params_default();
    vp.use_gpu = false;
    vp.n_threads = 6;
    vp.image_min_tokens = 16;
    vp.image_max_tokens = 256;
    auto * vision = mtmd_init_from_file(argv[2], model, vp);
    if (!ctx || !vision) return 4;
    std::string line;
    int count = 0;
    while (std::getline(samples, line)) {
        auto sep = line.find('\t');
        if (sep == std::string::npos) return 5;
        llama_memory_clear(llama_get_memory(ctx), true);
        auto image = mtmd_helper_bitmap_init_from_file(vision, line.substr(0,sep).c_str(), false, mtmd_helper_init_opt_default());
        const mtmd_bitmap * bitmap = image.bitmap;
        if (!bitmap) return 6;
        std::string prompt = std::string("<|im_start|>user\n") + mtmd_default_marker() +
            "Read all the text in the image. Output only the original plain text in natural reading order.<|im_end|>\n<|im_start|>assistant\n" +
            line.substr(sep+1) + "<|im_end|>";
        mtmd_input_text text{prompt.c_str(),prompt.size(),true,true};
        auto * chunks = mtmd_input_chunks_init();
        if (mtmd_tokenize(vision, chunks, &text, &bitmap, 1)) return 7;
        llama_pos past = 0;
        if (mtmd_helper_eval_chunks(vision, ctx, chunks, 0, 0, 128, true, &past)) return 8;
        llama_synchronize(ctx);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(image.bitmap);
        std::cout << ++count << " samples, first/last layer rows " << c.rows[0] << "/" << c.rows[23] << std::endl;
        for (int i=0; i<24; ++i) {
            if (c.failed || !c.rows[i] || c.rows[i] != c.rows[0]) return 9;
        }
    }
    mtmd_free(vision);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    for (auto & file : c.files) {
        file.close();
        if (!file) return 9;
    }
    return count > 0 ? 0 : 10;
}

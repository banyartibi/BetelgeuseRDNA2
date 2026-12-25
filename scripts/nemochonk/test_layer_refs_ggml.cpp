// Phase A layer-level reference fixture runner on ggml CPU and CUDA using original checkpoint tensors.
// Reads compact float32/uint8/bf16 fixtures produced by test_layer_refs.py and dumps ggml outputs.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    const size_t n = (size_t) f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf(n);
    f.read((char *) buf.data(), (std::streamsize) n);
    return buf;
}

static void write_file(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char *) data, (std::streamsize) n);
}

static void run_dev(ggml_backend_t dev, const std::string & dir, const std::string & tag) {
    // 1. Router + latent + MXFP4 expert (blk.3: experts 0 and 511)
    {
        constexpr int64_t E = 3072, D = 768, F = 4096, N_EXP = 512, N_USED = 10;
        auto x_raw = read_file(dir + "/moe_x.f32");
        auto gate_w = read_file(dir + "/moe_gate_w.bf16");
        auto gate_b = read_file(dir + "/moe_gate_b.f32");
        auto lat_dn = read_file(dir + "/moe_lat_dn.bf16");
        auto lat_up = read_file(dir + "/moe_lat_up.bf16");
        auto r_norm = read_file(dir + "/moe_routed_norm.f32");
        auto sh_w1 = read_file(dir + "/moe_sh_w1.bf16");
        auto sh_w2 = read_file(dir + "/moe_sh_w2.bf16");
        auto exp_up = read_file(dir + "/moe_exp2_up.mxfp4"); // 2 experts: [0, 511] packed as [2]
        auto exp_dn = read_file(dir + "/moe_exp2_dn.mxfp4");

        ggml_init_params p = { 48 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * t_x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, 1);
        ggml_tensor * t_gw = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, N_EXP);
        ggml_tensor * t_gb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N_EXP);
        ggml_tensor * t_ld = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, D);
        ggml_tensor * t_lu = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, D, E);
        ggml_tensor * t_rn = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
        ggml_tensor * t_sw1 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, E, F);
        ggml_tensor * t_sw2 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, F, E);
        ggml_tensor * t_eu = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, D, F, 2);
        ggml_tensor * t_ed = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, F, D, 2);
        ggml_tensor * t_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);

        ggml_tensor * logits = ggml_mul_mat(ctx, t_gw, t_x);
        ggml_tensor * probs = ggml_sigmoid(ctx, logits);
        ggml_tensor * sel_p = ggml_add(ctx, probs, t_gb);
        ggml_tensor * topk = ggml_argsort_top_k(ctx, sel_p, N_USED);

        ggml_tensor * lat = ggml_mul_mat(ctx, t_ld, t_x);
        ggml_tensor * lat3 = ggml_reshape_3d(ctx, lat, D, 1, 1);
        ggml_tensor * eu_out = ggml_mul_mat_id(ctx, t_eu, lat3, t_ids);
        ggml_tensor * act = ggml_sqr(ctx, ggml_relu(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, eu_out, 1.0f / 16.0f)), 16.0f)));
        ggml_tensor * ed_out = ggml_mul_mat_id(ctx, t_ed, act, t_ids);
        ggml_tensor * lat_norm = ggml_mul(ctx, ggml_rms_norm(ctx, lat, 1e-5f), t_rn);
        ggml_tensor * lat_back = ggml_mul_mat(ctx, t_lu, lat_norm);
        ggml_tensor * sh_h = ggml_sqr(ctx, ggml_relu(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, t_sw1, t_x), 1.0f / 16.0f)), 16.0f)));
        ggml_tensor * sh_out = ggml_mul_mat(ctx, t_sw2, sh_h);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (ggml_tensor * o : { logits, probs, topk, lat, ed_out, lat_back, sh_out }) {
            ggml_build_forward_expand(gf, o);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(t_x, x_raw.data(), 0, x_raw.size());
        ggml_backend_tensor_set(t_gw, gate_w.data(), 0, gate_w.size());
        ggml_backend_tensor_set(t_gb, gate_b.data(), 0, gate_b.size());
        ggml_backend_tensor_set(t_ld, lat_dn.data(), 0, lat_dn.size());
        ggml_backend_tensor_set(t_lu, lat_up.data(), 0, lat_up.size());
        ggml_backend_tensor_set(t_rn, r_norm.data(), 0, r_norm.size());
        ggml_backend_tensor_set(t_sw1, sh_w1.data(), 0, sh_w1.size());
        ggml_backend_tensor_set(t_sw2, sh_w2.data(), 0, sh_w2.size());
        ggml_backend_tensor_set(t_eu, exp_up.data(), 0, exp_up.size());
        ggml_backend_tensor_set(t_ed, exp_dn.data(), 0, exp_dn.size());
        int32_t ids2[2] = { 0, 1 };
        ggml_backend_tensor_set(t_ids, ids2, 0, sizeof(ids2));

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);

        auto dump = [&](const char * name, ggml_tensor * t) {
            std::vector<uint8_t> b(ggml_nbytes(t));
            ggml_backend_tensor_get(t, b.data(), 0, b.size());
            write_file(dir + "/out_" + tag + "_" + name, b.data(), b.size());
        };
        dump("moe_logits.f32", logits);
        dump("moe_probs.f32", probs);
        dump("moe_topk.i32", topk);
        dump("moe_lat.f32", lat);
        dump("moe_exp2_out.f32", ed_out);
        dump("moe_lat_back.f32", lat_back);
        dump("moe_sh_out.f32", sh_out);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 2. GDP recurrent state parity: T=8 tokens vs single-token step-by-step (blk.0)
    {
        constexpr int64_t H = 24, D = 128, V = 64, R = 3, T = 8;
        auto q_raw = read_file(dir + "/gdp_q.f32"); // [D, H, T*R, 1]
        auto k_raw = read_file(dir + "/gdp_k.f32");
        auto v_raw = read_file(dir + "/gdp_v.f32");
        auto g_raw = read_file(dir + "/gdp_g.f32"); // [1, H, T*R, 1]
        auto b_raw = read_file(dir + "/gdp_b.f32"); // [1, H, T*R, 1]

        // Chunked T=8 run
        {
            ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T * R, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T * R, 1);
            ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T * R, 1);
            ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T * R, 1);
            ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T * R, 1);
            ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, 1);
            ggml_tensor * o = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, o);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
            ggml_backend_tensor_set(q, q_raw.data(), 0, q_raw.size());
            ggml_backend_tensor_set(k, k_raw.data(), 0, k_raw.size());
            ggml_backend_tensor_set(v, v_raw.data(), 0, v_raw.size());
            ggml_backend_tensor_set(g, g_raw.data(), 0, g_raw.size());
            ggml_backend_tensor_set(b, b_raw.data(), 0, b_raw.size());
            std::vector<float> sz(D * D * H, 0.0f);
            ggml_backend_tensor_set(s, sz.data(), 0, sz.size() * sizeof(float));
            ggml_backend_graph_compute(dev, gf);
            ggml_backend_synchronize(dev);
            std::vector<uint8_t> out(ggml_nbytes(o));
            ggml_backend_tensor_get(o, out.data(), 0, out.size());
            write_file(dir + "/out_" + tag + "_gdp_chunk.f32", out.data(), out.size());
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        // Step-by-step T=1 run (carrying recurrent state across 8 steps)
        {
            std::vector<float> state(D * D * H, 0.0f);
            std::vector<float> step_outs((size_t) D * H * T * R, 0.0f);
            for (int t = 0; t < T; ++t) {
                ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
                ggml_context * ctx = ggml_init(p);
                ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, R, 1);
                ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, R, 1);
                ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, R, 1);
                ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, R, 1);
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, R, 1);
                ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, 1);
                ggml_tensor * o = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, o);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
                const size_t qkv_step = (size_t) D * H * R * sizeof(float);
                const size_t gb_step = (size_t) H * R * sizeof(float);
                ggml_backend_tensor_set(q, q_raw.data() + t * qkv_step, 0, qkv_step);
                ggml_backend_tensor_set(k, k_raw.data() + t * qkv_step, 0, qkv_step);
                ggml_backend_tensor_set(v, v_raw.data() + t * qkv_step, 0, qkv_step);
                ggml_backend_tensor_set(g, g_raw.data() + t * gb_step, 0, gb_step);
                ggml_backend_tensor_set(b, b_raw.data() + t * gb_step, 0, gb_step);
                ggml_backend_tensor_set(s, state.data(), 0, state.size() * sizeof(float));
                ggml_backend_graph_compute(dev, gf);
                ggml_backend_synchronize(dev);
                std::vector<float> obuf((size_t) ggml_nelements(o));
                ggml_backend_tensor_get(o, obuf.data(), 0, obuf.size() * sizeof(float));
                const size_t out_elems = (size_t) D * H * R;
                std::memcpy(step_outs.data() + (size_t) t * out_elems, obuf.data(), out_elems * sizeof(float));
                std::memcpy(state.data(), obuf.data() + out_elems, state.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
            write_file(dir + "/out_" + tag + "_gdp_step.f32", step_outs.data(), step_outs.size() * sizeof(float));
            write_file(dir + "/out_" + tag + "_gdp_state.f32", state.data(), state.size() * sizeof(float));
        }
    }

    // 3. Sparse attention DSA lightning indexer + causal mask + top_k (N_KV=2560 > 2048, N_TOK=4)
    {
        constexpr int64_t H = 4, D = 128, N_KV = 2560, N_TOK = 4, TOPK = 2048;
        auto q_raw = read_file(dir + "/idx_q.f32");
        auto k_raw = read_file(dir + "/idx_k.f32");
        auto w_raw = read_file(dir + "/idx_w.f32");
        auto m_raw = read_file(dir + "/idx_mask.f16");
        ggml_init_params p = { 16 * ggml_tensor_overhead() + ggml_graph_overhead() + 65536, nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, N_TOK, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, N_KV, 1);
        ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, N_TOK, 1, 1);
        ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_KV, N_TOK, 1, 1);
        ggml_tensor * scores = ggml_lightning_indexer(ctx, q, k, w, m);
        ggml_tensor * topk = ggml_top_k(ctx, scores, TOPK);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, scores);
        ggml_build_forward_expand(gf, topk);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
        ggml_backend_tensor_set(q, q_raw.data(), 0, q_raw.size());
        ggml_backend_tensor_set(k, k_raw.data(), 0, k_raw.size());
        ggml_backend_tensor_set(w, w_raw.data(), 0, w_raw.size());
        ggml_backend_tensor_set(m, m_raw.data(), 0, m_raw.size());
        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        std::vector<uint8_t> sc(ggml_nbytes(scores)), tk(ggml_nbytes(topk));
        ggml_backend_tensor_get(scores, sc.data(), 0, sc.size());
        ggml_backend_tensor_get(topk, tk.data(), 0, tk.size());
        write_file(dir + "/out_" + tag + "_idx_scores.f32", sc.data(), sc.size());
        write_file(dir + "/out_" + tag + "_idx_topk.i32", tk.data(), tk.size());
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s FIXTURE_DIR\n", argv[0]);
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 6);
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    run_dev(cpu, argv[1], "cpu");
    run_dev(cuda, argv[1], "cuda");
    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    return 0;
}

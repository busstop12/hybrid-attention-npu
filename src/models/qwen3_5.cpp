#include "models.h"

#include <algorithm>

// Qwen3.5: hybrid architecture.
//   - "linear_attention" layers: Gated DeltaNet (conv1d + gated delta rule via wkv7)
//   - "full_attention" layers:   gated-output attention, q/k-norm, partial RoPE + interleaved MRoPE
//   - dense SwiGLU MLP on every layer; zero-centered RMSNorms (+1 baked at convert)

// Gated full-attention layer with output gate.
ggml_tensor * llm_build_qwen3_5::build_qwen3_5_attention_layer(
        ggml_tensor * cur, ggml_tensor * inp_pos, llm_graph_input_attn_kv * inp_attn,
        const llama_model & model, int il) {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head = hparams.n_embd_head_k;  // 256
    const int64_t n_head      = hparams.n_head(il);     // 8
    const int64_t n_head_kv   = hparams.n_head_kv(il);  // 2

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // q_proj produces [query | gate], each n_head * head_dim
    ggml_tensor * qg = build_lora_mm(layer.wq, cur);
    qg = ggml_reshape_3d(ctx0, qg, n_embd_head * 2, n_head, n_tokens);
    ggml_tensor * Qcur = ggml_cont(ctx0, ggml_view_3d(ctx0, qg, n_embd_head, n_head, n_tokens,
                                   qg->nb[1], qg->nb[2], 0));
    ggml_tensor * gate = ggml_cont(ctx0, ggml_view_3d(ctx0, qg, n_embd_head, n_head, n_tokens,
                                   qg->nb[1], qg->nb[2], n_embd_head * ggml_element_size(qg)));

    ggml_tensor * Kcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, cur), n_embd_head, n_head_kv, n_tokens);
    ggml_tensor * Vcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, cur), n_embd_head, n_head_kv, n_tokens);

    // q/k RMSNorm (zero-centered; +1 baked at convert)
    Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
    Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);

    // partial RoPE (n_rot < head_dim) + interleaved MRoPE
    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr, n_rot, sections, rope_type,
                           n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, n_rot, sections, rope_type,
                           n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // attention without o_proj (output gate is applied before o_proj)
    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));
    cur = build_attn(inp_attn, /*wo*/ nullptr, /*wo_b*/ nullptr,
                     Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    // cur: [n_head * head_dim, n_tokens]

    // output gate
    gate = ggml_reshape_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cur  = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));

    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "attn_out", il);
    return cur;
}

// Gated DeltaNet linear-attention layer. Mapped onto wkv7:
//   S_t = S_{t-1}(diag(w) + a b^T) + v k^T,  o_t = S_t r
// with w=alpha, k=beta*khat, v=v, a=khat, b=-alpha*beta*khat, r=qhat
// reproduces  S_t = alpha*S_{t-1}(I - beta*khat*khat^T) + beta*v*khat^T.
ggml_tensor * llm_build_qwen3_5::build_qwen3_5_linear_attn_layer(
        llm_graph_input_rs * inp, ggml_tensor * cur, const llama_model & model,
        const llama_ubatch & ubatch, int il) {
    const auto & layer = model.layers[il];
    const auto * mctx_cur = inp->mctx;
    const auto kv_head = mctx_cur->get_head();

    const int64_t d_conv    = hparams.ssm_d_conv;       // 4
    const int64_t d_state   = hparams.ssm_d_state;      // head dim = 128 (head_k_dim == head_v_dim)
    const int64_t n_head    = hparams.ssm_n_group;      // 16 (num k/v heads)
    const int64_t value_dim = hparams.ssm_d_inner;      // n_head * head_v_dim = 2048
    const int64_t key_dim   = n_head * d_state;         // n_head * head_k_dim = 2048
    const int64_t conv_dim  = value_dim + 2 * key_dim;  // q + k + v = 6144
    const int64_t head_dim  = d_state;                  // 128

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    conv = ggml_reshape_3d(ctx0, conv, d_conv - 1, conv_dim, n_seqs);

    cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], n_seq_tokens, n_seqs);

    // projections
    ggml_tensor * qkv   = build_lora_mm(layer.ssm_in_qkv, cur); // {conv_dim, n_seq_tokens, n_seqs}
    ggml_tensor * z     = build_lora_mm(layer.ssm_in_z,   cur); // {value_dim, ...}
    ggml_tensor * b_raw = build_lora_mm(layer.ssm_in_b,   cur); // {n_head, ...}
    ggml_tensor * a_raw = build_lora_mm(layer.ssm_in_a,   cur); // {n_head, ...}

    // causal depthwise conv over the qkv channels + SiLU (no bias in qwen3.5)
    {
        ggml_tensor * conv_x = ggml_concat(ctx0, conv, ggml_transpose(ctx0, qkv), 0);
        ggml_tensor * last_conv = ggml_view_3d(ctx0, conv_x, d_conv - 1, conv_dim, n_seqs,
                                               conv_x->nb[1], conv_x->nb[2], n_seq_tokens * conv_x->nb[0]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last_conv,
            ggml_view_1d(ctx0, conv_states_all, (d_conv - 1) * conv_dim * n_seqs,
                         kv_head * (d_conv - 1) * conv_dim * ggml_element_size(conv_states_all))));
        qkv = ggml_ssm_conv(ctx0, conv_x, layer.ssm_conv1d); // {conv_dim, n_seq_tokens, n_seqs}
        qkv = ggml_silu(ctx0, qkv);
    }

    // split q, k, v  (sizes key_dim, key_dim, value_dim)
    ggml_tensor * q = ggml_view_3d(ctx0, qkv, key_dim,   n_seq_tokens, n_seqs, qkv->nb[1], qkv->nb[2], 0);
    ggml_tensor * k = ggml_view_3d(ctx0, qkv, key_dim,   n_seq_tokens, n_seqs, qkv->nb[1], qkv->nb[2], key_dim * ggml_element_size(qkv));
    ggml_tensor * v = ggml_view_3d(ctx0, qkv, value_dim, n_seq_tokens, n_seqs, qkv->nb[1], qkv->nb[2], 2 * key_dim * ggml_element_size(qkv));

    // [.., n_seq_tokens, n_seqs] -> [head_dim, n_head, n_tokens]
    q = ggml_reshape_3d(ctx0, ggml_cont(ctx0, q), head_dim, n_head, n_tokens);
    k = ggml_reshape_3d(ctx0, ggml_cont(ctx0, k), head_dim, n_head, n_tokens);
    v = ggml_reshape_3d(ctx0, ggml_cont(ctx0, v), head_dim, n_head, n_tokens);

    // L2 normalize q, k (over head_dim)
    q = ggml_l2_norm(ctx0, q, 1e-6f);
    k = ggml_l2_norm(ctx0, k, 1e-6f);

    // beta = sigmoid(b);  g = A * softplus(a + dt_bias);  alpha = exp(g)
    ggml_tensor * beta = ggml_sigmoid(ctx0, b_raw);              // {n_head, n_seq_tokens, n_seqs}
    ggml_tensor * x    = ggml_add(ctx0, a_raw, layer.ssm_dt);    // a + dt_bias (broadcast over tokens)
    // softplus(x) = log(exp(x) + 1); a ones-tensor is exp(0*x)
    ggml_tensor * sp   = ggml_log(ctx0, ggml_add(ctx0, ggml_exp(ctx0, x),
                                                 ggml_exp(ctx0, ggml_scale(ctx0, x, 0.0f))));
    ggml_tensor * alpha = ggml_exp(ctx0, ggml_mul(ctx0, sp, layer.ssm_a)); // A = -exp(A_log)

    // reshape to [1, n_head, n_tokens] for broadcasting over head_dim
    beta  = ggml_reshape_3d(ctx0, ggml_cont(ctx0, beta),  1, n_head, n_tokens);
    alpha = ggml_reshape_3d(ctx0, ggml_cont(ctx0, alpha), 1, n_head, n_tokens);

    ggml_tensor * r_in = ggml_cont(ctx0, ggml_scale(ctx0, q, 1.0f / sqrtf((float) head_dim))); // qhat / sqrt(head_k_dim)
    ggml_tensor * k_in = ggml_cont(ctx0, ggml_mul(ctx0, k, beta));            // beta * khat
    ggml_tensor * v_in = ggml_cont(ctx0, v);                                  // v
    ggml_tensor * a_in = ggml_cont(ctx0, k);                                  // khat
    ggml_tensor * b_in = ggml_cont(ctx0, ggml_neg(ctx0, ggml_mul(ctx0, k_in, alpha))); // -alpha*beta*khat
    ggml_tensor * w_in = ggml_cont(ctx0, ggml_repeat(ctx0, alpha, q));        // decay broadcast

    ggml_tensor * wkv_state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    ggml_tensor * wkv = ggml_rwkv_wkv7(ctx0, r_in, w_in, k_in, v_in, a_in, b_in, wkv_state);

    ggml_tensor * core      = ggml_view_1d(ctx0, wkv, value_dim * n_tokens, 0);
    ggml_tensor * new_state = ggml_view_1d(ctx0, wkv, hparams.n_embd_s() * n_seqs,
                                           value_dim * n_tokens * ggml_element_size(wkv));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state,
        ggml_view_1d(ctx0, ssm_states_all, hparams.n_embd_s() * n_seqs,
                     hparams.n_embd_s() * kv_head * ggml_element_size(ssm_states_all))));

    // gated RMSNorm: RMSNorm(core) * silu(z)  (ssm_norm is NOT zero-centered)
    core = ggml_reshape_3d(ctx0, core, head_dim, n_head, n_tokens);
    core = build_norm(core, layer.ssm_norm, NULL, LLM_NORM_RMS, il);
    z    = ggml_reshape_3d(ctx0, ggml_cont(ctx0, z), head_dim, n_head, n_tokens);
    core = ggml_mul(ctx0, core, ggml_silu(ctx0, z));

    core = ggml_reshape_2d(ctx0, core, value_dim, n_tokens);
    cur  = build_lora_mm(layer.ssm_out, core); // {n_embd, n_tokens}
    cb(cur, "linear_attn_out", il);
    return cur;
}

llm_build_qwen3_5::llm_build_qwen3_5(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context_mamba(params) {

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos = build_inp_pos();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (hparams.is_recurrent(il)) {
            cur = build_qwen3_5_linear_attn_layer(inp->get_recr(), cur, model, ubatch, il);
        } else {
            cur = build_qwen3_5_attention_layer(cur, inp_pos, inp->get_attn(), model, il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // dense SwiGLU MLP
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, NULL,
                model.layers[il].ffn_gate, NULL, NULL,
                model.layers[il].ffn_down, NULL, NULL,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

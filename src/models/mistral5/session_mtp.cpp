// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/mistral5/mxfp8_screen.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prof.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
int draft_vocab_of(int n_vocab) {
    const char* s = std::getenv("MISTRAL5_DRAFT_VOCAB");
    if (!s || !s[0]) return n_vocab;
    const int v = std::atoi(s);
    if (v < 1024 || v >= n_vocab) return n_vocab;
    return (v / 16) * 16;
}
}  // namespace

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.ffh, stream_);
        mx8(w, mt.eh, w.ffh, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
        moe_start(w, mt.moe, w.xr, 1, true);
        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
        add(ds_.x, w.upd, ds_.res, E, stream_);
        bk::rms_norm_rows(ds_.res, mt.ffn_norm, 1, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, 1, w.upd);
        moe_finish(w, mt.moe, 1, true, w.routed);
        add(w.routed, w.upd, w.upd, E, stream_);
        add(w.upd, ds_.res, w.upd, E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, 1, E, eps, w.hn, stream_);
        bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
        if (m_.head_screen()) {
            bk::PdlScope pdl(true, true);
            mxfp8_screen_top1(m_.head_screen(), m_.head().w, w.xq, E, g_.n_vocab, ds_.screen_scr,
                              ds_.io + kMaxDrafts + 1 + j, ds_.prob + j, stream_);
        } else {
            const int dv = draft_vocab_of(g_.n_vocab);
            bk::native_mxfp8_mmvq(m_.head().w, w.xq, ds_.logits, E, dv, 1, stream_);
            bk::sample_tokens(ds_.logits, 1, dv, nullptr, 0, greedy, ds_.io + kMaxDrafts + 1 + j, stream_);
            bk::row_logprobs(ds_.logits, 1, dv, ds_.io + kMaxDrafts + 1 + j, 0, ds_.lp + (size_t) j * bk::kLogprobStride,
                             ds_.lp_scr, stream_);
        }
    }
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    const bool pr = prof::on();
    const auto t0 = pr ? prof::Clock::now() : prof::Clock::time_point{};
    ds_.pending = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context()) return {};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (!ensure_positions(pos + n, err)) return {};   // no drafts past the backed positions; the next window grows them
    if (stale_ || !settle(pos, err)) return {};   // the next window reports what is wrong
    if (mtp_next_ != pos - 1) return {};          // no state for the row before the anchor
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_draft(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos - 1 + n - 1);
    const uint64_t key = ((uint64_t) keys << 8) | (uint64_t) n;
    try {
        auto it = ds_.graphs.find(key);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (ds_.direct.insert(key).second) {
            draft_chain(n, keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            draft_chain(n, keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            ds_.graphs.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    m_.experts()->issue_draft_copies();
    m_.experts()->end_draft(1, stream_);
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    if (m_.head_screen()) {
        cudaMemcpyAsync(ds_.prob_h, ds_.prob, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    } else {
        cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    }
    ds_.pending = n;
    if (pr) prof::get().mtp_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(prof::Clock::now() - t0).count(), std::memory_order_relaxed);
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    const bool pr = prof::on();
    const auto t0 = pr ? prof::Clock::now() : prof::Clock::time_point{};
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        conf[i] = m_.head_screen() ? ds_.prob_h[i] : std::exp(ds_.lp_h[(size_t) i * bk::kLogprobStride]);
    }
    ds_.pending = 0;
    if (pr) {
        prof::get().mtp_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(prof::Clock::now() - t0).count(), std::memory_order_relaxed);
        prof::get().mtp_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return {};
}

}  // namespace basalt::models::mistral5
